import soundfile as sf
import numpy as np
from scipy.signal import fftconvolve, oaconvolve, windows, butter, lfilter
import librosa
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Button, Slider
import sofar
import pyaudio
import threading
import queue
from collections import deque
# =========================
# CONFIGURATION
# =========================
SOFA_FILE = "mit_kemar_normal_pinna.sofa"  # Path to your SOFA file
INPUT_AUDIO = "amoeba.mp3"  # Your input audio file
OUTPUT_AUDIO = "spatial_audio.wav"  # Output file name

# Global variables for interactive control
sound_position = np.array([2.0, 0.0, 0.0])  # Initial position (x, y, z)
head_position = np.array([0.0, 0.0, 0.0])
head_direction = np.array([1.0, 0.0, 0.0])  # Head looking in +X direction initially

# Load SOFA file once at startup
print(f"Loading SOFA file: {SOFA_FILE}")
try:
    sofa_data = sofar.read_sofa(SOFA_FILE)
    print(f"✅ SOFA file loaded successfully!")
    # Access SOFA attributes correctly for sofar library
    if hasattr(sofa_data, 'SourcePosition'):
        print(f"   Measurements: {sofa_data.SourcePosition.shape[0]}")
    if hasattr(sofa_data, 'sample_rate'):
        print(f"   Sample rate: {sofa_data.sample_rate} Hz")
except Exception as e:
    print(f"❌ Error loading SOFA file: {e}")
    print(f"   Please make sure '{SOFA_FILE}' is in the same directory")
    exit(1)

def get_hrtf_from_sofa(azimuth, elevation):
    """
    Get HRTF impulse responses from SOFA file.
    
    Args:
        azimuth: angle in degrees (0=front, 90=right, 180=back, 270=left)
        elevation: angle in degrees (-90=below to 90=above)
    
    Returns:
        hl, hr: left and right ear impulse responses
    """
    # Clamp values to reasonable ranges
    elevation = max(-90, min(90, elevation))
    azimuth = azimuth % 360
    
    try:
        # sofar library uses different method to access IRs
        # Get source positions (azimuth, elevation, radius)
        source_positions = sofa_data.SourcePosition
        
        # Find closest measurement to desired angles
        # SOFA positions are typically in spherical coordinates (azimuth, elevation, radius)
        azimuths = source_positions[:, 0]
        elevations = source_positions[:, 1]
        
        # Calculate angular distance to find nearest measurement
        azim_diff = np.abs(azimuths - azimuth)
        azim_diff = np.minimum(azim_diff, 360 - azim_diff)  # Handle wrap-around
        elev_diff = np.abs(elevations - elevation)
        
        # Combined angular distance
        angular_distance = np.sqrt(azim_diff**2 + elev_diff**2)
        nearest_idx = np.argmin(angular_distance)
        
        # Get IR data (shape is typically [measurements, receivers, samples])
        # receivers: 0=left ear, 1=right ear
        ir_data = sofa_data.Data_IR
        
        hl = ir_data[nearest_idx, 0, :]  # Left ear
        hr = ir_data[nearest_idx, 1, :]  # Right ear
        
        return hl, hr
    except Exception as e:
        print(f"⚠️  Warning: Could not get HRTF at azim={azimuth}°, elev={elevation}°")
        print(f"   Error: {e}")
        print(f"   Using first measurement as fallback")
        # Fallback to first measurement
        ir_data = sofa_data.Data_IR
        return ir_data[0, 0, :], ir_data[0, 1, :]
    
def apply_distance_effect(audio, distance, sr):
    """
    Apply distance attenuation and air absorption.
    
    Distance effects:
    - Amplitude decreases with distance (inverse square law)
    - High frequencies attenuate more (air absorption)
    - Adds slight reverb for far distances
    """
    # Clamp distance to reasonable range
    distance = max(0.5, min(distance, 10.0))
    
    # 1. Amplitude attenuation (inverse square law, but scaled for perception)
    # Reference distance is 1.4m (HRTF measurement distance)
    reference_distance = 1.4
    attenuation = reference_distance / distance
    audio_attenuated = audio * attenuation
    
    # 2. Air absorption (low-pass filter for distant sounds)
    if distance > 2.0:
        cutoff = 20000 / (distance ** 0.5)
        cutoff = max(2000, min(cutoff, sr / 2 - 1000))
        
        nyquist = sr / 2
        normalized_cutoff = cutoff / nyquist
        b, a = butter(2, normalized_cutoff, btype='low')
        audio_attenuated = lfilter(b, a, audio_attenuated)
    
    # 3. Simple early reflections for distance > 3m
    if distance > 3.0:
        delay_samples = int(0.05 * sr)
        reflection_gain = 0.1 * (distance / 10.0)
        
        reflection = np.zeros_like(audio_attenuated)
        reflection[delay_samples:] = audio_attenuated[:-delay_samples] * reflection_gain
        audio_attenuated = audio_attenuated + reflection
    
    return audio_attenuated

def apply_hrtf(audio, hl, hr):
    """Convolve mono audio with left/right HRTFs."""
    left = fftconvolve(audio, hl, mode='same')
    right = fftconvolve(audio, hr, mode='same')
    stereo = np.vstack([left, right]).T
    return stereo

def calculate_spatial_params(sound_pos, head_pos, head_dir):
    """
    Calculate elevation, azimuth, and distance from head to sound source.
    
    Returns:
        elevation: angle above/below horizontal plane (-90 to 90)
        azimuth: angle in horizontal plane (0=front, 90=right, 180=back, 270=left)
        distance: distance in meters
    """
    # Vector from head to sound
    rel_vec = sound_pos - head_pos
    distance = np.linalg.norm(rel_vec)
    
    if distance < 0.01:
        return 0, 0, 0.5
    
    # Normalize
    rel_vec_norm = rel_vec / distance
    
    # Calculate elevation (angle from horizontal plane)
    elevation = np.arcsin(np.clip(rel_vec_norm[2], -1, 1)) * 180 / np.pi
    
    # Project onto horizontal plane for azimuth calculation
    horizontal_vec = np.array([rel_vec[0], rel_vec[1], 0])
    horizontal_dist = np.linalg.norm(horizontal_vec)
    
    if horizontal_dist < 0.01:
        # Sound is directly above or below
        azimuth = 0
    else:
        horizontal_vec_norm = horizontal_vec / horizontal_dist
        
        # Create coordinate system based on head direction
        forward = np.array([head_dir[0], head_dir[1], 0])
        forward_norm = forward / (np.linalg.norm(forward) + 1e-8)
        right = np.array([forward_norm[1], -forward_norm[0], 0])
        
        # Calculate azimuth using dot and cross products
        forward_component = np.dot(horizontal_vec_norm, forward_norm)
        right_component = np.dot(horizontal_vec_norm, right)
        
        azimuth = np.arctan2(right_component, forward_component) * 180 / np.pi
        azimuth = azimuth % 360
    
    return elevation, azimuth, distance

def draw_head(ax, position, direction, scale=0.3):
    """Draw a simple head representation with direction indicator."""
    x, y, z = position
    
    # Head (sphere)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    xs = scale * np.outer(np.cos(u), np.sin(v)) + x
    ys = scale * np.outer(np.sin(u), np.sin(v)) + y
    zs = scale * np.outer(np.ones(np.size(u)), np.cos(v)) + z
    ax.plot_surface(xs, ys, zs, color='lightblue', alpha=0.6)
    
    # Direction arrow (nose)
    arrow_length = scale * 1.5
    ax.quiver(x, y, z, 
              direction[0] * arrow_length, 
              direction[1] * arrow_length, 
              direction[2] * arrow_length,
              color='red', arrow_length_ratio=0.3, linewidth=2)
    
    # Ears (small spheres)
    ear_offset = scale * 0.8
    right_vec = np.array([direction[1], -direction[0], 0])
    right_vec = right_vec / (np.linalg.norm(right_vec) + 1e-8) * ear_offset
    
    # Right ear
    ax.scatter([x + right_vec[0]], [y + right_vec[1]], [z], 
               color='peachpuff', s=100, alpha=0.8)
    # Left ear
    ax.scatter([x - right_vec[0]], [y - right_vec[1]], [z], 
               color='peachpuff', s=100, alpha=0.8)

def process_audio(sound_pos, head_pos, head_dir):
    """Process audio with calculated spatial parameters."""
    print(f"\n{'='*50}")
    print(f"Loading audio from: {INPUT_AUDIO}")
    audio, sr = librosa.load(INPUT_AUDIO, sr=None, mono=True)
    
    # Calculate spatial parameters
    elevation, azimuth, distance = calculate_spatial_params(sound_pos, head_pos, head_dir)
    
    print(f"\n📍 Sound Position: ({sound_pos[0]:.2f}, {sound_pos[1]:.2f}, {sound_pos[2]:.2f})")
    print(f"👤 Head Position: ({head_pos[0]:.2f}, {head_pos[1]:.2f}, {head_pos[2]:.2f})")
    print(f"👁️  Head Direction: ({head_dir[0]:.2f}, {head_dir[1]:.2f}, {head_dir[2]:.2f})")
    print(f"\n🎯 Calculated Parameters:")
    print(f"   Elevation: {elevation:.1f}°")
    print(f"   Azimuth: {azimuth:.1f}°")
    print(f"   Distance: {distance:.2f}m")
    
    # Apply distance effects
    print(f"Applying distance effects...")
    audio = apply_distance_effect(audio, distance, sr)
    
    # Get HRTF from SOFA file
    print(f"Getting HRTF from SOFA file...")
    hl, hr = get_hrtf_from_sofa(azimuth, elevation)
    
    # Apply windowing
    window = windows.hann(len(audio))
    audio_windowed = audio * window
    
    # Apply HRTF
    print(f"Applying HRTF convolution...")
    output = apply_hrtf(audio_windowed, hl, hr)
    
    # Remove DC offset and normalize
    output = output - np.mean(output, axis=0)
    max_val = np.max(np.abs(output))
    if max_val > 0:
        output = output / max_val * 0.95
    
    sf.write(OUTPUT_AUDIO, output, sr)
    print(f"\n✅ 3D audio saved to: {OUTPUT_AUDIO}")
    print(f"{'='*50}\n")

class RealtimeAudioProcessor:
    def __init__(self, audio_file, sofa_data, chunk_size=2048):
        self.sofa_data = sofa_data
        self.chunk_size = chunk_size
        self.is_playing = False
        self.position_queue = queue.Queue()
        
        # Load audio
        print(f"Loading audio: {audio_file}")
        self.audio, self.sr = librosa.load(audio_file, sr=None, mono=True)
        self.audio_pos = 0
        
        # PyAudio setup
        self.p = pyaudio.PyAudio()
        self.stream = None
        
        # Current spatial parameters (will be updated from main thread)
        self.current_sound_pos = np.array([2.0, 0.0, 0.0])
        self.current_head_pos = np.array([0.0, 0.0, 0.0])
        self.current_head_dir = np.array([1.0, 0.0, 0.0])
        
        # Cache for HRTF to avoid repeated lookups
        self.hrtf_cache = {}
        self.last_azimuth = None
        self.last_elevation = None

        # Buffers to store leftover samples (for smooth overlap)
        self.left_tail = np.zeros(256, dtype=np.float32)
        self.right_tail = np.zeros(256, dtype=np.float32)

        # Add after the existing tail buffers:
        self.left_tail = np.zeros(256, dtype=np.float32)
        self.right_tail = np.zeros(256, dtype=np.float32)

        # Add these new lines for HRTF smoothing:
        self.prev_hl = None
        self.prev_hr = None
        self.hrtf_fade_samples = 512  # Crossfade length when HRTF changes
        self.fade_counter = 0

        
    def get_hrtf_cached(self, azimuth, elevation):
        """Get HRTF with caching to reduce computation."""
        # Round to nearest degree for caching
        azim_key = round(azimuth)
        elev_key = round(elevation)
        cache_key = (azim_key, elev_key)
        
        if cache_key not in self.hrtf_cache:
            self.hrtf_cache[cache_key] = get_hrtf_from_sofa(azimuth, elevation)
        
        return self.hrtf_cache[cache_key]
    
    def update_position(self, sound_pos, head_pos, head_dir):
        """Update spatial parameters (called from main thread)."""
        self.current_sound_pos = sound_pos.copy()
        self.current_head_pos = head_pos.copy()
        self.current_head_dir = head_dir.copy()
        
    def audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback - processes audio in real-time."""
        if not self.is_playing:
            return (np.zeros(frame_count * 2, dtype=np.float32).tobytes(), pyaudio.paContinue)
        
        # Get chunk of audio
        end_pos = min(self.audio_pos + frame_count, len(self.audio))
        audio_chunk = self.audio[self.audio_pos:end_pos]
        
        # Loop if we reach the end
        if len(audio_chunk) < frame_count:
            remaining = frame_count - len(audio_chunk)
            audio_chunk = np.concatenate([audio_chunk, self.audio[:remaining]])
            self.audio_pos = remaining
        else:
            self.audio_pos = end_pos
        
        # Calculate spatial parameters
        elevation, azimuth, distance = calculate_spatial_params(
            self.current_sound_pos, self.current_head_pos, self.current_head_dir)
        
        # Apply distance effects
        audio_processed = apply_distance_effect(audio_chunk, distance, self.sr)
        
        # Get HRTF (cached)
        hl, hr = self.get_hrtf_cached(azimuth, elevation)
        
        # Limit HRTF length
        hrtf_len = min(len(hl), 256)
        hl_short = hl[:hrtf_len]
        hr_short = hr[:hrtf_len]
        
        # Check if HRTF changed (position moved)
        hrtf_changed = (self.prev_hl is None or 
                        not np.array_equal(hl_short, self.prev_hl))
        
        if hrtf_changed and self.prev_hl is not None:
            # HRTF changed - do crossfade between old and new HRTF
            # Process with old HRTF
            left_old = oaconvolve(audio_processed, self.prev_hl, mode='full')
            right_old = oaconvolve(audio_processed, self.prev_hr, mode='full')
            
            # Process with new HRTF
            left_new = oaconvolve(audio_processed, hl_short, mode='full')
            right_new = oaconvolve(audio_processed, hr_short, mode='full')
            
            # Crossfade between old and new
            fade_length = min(frame_count, self.hrtf_fade_samples)
            fade_in = np.linspace(0, 1, fade_length)
            fade_out = 1 - fade_in
            
            left_conv = left_old.copy()
            right_conv = right_old.copy()
            left_conv[:fade_length] = (left_old[:fade_length] * fade_out + 
                                        left_new[:fade_length] * fade_in)
            right_conv[:fade_length] = (right_old[:fade_length] * fade_out + 
                                        right_new[:fade_length] * fade_in)
            
            # After fade, use new HRTF
            if len(left_conv) > fade_length:
                left_conv[fade_length:] = left_new[fade_length:]
                right_conv[fade_length:] = right_new[fade_length:]
        else:
            # No change or first frame - process normally
            left_conv = oaconvolve(audio_processed, hl_short, mode='full')
            right_conv = oaconvolve(audio_processed, hr_short, mode='full')
        
        # Store current HRTF for next iteration
        self.prev_hl = hl_short.copy()
        self.prev_hr = hr_short.copy()
        
        # Overlap-add: Add the tail from previous chunk
        left_conv[:len(self.left_tail)] += self.left_tail
        right_conv[:len(self.right_tail)] += self.right_tail
        
        # Extract current frame
        left = left_conv[:frame_count]
        right = right_conv[:frame_count]
        
        # Store tail for next iteration
        tail_len = len(self.left_tail)
        self.left_tail = left_conv[frame_count:frame_count + tail_len].copy()
        self.right_tail = right_conv[frame_count:frame_count + tail_len].copy()
        
        # Interleave stereo
        stereo = np.zeros(frame_count * 2, dtype=np.float32)
        stereo[0::2] = left
        stereo[1::2] = right
        
        # Normalize more gently
        max_val = np.max(np.abs(stereo))
        if max_val > 0.95:
            stereo = stereo / max_val * 0.8
        
        return (stereo.tobytes(), pyaudio.paContinue)
    
    def start(self):
        """Start real-time audio playback."""
        if self.is_playing:
            return
        
        self.is_playing = True
        self.audio_pos = 0
        
        self.stream = self.p.open(
            format=pyaudio.paFloat32,
            channels=2,
            rate=self.sr,
            output=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self.audio_callback
        )
        
        self.stream.start_stream()
        print("▶️  Real-time audio started!")
    
    def stop(self):
        """Stop real-time audio playback."""
        if not self.is_playing:
            return
        
        self.is_playing = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        print("⏹️  Real-time audio stopped!")
    
    def toggle(self):
        """Toggle playback on/off."""
        if self.is_playing:
            self.stop()
        else:
            self.start()
    
    def cleanup(self):
        """Cleanup resources."""
        self.stop()
        self.p.terminate()

class Interactive3DAudio:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 9))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.sound_pos = sound_position.copy()
        self.head_pos = head_position.copy()
        self.head_dir = head_direction.copy()
        self.sound_point = None
        
        # Initialize real-time audio processor
        self.audio_processor = RealtimeAudioProcessor(INPUT_AUDIO, sofa_data, chunk_size=4096)
        
        self.setup_plot()
        self.setup_controls()
        self.update_display()
        
    def setup_plot(self):
        """Setup the 3D plot."""
        self.ax.set_xlim([-5, 5])
        self.ax.set_ylim([-5, 5])
        self.ax.set_zlim([-5, 5])
        self.ax.set_xlabel('X (Forward/Back)', fontsize=10)
        self.ax.set_ylabel('Y (Left/Right)', fontsize=10)
        self.ax.set_zlabel('Z (Up/Down)', fontsize=10)
        self.ax.set_title('Interactive 3D Audio Spatializer (SOFA HRTF)\nUse sliders on the right to position sound source', 
                          fontsize=12, fontweight='bold')
        
        # Add grid
        self.ax.grid(True, alpha=0.3)
        
    def setup_controls(self):
        """Setup control buttons and sliders."""
        # Play/Pause button (replaces Generate Audio)
        ax_play = plt.axes([0.30, 0.02, 0.15, 0.04])
        self.btn_play = Button(ax_play, '▶️  Start Real-Time', color='lightgreen')
        self.btn_play.on_clicked(self.toggle_audio)
        
        # Save Audio button
        ax_save = plt.axes([0.47, 0.02, 0.15, 0.04])
        self.btn_save = Button(ax_save, '💾 Save Audio', color='lightyellow')
        self.btn_save.on_clicked(self.generate_audio)
        
        # Reset button
        ax_reset = plt.axes([0.64, 0.02, 0.1, 0.04])
        self.btn_reset = Button(ax_reset, 'Reset', color='lightcoral')
        self.btn_reset.on_clicked(self.reset_position)
        
        # Sliders for X, Y, Z position (keep as is)
        ax_slider_x = plt.axes([0.92, 0.25, 0.03, 0.5])
        ax_slider_y = plt.axes([0.96, 0.25, 0.03, 0.5])
        ax_slider_z = plt.axes([0.88, 0.25, 0.03, 0.5])
        
        self.slider_x = Slider(ax_slider_x, 'X', -5, 5, valinit=self.sound_pos[0], 
                            orientation='vertical', color='red')
        self.slider_y = Slider(ax_slider_y, 'Y', -5, 5, valinit=self.sound_pos[1], 
                            orientation='vertical', color='green')
        self.slider_z = Slider(ax_slider_z, 'Z', -5, 5, valinit=self.sound_pos[2], 
                            orientation='vertical', color='blue')
        
        self.slider_x.on_changed(self.update_x)
        self.slider_y.on_changed(self.update_y)
        self.slider_z.on_changed(self.update_z)
        
    def update_display(self):
        """Update the 3D visualization."""
        self.ax.clear()
        self.setup_plot()
        
        # Draw head
        draw_head(self.ax, self.head_pos, self.head_dir)
        
        # Draw sound source
        self.sound_point = self.ax.scatter([self.sound_pos[0]], 
                                          [self.sound_pos[1]], 
                                          [self.sound_pos[2]], 
                                          color='orange', s=200, 
                                          marker='o', edgecolors='black', 
                                          linewidths=2, label='Sound Source')
        
        # Draw connection line
        self.ax.plot([self.head_pos[0], self.sound_pos[0]],
                    [self.head_pos[1], self.sound_pos[1]],
                    [self.head_pos[2], self.sound_pos[2]],
                    'g--', alpha=0.5, linewidth=1)
        
        # Calculate and display parameters
        elevation, azimuth, distance = calculate_spatial_params(
            self.sound_pos, self.head_pos, self.head_dir)
        
        info_text = f"Elevation: {elevation:.1f}°\n"
        info_text += f"Azimuth: {azimuth:.1f}°\n"
        info_text += f"Distance: {distance:.2f}m"
        
        self.ax.text2D(0.02, 0.98, info_text, transform=self.ax.transAxes,
                      fontsize=11, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                      family='monospace')
        
        # Add legend
        self.ax.legend(loc='upper right')
        
        self.fig.canvas.draw_idle()
    
    def update_x(self, val):
        """Update X position from slider."""
        self.sound_pos[0] = val
        self.audio_processor.update_position(self.sound_pos, self.head_pos, self.head_dir)
        self.update_display()

    def update_y(self, val):
        """Update Y position from slider."""
        self.sound_pos[1] = val
        self.audio_processor.update_position(self.sound_pos, self.head_pos, self.head_dir)
        self.update_display()

    def update_z(self, val):
        """Update Z position from slider."""
        self.sound_pos[2] = val
        self.audio_processor.update_position(self.sound_pos, self.head_pos, self.head_dir)
        self.update_display()
    
    def generate_audio(self, event):
        """Generate audio with current spatial configuration."""
        print("\n🎵 Generating spatial audio...")
        process_audio(self.sound_pos, self.head_pos, self.head_dir)
    
    def reset_position(self, event):
        """Reset sound source to initial position."""
        self.sound_pos = np.array([2.0, 0.0, 0.0])
        self.slider_x.set_val(2.0)
        self.slider_y.set_val(0.0)
        self.slider_z.set_val(0.0)
        self.update_display()
    
    def toggle_audio(self, event):
        """Toggle real-time audio playback."""
        self.audio_processor.toggle()
        if self.audio_processor.is_playing:
            self.btn_play.label.set_text('⏸️  Pause')
            self.btn_play.color = 'lightcoral'
        else:
            self.btn_play.label.set_text('▶️  Start Real-Time')
            self.btn_play.color = 'lightgreen'
        self.fig.canvas.draw_idle()

    def generate_audio(self, event):
        """Generate and save audio file with current spatial configuration."""
        print("\n💾 Saving spatial audio to file...")
        process_audio(self.sound_pos, self.head_pos, self.head_dir)

    def show(self):
        """Display the interactive plot."""
        def on_close(event):
            self.audio_processor.cleanup()
        
        self.fig.canvas.mpl_connect('close_event', on_close)
        plt.show()

    def show(self):
        """Display the interactive plot."""
        plt.show()

if __name__ == "__main__":
    print("🎧 Interactive 3D Audio Spatializer (REAL-TIME)")
    print("="*50)
    print("Instructions:")
    print("  1. Click '▶️ Start Real-Time' to begin audio playback")
    print("  2. Move the sliders to change sound position in REAL-TIME")
    print("     - Z (Blue): Up/Down")
    print("     - X (Red): Forward/Back")
    print("     - Y (Green): Left/Right")
    print("  3. Hear the spatial effect change as you move the source!")
    print("  4. Click '💾 Save Audio' to export current position to file")
    print("  5. Click '⏸️ Pause' to stop playback")
    print("="*50)
    
    app = Interactive3DAudio()
    app.show()