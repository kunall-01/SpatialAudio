import soundfile as sf
import numpy as np
from scipy.signal import fftconvolve, windows, butter, lfilter
import librosa
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Button, Slider
import sofar

# =========================
# CONFIGURATION
# =========================
SOFA_FILE = "mit_kemar_normal_pinna.sofa"  # Path to your SOFA file
INPUT_AUDIO = "twoholdu.mp3"  # Your input audio file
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

class Interactive3DAudio:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 9))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.sound_pos = sound_position.copy()
        self.head_pos = head_position.copy()
        self.head_dir = head_direction.copy()
        self.sound_point = None
        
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
        # Generate Audio button
        ax_generate = plt.axes([0.35, 0.02, 0.15, 0.04])
        self.btn_generate = Button(ax_generate, 'Generate Audio', color='lightgreen')
        self.btn_generate.on_clicked(self.generate_audio)
        
        # Reset button
        ax_reset = plt.axes([0.55, 0.02, 0.1, 0.04])
        self.btn_reset = Button(ax_reset, 'Reset', color='lightcoral')
        self.btn_reset.on_clicked(self.reset_position)
        
        # Sliders for X, Y, Z position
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
        self.update_display()
    
    def update_y(self, val):
        """Update Y position from slider."""
        self.sound_pos[1] = val
        self.update_display()
    
    def update_z(self, val):
        """Update Z position from slider."""
        self.sound_pos[2] = val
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
    
    def show(self):
        """Display the interactive plot."""
        plt.show()

# Main execution
if __name__ == "__main__":
    print("🎧 Interactive 3D Audio Spatializer (SOFA HRTF)")
    print("="*50)
    print("Instructions:")
    print("  1. Use the sliders on the right to position the sound source:")
    print("     - Z (Blue): Up/Down")
    print("     - X (Red): Forward/Back")
    print("     - Y (Green): Left/Right")
    print("  2. The blue head shows the listener position and direction")
    print("  3. Click 'Generate Audio' to create spatial audio")
    print("  4. Rotate the view to see 3D positioning")
    print("="*50)
    
    app = Interactive3DAudio()
    app.show()