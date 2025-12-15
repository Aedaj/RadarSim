import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c, pi


class SARSimulator:
    def __init__(self, fc, bw, prf, fs, duration):
        """
        Initialize Radar System Parameters
        :param fc: Carrier Frequency (Hz) - e.g., 9.6e9 for X-Band
        :param bw: Bandwidth (Hz) - e.g., 100e6
        :param prf: Pulse Repetition Frequency (Hz)
        :param fs: Sampling Rate (Hz)
        :param duration: Pulse Duration (s)
        """
        self.fc = fc
        self.bw = bw
        self.prf = prf
        self.fs = fs
        self.tau_p = duration
        self.wavelength = c / fc

        # Derived Parameters
        self.pri = 1.0 / prf
        self.chirp_rate = bw / duration

        # Waveform generation (Baseband LFM Chirp)
        self.num_samples = int(fs * duration)
        self.t_p = np.linspace(-duration / 2, duration / 2, self.num_samples)
        self.waveform = np.exp(1j * pi * self.chirp_rate * self.t_p ** 2)

        print(f"--- RADAR INITIALIZED ---")
        print(f"Band: {fc / 1e9:.2f} GHz | Resolution: {c / (2 * bw):.2f} m")
        print(f"PRF: {prf} Hz | Samples per pulse: {self.num_samples}")

    def generate_flight_path(self, start_pos, velocity, flight_time):
        """
        Simulate the SAR platform trajectory (Azimuth)
        :param start_pos: [x, y, z] in meters
        :param velocity: [vx, vy, vz] in m/s
        :param flight_time: Total acquisition time in seconds
        """
        num_pulses = int(flight_time * self.prf)
        times = np.linspace(0, flight_time, num_pulses)
        path = np.zeros((num_pulses, 3))

        for i, t in enumerate(times):
            path[i, :] = np.array(start_pos) + np.array(velocity) * t

        self.platform_pos = path
        self.slow_time = times
        print(f"--- FLIGHT PATH GENERATED ---")
        print(f"Pulses: {num_pulses} | Coverage: {np.linalg.norm(np.array(velocity) * flight_time):.2f} m")
        return path

    def ray_trace_scene(self, targets):
        """
        THE RAY TRACER (Simplified SBR)
        In a full Sionna/Mitsuba implementation, this function would:
        1. Load a .obj/.ply mesh.
        2. Shoot rays from self.platform_pos[i] to the scene.
        3. Return hit distance (range) and material reflectivity (rcs).

        Here, we calculate exact vector distances for 'Point Targets' to allow
        perfect validation of the Signal Processing.
        """
        num_pulses = self.platform_pos.shape[0]
        # Fast-time window (Range)
        max_range = 10000  # m
        # Range gate samples
        num_range_bins = int((2 * max_range / c) * self.fs)

        # The Raw Data Matrix (Azimuth x Range)
        raw_data = np.zeros((num_pulses, num_range_bins), dtype=np.complex64)

        print("--- SHOOTING RAYS & GENERATING PHASE HISTORY ---")

        # For every pulse (Azimuth step)
        for i in range(num_pulses):
            sensor_loc = self.platform_pos[i]

            # Initialize received signal for this pulse
            rx_signal = np.zeros(num_range_bins, dtype=np.complex64)

            # "Ray Trace" against every target in the scene
            for target in targets:
                t_pos = np.array(target['pos'])
                rcs = target['rcs']

                # Vector Algebra: Calculate Slant Range R(eta)
                # This aligns with R_s = r_1 logic
                r_vec = t_pos - sensor_loc
                slant_range = np.linalg.norm(r_vec)

                # Round trip time delay
                tau = 2 * slant_range / c

                # Calculate attenuation (Radar Range Equation basics)
                # 1/R^4 loss (2-way) + Phase Rotation
                amplitude = rcs  # Simplified, can add 1/R^4 here
                phase_shift = np.exp(-1j * 4 * pi * self.fc * slant_range / c)

                # Determine start index in fast-time window
                start_idx = int(tau * self.fs)

                # Superimpose the Chirp (Pulse Compression)
                if 0 <= start_idx < (num_range_bins - self.num_samples):
                    # In standard simulation, we add the uncompressed chirp:
                    rx_signal[start_idx: start_idx + self.num_samples] += \
                        amplitude * phase_shift * self.waveform

            raw_data[i, :] = rx_signal

        self.raw_data = raw_data
        return raw_data

    def focus_image_backprojection(self, grid_x, grid_y, z_ref=0):
        """
        Time-Domain Backprojection Algorithm (TDBP)
        Standard rigorous imaging method.
        Maps every pixel (x,y) on the ground to the raw data based on calculated hyperbolas.
        """
        print("--- FORMING IMAGE (BACKPROJECTION) ---")

        nx = len(grid_x)
        ny = len(grid_y)
        image = np.zeros((ny, nx), dtype=np.complex64)

        # Range Compression (Matched Filtering)
        # FFT based correlation
        print("Step 1: Range Compression...")
        matched_filter = np.conj(np.flip(self.waveform))
        compressed_data = np.zeros_like(self.raw_data)

        for i in range(self.raw_data.shape[0]):
            # Convolution in freq domain is multiplication
            spec_data = np.fft.fft(self.raw_data[i, :])
            spec_filter = np.fft.fft(matched_filter, n=len(spec_data))
            compressed_data[i, :] = np.fft.ifft(spec_data * spec_filter)

        print("Step 2: Azimuth Accumulation (Backprojection)...")
        # Iterate over every pixel in the output image grid
        for ix in range(nx):
            for iy in range(ny):
                pixel_pos = np.array([grid_x[ix], grid_y[iy], z_ref])
                pixel_val = 0j

                # Coherent summation over the aperture
                for i in range(len(self.platform_pos)):
                    sensor_loc = self.platform_pos[i]
                    dist = np.linalg.norm(pixel_pos - sensor_loc)
                    tau = 2 * dist / c

                    # Convert time to index in compressed data
                    bin_idx = int(tau * self.fs)

                    if 0 <= bin_idx < compressed_data.shape[1]:
                        # Phase Correction (compensate for the R(eta) phase variation)
                        # We must "deramp" the phase at this specific pixel distance
                        phase_corr = np.exp(1j * 4 * pi * self.fc * dist / c)

                        pixel_val += compressed_data[i, bin_idx] * phase_corr

                image[iy, ix] = pixel_val

        return image


# --- SIMULATION CONFIGURATION ---

# 1. Setup X-Band Radar (typical for high res SAR)
# Parameters similar to TerraSAR-X
sar = SARSimulator(
    fc=9.6e9,  # 9.6 GHz
    bw=150e6,  # 150 MHz Bandwidth
    prf=1000,  # 1000 Hz PRF
    fs=300e6,  # 300 MHz Sampling
    duration=10e-6  # 10 microsecond pulse
)

# 2. Setup Scene (Physics)
# We define 3 Point Scatterers (Vector Coordinates)
targets = [
    {'pos': [0, 0, 0], 'rcs': 1.0},  # Center Target
    {'pos': [20, 10, 0], 'rcs': 0.8},  # Offset Target 1
    {'pos': [-15, -5, 0], 'rcs': 1.2}  # Offset Target 2
]

# 3. Setup Flight Path (Synthetic Aperture)
# Flying at 3000m altitude, 100m/s velocity
path = sar.generate_flight_path(
    start_pos=[-500, -2000, 3000],  # Start [x,y,z]
    velocity=[0, 100, 0],  # Moving in Y (Azimuth)
    flight_time=4.0  # 4 seconds
)

# 4. Run the "Ray Tracer" and Signal Generator
raw_phase_history = sar.ray_trace_scene(targets)

# 5. Form Image
# Define the ground grid to image
grid_x = np.linspace(-30, 30, 61)
grid_y = np.linspace(-30, 30, 61)
focused_image = sar.focus_image_backprojection(grid_x, grid_y)

# 6. Visualization
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(np.abs(raw_phase_history), aspect='auto', cmap='gray')
plt.title("Raw Phase History (Range Compressed)")
plt.xlabel("Fast Time (Range)")
plt.ylabel("Slow Time (Azimuth)")

plt.subplot(1, 2, 2)
# Extent matches grid_x/y
plt.imshow(np.abs(focused_image), origin='lower', extent=[grid_x[0], grid_x[-1], grid_y[0], grid_y[-1]], cmap='inferno')
plt.title("Focused SAR Image (Backprojection)")
plt.xlabel("Ground Range (X)")
plt.ylabel("Azimuth (Y)")
plt.grid(True, color='white', alpha=0.3)

plt.tight_layout()
plt.show()