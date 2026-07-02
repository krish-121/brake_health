import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

# Paths
base_dir = r"d:\Tata hackathon\dataset_split\train\id_00"

# Find one normal and one abnormal file
normal_files = glob.glob(os.path.join(base_dir, 'normal', '*.wav'))
abnormal_files = glob.glob(os.path.join(base_dir, 'abnormal', '*.wav'))

if not normal_files or not abnormal_files:
    print("Could not find audio files to process.")
    exit(1)

normal_file = normal_files[0]
abnormal_file = abnormal_files[0]

def bandpass_filter(data, sample_rate, lowcut=1000.0, highcut=8000.0, order=5):
    nyq = 0.5 * sample_rate
    highcut = min(highcut, nyq * 0.99)  # Prevent nyquist violation
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def compute_fft(data, sample_rate):
    n = len(data)
    yf = np.fft.rfft(data)
    xf = np.fft.rfftfreq(n, 1 / sample_rate)
    magnitude = np.abs(yf)
    return xf, magnitude

def process_and_plot(normal_path, abnormal_path):
    # Load audio
    sr_n, data_n = wavfile.read(normal_path)
    sr_a, data_a = wavfile.read(abnormal_path)
    
    # Ensure they are floats
    data_n = data_n.astype(np.float32)
    data_a = data_a.astype(np.float32)
    
    # If stereo, convert to mono by taking one channel
    if len(data_n.shape) > 1:
        data_n = data_n[:, 0]
    if len(data_a.shape) > 1:
        data_a = data_a[:, 0]

    # Filter
    filtered_n = bandpass_filter(data_n, sr_n)
    filtered_a = bandpass_filter(data_a, sr_a)
    
    # FFT
    xf_n, mag_n = compute_fft(filtered_n, sr_n)
    xf_a, mag_a = compute_fft(filtered_a, sr_a)
    
    # Create plots
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    
    # Time domain plots
    time_n = np.linspace(0, len(data_n)/sr_n, len(data_n))
    axs[0, 0].plot(time_n, filtered_n, color='blue')
    axs[0, 0].set_title('Filtered Signal - Normal')
    axs[0, 0].set_xlabel('Time [s]')
    axs[0, 0].set_ylabel('Amplitude')
    
    time_a = np.linspace(0, len(data_a)/sr_a, len(data_a))
    axs[0, 1].plot(time_a, filtered_a, color='red')
    axs[0, 1].set_title('Filtered Signal - Abnormal')
    axs[0, 1].set_xlabel('Time [s]')
    axs[0, 1].set_ylabel('Amplitude')
    
    # Frequency domain plots (zoom in on the 0 - 8000 Hz range)
    max_freq_idx = np.searchsorted(xf_n, 8000)
    
    axs[1, 0].plot(xf_n[:max_freq_idx], mag_n[:max_freq_idx], color='blue')
    axs[1, 0].set_title('FFT Spectrum - Normal')
    axs[1, 0].set_xlabel('Frequency [Hz]')
    axs[1, 0].set_ylabel('Magnitude')
    
    axs[1, 1].plot(xf_a[:max_freq_idx], mag_a[:max_freq_idx], color='red')
    axs[1, 1].set_title('FFT Spectrum - Abnormal')
    axs[1, 1].set_xlabel('Frequency [Hz]')
    axs[1, 1].set_ylabel('Magnitude')
    
    plt.tight_layout()
    plot_path = r"d:\Tata hackathon\fft_comparison.png"
    plt.savefig(plot_path)
    print(f"\nSuccessfully generated plot: {plot_path}")

if __name__ == "__main__":
    print(f"Processing normal file: {os.path.basename(normal_file)}")
    print(f"Processing abnormal file: {os.path.basename(abnormal_file)}")
    process_and_plot(normal_file, abnormal_file)
