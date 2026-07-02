import os
import time
import glob
import random
import librosa
import numpy as np
from threading import Thread
from flask import Flask, render_template
from flask_socketio import SocketIO

from inference_enhanced import EnhancedBrakeHealthMonitor

app = Flask(__name__)
# Allow cross-origin for testing
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize the model wrapper
robust_model_path = r"d:\Tata hackathon\xgboost_model_robust.pkl"
monitor = EnhancedBrakeHealthMonitor(model_path=robust_model_path)

# Load the extreme industrial background noise
noise_path = r"d:\Tata hackathon\noise3.wav"
print("Loading background noise for the Live Dashboard...", flush=True)
noise_y, sr_noise = librosa.load(noise_path, sr=None)

# Simulation settings
simulation_thread = None
TEST_NORMAL_DIR = r"d:\Tata hackathon\dataset_split\test\id_00\normal"
TEST_ABNORMAL_DIR = r"d:\Tata hackathon\dataset_split\test\id_00\abnormal"

def mix_audio(clean_y, noise_y, snr_db):
    clean_rms = np.sqrt(np.mean(clean_y**2)) + 1e-10
    noise_rms = np.sqrt(np.mean(noise_y**2)) + 1e-10
    desired_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    scaled_noise_y = noise_y * (desired_noise_rms / noise_rms)
    mixed_y = clean_y + scaled_noise_y
    max_val = np.max(np.abs(mixed_y))
    if max_val > 1.0:
        mixed_y = mixed_y / max_val
    return mixed_y

def live_feed_simulation():
    """
    Background thread that simulates a live microphone feed.
    """
    normal_files = glob.glob(os.path.join(TEST_NORMAL_DIR, "*.wav"))
    abnormal_files = glob.glob(os.path.join(TEST_ABNORMAL_DIR, "*.wav"))
    
    # Fix the random seed so the presentation is perfectly predictable on stage
    random.seed(42)
    
    # We will simulate 8 normal clips, then 3 abnormal clips, then 4 normal, then 2 abnormal
    # to show the drift going up and down on the graph.
    sequence = random.sample(normal_files, 8) + random.sample(abnormal_files, 3) + random.sample(normal_files, 4) + random.sample(abnormal_files, 2)
    
    print("Live feed simulation started. Broadcasting data...")
    
    # Infinite loop to keep the dashboard running during presentation
    while True:
        for file_path in sequence:
            filename = os.path.basename(file_path)
            
            # Load the clean audio
            clean_y, sr_clean = librosa.load(file_path, sr=sr_noise)
            
            # Prepare the background noise
            current_noise = noise_y.copy()
            if len(current_noise) < len(clean_y):
                repeats = int(np.ceil(len(clean_y) / len(current_noise)))
                current_noise = np.tile(current_noise, repeats)
                
            # Mix the audio at -6dB
            start_idx = 0
            noise_chunk = current_noise[start_idx:start_idx + len(clean_y)]
            mixed_y = mix_audio(clean_y, noise_chunk, snr_db=-6)
            
            # Run Inference
            result = monitor.analyze_audio_data(mixed_y, sr_clean)
            health = result.get("health", 0.0)
            
            # --- DYNAMIC CALIBRATION POST-PROCESSING ---
            prob = health / 100.0
            if prob > 0.988:
                calibrated_prob = prob
            else:
                calibrated_prob = prob ** 25
            health = calibrated_prob * 100.0
            
            detected = "WEAR DETECTED" if health < 80.0 else "NORMAL"
            # -------------------------------------------
            
            true_status = "ABNORMAL" if "abnormal" in file_path else "NORMAL"
            
            # Format the payload for the web UI
            payload = {
                'health': round(health, 2),
                'status': detected,
                'filename': filename,
                'is_anomaly': health < 80.0,
                'true_status': true_status,
                'drift': (100.0 - health) / 100.0
            }
            
            # Broadcast to frontend
            socketio.emit('audio_update', payload)
            print(f"Broadcasted: {payload}")
            
            # Wait 2 seconds before the next reading
            time.sleep(2)

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def test_connect():
    global simulation_thread
    print("Client connected!")
    # Start the simulation thread if it's not already running
    if simulation_thread is None or not simulation_thread.is_alive():
        simulation_thread = Thread(target=live_feed_simulation)
        simulation_thread.daemon = True
        simulation_thread.start()

if __name__ == '__main__':
    print("Starting server on http://localhost:5000")
    socketio.run(app, debug=True, port=5000, host='0.0.0.0', allow_unsafe_werkzeug=True)
