import os
import time
import glob
from threading import Thread
from flask import Flask, render_template
from flask_socketio import SocketIO

from inference import BrakeHealthMonitor

app = Flask(__name__)
# Allow cross-origin for testing
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize the model wrapper
monitor = BrakeHealthMonitor()

# Simulation settings
simulation_thread = None
TEST_NORMAL_DIR = r"d:\Tata hackathon\dataset_split\test\id_00\normal"
TEST_ABNORMAL_DIR = r"d:\Tata hackathon\dataset_split\test\id_00\abnormal"

def live_feed_simulation():
    """
    Background thread that simulates a live microphone feed.
    It reads normal and abnormal audio files sequentially, processes them,
    and broadcasts the results to connected web clients via WebSockets.
    """
    normal_files = glob.glob(os.path.join(TEST_NORMAL_DIR, "*.wav"))[:15]
    abnormal_files = glob.glob(os.path.join(TEST_ABNORMAL_DIR, "*.wav"))[:5]
    
    # We will simulate 8 normal clips, then 3 abnormal clips, then 4 normal, then 2 abnormal
    # to show the drift going up and down on the graph.
    sequence = normal_files[:8] + abnormal_files[:3] + normal_files[8:12] + abnormal_files[3:5]
    
    print("Live feed simulation started. Broadcasting data...")
    
    # Infinite loop to keep the dashboard running during presentation
    while True:
        for file_path in sequence:
            filename = os.path.basename(file_path)
            # Run inference
            result = monitor.analyze_audio(file_path)
            
            # Attach filename just for display if we want
            result['filename'] = filename
            
            # Broadcast to frontend
            socketio.emit('audio_update', result)
            print(f"Broadcasted: {result}")
            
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
