import os
import glob
from inference import BrakeHealthMonitor

def test_0db_files():
    monitor = BrakeHealthMonitor()
    
    normal_dir = r"d:\Tata hackathon\normal"
    abnormal_dir = r"d:\Tata hackathon\abnormal"
    
    normal_files = glob.glob(os.path.join(normal_dir, "*.wav"))
    abnormal_files = glob.glob(os.path.join(abnormal_dir, "*.wav"))
    
    print("Testing 0_dB NORMAL files:")
    print("-" * 60)
    for f in normal_files:
        res = monitor.analyze_audio(f)
        print(f"File: {os.path.basename(f):15} | Predicted: {res['status']:15} | Health Score: {res['health']}%")
        
    print("\nTesting 0_dB ABNORMAL files:")
    print("-" * 60)
    for f in abnormal_files:
        res = monitor.analyze_audio(f)
        print(f"File: {os.path.basename(f):15} | Predicted: {res['status']:15} | Health Score: {res['health']}%")

if __name__ == "__main__":
    test_0db_files()
