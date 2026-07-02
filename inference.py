import os
import librosa
import numpy as np
import joblib
from scipy.signal import butter, filtfilt

class BrakeHealthMonitor:
    def __init__(self, model_path=r"d:\Tata hackathon\random_forest_model.pkl"):
        # Load the trained model
        self.model = joblib.load(model_path)
        
        # State for crude drift tracking
        self.normal_history = []
        self.MAX_HISTORY = 20
        
        # Bandpass filter settings
        self.LOWCUT = 1000.0
        self.HIGHCUT = 7999.0
        
    def _bandpass_filter(self, data, sample_rate):
        nyq = 0.5 * sample_rate
        highcut = min(self.HIGHCUT, nyq * 0.99)
        low = self.LOWCUT / nyq
        high = highcut / nyq
        b, a = butter(5, [low, high], btype='band')
        y = filtfilt(b, a, data)
        return y
        
    def _extract_features(self, file_path):
        y, sr = librosa.load(file_path, sr=None)
        y_filtered = self._bandpass_filter(y, sr)
        
        # Feature 1: Spectral Centroid
        cent = librosa.feature.spectral_centroid(y=y_filtered, sr=sr)
        cent_mean = np.mean(cent)
        
        # Feature 2: Spectral Flux (proxy via onset strength)
        onset_env = librosa.onset.onset_strength(y=y_filtered, sr=sr)
        flux_mean = np.mean(onset_env)
        
        # Feature 3: Peak Amplitude
        S = np.abs(librosa.stft(y_filtered))
        peak_amp = np.max(S)
        
        # Feature 4: Harmonic-to-Noise Ratio (HNR)
        y_harm, y_perc = librosa.effects.hpss(y_filtered)
        harm_energy = np.sum(y_harm**2)
        perc_energy = np.sum(y_perc**2)
        hnr = 10 * np.log10(harm_energy / (perc_energy + 1e-10)) if perc_energy > 0 else 0
        
        return [cent_mean, flux_mean, peak_amp, hnr]

    def analyze_audio(self, file_path):
        """
        Takes a wav file path and returns {health, drift, status}
        """
        # 1. Extract features
        try:
            features = self._extract_features(file_path)
        except Exception as e:
            return {"error": str(e)}
        
        # 2. Run classifier
        probs = self.model.predict_proba([features])[0]
        prob_normal = float(probs[0])
        is_abnormal = int(self.model.predict([features])[0]) == 1
        
        status = "WEAR DETECTED" if is_abnormal else "NORMAL"
        
        # 3. Calculate drift
        drift = 0.0
        if len(self.normal_history) > 0:
            # Calculate distance from the rolling baseline
            baseline = np.mean(self.normal_history, axis=0)
            
            # Crude relative distance across all 4 features
            relative_diffs = np.abs(np.array(features) - baseline) / (np.abs(baseline) + 1e-5)
            drift = float(np.mean(relative_diffs))
        
        # 4. Update rolling history only if the clip is classified as normal
        # This keeps our baseline "healthy"
        if not is_abnormal:
            self.normal_history.append(features)
            if len(self.normal_history) > self.MAX_HISTORY:
                self.normal_history.pop(0)
                
        # 5. Format Health Score (1-100 scale)
        health_score = round(prob_normal * 100, 1)
        
        return {
            "health": health_score,
            "drift": round(drift, 4),
            "status": status
        }

if __name__ == "__main__":
    monitor = BrakeHealthMonitor()
    
    # Test a sequence to simulate live feed and watch drift
    test_normal = r"d:\Tata hackathon\dataset_split\test\id_00\normal"
    test_abnormal = r"d:\Tata hackathon\dataset_split\test\id_00\abnormal"
    
    import glob
    normal_clips = glob.glob(os.path.join(test_normal, "*.wav"))[:3]
    abnormal_clips = glob.glob(os.path.join(test_abnormal, "*.wav"))[:2]
    
    # 3 normal followed by 2 abnormal
    sequence = normal_clips + abnormal_clips
    
    print("Running inference test sequence to observe drift...")
    print("-" * 60)
    for clip in sequence:
        filename = os.path.basename(clip)
        result = monitor.analyze_audio(clip)
        print(f"File: {filename:15} | Health: {result['health']:5.1f}% | Drift: {result['drift']:6.4f} | Status: {result['status']}")
    print("-" * 60)
