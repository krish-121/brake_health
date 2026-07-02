import os
import librosa
import numpy as np
import joblib
from scipy.signal import butter, filtfilt

class EnhancedBrakeHealthMonitor:
    def __init__(self, model_path=r"d:\Tata hackathon\xgboost_model_enhanced.pkl"):
        # Load the enhanced XGBoost model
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
        
    def _extract_features(self, y, sr):
        # Taking raw audio data instead of file_path to allow testing in-memory mixed audio
        y_filtered = self._bandpass_filter(y, sr)
        
        # Original features
        cent = librosa.feature.spectral_centroid(y=y_filtered, sr=sr)
        cent_mean = np.mean(cent)
        
        onset_env = librosa.onset.onset_strength(y=y_filtered, sr=sr)
        flux_mean = np.mean(onset_env)
        
        S = np.abs(librosa.stft(y_filtered))
        peak_amp = np.max(S)
        
        y_harm, y_perc = librosa.effects.hpss(y_filtered)
        harm_energy = np.sum(y_harm**2)
        perc_energy = np.sum(y_perc**2)
        hnr = 10 * np.log10(harm_energy / (perc_energy + 1e-10)) if perc_energy > 0 else 0
        
        # Enhanced features
        mfccs = librosa.feature.mfcc(y=y_filtered, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs, axis=1).tolist()
        
        rolloff = librosa.feature.spectral_rolloff(y=y_filtered, sr=sr)
        rolloff_mean = np.mean(rolloff)
        
        zcr = librosa.feature.zero_crossing_rate(y_filtered)
        zcr_mean = np.mean(zcr)
        
        return [cent_mean, flux_mean, peak_amp, hnr, rolloff_mean, zcr_mean] + mfccs_mean

    def analyze_audio_data(self, y, sr):
        """
        Takes raw audio array and returns {health, drift, status}
        """
        try:
            features = self._extract_features(y, sr)
            features = np.array([features])
        except Exception as e:
            return {"error": str(e)}
        
        # XGBoost requires a 2D array, predict_proba returns a 2D array
        probs = self.model.predict_proba(features)[0]
        prob_normal = float(probs[0])
        is_abnormal = int(self.model.predict(features)[0]) == 1
        
        status = "WEAR DETECTED" if is_abnormal else "NORMAL"
        
        # Calculate drift
        drift = 0.0
        if len(self.normal_history) > 0:
            baseline = np.mean(self.normal_history, axis=0)
            relative_diffs = np.abs(features[0] - baseline) / (np.abs(baseline) + 1e-5)
            drift = float(np.mean(relative_diffs))
        
        if not is_abnormal:
            self.normal_history.append(features[0])
            if len(self.normal_history) > self.MAX_HISTORY:
                self.normal_history.pop(0)
                
        health_score = round(prob_normal * 100, 1)
        
        return {
            "health": health_score,
            "drift": round(drift, 4),
            "status": status
        }
