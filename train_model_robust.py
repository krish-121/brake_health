import os
import glob
import numpy as np
import librosa
import random
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from scipy.signal import butter, filtfilt

# Paths
train_dir = r"d:\Tata hackathon\dataset_split\train"
test_dir = r"d:\Tata hackathon\dataset_split\test"
noise_dir = r"d:\Tata hackathon\vehicle_noises"

# Bandpass filter settings
LOWCUT = 1000.0
HIGHCUT = 7999.0

def bandpass_filter(data, sample_rate, lowcut=LOWCUT, highcut=HIGHCUT, order=5):
    nyq = 0.5 * sample_rate
    highcut = min(highcut, nyq * 0.99)
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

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

def process_single_file(file_path, noise_files):
    try:
        y, sr = librosa.load(file_path, sr=None)
        
        # --- DATA AUGMENTATION ---
        if noise_files and len(noise_files) > 0:
            noise_path = random.choice(noise_files)
            noise_y, _ = librosa.load(noise_path, sr=sr)
            
            if len(noise_y) < len(y):
                repeats = int(np.ceil(len(y) / len(noise_y)))
                noise_y = np.tile(noise_y, repeats)
                
            start_idx = random.randint(0, len(noise_y) - len(y))
            noise_chunk = noise_y[start_idx:start_idx + len(y)]
            
            snr_db = random.uniform(-6, 6)
            y = mix_audio(y, noise_chunk, snr_db)
        # -------------------------

        y_filtered = bandpass_filter(y, sr)
        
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
        
        mfccs = librosa.feature.mfcc(y=y_filtered, sr=sr, n_mfcc=13)
        mfccs_mean = np.mean(mfccs, axis=1).tolist()
        
        rolloff = librosa.feature.spectral_rolloff(y=y_filtered, sr=sr)
        rolloff_mean = np.mean(rolloff)
        
        zcr = librosa.feature.zero_crossing_rate(y_filtered)
        zcr_mean = np.mean(zcr)
        
        return [cent_mean, flux_mean, peak_amp, hnr, rolloff_mean, zcr_mean] + mfccs_mean
    except Exception as e:
        print(f"Error processing {file_path}: {e}", flush=True)
        return [0.0] * 19

def load_data(base_path, noise_files):
    files = []
    labels = []
    
    for machine_id in os.listdir(base_path):
        machine_path = os.path.join(base_path, machine_id)
        if not os.path.isdir(machine_path):
            continue
            
        print(f"Queueing {machine_id} from {base_path}...", flush=True)
        
        normal_files = glob.glob(os.path.join(machine_path, 'normal', '*.wav'))
        files.extend(normal_files)
        labels.extend([0]*len(normal_files))
            
        abnormal_files = glob.glob(os.path.join(machine_path, 'abnormal', '*.wav'))
        files.extend(abnormal_files)
        labels.extend([1]*len(abnormal_files))
            
    print(f"Processing {len(files)} files in parallel...", flush=True)
    
    features = joblib.Parallel(n_jobs=-1, batch_size=50, verbose=10)(
        joblib.delayed(process_single_file)(f, noise_files) for f in files
    )
    
    return np.array(features), np.array(labels)

if __name__ == "__main__":
    print("Loading global noise index...", flush=True)
    global_noise_files = glob.glob(os.path.join(noise_dir, "*.wav"))
    print(f"Found {len(global_noise_files)} noise files to augment with.", flush=True)

    print("\nExtracting features from Training Set (with random noise injections)...", flush=True)
    X_train, y_train = load_data(train_dir, global_noise_files)
    
    print("\nExtracting features from Testing Set (with random noise injections)...", flush=True)
    X_test, y_test = load_data(test_dir, global_noise_files)
    
    print("\nTraining Robust XGBoost Classifier (Ultra-Sensitive)...", flush=True)
    # Multiply scale_pos_weight by 2.0 to make the model highly biased toward catching anomalies
    weight = 2.0 * (len(y_train) - sum(y_train)) / sum(y_train)
    rf = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, scale_pos_weight=weight, random_state=42)
    rf.fit(X_train, y_train)
    
    print("Evaluating Robust Model on highly corrupted Testing Set...", flush=True)
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40, flush=True)
    print(f"ROBUST MODEL ACCURACY: {acc * 100:.2f}%", flush=True)
    print("="*40, flush=True)
    print("\nConfusion Matrix:", flush=True)
    print("                Predicted Normal | Predicted Abnormal", flush=True)
    print(f"Actual Normal   | {cm[0][0]:<14} | {cm[0][1]}", flush=True)
    print(f"Actual Abnormal | {cm[1][0]:<14} | {cm[1][1]}", flush=True)
    print("\nClassification Report:", flush=True)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Abnormal']), flush=True)
    
    model_path = r"d:\Tata hackathon\xgboost_model_robust.pkl"
    joblib.dump(rf, model_path)
    print(f"\nRobust model saved to {model_path}", flush=True)
