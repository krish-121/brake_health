import os
import glob
import numpy as np
import librosa
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from scipy.signal import butter, filtfilt

# Paths
train_dir = r"d:\Tata hackathon\dataset_split\train"
test_dir = r"d:\Tata hackathon\dataset_split\test"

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

def process_single_file(file_path):
    try:
        y, sr = librosa.load(file_path, sr=None)
        y_filtered = bandpass_filter(y, sr)
        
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
        
        # Combine all features
        features = [cent_mean, flux_mean, peak_amp, hnr, rolloff_mean, zcr_mean] + mfccs_mean
        return features
    except Exception as e:
        print(f"Error processing {file_path}: {e}", flush=True)
        return [0.0] * 19

def load_data(base_path):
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
    
    # Use joblib to parallelize
    features = joblib.Parallel(n_jobs=-1, batch_size=50, verbose=10)(
        joblib.delayed(process_single_file)(f) for f in files
    )
    
    return np.array(features), np.array(labels)

if __name__ == "__main__":
    print("Extracting features from Training Set (Parallelized)...", flush=True)
    X_train, y_train = load_data(train_dir)
    
    print("\nExtracting features from Testing Set (Parallelized)...", flush=True)
    X_test, y_test = load_data(test_dir)
    
    print("\nTraining XGBoost Classifier...", flush=True)
    rf = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, scale_pos_weight=(len(y_train) - sum(y_train))/sum(y_train), random_state=42)
    rf.fit(X_train, y_train)
    
    print("Evaluating Model...", flush=True)
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40, flush=True)
    print(f"MODEL ACCURACY: {acc * 100:.2f}%", flush=True)
    print("="*40, flush=True)
    print("\nConfusion Matrix:", flush=True)
    print("                Predicted Normal | Predicted Abnormal", flush=True)
    print(f"Actual Normal   | {cm[0][0]:<14} | {cm[0][1]}", flush=True)
    print(f"Actual Abnormal | {cm[1][0]:<14} | {cm[1][1]}", flush=True)
    print("\nClassification Report:", flush=True)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Abnormal']), flush=True)
    
    # Save the enhanced model
    model_path = r"d:\Tata hackathon\xgboost_model_enhanced.pkl"
    joblib.dump(rf, model_path)
    print(f"\nEnhanced model saved to {model_path}", flush=True)
