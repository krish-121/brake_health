import os
import shutil
import csv
import glob

def build_dataset():
    output_dir = r"d:\Tata hackathon\vehicle_noises"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Process ESC-50
    esc_csv = r"d:\Tata hackathon\ESC-50-master\ESC-50-master\meta\esc50.csv"
    esc_audio = r"d:\Tata hackathon\ESC-50-master\ESC-50-master\audio"
    esc_categories = {'engine', 'wind', 'car_horn', 'rain', 'train'}
    
    esc_count = 0
    if os.path.exists(esc_csv):
        with open(esc_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['category'] in esc_categories:
                    src = os.path.join(esc_audio, row['filename'])
                    dest = os.path.join(output_dir, f"esc50_{row['filename']}")
                    if os.path.exists(src):
                        shutil.copy2(src, dest)
                        esc_count += 1
    print(f"Copied {esc_count} files from ESC-50.")

    # 2. Process UrbanSound8K
    us_csv = r"d:\Tata hackathon\UrbanSound8K\UrbanSound8K\metadata\UrbanSound8K.csv"
    us_audio = r"d:\Tata hackathon\UrbanSound8K\UrbanSound8K\audio"
    us_categories = {'engine_idling', 'car_horn', 'air_conditioner', 'street_music', 'jackhammer', 'drilling'}
    
    us_count = 0
    if os.path.exists(us_csv):
        with open(us_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['class'] in us_categories:
                    fold_dir = os.path.join(us_audio, f"fold{row['fold']}")
                    src = os.path.join(fold_dir, row['slice_file_name'])
                    dest = os.path.join(output_dir, f"us8k_{row['slice_file_name']}")
                    if os.path.exists(src):
                        shutil.copy2(src, dest)
                        us_count += 1
    print(f"Copied {us_count} files from UrbanSound8K.")
    print(f"Total noise files prepared: {esc_count + us_count}")

if __name__ == "__main__":
    build_dataset()
