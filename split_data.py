import os
import random
import shutil

# Paths
source_dirs = [
    r"d:\Tata hackathon\6_dB_slider\slider",
    r"d:\Tata hackathon\0_dB_slider\slider",
    r"d:\Tata hackathon\-6_dB_slider\slider"
]
dest_dir = r"d:\Tata hackathon\dataset_split"

# Set random seed for reproducibility
random.seed(42)

def split_data():
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        
    for source_dir in source_dirs:
        print(f"Processing source directory: {source_dir}")
        # Extract dB prefix like "6_dB", "0_dB", "-6_dB"
        prefix = os.path.basename(os.path.dirname(source_dir))
        
        # We expect folders like id_00, id_02, id_04, id_06
        for machine_id in os.listdir(source_dir):
            machine_path = os.path.join(source_dir, machine_id)
            if not os.path.isdir(machine_path):
                continue
                
            print(f"  Processing {machine_id}...")
            
            # In MIMII, each machine ID folder usually has 'normal' and 'abnormal' folders
            for state in ['normal', 'abnormal']:
                state_path = os.path.join(machine_path, state)
                if not os.path.exists(state_path):
                    print(f"    Warning: {state_path} does not exist.")
                    continue
                    
                files = [f for f in os.listdir(state_path) if f.endswith('.wav')]
                random.shuffle(files)
                
                # 80/20 split
                split_idx = int(len(files) * 0.8)
                train_files = files[:split_idx]
                test_files = files[split_idx:]
                
                # Create destination directories
                train_dest = os.path.join(dest_dir, 'train', machine_id, state)
                test_dest = os.path.join(dest_dir, 'test', machine_id, state)
                
                os.makedirs(train_dest, exist_ok=True)
                os.makedirs(test_dest, exist_ok=True)
                
                # Copy files with prefix to avoid overwriting
                for f in train_files:
                    new_filename = f"{prefix}_{f}"
                    shutil.copy2(os.path.join(state_path, f), os.path.join(train_dest, new_filename))
                    
                for f in test_files:
                    new_filename = f"{prefix}_{f}"
                    shutil.copy2(os.path.join(state_path, f), os.path.join(test_dest, new_filename))
                    
                print(f"    {state}: {len(train_files)} train files, {len(test_files)} test files")

if __name__ == "__main__":
    print("Starting data split...")
    split_data()
    print("Data split complete. Data saved in", dest_dir)
