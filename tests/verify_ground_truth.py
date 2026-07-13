import os
import csv
import numpy as np
import matplotlib.pyplot as plt

# --- Configuration ---
# Point this to the CSV file the model uses for training.
INDEX_CSV_PATH = 'data/CT_Dose_Dataset/train/index.csv'
# Pick a specific patient group to look at.
TARGET_GROUP = '46_53'
# The name of the output image file.
OUTPUT_FILENAME = 'ground_truth_verification.png'
# ---------------------

# Scans the CSV to find the first sample that belongs to the target group.
def find_sample_in_csv(csv_path, target_group):
    print(f"[*] Searching for a sample from group '{target_group}' in '{csv_path}'...")
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV file not found at '{csv_path}'.")
        print("Please ensure the path is correct and you are running the script from the project root.")
        return None

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('group') == target_group:
                print(f"[*] Found sample: UID={row['uid']}, Slice={row['slice']}")
                return row
    
    print(f"[ERROR] Could not find any samples for group '{target_group}' in the CSV.")
    return None

# Loads the specified numpy file and pulls out the correct 2D slice.
def load_and_extract_slice(dose_path, slice_num_str):
    slice_index = int(slice_num_str)
    
    print(f"[*] Loading dose file: '{dose_path}'")
    if not os.path.exists(dose_path):
        print(f"[ERROR] The dose file '{dose_path}' does not exist.")
        print("This may happen if the paths in index.csv are absolute or incorrect.")
        return None
        
    try:
        data_volume = np.load(dose_path)
    except Exception as e:
        print(f"[ERROR] Failed to load numpy file '{dose_path}': {e}")
        return None

    print(f"[*] Raw data shape: {data_volume.shape}")

    # Handle both 2D and 3D files gracefully.
    if data_volume.ndim == 2:
        return data_volume
    elif data_volume.ndim == 3:
        # Assumes the last dimension is the slice axis, matching the dataset loader.
        if slice_index < data_volume.shape[-1]:
            print(f"[*] Extracting slice {slice_index} from 3D volume.")
            return data_volume[..., slice_index]
        else:
            print(f"[ERROR] Slice index {slice_index} is out of bounds for shape {data_volume.shape}.")
            return None
    else:
        print(f"[ERROR] Unsupported data dimension: {data_volume.ndim}. Expected 2D or 3D.")
        return None

# Takes the raw dose data and creates a high-quality visualization for review.
def plot_and_save(dose_slice, sample_info):
    if dose_slice is None:
        return

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    
    # Using a good colormap makes it easier to see the distribution.
    im = ax.imshow(dose_slice, cmap='viridis')

    # The color bar is key, as it shows the actual numerical scale of the dose.
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Raw Dose Value (Arbitrary Simulation Units)', rotation=270, labelpad=20)
    
    # Adding some helpful labels to the plot.
    title = (
        f"Raw Ground Truth Dose Distribution (Group: {sample_info['group']})\n"
        f"UID: {sample_info['uid']}, Slice: {sample_info['slice']}"
    )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("X-pixel Coordinate")
    ax.set_ylabel("Y-pixel Coordinate")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_FILENAME, dpi=300)
    
    print("-" * 50)
    print(f"[SUCCESS] Verification plot saved to '{OUTPUT_FILENAME}'")
    print("[*] Please inspect this file and share it with your domain expert.")
    print("-" * 50)

def main():
    sample_row = find_sample_in_csv(INDEX_CSV_PATH, TARGET_GROUP)
    
    if sample_row:
        dose_slice = load_and_extract_slice(sample_row['dose_path'], sample_row['slice'])
        plot_and_save(dose_slice, sample_row)

if __name__ == '__main__':
    main()