import os
import csv
import argparse
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True, help="Path to Cube_Dose_Simulation_Data")
    parser.add_argument("--out_csv", default="data/CT_Dose_Dataset/master_index.csv")
    parser.add_argument("--target_prefix", type=str, default="46_53") 
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    print(f"[*] Scanning {args.dataset_root}...")
    print(f"[*] Search Strategy: Decoupled Global Match for prefix '{args.target_prefix}'")

    # Dictionaries to hold paths: { filename : full_path }
    ct_registry = {}
    dose_registry = {}

    # 1. Global Walk
    # We walk the whole tree once.
    for root, dirs, files in os.walk(args.dataset_root):
        
        # Optimization: Skip folders that clearly don't belong to the target energy group
        # We check if '46_53' appears anywhere in the path up to this point
        if args.target_prefix not in root:
            # However, we must be careful not to stop recursion if the prefix is deeper.
            # But usually prefix is at the top level. 
            # To be safe, we iterate everything, but only process if path looks right.
            pass

        # Determine if this current folder is an Input or Output bin
        is_input_folder = "input_cubes" in os.path.basename(root)
        is_output_folder = "output_cubes" in os.path.basename(root)

        if not (is_input_folder or is_output_folder):
            continue

        # If the path doesn't contain our target energy group, skip files
        if args.target_prefix not in root:
            continue

        for file in files:
            if not file.endswith(".npy"): continue

            full_path = os.path.join(root, file)

            if is_input_folder:
                ct_registry[file] = full_path
            elif is_output_folder:
                dose_registry[file] = full_path

    print(f"[*] Scan Complete.")
    print(f"    Total Input Cubes (CT) Found:   {len(ct_registry)}")
    print(f"    Total Output Cubes (Dose) Found: {len(dose_registry)}")

    # 2. Matching Phase
    # We only keep files that exist in BOTH registries
    rows = []
    
    # Iterate through Dose files (Targets) and try to find matching CT
    for filename, dose_path in tqdm(dose_registry.items(), desc="Matching Pairs"):
        if filename in ct_registry:
            ct_path_full = ct_registry[filename]
            
            # Extract Metadata
            # Filename format typically: UID_ChunkID.npy
            # We assume the UID is the long string before the last underscore
            try:
                uid = filename.rsplit('_', 1)[0]
            except:
                uid = "unknown"

            # Determine Group Name (just for logging/csv)
            # Find the part of the path that contains the target prefix
            path_parts = dose_path.split(os.sep)
            group_name = "unknown"
            for p in path_parts:
                if args.target_prefix in p:
                    group_name = p
                    break

            rows.append({
                "group": group_name,
                "uid": uid,
                "slice": 0, # Not used for 3D
                # Store the DIRECTORY of the CT to maintain compatibility with dataset loader
                # The dataset loader does: os.path.join(row['ct_path'], os.path.basename(dose_path))
                "ct_path": os.path.dirname(ct_path_full), 
                "dose_path": dose_path
            })

    # 3. Save
    rows.sort(key=lambda x: (x['uid'], x['dose_path']))
    
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group","uid","slice","ct_path","dose_path"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "="*50)
    print(f"[SUCCESS] Indexing complete.")
    print(f"[*] Valid Pairs Matched: {len(rows)}")
    print(f"[*] Saved to: {args.out_csv}")
    print("="*50)

if __name__ == "__main__":
    main()