import pandas as pd
import os
import numpy as np
import argparse

def split_data():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_csv", default="data/CT_Dose_Dataset/master_index.csv")
    parser.add_argument("--output_root", default="data/CT_Dose_Dataset")
    parser.add_argument("--val_ratio", type=float, default=0.10, help="10% for Validation")
    parser.add_argument("--test_ratio", type=float, default=0.10, help="10% for Test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.master_csv):
        print(f"[Error] Master index not found: {args.master_csv}")
        return

    df = pd.read_csv(args.master_csv)
    
    # 1. Get unique patients (UIDs) to split by Patient, NOT by slice
    unique_uids = df['uid'].unique()
    np.random.seed(args.seed)
    np.random.shuffle(unique_uids)

    # 2. Calculate split counts
    n_total = len(unique_uids)
    n_val = int(n_total * args.val_ratio)
    n_test = int(n_total * args.test_ratio)
    n_train = n_total - n_val - n_test

    # 3. Assign UIDs
    train_uids = unique_uids[:n_train]
    val_uids   = unique_uids[n_train : n_train + n_val]
    test_uids  = unique_uids[n_train + n_val:]

    print(f"[*] Total Patients: {n_total}")
    print(f"    Train Patients: {len(train_uids)}")
    print(f"    Val Patients:   {len(val_uids)}")
    print(f"    Test Patients:  {len(test_uids)}")

    # 4. Create DataFrames
    train_df = df[df['uid'].isin(train_uids)]
    val_df   = df[df['uid'].isin(val_uids)]
    test_df  = df[df['uid'].isin(test_uids)]

    # 5. Save separate CSVs
    for phase, data in [('train', train_df), ('val', val_df), ('test', test_df)]:
        save_dir = os.path.join(args.output_root, phase)
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, "index.csv")
        data.to_csv(out_path, index=False)
        print(f"    -> Saved {phase}: {len(data)} slices to {out_path}")

if __name__ == "__main__":
    split_data()