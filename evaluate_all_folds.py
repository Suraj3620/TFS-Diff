import os
import glob
import pandas as pd
import numpy as np

def evaluate_model_folds(model_prefix):
    print(f"\n{'='*50}")
    print(f"EVALUATING 5-FOLD CV FOR: {model_prefix}")
    print(f"{'='*50}")
    
    high_dose_rmsds = []
    
    for fold in range(1, 6):
        # 1. Find the best checkpoint for this fold using WILDCARDS
        # This handles the timestamp appended by the logger (e.g., _260512_142352)
        search_pattern = f"experiments/CV_{model_prefix}_Fold_{fold}_*/**/checkpoints/*_gen.pth"
        ckpts = glob.glob(search_pattern, recursive=True)
        
        if not ckpts:
            print(f"[!] No checkpoints found for {model_prefix} Fold {fold}. Did this fold finish training?")
            continue
            
        # Sort by modification time to get the latest/best checkpoint
        ckpts.sort(key=os.path.getmtime)
        best_ckpt = ckpts[-1]
        
        config_path = f"config/temp_{model_prefix}_fold_{fold}.json"
        out_csv = f"ablation_CV_{model_prefix}_fold_{fold}.csv"
        
        # 2. Run the evaluation script
        print(f"\n[*] Evaluating {model_prefix} - Fold {fold}")
        print(f"    Found checkpoint: {best_ckpt}")
        cmd = f"python3 evaluate_ablation.py -c {config_path} --ckpt {best_ckpt} --output_csv {out_csv}"
        exit_code = os.system(cmd)
        
        if exit_code != 0:
            print(f"[!] Error evaluating Fold {fold}.")
            continue
            
        # 3. Read the result and store the High-Dose RMSD
        try:
            df = pd.read_csv(out_csv)
            fold_rmsd = df['Model_HighDose_RMSD'].mean()
            high_dose_rmsds.append(fold_rmsd)
            print(f"[+] {model_prefix} Fold {fold} High-Dose RMSD: {fold_rmsd:.6f}")
        except Exception as e:
            print(f"[!] Could not read {out_csv}: {e}")

    # 4. Calculate Mean ± Std
    if len(high_dose_rmsds) > 0:
        # Scale by 1000 for readability (e.g. 0.0057 -> 5.7)
        scaled_rmsds = np.array(high_dose_rmsds) * 1000
        mean_val = np.mean(scaled_rmsds)
        std_val = np.std(scaled_rmsds)
        
        print(f"\n{'='*50}")
        print(f"FINAL K-FOLD RESULT: {model_prefix}")
        print(f"High-Dose RMSD: {mean_val:.3f} ± {std_val:.3f} (Scaled x10^3)")
        print(f"{'='*50}\n")
    else:
        print(f"\n[!] No folds were evaluated for {model_prefix}.")

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    # Evaluate Attention Folds
    evaluate_model_folds("Attn")
    
    # Evaluate No-Attention Folds
    evaluate_model_folds("No_Attn")