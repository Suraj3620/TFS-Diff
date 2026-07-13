import os
import glob
import pandas as pd
import numpy as np
from scipy import stats

def evaluate_critical_folds(model_prefix):
    print(f"\n{'='*50}")
    print(f"EVALUATING BONE SHADOWS FOR: {model_prefix}")
    print(f"{'='*50}")
    
    shadow_rmsds = []
    
    for fold in range(1, 6):
        search_pattern = f"experiments/CV_{model_prefix}_Fold_{fold}_*/**/checkpoints/*_gen.pth"
        ckpts = glob.glob(search_pattern, recursive=True)
        if not ckpts: continue
        
        ckpts.sort(key=os.path.getmtime)
        best_ckpt = ckpts[-1]
        
        config_path = f"config/temp_{model_prefix}_fold_{fold}.json"
        out_csv = f"critical_CV_{model_prefix}_fold_{fold}.csv"
        
        cmd = f"python3 evaluate_critical.py -c {config_path} --ckpt {best_ckpt} --output_csv {out_csv}"
        os.system(cmd)
        
        try:
            df = pd.read_csv(out_csv)
            # Drop NaN values (slices that didn't have any bone shadows)
            fold_rmsd = df['Model_Shadow_RMSD'].dropna().mean()
            shadow_rmsds.append(fold_rmsd)
        except Exception as e:
            pass

    return shadow_rmsds

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    attn_rmsds = evaluate_critical_folds("Attn")
    no_attn_rmsds = evaluate_critical_folds("No_Attn")
    
    # Scale by 1000 for readability
    attn_scaled = np.array(attn_rmsds) * 1000
    no_attn_scaled = np.array(no_attn_rmsds) * 1000
    
    print("\n" + "="*80)
    print("BONE SHADOW (CRITICAL AREA) STATISTICAL RELEVANCE")
    print("="*80)
    print(f"U-Net (Cross-Attn) Shadow RMSD : {np.mean(attn_scaled):.3f} ± {np.std(attn_scaled):.3f}")
    print(f"U-Net (No Attn)    Shadow RMSD : {np.mean(no_attn_scaled):.3f} ± {np.std(no_attn_scaled):.3f}")
    
    t_stat, p_value = stats.ttest_rel(attn_scaled, no_attn_scaled)
    print(f"\nPaired T-Test P-Value: {p_value:.4f}")
    
    if p_value < 0.05 and np.mean(attn_scaled) < np.mean(no_attn_scaled):
        print("\n[!!!] CONCLUSION: THE PROFESSOR WAS RIGHT! [!!!]")
        print("In the critical bone shadows, the Attention Model is STATISTICALLY SIGNIFICANTLY BETTER.")
    elif p_value < 0.05:
        print("\nCONCLUSION: The difference is statistically significant.")
    else:
        print("\nCONCLUSION: Even in the critical regions, the difference is NOT statistically significant.")