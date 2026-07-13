import pandas as pd
import numpy as np
from scipy import stats
import os

def get_fold_metrics(csv_path):
    if not os.path.exists(csv_path):
        return None
        
    df = pd.read_csv(csv_path)
    
    global_rmsd = df['Model_Global_RMSD'].mean()
    high_dose_rmsd = df['Model_HighDose_RMSD'].mean()
    base_high_dose = df['Base_HighDose_RMSD'].mean()
    
    valid_95th = df[df['Model_HighDose_95th_Error'] > 0.0]['Model_HighDose_95th_Error']
    valid_max = df[df['Model_HighDose_MAX_Error'] > 0.0]['Model_HighDose_MAX_Error']
    
    p95 = valid_95th.mean() if len(valid_95th) > 0 else 0
    max_err = valid_max.mean() if len(valid_max) > 0 else 0
    
    return global_rmsd, high_dose_rmsd, base_high_dose, p95, max_err

def main():
    models = ['Attn', 'No_Attn']
    metrics = {'global': [], 'high_dose': [], 'base_high': [], 'p95': [], 'max': []}
    results = {m: {k: [] for k in metrics} for m in models}
    
    print("\n" + "="*80)
    print("READING 5-FOLD CROSS VALIDATION RESULTS")
    print("="*80)
    
    for fold in range(1, 6):
        for m in models:
            csv_path = f"ablation_CV_{m}_fold_{fold}.csv"
            res = get_fold_metrics(csv_path)
            if res:
                g_rmsd, hd_rmsd, b_hd, p95, max_err = res
                results[m]['global'].append(g_rmsd)
                results[m]['high_dose'].append(hd_rmsd)
                results[m]['base_high'].append(b_hd)
                results[m]['p95'].append(p95)
                results[m]['max'].append(max_err)

    # --- PRINT THE FINAL TABLE ---
    print(f"\n{'-'*80}")
    print(f"{'Model Architecture':<22} | {'High-Dose RMSD (Mean ± Std)':<30} | {'95th %ile Error':<15}")
    print(f"{'-'*80}")
    
    # Baseline (Average across all folds for reference)
    base_mean = np.mean(results['Attn']['base_high']) * 1000
    base_std = np.std(results['Attn']['base_high']) * 1000
    print(f"{'Baseline (B-Spline)':<22} | {base_mean:>7.3f} ± {base_std:<18.3f} | {'N/A':<15}")
    
    for m in models:
        name = "U-Net (Cross-Attn)" if m == 'Attn' else "U-Net (No Attn)"
        
        # Multiply by 1000 for readability (as we did in the previous statistical report)
        hd_mean = np.mean(results[m]['high_dose']) * 1000
        hd_std = np.std(results[m]['high_dose']) * 1000
        
        p95_mean = np.mean(results[m]['p95'])
        p95_std = np.std(results[m]['p95'])
        
        print(f"{name:<22} | {hd_mean:>7.3f} ± {hd_std:<18.3f} | {p95_mean:.4f} ± {p95_std:.4f}")
        
    print(f"{'-'*80}")
    
    # --- STATISTICAL SIGNIFICANCE (Paired T-Test across the 5 Folds) ---
    t_stat, p_value = stats.ttest_rel(results['Attn']['high_dose'], results['No_Attn']['high_dose'])
    print("\n[*] PAired T-Test across the 5 folds (Attention vs. No-Attention):")
    print(f"    P-Value = {p_value:.4f}")
    
    if p_value > 0.05:
        print("    -> Conclusion: The difference in accuracy is NOT statistically significant.")
        print("    -> Thesis Impact: Attention provides critical explainability without changing raw accuracy.")
    else:
        print("    -> Conclusion: The difference in accuracy IS statistically significant.")

if __name__ == "__main__":
    main()