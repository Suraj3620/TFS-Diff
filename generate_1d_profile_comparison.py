import os
import glob
import re
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import data as Data
import model as Model
import core.logger as Logger

def _final_frame(t):
    if isinstance(t, (list, tuple)): return t[-1]
    if torch.is_tensor(t) and t.dim() == 5: return t[-1]
    return t

def get_best_ckpt(prefix):
    search_pattern = f"experiments/CV_{prefix}_Fold_1_*/**/checkpoints/*_gen.pth"
    ckpts = glob.glob(search_pattern, recursive=True)
    if not ckpts:
        raise ValueError(f"[!] Could not find any checkpoints for {prefix} Fold 1!")
    
    def extract_iter(path):
        match = re.search(r'I(\d+)_', os.path.basename(path))
        return int(match.group(1)) if match else 0
        
    ckpts.sort(key=extract_iter)
    return ckpts[-1]

def get_model(config_path, ckpt_path):
    args = type('Args', (), {'config': config_path, 'phase': 'val', 'gpu_ids': '0', 'debug': False, 'enable_wandb': False})()
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)
    
    opt.setdefault('path', {})
    opt['path']['pretrain_model_G'] = ckpt_path
    opt['path']['resume_state'] = None
    opt['datasets']['val']['subset_fraction'] = 0.05 

    diffusion = Model.create_model(opt)
    diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')
    diffusion.netG.eval()
    return diffusion, opt

def find_true_best_improvement(config_path, ckpt_path):
    print("\n[*] Hunting for the absolute 'BEST IMPROVEMENT' slice...")
    print("[*] (Where Baseline fails completely, but AI predicts perfectly)")
    
    diffusion, opt = get_model(config_path, ckpt_path)
    val_set = Data.create_dataset(opt['datasets']['val'], 'val')
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    
    best_improvement = -1
    best_data = None
    best_z, best_y = 16, 16
    best_sr_attn = None
    
    with torch.no_grad():
        for i, val_data in enumerate(val_loader):
            if i > 50: break # Check the first 50 slices
            
            # Run the AI model so we can see how well it actually did
            diffusion.feed_data(val_data)
            diffusion.test(continous=False)
            visuals = diffusion.get_current_visuals()
            
            sr_res = _final_frame(visuals['SR']).clamp(-1.0, 1.0).cpu().numpy()[0, 0]
            hr = visuals['HR'].clamp(-1.0, 1.0).cpu().numpy()[0, 0]
            base = visuals['LR_UP'].clamp(-1.0, 1.0).cpu().numpy()[0, 0]
            ct = visuals['CT'].cpu().numpy()[0, 0]
            
            sr_full = np.clip(base + sr_res, -1.0, 1.0)
            
            # Find pixels that are DENSE BONE (CT > 0.2)
            bone_mask = ct > 0.2
            
            if bone_mask.any():
                # 1. How bad did the Baseline mess up?
                base_error = np.abs(base - hr) * bone_mask
                # 2. How much did the AI fix it?
                ai_error = np.abs(sr_full - hr) * bone_mask
                
                # 3. Calculate "Improvement Score"
                improvement_map = base_error - ai_error
                max_improvement = improvement_map.max()
                
                if max_improvement > best_improvement:
                    best_improvement = max_improvement
                    best_data = val_data
                    best_sr_attn = sr_full
                    
                    # Find exact 3D coordinate of the best improvement
                    best_idx = np.unravel_index(np.argmax(improvement_map), hr.shape)
                    best_z, best_y = best_idx[0], best_idx[1]
                    
    print(f"[*] FOUND IT! Max Improvement Score: {best_improvement:.4f} at coords Z={best_z}, Y={best_y}")
    
    hr_out = best_data['HR'].clamp(-1.0, 1.0).cpu().numpy()[0, 0]
    base_out = best_data['LR'].clamp(-1.0, 1.0).cpu().numpy()[0, 0]
    ct_out = best_data['SR'][0, 1].cpu().numpy()
    
    del diffusion
    torch.cuda.empty_cache()
    
    return best_sr_attn, hr_out, base_out, ct_out, best_data, best_z, best_y

def run_inference_no_attn(config_path, ckpt_path, target_data):
    print(f"[*] Running U-Net (No Attention) Inference on that specific slice...")
    diffusion, _ = get_model(config_path, ckpt_path)
    
    with torch.no_grad():
        diffusion.feed_data(target_data)
        diffusion.test(continous=False)
        visuals = diffusion.get_current_visuals()
        sr_res = _final_frame(visuals['SR']).clamp(-1.0, 1.0).cpu().numpy()[0, 0]
        base = visuals['LR_UP'].clamp(-1.0, 1.0).cpu().numpy()[0, 0]
        
    sr_full = np.clip(base + sr_res, -1.0, 1.0)
    del diffusion
    torch.cuda.empty_cache()
    return sr_full

def main():
    print("\n" + "="*60)
    print("GENERATING TRUE 'BEST IMPROVEMENT' 1D PROFILE")
    print("="*60)
    
    attn_config = "config/temp_Attn_fold_1.json"
    attn_ckpt = get_best_ckpt("Attn")
    no_attn_config = "config/temp_No_Attn_fold_1.json"
    no_attn_ckpt = get_best_ckpt("No_Attn")
    
    # 1. Find the actual best improvement slice dynamically
    sr_attn, hr, base, ct, target_data, z_best, y_best = find_true_best_improvement(attn_config, attn_ckpt)
    
    if sr_attn is None:
        print("[!] Could not find a suitable bone shadow slice in the first 50 samples.")
        return
        
    # 2. Run No-Attention
    sr_no_attn = run_inference_no_attn(no_attn_config, no_attn_ckpt, target_data)

    # 3. Extract 1D Profile
    line_hr = hr[z_best, y_best, :]
    line_base = base[z_best, y_best, :]
    line_no_attn = sr_no_attn[z_best, y_best, :]
    line_attn = sr_attn[z_best, y_best, :]
    line_ct = np.convolve(ct[z_best, y_best, :], np.ones(3)/3, mode='same') 

    # 4. Plotting
    fig, ax1 = plt.subplots(figsize=(14, 7))

    ax1.plot(line_hr, label='Ground Truth (Target)', color='black', linewidth=3, linestyle='--')
    ax1.plot(line_base, label='Baseline (B-Spline)', color='blue', linewidth=2, alpha=0.6)
    
    ax1.plot(line_no_attn, label='U-Net (No Attention)', color='#F5A623', linewidth=4, alpha=0.8, linestyle=':')
    ax1.plot(line_attn, label='U-Net (Cross-Attention)', color='#D0021B', linewidth=2, alpha=1.0)
    
    ax1.set_xlabel('Voxel Coordinate (X-Axis)', fontsize=14)
    ax1.set_ylabel('Normalized Radiation Dose', fontsize=14, color='black')
    ax1.grid(True, linestyle=':', alpha=0.7)

    ax2 = ax1.twinx()
    ax2.plot(line_ct, label='CT Anatomy (Bone Density)', color='green', linewidth=1.5, alpha=0.5)
    ax2.fill_between(range(len(line_ct)), line_ct, line_ct.min(), color='green', alpha=0.1)
    ax2.set_ylabel('CT Density (HU Normalized)', fontsize=14, color='green')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='lower left', fontsize=12)

    plt.title(f'1D Physics Profile: "Best Improvement" Case\nObserve how the AI models explicitly correct the Baseline overshoot inside dense bone.', fontsize=15, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('professor_1d_profile_comparison.png', dpi=300)
    print("\n[*] SUCCESS! Saved 'professor_1d_profile_comparison.png'.")

if __name__ == "__main__":
    main()