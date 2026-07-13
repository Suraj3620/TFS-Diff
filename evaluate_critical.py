import os
import argparse
import torch
import pandas as pd
from tqdm import tqdm
import numpy as np
from torch.utils.data import DataLoader

import data as Data
import model as Model
import core.logger as Logger
from core.metrics_bodymask import ct_body_mask

def _rmsd(a_cpu, b_cpu, mask_cpu=None):
    a, b = a_cpu.float(), b_cpu.float()
    diff2 = (a - b) ** 2
    if mask_cpu is not None:
        valid_pixels = mask_cpu.sum().clamp_min(1.0)
        if valid_pixels == 1.0 and mask_cpu.sum() == 0:
            return np.nan # Return NaN if the mask is completely empty for this slice
        mse = (diff2 * mask_cpu).sum() / valid_pixels
    else:
        mse = diff2.mean()
    return torch.sqrt(mse.clamp_min(1e-12)).item()

def _final_frame(t):
    if isinstance(t, (list, tuple)): return t[-1]
    if torch.is_tensor(t) and t.dim() == 5: return t[-1]
    return t

def main():
    parser = argparse.ArgumentParser(description="Critical Area Bone Shadow Evaluation")
    parser.add_argument('-c', '--config', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--output_csv', type=str, required=True)
    
    parser.add_argument('-p', '--phase', type=str, default='val')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default='0')
    parser.add_argument('-debug', '-d', action='store_true')
    parser.add_argument('-enable_wandb', action='store_true')
    args = parser.parse_args()

    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)
    opt.setdefault('path', {})
    opt['path']['pretrain_model_G'] = args.ckpt          
    opt['path']['resume_state'] = None                   

    # Evaluate 100 samples
    opt['datasets']['val']['subset_fraction'] = 0.05 

    diffusion = Model.create_model(opt)
    diffusion.netG.eval()
    val_set = Data.create_dataset(opt['datasets']['val'], 'val')
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    
    results_list =[]
    
    with torch.no_grad():
        for val_data in tqdm(val_loader, desc="Evaluating Critical Bone Shadows"):
            diffusion.feed_data(val_data)
            diffusion.test(continous=False)
            visuals = diffusion.get_current_visuals()
            
            sr_res = _final_frame(visuals['SR'])
            hr_m11, base_m11, ct_m11 = visuals['HR'], visuals['LR_UP'], visuals['CT']
            
            sr_m11 = (base_m11 + sr_res).clamp(-1.0, 1.0)
            hr_m11 = hr_m11.clamp(-1.0, 1.0)
            
            hr_01 = ((hr_m11 + 1.0) / 2.0).cpu()
            sr_01 = ((sr_m11 + 1.0) / 2.0).cpu()
            base_01 = ((base_m11 + 1.0) / 2.0).cpu()
            
            for b in range(hr_01.shape[0]):
                global_mask = ct_body_mask(ct_m11[b:b+1].cpu())
                
                # --- THE PROFESSOR's "BONE SHADOW" MASK ---
                # 1. We are in a high/medium dose region (> 5% max dose)
                # 2. The Baseline OVERESTIMATES the dose by at least 2% (proving it missed a shadow)
                shadow_mask = (hr_01[b:b+1] > 0.05).float() * ((base_01[b:b+1] - hr_01[b:b+1]) > 0.02).float() * global_mask
                
                rmsd_model_shadow = _rmsd(sr_01[b:b+1], hr_01[b:b+1], shadow_mask)
                rmsd_base_shadow  = _rmsd(base_01[b:b+1], hr_01[b:b+1], shadow_mask)
                
                # --- SAFE METADATA EXTRACTION ---
                if 'uid' in val_data and len(val_data['uid']) > b:
                    uid = val_data['uid'][b]
                else:
                    uid = 'N/A'

                if 'slice' in val_data and len(val_data['slice']) > b:
                    slc = val_data['slice'][b]
                    slice_idx = slc.item() if torch.is_tensor(slc) else slc
                else:
                    slice_idx = -1

                results_list.append({
                    'uid': uid, 'slice': slice_idx,
                    'Model_Shadow_RMSD': rmsd_model_shadow,
                    'Base_Shadow_RMSD': rmsd_base_shadow
                })
            
    df = pd.DataFrame(results_list)
    out_dir = os.path.dirname(args.output_csv)
    if out_dir: os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"\n[*] Critical Evaluation saved to: {args.output_csv}")

if __name__ == "__main__":
    main()