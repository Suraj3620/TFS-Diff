import os, glob, argparse, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage.metrics import structural_similarity as ssim

# A little helper to normalize an array to the [0, 1] range for visualization.
def n01(x):
    x = x.astype(np.float32); mn, mx = x.min(), x.max()
    return np.zeros_like(x) if mx<=mn else (x-mn)/(mx-mn)

# Standard image quality metrics.
def rmse(a,b): return float(np.sqrt(np.mean((a.astype(np.float32)-b.astype(np.float32))**2)))
def psnr(a,b):
    a,b = a.astype(np.float32), b.astype(np.float32)
    mse = np.mean((a-b)**2); 
    if mse<=1e-12: return 99.0
    mx = max(a.max(), b.max()); 
    return float(20*np.log10(mx+1e-8) - 10*np.log10(mse+1e-12))

# A flexible way to load a 2D slice, even if it's stored in a 3D numpy array.
def load_slice(p, sl):
    arr = np.load(p, mmap_mode="r")
    if arr.ndim == 2: return arr.astype(np.float32)
    # Try to get the slice from the last axis first.
    try:
        s = arr[:,:,sl]; 
        if s.ndim==2: return s.astype(np.float32)
    except Exception: pass
    # If that failed, try slicing along other axes.
    for ax in range(arr.ndim):
        if sl < arr.shape[ax]:
            s = np.take(arr, sl, axis=ax)
            if s.ndim==2: return s.astype(np.float32)
    raise ValueError(f"Cannot take 2D slice sl={sl} from {p}, shape={arr.shape}")

# (This function isn't used in the main script but is a handy utility)
# Creates a high-res baseline from a low-res 3D volume.
def baseline_from_lr(dose_lr_or_hr_path, sl, out_hw):
    arr = np.load(dose_lr_or_hr_path, mmap_mode="r")
    if arr.ndim == 3:
        tgt = (out_hw[0], out_hw[1], arr.shape[2])
        up = resize(arr, tgt, order=1, preserve_range=True, anti_aliasing=False)
        return up[:,:,sl].astype(np.float32)
    return resize(arr.astype(np.float32), out_hw, order=1, preserve_range=True, anti_aliasing=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/CT_Dose_Dataset/index.csv")
    ap.add_argument("--sr_dir", required=False, help="Folder of your model's .npy outputs.")
    ap.add_argument("--outdir", default="_sr_eval")
    ap.add_argument("--n", type=int, default=40, help="Number of random samples to evaluate.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    # Grab a random sample of slices from the dataset to evaluate.
    df = pd.read_csv(args.csv).sample(n=min(args.n, len(pd.read_csv(args.csv))), random_state=1)

    rows = []
    # Loop through each sample slice for evaluation.
    for r in df.itertuples(index=False):
        uid, sl = str(r.uid), int(r.slice)
        
        # Load the ground truth dose map.
        gt = load_slice(r.dose_path, sl)

        # Create a simple baseline by downsampling and then upsampling the ground truth.
        # This simulates the input to our model and shows the improvement.
        lr_baseline = resize(gt, (gt.shape[0]//4, gt.shape[1]//4), order=1, preserve_range=True, anti_aliasing=False)
        bl = resize(lr_baseline, gt.shape, order=1, preserve_range=True, anti_aliasing=False)

        # Try to find the corresponding super-resolution output from our model.
        sr = None
        if args.sr_dir:
            patt = glob.glob(os.path.join(args.sr_dir, f"{uid}_{sl}.*"))
            if patt:
                p = patt[0]
                if p.endswith(".npy"):
                    sr = np.load(p).astype(np.float32)
                else:
                    from PIL import Image
                    sr = np.array(Image.open(p)).astype(np.float32)
                    if sr.ndim==3: sr = sr[...,0]
        if sr is None:
            # If we don't find an SR file, we'll just compare the baseline to the GT.
            sr = bl.copy()

        # Calculate all the metrics for both the SR and baseline images.
        row = dict(group=r.group, uid=uid, slice=sl)
        row["rmse_sr"] = rmse(sr, gt); row["psnr_sr"] = psnr(sr, gt); row["ssim_sr"] = float(ssim(sr, gt, data_range=gt.max()-gt.min()))
        row["rmse_bl"] = rmse(bl, gt); row["psnr_bl"] = psnr(bl, gt); row["ssim_bl"] = float(ssim(bl, gt, data_range=gt.max()-gt.min()))
        rows.append(row)

        # Generate a nice visual comparison for this slice.
        for name, img in [("SR", sr), ("BL", bl)]:
            diff = np.abs(img - gt)
            d01 = n01(diff)
            # Highlight the top 5% of errors with a transparent red mask.
            thr = np.quantile(diff, 0.95)
            mask = (diff >= thr).astype(np.float32)
            fig = plt.figure(figsize=(9,3))
            ax1 = plt.subplot(1,3,1); ax1.imshow(n01(gt), cmap="gray"); ax1.set_title("GT dose"); ax1.axis("off")
            ax2 = plt.subplot(1,3,2); ax2.imshow(d01, cmap="gray"); ax2.set_title(f"|{name}-GT|"); ax2.axis("off")
            ax3 = plt.subplot(1,3,3); ax3.imshow(n01(gt), cmap="gray"); ax3.imshow(mask, alpha=0.35); ax3.set_title(f"Top errors ({name})"); ax3.axis("off")
            out = os.path.join(args.outdir, f"{r.group}_{uid}_sl{sl}_{name}.png")
            plt.tight_layout(); plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)

    # Save all the metrics to a CSV and print the averages.
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "metrics.csv"), index=False)
    print(f"Wrote per-sample metrics to {os.path.join(args.outdir, 'metrics.csv')}")
    if rows:
        dfm = pd.DataFrame(rows)
        print("\nAverages over evaluated samples:")
        print(dfm[["rmse_sr","rmse_bl","psnr_sr","psnr_bl","ssim_sr","ssim_bl"]].mean(numeric_only=True))

if __name__ == "__main__":
    main()