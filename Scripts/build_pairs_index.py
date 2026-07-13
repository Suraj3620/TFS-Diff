import os, re, csv, argparse
from glob import glob
import numpy as np

# A little helper to grab the slice number from filenames like '..._50.npy'
SLICE_RE = re.compile(r"_(\d+)\.npy$")

def parse_slice_from_name(path):
    m = SLICE_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None

def list_groups(root, include_names=None):
    groups = sorted([d for d in glob(os.path.join(root, "*_*")) if os.path.isdir(d)])
    if include_names:
        inc = set(include_names)
        groups = [g for g in groups if os.path.basename(g) in inc]
        if not groups:
            raise ValueError(f"No group folders matched {sorted(inc)} under {root}.")
    return groups

# Tries to find a single representative 2D slice for a UID, preferring the exact middle.
def pick_slice_from_2d(uid, dose_dir, middle, strict):
    cand = sorted(glob(os.path.join(dose_dir, f"{uid}_*.npy")))
    pairs = [(parse_slice_from_name(p), p) for p in cand]
    pairs = [(s,p) for (s,p) in pairs if s is not None and 0 <= s <= 999]
    if not pairs:
        return None, None
    slices = sorted(s for s,_ in pairs)
    pmap = {s:p for s,p in pairs}
    # Best case: the exact middle slice exists.
    if middle in pmap:
        return middle, pmap[middle]
    # If not strict, fall back to the median slice.
    if strict:
        return None, None
    mid_idx = slices[len(slices)//2]
    return mid_idx, pmap[mid_idx]

# Finds all available 2D slice files for a given UID.
def list_all_slices_2d(uid, dose_dir):
    cand = sorted(glob(os.path.join(dose_dir, f"{uid}_*.npy")))
    out = []
    for p in cand:
        s = parse_slice_from_name(p) 
        if s is None or not (0 <= s <= 9999):
            continue
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception:
            continue
        if arr.ndim == 2:
            out.append((s, p))
    return sorted(out, key=lambda t: t[0])

# Finds all 3D cube files and returns the middle slice of each.
def list_all_cubes_3d(dose_dir, middle):
    out = []
    for p in sorted(glob(os.path.join(dose_dir, "*.npy"))):
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception:
            continue
        if arr.ndim == 3:
            depth = arr.shape[-1]
            if depth <= 0:
                continue
            sl = middle if (0 <= middle < depth) else depth // 2
            out.append((sl, p))
    return out

# A fallback for the legacy mode to find a single 3D cube.
def try_3d_middle(dose_dir, middle):
    for p in sorted(glob(os.path.join(dose_dir, "*.npy"))):
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception:
            continue
        if arr.ndim == 3:
            depth = arr.shape[-1]
            if depth <= 0:
                continue
            sl = middle if (0 <= middle < depth) else depth // 2
            return sl, p
    return None, None

def parse_only_groups_arg(values):
    if not values:
        return None
    out = []
    for token in values:
        out.extend([t for t in token.split(",") if t.strip()])
    return out or None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True,
                    help="Path to Cube_Dose_Simulation_Data")
    ap.add_argument("--out_csv", default="data/CT_Dose_Dataset/index.csv")
    ap.add_argument("--middle", type=int, default=50)
    ap.add_argument("--strict_middle", action="store_true")
    ap.add_argument("--only_groups", nargs="*", default=None)
    # This flag controls the script's main behavior.
    ap.add_argument("--all_slices", action="store_true",
                    help="If set, index every valid slice. If not, index one slice per UID.")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    include = parse_only_groups_arg(args.only_groups)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    rows = []
    stats_total_uids = 0
    stats_used_exact_middle = 0
    stats_used_fallback_2d = 0
    stats_used_3d_single = 0
    stats_rows_from_all_slices_2d = 0
    stats_rows_from_all_cubes_3d = 0

    # Go through each patient group folder.
    for group_dir in list_groups(args.dataset_root, include_names=include):
        group = os.path.basename(group_dir)
        out_root = os.path.join(group_dir, "output")
        if not os.path.isdir(out_root):
            if args.verbose: print(f"[skip] no output/ in {group_dir}")
            continue
        
        # Then go through each unique ID (patient) within that group.
        for uid_dir in sorted(glob(os.path.join(out_root, "*"))):
            if not os.path.isdir(uid_dir):
                continue
            stats_total_uids += 1

            uid = os.path.basename(uid_dir)
            ct_path = os.path.join(uid_dir, "input_cubes")
            dose_dir = os.path.join(uid_dir, "output_cubes")
            if not (os.path.isdir(ct_path) and os.path.isdir(dose_dir)):
                if args.verbose: print(f"[skip] missing input_cubes or output_cubes for uid={uid}")
                continue

            # --- BEHAVIOR 1: Index every slice we can find. ---
            if args.all_slices:
                # First, we strongly prefer the per-slice 2D files if they exist.
                pairs2d = list_all_slices_2d(uid, dose_dir)
                if pairs2d:
                    for sl, dose_path in pairs2d:
                        rows.append({"group": group, "uid": uid, "slice": sl,
                                     "ct_path": ct_path, "dose_path": dose_path, "left_edge": 0})
                    stats_rows_from_all_slices_2d += len(pairs2d)
                    if args.verbose: print(f"[{group}] uid={uid}: +{len(pairs2d)} rows from 2-D slices")
                    continue
                # If not, we fall back to indexing the middle slice of any 3D cubes.
                cubes3d = list_all_cubes_3d(dose_dir, args.middle)
                if cubes3d:
                    for sl, dose_path in cubes3d:
                        rows.append({"group": group, "uid": uid, "slice": sl,
                                     "ct_path": ct_path, "dose_path": dose_path, "left_edge": 0})
                    stats_rows_from_all_cubes_3d += len(cubes3d)
                    if args.verbose: print(f"[{group}] uid={uid}: +{len(cubes3d)} rows from 3-D cubes")
                    continue

                if args.verbose: print(f"[skip] uid={uid}: no 2-D or 3-D dose files")
                continue

            # --- BEHAVIOR 2: Index only ONE slice per UID (legacy mode). ---
            # This logic follows a priority: exact 2D middle -> median 2D -> middle of one 3D cube.
            sl, dose_path = pick_slice_from_2d(uid, dose_dir, args.middle, args.strict_middle)
            if sl is not None and dose_path is not None:
                if sl == args.middle: stats_used_exact_middle += 1
                else:                 stats_used_fallback_2d += 1
            else:
                sl, dose_path = try_3d_middle(dose_dir, args.middle)
                if sl is None or dose_path is None:
                    if args.verbose: print(f"[skip] uid={uid}: no 2-D or 3-D dose found")
                    continue
                stats_used_3d_single += 1

            rows.append({"group": group, "uid": uid, "slice": sl,
                         "ct_path": ct_path, "dose_path": dose_path, "left_edge": 0})

    # Finally, write all the collected info into a nice, clean CSV file.
    rows.sort(key=lambda r: (r["group"], r["uid"], int(r["slice"])))
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group","uid","slice","ct_path","dose_path","left_edge"])
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out_csv}")
    print(f"UIDs scanned:                           {stats_total_uids}")
    print(f"Rows from --all_slices (2-D):           {stats_rows_from_all_slices_2d}")
    print(f"Rows from --all_slices (3-D cubes):     {stats_rows_from_all_cubes_3d}")
    print(f"Using exact middle slice {args.middle}:  {stats_used_exact_middle}")
    print(f"Using 2-D fallback median slice:        {stats_used_fallback_2d}")
    print(f"Using single 3-D middle (legacy):       {stats_used_3d_single}")
    if include:
        print(f"Groups included: {', '.join(sorted(set(include)))}")

if __name__ == "__main__":
    main()