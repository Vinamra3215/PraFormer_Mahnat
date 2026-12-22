"""
PraFormer — Build Leave-One-Out Dataset for Real 1→2 NSA
=========================================================
For each file {patient}_scan{i}_slice{j}.npz:
  - input  = 'low' from that file (scan i)
  - target = mean of 'low' from the OTHER 2 scans (LOO, no leakage)

Saves to a new directory with the same structure.
"""
import os, re, glob, numpy as np
from collections import defaultdict
from tqdm import tqdm

SRC_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/processed"
DST_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/processed_loo"

def build_loo_split(split):
    src_dir = os.path.join(SRC_ROOT, split)
    dst_dir = os.path.join(DST_ROOT, split)
    os.makedirs(dst_dir, exist_ok=True)

    all_files = sorted(glob.glob(os.path.join(src_dir, "*.npz")))

    # Group by (patient, slice)
    groups = defaultdict(dict)
    for f in all_files:
        basename = os.path.basename(f)
        m = re.match(r'(.+)_scan(\d+)_slice(\d+)\.npz', basename)
        if m:
            pid, scan_idx, slice_idx = m.group(1), int(m.group(2)), int(m.group(3))
            groups[(pid, slice_idx)][scan_idx] = f

    saved = 0
    for (pid, sl), scan_dict in tqdm(groups.items(), desc=f"  {split}"):
        if len(scan_dict) != 3:   # three repetitions: input = one, target = mean of other two
            continue
        for scan_idx, input_file in scan_dict.items():
            # Input = this scan
            inp = np.load(input_file)['low'].astype(np.float32)

            # Target = mean of OTHER scans (leave-one-out)
            others = [np.load(scan_dict[s])['low'].astype(np.float32)
                      for s in scan_dict if s != scan_idx]
            tgt = np.mean(others, axis=0)

            out_name = f"{pid}_scan{scan_idx}_slice{sl}.npz"
            np.savez(os.path.join(dst_dir, out_name),
                     input=inp, target=tgt)
            saved += 1

    print(f"  {split}: {saved} LOO pairs saved to {dst_dir}")
    return saved

if __name__ == "__main__":
    print("Building Leave-One-Out Dataset (Real 1→2 NSA)")
    print("=" * 60)
    total = 0
    for split in ["train", "val", "test"]:
        total += build_loo_split(split)
    print(f"\nTotal: {total} pairs")
    print(f"Output: {DST_ROOT}")
