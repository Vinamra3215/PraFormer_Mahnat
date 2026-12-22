import h5py
import numpy as np
from pathlib import Path
from collections import defaultdict
import random
import shutil
from tqdm import tqdm

# ==============================
# CONFIGURATION
# ==============================

# Base path for Raw data (all T1 files in multicoil_train)
RAW_ROOT = Path("/home/B24CM1068/Vinamra_and_Parneeka/raw dataset")

SRC_DIRS = [
    RAW_ROOT / "multicoil_train",
    RAW_ROOT / "multicoil_val",
]

# Output directories
OUT_ROOT  = Path("/home/B24CM1068/Vinamra_Parneeka_root/dataset/processed")
OUT_TRAIN = OUT_ROOT / "train"
OUT_VAL   = OUT_ROOT / "val"
OUT_TEST  = OUT_ROOT / "test"

# ==============================
# UTILITIES
# ==============================

def collect_groups():
    """
    Scans source directories and groups T1 files by Patient ID.
    Each patient should have 3 T1 repetitions (T101, T102, T103).
    Only keeps patients with exactly 3 T1 scans (all 158 subjects used in the paper).
    """
    groups = defaultdict(list)
    print("🔍 Scanning directories for T1 files...")
    
    total_files = 0
    for src in SRC_DIRS:
        if not src.exists():
            print(f"⚠️ Warning: Source directory not found: {src}")
            continue
            
        # Filter strictly for T1 files
        for f in sorted(src.glob("*_T1*.h5")):
            # Filename format: PatientID_T1Rep.h5 (e.g., 2022061001_T101.h5)
            pid = f.name.split("_")[0]
            groups[pid].append(f)
            total_files += 1
            
    # Filter: keep only patients with exactly 3 repetitions
    valid_groups = {k: sorted(v) for k, v in groups.items() if len(v) == 3}
    
    print(f"✅ Found {total_files} T1 files.")
    print(f"✅ Grouped into {len(valid_groups)} unique patients (with 3 scans).")
    
    # Show scan count distribution
    counts = [len(v) for v in valid_groups.values()]
    for c in sorted(set(counts)):
        n = counts.count(c)
        print(f"   {n} patients with {c} T1 scans")
    
    return valid_groups


def process_patient(patient_id, files, out_dir):
    """
    Correct 1-NSA → 3-NSA pair generation for real acquired data.
    
    Strategy:
      - Use 'reconstruction_rss' from each h5 file (vendor-provided RSS
        magnitude images) to ensure consistent intensity scaling.
      - Target (3-NSA) = pixel-wise average of ALL scans' magnitude images.
        Averaging magnitude images (instead of k-space) avoids phase
        inconsistencies between separately acquired repetitions.
      - Input (1-NSA) = each individual scan's magnitude image.
      - Each patient produces N_scans × N_slices pairs (e.g. 3 × 16 = 48).
    
    Saves: {patient_id}_scan{idx}_slice{i}.npz  with keys 'low', 'high'
    """
    if not files:
        return 0
    
    try:
        # --- 1. LOAD ALL MAGNITUDE IMAGES ---
        all_magnitude = []
        for f in files:
            with h5py.File(f, "r") as hf:
                if "reconstruction_rss" in hf:
                    # Use vendor-provided RSS (consistent scaling)
                    mag = hf["reconstruction_rss"][:].astype(np.float32)
                else:
                    # Fallback: manual RSS from k-space
                    ks = hf["kspace"][:]
                    k_shifted = np.fft.ifftshift(ks, axes=(-2, -1))
                    img = np.fft.ifft2(k_shifted, axes=(-2, -1))
                    img = np.fft.fftshift(img, axes=(-2, -1))
                    mag = np.sqrt((np.abs(img) ** 2).sum(axis=1)).astype(np.float32)
                all_magnitude.append(mag)
        
        # --- 2. COMPUTE TARGET (averaged magnitude = higher NSA equivalent) ---
        # Average in MAGNITUDE domain to avoid phase inconsistency
        high_img = np.mean(np.stack(all_magnitude, axis=0), axis=0)
        # high_img shape: (num_slices, 256, 256)
        
        # --- 3. GENERATE PAIRS ---
        total_saved = 0
        
        for scan_idx, low_img in enumerate(all_magnitude):
            num_slices = low_img.shape[0]
            
            # Skip first/last slices (often noisy or empty)
            start_slice = 1
            end_slice = num_slices - 1
            if end_slice <= start_slice:
                start_slice, end_slice = 0, num_slices

            for i in range(start_slice, end_slice):
                # Skip slices with negligible signal
                if high_img[i].max() > 1e-5:
                    np.savez(
                        out_dir / f"{patient_id}_scan{scan_idx}_slice{i}.npz",
                        low=low_img[i],
                        high=high_img[i]
                    )
                    total_saved += 1
                    
        return total_saved
            
    except Exception as e:
        print(f"⚠️ Error processing patient {patient_id}: {e}")
        import traceback
        traceback.print_exc()
        return 0

# ==============================
# MAIN EXECUTION
# ==============================
if __name__ == "__main__":
    # Fix seed for reproducibility
    random.seed(42)

    # 1. Clean output directories
    print(f"🧹 Cleaning old processed data at {OUT_ROOT}...")
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    
    for d in [OUT_TRAIN, OUT_VAL, OUT_TEST]:
        d.mkdir(parents=True, exist_ok=True)

    # 2. Group Patients
    groups = collect_groups()
    patient_ids = list(groups.keys())
    
    # Shuffle patients randomly before splitting
    random.shuffle(patient_ids)
    n_total = len(patient_ids)

    if n_total == 0:
        print(f"❌ CRITICAL: No valid patients found in {RAW_ROOT}. Check your paths.")
        exit()

    # 3. Calculate Splits (70% Train, 10% Val, 20% Test)
    n_val   = int(n_total * 0.10)
    n_test  = int(n_total * 0.20)
    
    # Ensure Val and Test have at least 1 patient if data allows
    if n_total > 2:
        n_val = max(1, n_val)
        n_test = max(1, n_test)
        
    n_train = n_total - n_val - n_test

    # Slice the list
    train_ids = patient_ids[:n_train]
    val_ids   = patient_ids[n_train : n_train + n_val]
    test_ids  = patient_ids[n_train + n_val :]

    print(f"\n📊 Dataset Split (Total Patients: {n_total})")
    print(f"   Train: {len(train_ids)} patients (70%)")
    print(f"   Val:   {len(val_ids)} patients (10%)")
    print(f"   Test:  {len(test_ids)} patients (20%)")

    # 4. Process Splits
    
    print("\n🔹 Processing TRAIN split...")
    count_train = 0
    for pid in tqdm(train_ids):
        count_train += process_patient(pid, groups[pid], OUT_TRAIN)

    print("\n🔹 Processing VAL split...")
    count_val = 0
    for pid in tqdm(val_ids):
        count_val += process_patient(pid, groups[pid], OUT_VAL)

    print("\n🔹 Processing TEST split...")
    count_test = 0
    for pid in tqdm(test_ids):
        count_test += process_patient(pid, groups[pid], OUT_TEST)

    # 5. Summary & Verification
    print("\n✅ Processing Complete.")
    print(f"   Total Images -> Train: {count_train} | Val: {count_val} | Test: {count_test}")
    print(f"   Data saved to: {OUT_ROOT}")
    
    # Verify intensity consistency
    print("\n🔍 Verifying intensity consistency...")
    sample_files = list(OUT_TEST.glob("*.npz"))[:3]
    for sf in sample_files:
        d = np.load(sf)
        low, high = d['low'], d['high']
        ratio = high.max() / (low.max() + 1e-8)
        print(f"   {sf.name}: low=[{low.min():.2f}, {low.max():.2f}], "
              f"high=[{high.min():.2f}, {high.max():.2f}], ratio={ratio:.3f}")