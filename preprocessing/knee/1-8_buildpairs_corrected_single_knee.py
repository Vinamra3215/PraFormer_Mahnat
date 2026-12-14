import os
import glob
import random
import numpy as np
import h5py
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
RAW_DATA_TRAIN = "/home/B24CM1068/Vinamra_Parneeka_root/raw dataset_knee/train/"
RAW_DATA_TEST  = "/home/B24CM1068/Vinamra_Parneeka_root/raw dataset_knee/test/"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_knee_mri/"
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.20
RANDOM_SEED = 42
NUM_REALIZATIONS = 8
# No MAX caps -- use the full dataset

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_patient_id_from_h5(filepath):
    """Extract patient_id from H5 file attributes."""
    with h5py.File(filepath, 'r') as hf:
        pid = str(hf.attrs.get('patient_id', os.path.basename(filepath)))
    return pid

def load_h5_scan(filepath):
    """Load RSS image from H5 file."""
    with h5py.File(filepath, 'r') as hf:
        keys = list(hf.keys())
        if 'reconstruction_rss' in keys:
            return hf['reconstruction_rss'][:]
        elif 'kspace' in keys:
            kspace = hf['kspace'][:]
            image_complex = np.fft.ifft2(kspace, axes=(-2, -1))
            rss_image = np.sqrt(np.sum(np.abs(image_complex)**2, axis=1))
            return rss_image.astype(np.float32)
        else:
            raise ValueError(f"File {filepath} contains no recognizable keys: {keys}")

def load_patient_scans(file_list):
    """Load all scans for a patient. Returns (N_scans, Slices, H, W) or None."""
    scans = []
    for f in file_list:
        try:
            img = load_h5_scan(f)
            if img.ndim != 3:
                print(f"Warning: Unexpected dims ({img.ndim}D) in {f}, skipping")
                continue
            scans.append(img)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    if len(scans) == 0:
        return None
    # Check if all scans have same shape
    shapes = [s.shape for s in scans]
    if len(set(shapes)) > 1:
        print(f"Warning: Mismatched shapes {shapes}, using first scan only")
        return scans[0][np.newaxis, ...]  # (1, Slices, H, W)
    try:
        return np.stack(scans, axis=0)
    except ValueError:
        print(f"Warning: Stack failed for {file_list}")
        return scans[0][np.newaxis, ...]

def save_pair(low_nsa, high_nsa, folder, filename):
    path = os.path.join(folder, filename)
    np.savez_compressed(path, input=low_nsa, target=high_nsa)

# ==========================================
# NOISE ESTIMATION (Gudbjartsson & Patz 1995)
# ==========================================
def estimate_sigma_from_background(image_slice, background_percentile=10):
    """
    Estimate true Gaussian noise sigma from background (air) regions
    using Rayleigh distribution: sigma = mean(background) / sqrt(pi/2)
    """
    threshold = np.percentile(image_slice, background_percentile)
    background_pixels = image_slice[image_slice <= threshold]
    if len(background_pixels) == 0 or np.mean(background_pixels) < 1e-8:
        return np.std(image_slice) * 0.1
    sigma = np.mean(background_pixels) / np.sqrt(np.pi / 2.0)
    return sigma

# ==========================================
# RICIAN NOISE FORWARD MODEL
# ==========================================
def rician_forward_model(clean_slice, sigma):
    """Apply Rician noise: M = sqrt((A + n1)^2 + n2^2)"""
    if clean_slice.ndim != 2:
        raise ValueError(f"Expected 2D slice, got {clean_slice.ndim}D shape={clean_slice.shape}")
    h, w = clean_slice.shape
    n1 = np.random.normal(0, sigma, (h, w))
    n2 = np.random.normal(0, sigma, (h, w))
    magnitude = np.sqrt((clean_slice + n1)**2 + n2**2)
    return magnitude.astype(np.float32)

# ==========================================
# PROCESSING FUNCTIONS
# ==========================================
def process_patient_synthetic(patient_id_short, file_list, output_root, split_name):
    """
    Generate synthetic 1-NSA / 8-NSA pairs.
    No caps -- generates all possible pairs from all slices.
    """
    save_dir = os.path.join(output_root, split_name)
    os.makedirs(save_dir, exist_ok=True)

    scans = load_patient_scans(file_list)
    if scans is None:
        return 0

    # Clean reference
    clean_vol = np.mean(scans, axis=0)
    num_slices = clean_vol.shape[0]
    pair_count = 0

    for s in range(num_slices):
        clean_slice = clean_vol[s]

        # Skip non-2D slices
        if clean_slice.ndim != 2:
            continue

        # Estimate sigma from individual scans (average for stability)
        sigmas = [estimate_sigma_from_background(scans[i, s]) for i in range(scans.shape[0])]
        sigma = np.mean(sigmas)

        if sigma < 1e-8:
            continue

        # Generate 8 independent 1-NSA realizations
        realizations = []
        for k in range(NUM_REALIZATIONS):
            img_nsa1 = rician_forward_model(clean_slice, sigma)
            realizations.append(img_nsa1)

        # 8-NSA target = mean of 8 noisy realizations
        target_nsa8 = np.mean(realizations, axis=0)

        # Save pairs
        for k in range(NUM_REALIZATIONS):
            fname = f"{patient_id_short}_slice{s:03d}_k{k}.npz"
            save_pair(realizations[k], target_nsa8, save_dir, fname)
            pair_count += 1

    return pair_count

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Collect ALL H5 files from both train and test directories
    all_files = sorted(
        glob.glob(os.path.join(RAW_DATA_TRAIN, "*.h5")) +
        glob.glob(os.path.join(RAW_DATA_TEST, "*.h5"))
    )

    if not all_files:
        print("No .h5 files found!")
        exit()

    print(f"Found {len(all_files)} total knee MRI scan files.")

    # Group by patient_id (from H5 attributes)
    print("Reading patient IDs from H5 attributes...")
    patient_map = {}
    pid_to_short = {}
    for f in tqdm(all_files, desc="Scanning"):
        pid = get_patient_id_from_h5(f)
        if pid not in patient_map:
            patient_map[pid] = []
            pid_to_short[pid] = f"knee_{len(pid_to_short):04d}"
        patient_map[pid].append(f)

    patient_ids = list(patient_map.keys())
    print(f"Found {len(patient_ids)} unique patients.")

    multi = sum(1 for v in patient_map.values() if len(v) > 1)
    single = sum(1 for v in patient_map.values() if len(v) == 1)
    print(f"  Patients with >1 scan: {multi}")
    print(f"  Patients with 1 scan:  {single}")

    # Patient-level split (70/10/20)
    random.shuffle(patient_ids)
    n_total = len(patient_ids)
    n_train = int(n_total * TRAIN_SPLIT)
    n_val   = int(n_total * VAL_SPLIT)

    train_pids = patient_ids[:n_train]
    val_pids   = patient_ids[n_train : n_train + n_val]
    test_pids  = patient_ids[n_train + n_val :]

    print(f"Split -> Train: {len(train_pids)}, Val: {len(val_pids)}, Test: {len(test_pids)}")
    print(f"NO caps -- using full dataset")

    # Verify no data leakage
    assert len(set(train_pids) & set(val_pids)) == 0, "LEAKAGE!"
    assert len(set(train_pids) & set(test_pids)) == 0, "LEAKAGE!"
    assert len(set(val_pids) & set(test_pids)) == 0, "LEAKAGE!"
    print("No data leakage between splits.")

    # Save split info
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    with open(os.path.join(OUTPUT_ROOT, "split_info.txt"), "w") as f:
        f.write(f"RANDOM_SEED = {RANDOM_SEED}\n")
        f.write(f"NUM_REALIZATIONS = {NUM_REALIZATIONS}\n")
        f.write(f"Sigma: Background Rayleigh from single scans (Gudbjartsson & Patz 1995)\n")
        f.write(f"Source: Knee MRI (fastMRI)\n")
        f.write(f"Total patients: {n_total}\n")
        f.write(f"Train: {len(train_pids)} | Val: {len(val_pids)} | Test: {len(test_pids)}\n")
        f.write(f"Caps: NONE (full dataset)\n\n")
        f.write("TRAIN patients:\n")
        for pid in sorted(train_pids): f.write(f"  {pid_to_short[pid]} ({len(patient_map[pid])} scans)\n")
        f.write("\nVAL patients:\n")
        for pid in sorted(val_pids): f.write(f"  {pid_to_short[pid]} ({len(patient_map[pid])} scans)\n")
        f.write("\nTEST patients:\n")
        for pid in sorted(test_pids): f.write(f"  {pid_to_short[pid]} ({len(patient_map[pid])} scans)\n")
    print(f"Split info saved.")

    # Process TRAIN (no caps)
    print(f"\nProcessing TRAIN set (full dataset, no caps)...")
    train_count = 0
    for pid in tqdm(train_pids):
        train_count += process_patient_synthetic(pid_to_short[pid], patient_map[pid], OUTPUT_ROOT, "train")
    print(f"Train pairs generated: {train_count}")

    # Process VAL (no caps)
    print(f"\nProcessing VAL set (full dataset, no caps)...")
    val_count = 0
    for pid in tqdm(val_pids):
        val_count += process_patient_synthetic(pid_to_short[pid], patient_map[pid], OUTPUT_ROOT, "val")
    print(f"Val pairs generated: {val_count}")

    # Process TEST (no caps)
    print(f"\nProcessing TEST set (full dataset, no caps)...")
    test_count = 0
    for pid in tqdm(test_pids):
        test_count += process_patient_synthetic(pid_to_short[pid], patient_map[pid], OUTPUT_ROOT, "test")
    print(f"Test pairs generated: {test_count}")

    # Summary
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(OUTPUT_ROOT, split)
        if os.path.exists(split_dir):
            count = len(glob.glob(os.path.join(split_dir, "*.npz")))
            print(f"  {split}: {count} pairs")

    print(f"\nDone! Knee MRI 1-8 Dataset (FULL, no caps) at: {OUTPUT_ROOT}")
