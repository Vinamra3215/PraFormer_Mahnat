import os
import glob
import random
import numpy as np
import h5py
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
RAW_DATA_ROOT = "/scratch/m24csa026/Vinamra and Parneeka/raw dataset/multicoil_train/"
OUTPUT_ROOT = "/scratch/m24csa026/Vinamra and Parneeka/dataset/1-8_pairs_corrected_single/"
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.20
RANDOM_SEED = 42
NUM_REALIZATIONS = 8

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_patient_id(filename):
    basename = os.path.basename(filename)
    return basename.split('_')[0]

def kspace_to_rss(kspace):
    image_complex = np.fft.ifft2(kspace, axes=(-2, -1))
    rss_image = np.sqrt(np.sum(np.abs(image_complex)**2, axis=1))
    return rss_image.astype(np.float32)

def load_h5_scan(filepath):
    with h5py.File(filepath, 'r') as hf:
        keys = list(hf.keys())
        if 'reconstruction_rss' in keys:
            return hf['reconstruction_rss'][:]
        elif 'kspace' in keys:
            kspace = hf['kspace'][:]
            return kspace_to_rss(kspace)
        else:
            raise ValueError(f"File {filepath} contains no recognizable keys: {keys}")

def load_patient_scans(file_list):
    scans = []
    for f in file_list:
        try:
            img = load_h5_scan(f)
            scans.append(img)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    if len(scans) == 0:
        return None
    try:
        return np.stack(scans, axis=0)
    except ValueError:
        print(f"Warning: Mismatched scan shapes for files: {file_list}")
        return None

def save_pair(low_nsa, high_nsa, folder, filename):
    path = os.path.join(folder, filename)
    np.savez_compressed(path, input=low_nsa, target=high_nsa)

# ==========================================
# NOISE ESTIMATION (Gudbjartsson & Patz 1995)
# ==========================================
# From the paper: background (air) regions follow a Rayleigh distribution.
# Mean of Rayleigh = σ * √(π/2), so σ = mean(background) / √(π/2)
# We estimate σ per-slice from the lowest-intensity pixels (background/air).

def estimate_sigma_from_background(image_slice, background_percentile=10):
    """
    Estimate the true Gaussian noise σ from background (air) regions
    using the Rayleigh distribution property (Gudbjartsson & Patz, MRM 1995).
    
    In background regions where true signal A ≈ 0, the magnitude follows
    a Rayleigh distribution: mean_background = σ * √(π/2)
    Therefore: σ = mean_background / √(π/2)
    """
    threshold = np.percentile(image_slice, background_percentile)
    background_pixels = image_slice[image_slice <= threshold]
    
    if len(background_pixels) == 0 or np.mean(background_pixels) < 1e-6:
        # Fallback: use overall image statistics if no clear background
        return np.std(image_slice) * 0.1
    
    sigma = np.mean(background_pixels) / np.sqrt(np.pi / 2.0)
    return sigma

# ==========================================
# RICIAN NOISE FORWARD MODEL
# ==========================================
# From the paper: M = √((A + n1)² + n2²), where n1, n2 ~ N(0, σ)

def rician_forward_model(clean_slice, sigma):
    """Apply Rician noise to a clean image slice (Eq. 1 from paper)."""
    h, w = clean_slice.shape
    n1 = np.random.normal(0, sigma, (h, w))
    n2 = np.random.normal(0, sigma, (h, w))
    magnitude = np.sqrt((clean_slice + n1)**2 + n2**2)
    return magnitude.astype(np.float32)

# ==========================================
# PROCESSING FUNCTIONS
# ==========================================
def process_patient_train(patient_id, file_list, output_root, split_name="train"):
    """Generate synthetic 1-NSA / 8-NSA pairs."""
    save_dir = os.path.join(output_root, split_name)
    os.makedirs(save_dir, exist_ok=True)
    
    scans = load_patient_scans(file_list)
    if scans is None or scans.shape[0] < 2:
        return
    
    # Use mean of real scans as the "clean" reference
    clean_vol = np.mean(scans, axis=0)
    num_slices = clean_vol.shape[0]
    
    for s in range(num_slices):
        clean_slice = clean_vol[s]
        
        # Estimate σ from INDIVIDUAL scans (not the averaged clean ref)
        # Each single scan has the full acquisition noise.
        # Average the σ estimates from all scans for stability.
        sigmas = [estimate_sigma_from_background(scans[i, s]) for i in range(scans.shape[0])]
        sigma = np.mean(sigmas)
        
        if sigma < 1e-6:
            continue  # Skip slices with no estimable noise
        
        # Generate 8 independent 1-NSA realizations
        realizations = []
        for k in range(NUM_REALIZATIONS):
            img_nsa1 = rician_forward_model(clean_slice, sigma)
            realizations.append(img_nsa1)
        
        # 8-NSA target = mean of 8 noisy realizations (noise reduced by √8)
        target_nsa8 = np.mean(realizations, axis=0)
        
        # Save each 1-NSA input paired with the 8-NSA target
        for k in range(NUM_REALIZATIONS):
            fname = f"{patient_id}_slice{s:03d}_k{k}.npz"
            save_pair(realizations[k], target_nsa8, save_dir, fname)

def process_patient_real(patient_id, file_list, output_root, split_name):
    """Use real scans for val/test (no synthetic noise)."""
    save_dir = os.path.join(output_root, split_name)
    os.makedirs(save_dir, exist_ok=True)
    
    scans = load_patient_scans(file_list)
    if scans is None:
        return
    
    target_vol = np.mean(scans, axis=0)
    num_slices = target_vol.shape[0]
    
    for s in range(num_slices):
        target_slice = target_vol[s]
        for i in range(scans.shape[0]):
            input_slice = scans[i, s]
            fname = f"{patient_id}_slice{s:03d}_scan{i}.npz"
            save_pair(input_slice, target_slice, save_dir, fname)

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print(f"Scanning directory: {RAW_DATA_ROOT}")
    
    # Filter T1 scans only
    all_files = sorted(glob.glob(os.path.join(RAW_DATA_ROOT, "*_T1*.h5")))
    
    if not all_files:
        print("No T1 .h5 files found!")
        exit()
    
    print(f"Found {len(all_files)} T1 scan files.")
    
    # Group by patient
    patient_map = {}
    for f in all_files:
        pid = get_patient_id(f)
        if pid not in patient_map:
            patient_map[pid] = []
        patient_map[pid].append(f)
    
    patient_ids = list(patient_map.keys())
    print(f"Found {len(patient_ids)} unique patients.")
    
    # Patient-level split (70/10/20)
    random.shuffle(patient_ids)
    n_total = len(patient_ids)
    n_train = int(n_total * TRAIN_SPLIT)
    n_val   = int(n_total * VAL_SPLIT)
    
    train_pids = patient_ids[:n_train]
    val_pids   = patient_ids[n_train : n_train + n_val]
    test_pids  = patient_ids[n_train + n_val :]
    
    print(f"Split -> Train: {len(train_pids)}, Val: {len(val_pids)}, Test: {len(test_pids)}")
    
    # Verify no data leakage
    assert len(set(train_pids) & set(val_pids)) == 0, "LEAKAGE: train/val overlap!"
    assert len(set(train_pids) & set(test_pids)) == 0, "LEAKAGE: train/test overlap!"
    assert len(set(val_pids) & set(test_pids)) == 0, "LEAKAGE: val/test overlap!"
    print("✅ No data leakage between splits.")
    
    # Save split info
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    with open(os.path.join(OUTPUT_ROOT, "split_info.txt"), "w") as f:
        f.write(f"RANDOM_SEED = {RANDOM_SEED}\n")
        f.write(f"NUM_REALIZATIONS = {NUM_REALIZATIONS}\n")
        f.write(f"Sigma estimation: Background Rayleigh from SINGLE scans, averaged (Gudbjartsson & Patz 1995)\n")
        f.write(f"Total patients: {n_total}\n")
        f.write(f"Train: {len(train_pids)} | Val: {len(val_pids)} | Test: {len(test_pids)}\n\n")
        f.write("TRAIN patients:\n")
        for pid in sorted(train_pids): f.write(f"  {pid}\n")
        f.write("\nVAL patients:\n")
        for pid in sorted(val_pids): f.write(f"  {pid}\n")
        f.write("\nTEST patients:\n")
        for pid in sorted(test_pids): f.write(f"  {pid}\n")
    print(f"📄 Split info saved.")
    
    # Process — ALL splits use synthetic 1-NSA / 8-NSA pairs
    print("\nProcessing TRAIN set (Synthetic 1-8 NSA pairs)...")
    for pid in tqdm(train_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT, "train")
    
    print("\nProcessing VAL set (Synthetic 1-8 NSA pairs)...")
    for pid in tqdm(val_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT, "val")
    
    print("\nProcessing TEST set (Synthetic 1-8 NSA pairs)...")
    for pid in tqdm(test_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT, "test")
    
    # Summary
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(OUTPUT_ROOT, split)
        if os.path.exists(split_dir):
            count = len(glob.glob(os.path.join(split_dir, "*.npz")))
            print(f"  {split}: {count} pairs")
    
    print(f"\n✅ Done! Corrected 1-8 T1 (single-scan σ) Dataset at: {OUTPUT_ROOT}")
