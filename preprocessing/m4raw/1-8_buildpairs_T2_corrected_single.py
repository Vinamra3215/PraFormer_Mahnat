import os
import glob
import random
import numpy as np
import h5py
from tqdm import tqdm

# ==========================================
# 1. CONFIGURATION
# ==========================================

# Input: Directory containing .h5 files
RAW_DATA_ROOT = "/home/B24CM1068/Vinamra_and_Parneeka/raw dataset/multicoil_train/"

# Output: Where to save the .npz pairs (T2 dataset)
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_T2_pairs_corrected_single/"

# Splits
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.10
TEST_SPLIT  = 0.20

# Generation Parameters
RANDOM_SEED = 42
NUM_REALIZATIONS = 8  # K = 8 (Generate 8 NSA-1 images per slice)

# ==========================================
# 2. HELPER FUNCTIONS (IO & RECON)
# ==========================================

def get_patient_id(filename):
    """
    Extracts Patient ID from filename.
    Example: '2022061001_T201.h5' -> '2022061001'
    """
    basename = os.path.basename(filename)
    return basename.split('_')[0]

def kspace_to_rss(kspace):
    """
    Converts raw Multi-Coil K-Space to a Root-Sum-of-Squares (RSS) image.
    kspace shape: (Slices, Coils, H, W) (Complex64)
    Returns: (Slices, H, W) (Float32)
    """
    # Simple IFFT2 on last two dimensions
    image_complex = np.fft.ifft2(kspace, axes=(-2, -1))
    
    # RSS (Root Sum of Squares) across Coils (axis 1)
    rss_image = np.sqrt(np.sum(np.abs(image_complex)**2, axis=1))
    
    return rss_image.astype(np.float32)

def load_h5_scan(filepath):
    """
    Loads MRI volume from .h5 file.
    Tries to find 'reconstruction_rss' (pre-computed) or 'kspace' (raw).
    Returns: numpy array (Slices, H, W)
    """
    with h5py.File(filepath, 'r') as hf:
        keys = list(hf.keys())
        
        # Priority 1: Use pre-reconstructed RSS image if available
        if 'reconstruction_rss' in keys:
            return hf['reconstruction_rss'][:]
        
        # Priority 2: Reconstruct from K-Space
        elif 'kspace' in keys:
            kspace = hf['kspace'][:]
            return kspace_to_rss(kspace)
        
        else:
            raise ValueError(f"File {filepath} contains no recognizable keys: {keys}")

def load_patient_scans(file_list):
    """
    Loads all scans for a specific patient.
    Returns: numpy array of shape (N_Scans, Slices, H, W)
    """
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
# 3. PHYSICS MODEL (NOISE)
# ==========================================

def estimate_sigma_from_background(image_slice, background_percentile=10):
    """
    Estimate true Gaussian noise σ from background (air) regions
    using Rayleigh distribution (Gudbjartsson & Patz, MRM 1995).
    σ = mean(background) / √(π/2)
    """
    threshold = np.percentile(image_slice, background_percentile)
    background_pixels = image_slice[image_slice <= threshold]
    if len(background_pixels) == 0 or np.mean(background_pixels) < 1e-6:
        return np.std(image_slice) * 0.1
    sigma = np.mean(background_pixels) / np.sqrt(np.pi / 2.0)
    return sigma

def rician_forward_model(clean_slice, sigma):
    """
    Rician Noise Injection
    I = sqrt((Clean + n1)^2 + n2^2)
    """
    h, w = clean_slice.shape
    n1 = np.random.normal(0, sigma, (h, w))
    n2 = np.random.normal(0, sigma, (h, w))
    
    magnitude = np.sqrt((clean_slice + n1)**2 + n2**2)
    return magnitude.astype(np.float32)

# ==========================================
# 4. PROCESSING LOOPS
# ==========================================

def process_patient_train(patient_id, file_list, output_root, split_name="train"):
    """
    Data Generation: Synthetic NSA-1 -> Synthetic NSA-8
    σ estimated from INDIVIDUAL scans (full acquisition noise)
    Used for ALL splits (train, val, test) for consistency.
    """
    save_dir = os.path.join(output_root, split_name)
    os.makedirs(save_dir, exist_ok=True)
    
    scans = load_patient_scans(file_list)
    if scans is None or scans.shape[0] < 2:
        return 

    # Clean Anchor (Mean of Real Scans)
    clean_vol = np.mean(scans, axis=0)
    num_slices = clean_vol.shape[0]
    
    for s in range(num_slices):
        clean_slice = clean_vol[s]
        
        # Estimate σ from INDIVIDUAL scans (not averaged clean ref)
        sigmas = [estimate_sigma_from_background(scans[i, s]) for i in range(scans.shape[0])]
        sigma = np.mean(sigmas)
        
        if sigma < 1e-6:
            continue
        
        # Generate 8 Independent NSA-1 Realizations
        realizations = []
        for k in range(NUM_REALIZATIONS):
            img_nsa1 = rician_forward_model(clean_slice, sigma)
            realizations.append(img_nsa1)
            
        # Construct NSA-8 Target (Mean of Synthetic Realizations)
        target_nsa8 = np.mean(realizations, axis=0)
        
        # Save Pairs
        for k in range(NUM_REALIZATIONS):
            fname = f"{patient_id}_slice{s:03d}_k{k}.npz"
            save_pair(realizations[k], target_nsa8, save_dir, fname)

def process_patient_real(patient_id, file_list, output_root, split_name):
    """
    Val/Test Generation: Real Scan -> Real Mean
    Strictly no synthetic noise allowed.
    """
    save_dir = os.path.join(output_root, split_name)
    os.makedirs(save_dir, exist_ok=True)
    
    scans = load_patient_scans(file_list)
    if scans is None: return

    # Target is the best estimate we have (Mean of available real scans)
    target_vol = np.mean(scans, axis=0)
    num_slices = target_vol.shape[0]
    
    for s in range(num_slices):
        target_slice = target_vol[s]
        
        # Save each real scan as an input
        for i in range(scans.shape[0]):
            input_slice = scans[i, s]
            fname = f"{patient_id}_slice{s:03d}_scan{i}.npz"
            save_pair(input_slice, target_slice, save_dir, fname)

# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":
    # Setup
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print(f"Scanning directory: {RAW_DATA_ROOT}")
    
    # *** KEY DIFFERENCE: Only select T2 scans ***
    all_files = sorted(glob.glob(os.path.join(RAW_DATA_ROOT, "*_T2*.h5")))
    
    if not all_files:
        print("No T2 .h5 files found! Check your path.")
        exit()

    print(f"Found {len(all_files)} T2 scan files.")

    # 1. Group files by Patient ID (ensures no data leakage)
    patient_map = {}
    for f in all_files:
        pid = get_patient_id(f)
        if pid not in patient_map:
            patient_map[pid] = []
        patient_map[pid].append(f)
    
    patient_ids = list(patient_map.keys())
    print(f"Found {len(patient_ids)} unique patients with T2 scans.")
    
    # 2. Split Patients (70 / 10 / 20) — patient-level, no leakage
    random.shuffle(patient_ids)
    
    n_total = len(patient_ids)
    n_train = int(n_total * TRAIN_SPLIT)
    n_val   = int(n_total * VAL_SPLIT)
    
    train_pids = patient_ids[:n_train]
    val_pids   = patient_ids[n_train : n_train + n_val]
    test_pids  = patient_ids[n_train + n_val :]
    
    print(f"Split sizes -> Train: {len(train_pids)}, Val: {len(val_pids)}, Test: {len(test_pids)}")
    
    # Verify no overlap
    assert len(set(train_pids) & set(val_pids)) == 0, "DATA LEAKAGE: train/val overlap!"
    assert len(set(train_pids) & set(test_pids)) == 0, "DATA LEAKAGE: train/test overlap!"
    assert len(set(val_pids) & set(test_pids)) == 0, "DATA LEAKAGE: val/test overlap!"
    print("✅ No data leakage between splits.")
    
    # Save split info for reproducibility
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    with open(os.path.join(OUTPUT_ROOT, "split_info.txt"), "w") as f:
        f.write(f"RANDOM_SEED = {RANDOM_SEED}\n")
        f.write(f"Total patients: {n_total}\n")
        f.write(f"Train: {len(train_pids)} | Val: {len(val_pids)} | Test: {len(test_pids)}\n\n")
        f.write("TRAIN patients:\n")
        for pid in sorted(train_pids):
            f.write(f"  {pid}\n")
        f.write("\nVAL patients:\n")
        for pid in sorted(val_pids):
            f.write(f"  {pid}\n")
        f.write("\nTEST patients:\n")
        for pid in sorted(test_pids):
            f.write(f"  {pid}\n")
    print(f"📄 Split info saved to {OUTPUT_ROOT}split_info.txt")
    
    # 3. Process Train (Synthetic)
    print("\nProcessing TRAIN set (Synthetic Rician Noise)...")
    for pid in tqdm(train_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT)
        
    # 4. Process Val (Synthetic - same as train)
    print("\nProcessing VAL set (Synthetic Rician Noise)...")
    for pid in tqdm(val_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT, split_name="val")
        
    # 5. Process Test (Synthetic - same as train)
    print("\nProcessing TEST set (Synthetic Rician Noise)...")
    for pid in tqdm(test_pids):
        process_patient_train(pid, patient_map[pid], OUTPUT_ROOT, split_name="test")
        
    # Final summary
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(OUTPUT_ROOT, split)
        if os.path.exists(split_dir):
            count = len(glob.glob(os.path.join(split_dir, "*.npz")))
            print(f"  {split}: {count} pairs")
    
    print(f"\n✅ Done! T2 (single-scan σ) Dataset generated at: {OUTPUT_ROOT}")
