"""
Regenerate T2 val/test with synthetic 1-8 NSA pairs.
Train is copied from old dataset (unchanged). Same patient split.
"""
import os, glob, shutil
import numpy as np
import h5py
from tqdm import tqdm

RAW_DATA_ROOT = "/home/B24CM1068/Vinamra_and_Parneeka/raw dataset/multicoil_train/"
OLD_DATASET   = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_T2_pairs_corrected_single_old/"
NEW_DATASET   = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_T2_pairs_corrected_single/"
NUM_REALIZATIONS = 8
RANDOM_SEED = 42

VAL_PIDS = [
    "2022061006", "2022061104", "2022061201", "2022061204", "2022061404",
    "2022062408", "2022062501", "2022062601", "2022062614", "2022062704",
    "2022070504", "2022090206", "2022090503", "2022091404", "2022091504",
]
TEST_PIDS = [
    "2022061002", "2022061007", "2022061008", "2022061101", "2022061105",
    "2022061202", "2022061211", "2022061213", "2022061217", "2022061302",
    "2022061406", "2022062303", "2022062401", "2022062603", "2022062611",
    "2022062612", "2022062613", "2022062616", "2022062619", "2022062706",
    "2022062707", "2022090103", "2022090104", "2022090603", "2022090604",
    "2022090902", "2022091501", "2022091507", "2022092002", "2022092202",
    "2022092503", "2022092801", "2022111801",
]

def get_patient_id(filename):
    return os.path.basename(filename).split('_')[0]

def kspace_to_rss(kspace):
    image_complex = np.fft.ifft2(kspace, axes=(-2, -1))
    return np.sqrt(np.sum(np.abs(image_complex)**2, axis=1)).astype(np.float32)

def load_h5_scan(filepath):
    with h5py.File(filepath, 'r') as hf:
        keys = list(hf.keys())
        if 'reconstruction_rss' in keys:
            return hf['reconstruction_rss'][:]
        elif 'kspace' in keys:
            return kspace_to_rss(hf['kspace'][:])
        else:
            raise ValueError(f"No recognizable keys: {keys}")

def load_patient_scans(file_list):
    scans = []
    for f in file_list:
        try:
            scans.append(load_h5_scan(f))
        except Exception as e:
            print(f"  Error loading {f}: {e}")
    if not scans:
        return None
    try:
        return np.stack(scans, axis=0)
    except ValueError:
        print(f"  Warning: Mismatched shapes")
        return None

def estimate_sigma_from_background(image_slice, background_percentile=10):
    threshold = np.percentile(image_slice, background_percentile)
    bg = image_slice[image_slice <= threshold]
    if len(bg) == 0 or np.mean(bg) < 1e-6:
        return np.std(image_slice) * 0.1
    return np.mean(bg) / np.sqrt(np.pi / 2.0)

def rician_forward_model(clean_slice, sigma):
    h, w = clean_slice.shape
    n1 = np.random.normal(0, sigma, (h, w))
    n2 = np.random.normal(0, sigma, (h, w))
    return np.sqrt((clean_slice + n1)**2 + n2**2).astype(np.float32)

def process_patient_synthetic(patient_id, file_list, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    scans = load_patient_scans(file_list)
    if scans is None or scans.shape[0] < 2:
        print(f"  Skipping {patient_id}: insufficient scans")
        return 0
    clean_vol = np.mean(scans, axis=0)
    num_slices = clean_vol.shape[0]
    count = 0
    for s in range(num_slices):
        clean_slice = clean_vol[s]
        sigmas = [estimate_sigma_from_background(scans[i, s]) for i in range(scans.shape[0])]
        sigma = np.mean(sigmas)
        if sigma < 1e-6:
            continue
        realizations = [rician_forward_model(clean_slice, sigma) for _ in range(NUM_REALIZATIONS)]
        target_nsa8 = np.mean(realizations, axis=0)
        for k in range(NUM_REALIZATIONS):
            fname = f"{patient_id}_slice{s:03d}_k{k}.npz"
            np.savez_compressed(os.path.join(output_dir, fname),
                                input=realizations[k], target=target_nsa8)
            count += 1
    return count

if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    # Step 1: Copy train from old dataset
    old_train = os.path.join(OLD_DATASET, "train")
    new_train = os.path.join(NEW_DATASET, "train")
    if os.path.exists(new_train):
        print(f"Train dir exists: {new_train} ({len(glob.glob(os.path.join(new_train, '*.npz')))} files)")
    else:
        print("Copying T2 train from old dataset...")
        shutil.copytree(old_train, new_train)
        print(f"  Copied {len(glob.glob(os.path.join(new_train, '*.npz')))} files")

    # Step 2: Find raw T2 files
    all_files = sorted(glob.glob(os.path.join(RAW_DATA_ROOT, "*_T2*.h5")))
    print(f"Found {len(all_files)} raw T2 files")
    patient_map = {}
    for f in all_files:
        pid = get_patient_id(f)
        if pid not in patient_map:
            patient_map[pid] = []
        patient_map[pid].append(f)
    print(f"Found {len(patient_map)} T2 patients in raw data")

    # Step 3: Regen VAL
    print(f"\n{'='*60}\nRegenerating T2 VAL ({len(VAL_PIDS)} patients)...\n{'='*60}")
    val_dir = os.path.join(NEW_DATASET, "val")
    if os.path.exists(val_dir): shutil.rmtree(val_dir)
    os.makedirs(val_dir)
    val_total = 0
    for pid in tqdm(VAL_PIDS, desc="VAL"):
        if pid not in patient_map:
            print(f"  WARNING: {pid} not in raw T2 data")
            continue
        val_total += process_patient_synthetic(pid, patient_map[pid], val_dir)
    print(f"  VAL: {val_total} pairs")

    # Step 4: Regen TEST
    print(f"\n{'='*60}\nRegenerating T2 TEST ({len(TEST_PIDS)} patients)...\n{'='*60}")
    test_dir = os.path.join(NEW_DATASET, "test")
    if os.path.exists(test_dir): shutil.rmtree(test_dir)
    os.makedirs(test_dir)
    test_total = 0
    for pid in tqdm(TEST_PIDS, desc="TEST"):
        if pid not in patient_map:
            print(f"  WARNING: {pid} not in raw T2 data")
            continue
        test_total += process_patient_synthetic(pid, patient_map[pid], test_dir)
    print(f"  TEST: {test_total} pairs")

    # Save split info
    with open(os.path.join(NEW_DATASET, "split_info.txt"), "w") as f:
        f.write(f"RANDOM_SEED = {RANDOM_SEED}\nNUM_REALIZATIONS = {NUM_REALIZATIONS}\n")
        f.write("ALL splits use synthetic 1-NSA / 8-NSA pairs (T2)\n\n")
        f.write(f"Val: {val_total} pairs | Test: {test_total} pairs\n\n")
        f.write("VAL patients:\n")
        for pid in sorted(VAL_PIDS): f.write(f"  {pid}\n")
        f.write("\nTEST patients:\n")
        for pid in sorted(TEST_PIDS): f.write(f"  {pid}\n")

    print(f"\n{'='*60}\nSUMMARY\n{'='*60}")
    for split in ["train", "val", "test"]:
        d = os.path.join(NEW_DATASET, split)
        if os.path.exists(d):
            print(f"  {split}: {len(glob.glob(os.path.join(d, '*.npz')))} pairs")
    print(f"\n✅ Done! T2 Dataset at: {NEW_DATASET}")
