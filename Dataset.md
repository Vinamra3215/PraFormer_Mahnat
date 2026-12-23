# PraFormer 2D — Datasets and Preprocessing

The preprocessing scripts are in [`preprocessing/`](preprocessing/).

## 1. Pipeline from raw data

```mermaid
flowchart TD
    A["M4Raw multicoil_train/*.h5<br/>158 subjects × 3 repetitions<br/>T1 and T2, 4 coils, 18 × 256 × 256"] --> B["reconstruction_rss<br/>(stored RSS magnitude)"]
    B --> C["Clean reference<br/>mean of 3 repetitions"]
    B --> D["σ per slice<br/>mean(bottom-10% pixels) / √(π/2)<br/>on each repetition, then averaged"]
    C --> E["8 Rician realisations<br/>x_k = √((x_clean + n1)² + n2²), n ~ N(0, σ²)"]
    D --> E
    E --> F["Synthetic 1→8 pairs<br/>input = x_k, target = mean of the 8<br/>split 110 / 15 / 33 patients (seed 42)"]
    B --> G["Real 1→2 LOO pairs<br/>input = scan i, target = mean of the other 2 scans<br/>16 slices/patient, split 112 / 15 / 31"]

    K["fastMRI knee train/*.h5<br/>reconstruction_rss 320 × 320"] --> K1["Group volumes by patient_id<br/>(364 patients)"]
    K1 --> K2["Same σ + Rician 1→8 procedure<br/>split 255 / 38 / 71"]

    S["BraTS 2021 T1ce + seg<br/>1,261 patients"] --> S1["Volume p99 → [0,1]<br/>tumour slices only, 240 × 240"]
    S1 --> S2["Rician noise, σ estimated per slice (noisy input)<br/>split 882 / 126 / 253"]

    F --> N["At load time: ÷ p99 of target, clip [0,1]<br/>random h/v flips on training pairs"]
    G --> N
    K2 --> N
```

## 2. Datasets

| Dataset (`Vinamra_Parneeka_root/dataset/`) | Source | Pairs | Patients (train / val / test) | Slices (train / val / test) | Size |
|---|---|---|---|---|---|
| `1-8_pairs_corrected_single` | M4Raw T1 | synthetic 1→8 | 110 / 15 / 33 | 15,840 / 2,160 / 4,752 | 256² |
| `1-8_T2_pairs_corrected_single` | M4Raw T2 | synthetic 1→8 | same patients as T1 | 15,840 / 2,160 / 4,752 | 256² |
| `processed_loo` | M4Raw T1 | real 1→2 leave-one-out | 112 / 15 / 31 | 5,376 / 720 / 1,488 | 256² |
| `1-8_pairs_knee_mri` | fastMRI knee | synthetic 1→8 | 255 / 38 / 71 | 72,776 / 10,712 / 20,256 | 320² |
| built in memory | BraTS 2021 T1ce | clean / noisy (Rician, σ estimated per slice) | 882 / 126 / 253 | test: 15,301 tumour slices | 240² |

- All splits are at patient level, shuffled with seed 42, with no patient overlap within any dataset.
- No LOO test patient appears in the synthetic train or val sets.

## 3. Key preprocessing details

- **Reconstruction.** The stored `reconstruction_rss` (root-sum-of-squares of 4 coils) is used everywhere. All later steps work on these magnitude images.
- **Clean reference (synthetic 1→8).** Pixel-wise mean of all 3 repetitions' magnitudes (a real 3-NSA magnitude average). For the real LOO pairs the target is instead the mean of the 2 repetitions other than the input (a real 2-NSA magnitude average).
- **σ estimate.** The mean of the bottom 10% of pixels divided by √(π/2), computed on each repetition and then averaged. If the background mean is below 1e-6, 0.1 × std(slice) is used instead.
- **Synthetic pairs.** 8 Rician realisations per slice (`np.random.seed(42)`). The 8-NSA target is their mean. Each input is one of the 8 averaged into its target (`<pid>_slice<SSS>_k<k>.npz`).
- **Real LOO pairs.** The first and last slices are dropped (16 per patient). Input = scan i, target = mean of the other two scans. No synthetic noise is added (`<pid>_scan<i>_slice<j>.npz`).
- **Knee.**
  - Volumes are grouped by `patient_id`.
  - Clean reference: the single volume for 213 patients; the mean of the volumes for 140 (in 138 of these the volumes are PD and PD-FS); the first volume for 11 whose volumes have different slice counts.
  - The no-signal threshold is 1e-8.
- **Stored values.** The `.npz` files hold raw float32 magnitudes; nothing is normalised at build time.
- **Load time (all methods).** Input and target are divided by the 99th percentile of the target and clipped to [0,1]. Training pairs get random horizontal/vertical flips (p = 0.5) in every training script (T1, LOO, competitors, ablations, T2 and knee transfer).
- **Metrics (all methods), on the [0,1] images.**
  - PSNR with data range 1.
  - SSIM: torchmetrics, 11×11 Gaussian window, σ = 1.5.
  - LPIPS: AlexNet, inputs mapped to 2x − 1, grey channel copied to 3.
  - FID on 8-bit images.

## 4. Runs and the data they use

| Run | Training data | Checkpoint selection |
|---|---|---|
| **PraFormer T1, Optuna-tuned (paper Table 1)** | 1→8 train | 1→8 val; patience 20 from epoch 1 → **best epoch 65, stopped at 85** |
| Optuna search (24 trials × 4 epochs) | 20% of 1→8 train | full 1→8 val (test never used) |
| Competitors (7 learned; BM3D has no training) | Optuna search on 20% of 1→8 train (24 trials × 4 epochs, as for PraFormer), then 1→8 train | 1→8 val |
| Ablations | 1→8 train | 1→8 val |
| Real 1→2 LOO: zero-shot / few-shot / full-train | few-shot: 10% of LOO train (537), from the Optuna checkpoint, 15 epochs; full-train: all of LOO train, from scratch, ≤ 100 epochs, patience 20 | few-shot: 10% of LOO val (72); full-train: full LOO val |
| T1→T2: zero-shot / few-shot (10%, 15 epochs) / full-train (50 epochs) | T2 train (10% = 1,584 for few-shot) | few-shot: 10% of T2 val (216), best epoch 11; full-train: full T2 val, best epoch 40 |
| T1→knee: zero-shot / few-shot (10%, 15 epochs) | 10% of knee train (7,277) | 10% of knee val (1,071), best epoch 14 |
| Segmentation | 5% of BraTS train patients (44), 15 epochs | — |


## 5. Released scripts (`preprocessing/`)

| File | Produces |
|---|---|
| `m4raw/1-8_buildpairs_corrected_single.py`, `m4raw/build_val_test.py` | T1 1→8 pairs (train, then val/test) |
| `m4raw/1-8_buildpairs_T2_corrected_single.py`, `m4raw/build_T2_val_test.py` | T2 1→8 pairs (train, then val/test) |
| `m4raw/buildpairs.py` → `m4raw/build_loo_dataset.py` | `processed/` → `processed_loo/` (real 1→2 LOO) |
| `m4raw/split_info_T1_T2_1to8.txt`, `knee/split_info_knee.txt` | patient lists for each split |
| `knee/1-8_buildpairs_corrected_single_knee.py` | knee 1→8 pairs |
| `experiments/segmentation/` (repository root) | BraTS slices, noise, segmenter training, denoiser fine-tuning and evaluation (see `experiments/README.md`, section 5) |
| `common/rician_noise.py` | σ estimator and Rician model (reproduces the stored pairs exactly) |
| `common/intensity_normalization.py` | load-time p99 normalisation and flips |

Paths in the scripts are absolute; edit `RAW_DATA_ROOT` / `OUTPUT_ROOT` before running. Dependencies: `numpy`, `h5py`, `tqdm`, plus `nibabel`, `monai` and `torch` for BraTS.
