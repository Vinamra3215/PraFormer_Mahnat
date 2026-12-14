# PraFormer 2D — Datasets, Preprocessing and Data Use

This document describes every dataset used in the PraFormer 2D experiments. For each one it covers:
- the raw source
- how images are reconstructed
- how the clean references and noisy inputs are built
- how patients are split
- the normalisation applied when data is loaded
- which run uses which data

Every statement here was checked against the code and the files on disk on 2026-12-14. The preprocessing code is collected in [`preprocessing/`](preprocessing/) (see [§10](#10-released-preprocessing-pipeline)).

---

## 1. Overview

| Dataset (folder under `Vinamra_Parneeka_root/dataset/`) | Source | Pair type | Patients train/val/test | Pairs (slices) train/val/test | Image size | Used for |
|---|---|---|---|---|---|---|
| `1-8_pairs_corrected_single` | M4Raw T1 | synthetic 1-NSA → 8-NSA | 110 / 15 / 33 | 15,840 / 2,160 / 4,752 | 256×256 (centre crop) | main T1 results, competitors, ablations, T1 retrain |
| `1-8_T2_pairs_corrected_single` | M4Raw T2 | synthetic 1-NSA → 8-NSA | 110 / 15 / 33 (same patients as T1) | 15,840 / 2,160 / 4,752 | 256×256 (centre crop) | T1→T2 transfer (Table: cross-modality) |
| `processed_loo` (built from `processed`) | M4Raw T1 | **real** 1-NSA → 2-NSA, leave-one-out | 112 / 15 / 31 | 5,376 / 720 / 1,488 | 256×256 (centre crop) | real 1→2 transfer (zero/few/full-train) |
| `1-8_pairs_knee_mri` | fastMRI knee (single-coil) | synthetic 1-NSA → 8-NSA | 255 / 38 / 71 (364 patients) | 72,776 / 10,712 / 20,256 | 320×320 (fastMRI centre crop) | T1→knee transfer (Table: cross-organ) |
| *(built on the fly)* | BraTS 2021 T1ce + tumour masks | clean / synthetic-noisy slices | 882 / 126 / 253 | test: 15,301 tumour slices | 240×240 (centre crop) | downstream segmentation |

Not used in the paper:
- `1-8_pairs_corrected_single_old` and `1-8_T2_pairs_corrected_single_old`: older versions whose val/test splits were real 1→3 pairs (see [§4.6](#46-history-of-the-11-8-folders)).
- `1-8_pairs_BraTs_Seg`: a synthetic T1 BraTS pair set used only by an earlier segmentation script.

---

## 2. Raw data

### 2.1 M4Raw (T1 and T2 brain, 0.3 T)
- Location: `Vinamra_and_Parneeka/raw dataset/multicoil_train/`, files named `<patientID>_<SEQ><rep>.h5`, for example `2022061001_T101.h5`, `..._T102.h5`, `..._T103.h5`.
- T1: **474 files = 158 patients × 3 repetitions**. T2: the same 474/158/3.
- Each file contains:
  - `kspace`: complex64, shape (18 slices, 4 coils, 256, 256)
  - `reconstruction_rss`: float32, shape (18, 256, 256)
  - attributes: `acquisition` (`AXT1` / `AXT2`), `max`, `patient_id`
- All 948 T1/T2 files contain `reconstruction_rss`, and every volume has 18 axial slices of 256×256.
- Folder content: the builders use every T1/T2 subject present in `multicoil_train/` (158 subjects). No other M4Raw subjects or folders (official val/test, motion-corrupted) are on disk, and no script filters subjects. *The paper says the 158 subjects come from "excluding motion-corrupted subjects"; this should be checked against the M4Raw release notes. The code does no exclusion itself.*

### 2.2 fastMRI knee (single-coil)
- Location: `Vinamra_Parneeka_root/raw dataset_knee/train/`. Volumes with a fastMRI reconstruction are used: `reconstruction_rss`, (slices, 320, 320), the fastMRI 320×320 centre crop. Acquisitions are coronal PD (CORPD_FBK) and fat-suppressed PD (CORPDFS_FBK).
- Volumes are grouped by the HDF5 attribute `patient_id`; each patient gets a short ID `knee_NNNN`.
- The dataset contains **364 patients** (255 / 38 / 71 train / val / test).

### 2.3 BraTS 2021
- Location: `Vinamra_Parneeka_root/segmentation_dataset_with_ground_truth_masks/BraTS2021_*` (1,261 patient folders). The pipeline uses `<pid>_t1ce.nii.gz` and `<pid>_seg.nii.gz`.
- Volumes are 240×240×155.

---

## 3. Image reconstruction (RSS)

**M4Raw.** All builders call `load_h5_scan` and **use the stored `reconstruction_rss`**, the root-sum-of-squares coil combination of the 4-coil images provided with M4Raw:

```
RSS(x, y) = sqrt( sum_c |IFFT2(kspace_c)(x, y)|^2 )
```

The builders also contain a k-space fallback (`np.fft.ifft2` over the last two axes, then RSS over the coil axis 1) that runs only if `reconstruction_rss` is missing. Because every M4Raw file has it, **the fallback is never used**. The fallback in the 1→8 builders has no `fftshift`; the one in `buildpairs.py` (`ifftshift → ifft2 → fftshift`) is correct.

**Knee.** The stored fastMRI `reconstruction_rss` is used: the 320×320 centre crop provided by fastMRI.

**Magnitude domain.** Every later step (averaging, noise simulation) works on these magnitude RSS images, not on complex data. Images are centre-cropped: M4Raw to 256×256 (the full M4Raw field of view), knee to 320×320 (fastMRI's centre crop), BraTS to 240×240. No resampling or bias correction is applied.

---

## 4. Synthetic 1-NSA → 8-NSA pairs (M4Raw T1, M4Raw T2)

Scripts:
- [`preprocessing/m4raw/1-8_buildpairs_corrected_single.py`](preprocessing/m4raw/1-8_buildpairs_corrected_single.py) (T1)
- [`…_T2_corrected_single.py`](preprocessing/m4raw/1-8_buildpairs_T2_corrected_single.py) (T2, same code with `*_T2*.h5`)
- val/test regeneration: [`regenerate_val_test.py`](preprocessing/m4raw/regenerate_val_test.py) and [`regenerate_T2_val_test.py`](preprocessing/m4raw/regenerate_T2_val_test.py)

The noise code is also available as a standalone module, [`preprocessing/common/rician_noise.py`](preprocessing/common/rician_noise.py). It is verified to reproduce the stored val pairs **bit-exactly** (max |error| = 0).

### 4.1 Clean reference
For each patient, the three repetitions' RSS volumes are stacked, and the **pixel-wise mean of the magnitudes** is the clean reference:

```
x_clean[s] = (RSS_rep1[s] + RSS_rep2[s] + RSS_rep3[s]) / 3
```

This is a real-data 3-NSA magnitude average. It is not a complex-domain average.

### 4.2 Noise level σ (Gudbjartsson & Patz 1995)
Noise is estimated per slice, on each **single repetition** (not on the averaged reference), and the three estimates are averaged:

```
background = pixels <= 10th percentile of the slice
sigma_rep  = mean(background) / sqrt(pi/2)          # Rayleigh mean in air
             (fallback: 0.1 * std(slice) if mean(background) < 1e-6)
sigma      = mean(sigma_rep1, sigma_rep2, sigma_rep3)
```

Slices with σ < 1e-6 are skipped. None were skipped for M4Raw: 18 slices × 8 pairs for every patient.

### 4.3 Rician forward model and pair construction
For each slice, **N_r = 8** independent synthetic 1-NSA images are drawn:

```
x_k = sqrt( (x_clean + n1_k)^2 + n2_k^2 ),   n1_k, n2_k ~ N(0, sigma^2) i.i.d.,  k = 0..7
target = (1/8) * sum_k x_k                  # 8-NSA target, noise std reduced ~ sqrt(8)
```

Each x_k is saved with the shared target, giving **8 pairs per slice**:

```
<patientID>_slice<SSS>_k<k>.npz   keys: input = x_k (float32, 256×256), target (float32, 256×256)
```

**By design, each input is one of the 8 realisations averaged into its target.** This is how an 8-NSA acquisition containing the same 1-NSA repetition would behave.

### 4.4 Random seeds
- `random.seed(42)` sets the patient shuffle.
- `np.random.seed(42)` is called once at the start, so the noise realisations follow deterministically from the processing order (patients in split order, slices in order, k = 0..7).

### 4.5 Patient-level split
- Patients are shuffled (seed 42) and split **70/10/20 → 110/15/33** using `int(0.7n)` and `int(0.1n)`, with the remainder going to test.
- Disjointness is asserted in the code and was re-checked on disk: 0 overlapping patients between any two splits.
- The full patient lists are in [`preprocessing/m4raw/split_info_T1_T2_1to8.txt`](preprocessing/m4raw/split_info_T1_T2_1to8.txt). They match the files on disk exactly.
- **T2 uses the identical patient split**: the train/val/test patient sets on disk are equal to T1's.
- Size: 158 patients × 18 slices × 8 = 22,752 pairs (15,840 / 2,160 / 4,752).

### 4.6 History of the 1-8 folders
1. The first build of `1-8_pairs_corrected_single` (now `…_old`) made **train** with the synthetic procedure above but used **real 1→3 pairs** for val/test (each real scan vs the mean of 3 scans, input ≈ 30.0 dB).
2. On 2026-05-19, `regenerate_val_test.py` **copied train unchanged** and **regenerated val/test** with the same synthetic procedure, using the same patient lists and `np.random.seed(42)`. T2 was handled the same way by `regenerate_T2_val_test.py`.
3. All three splits are therefore now synthetic 1→8 (test input PSNR 27.28 dB).
4. The training data never changed. Training-set generation runs first, so its noise realisations are identical either way.

---

## 5. Real 1-NSA → 2-NSA leave-one-out (M4Raw T1)

Scripts:
- [`preprocessing/m4raw/buildpairs.py`](preprocessing/m4raw/buildpairs.py) builds `processed/`
- [`build_loo_dataset.py`](preprocessing/m4raw/build_loo_dataset.py) builds `processed_loo/`

1. **`processed/`.** Per patient, the 3 real T1 repetitions are loaded from `reconstruction_rss`.
   - The **first and last slices are dropped**, leaving 16 of 18.
   - Slices with negligible signal (max of the 3-scan mean ≤ 1e-5) are dropped; none in practice.
   - It saves `<pid>_scan<i>_slice<j>.npz` with `low` (scan i) and `high` (3-scan mean).
2. **Split.** Shuffle with seed 42, then val = `int(0.1n)` = 15, test = `int(0.2n)` = 31, train = the remainder, 112. This rounding differs from §4.5, so the split is close to the 1→8 split but not identical.
3. **Leave-one-out pairs.** For each `(patient, slice)` and each scan i:
   - `input` = scan i
   - `target` = **mean of the other two scans**: a real 2-NSA magnitude average that does **not** contain the input's noise.
   - Saved as `<pid>_scan<i>_slice<j>.npz` (keys `input`, `target`).
   - Sizes: 112·16·3 = 5,376 / 720 / 1,488.
4. **No synthetic noise** is added anywhere in this dataset.
5. **Cross-dataset leakage check.**
   - The real-LOO **test** patients share no patients with the synthetic-1→8 train or val sets, so the zero-shot evaluation (synthetic-trained checkpoint on real-LOO test) is leak-free.
   - The only overlaps are 2 patients in (LOO train ∩ synthetic val) and 2 in (LOO val ∩ synthetic test). Neither involves a test set used for reporting.

---

## 6. fastMRI knee synthetic 1-NSA → 8-NSA

Script: [`preprocessing/knee/1-8_buildpairs_corrected_single_knee.py`](preprocessing/knee/1-8_buildpairs_corrected_single_knee.py). The procedure is the same as [§4](#4-synthetic-1-nsa--8-nsa-pairs-m4raw-t1-m4raw-t2), with these differences:
- Volumes are grouped by the HDF5 `patient_id`. Patients are split at patient level (70/10/20 shuffle, seed 42) into **364 patients: 255 / 38 / 71**, with no patient in more than one split. The per-split patient lists, with slice and pair counts, are in [`split_info_knee.txt`](preprocessing/knee/split_info_knee.txt), generated from the files on disk.
- fastMRI has no repeated acquisitions of the same contrast, so a patient's "repetitions" are all of their volumes:

| Case | Patients | Clean reference |
|---|---|---|
| 1 volume | 213 | that single fastMRI image (no averaging) |
| 2–4 volumes, same shape | 140 | mean of the volumes. In **138** of these the volumes are **different contrasts (CORPD + CORPDFS)**, so the "clean" reference averages a proton-density and a fat-suppressed image |
| 2+ volumes, different slice counts | 11 | first volume only |

- About 39,600 of the 103,744 knee pairs (~38%) come from mixed-contrast references.
- The no-signal thresholds are 1e-8 instead of 1e-6.
- Images are the 320×320 fastMRI centre crop. The model is fully convolutional, so it runs at 320×320 directly.
- Pairs: 72,776 / 10,712 / 20,256, named `knee_<NNNN>_slice<SSS>_k<k>.npz`.
- The few-shot run uses a fixed 10% subset: 7,277 train and 1,071 val pairs, chosen with `np.random.RandomState(42).choice` over the sorted file lists.

---

## 7. BraTS 2021 T1ce (downstream segmentation)

Script: [`preprocessing/brats/seg_t1ce_downstream.py`](preprocessing/brats/seg_t1ce_downstream.py). The data is built in memory; nothing is written to disk.

1. **Patients.** The 1,261 folders are sorted, shuffled with seed 42, and split 70/10/20 → **882 / 126 / 253**. Denoiser fine-tuning uses the first **5%** of the training patients (**44 patients**, `--ft_pct 0.05`).
2. **Intensity.** Each T1ce volume is divided by its **volume-level 99th percentile** and clipped to [0,1].
3. **Slice selection.** An axial slice is kept only if its mask is non-empty and covers ≥ 0.1% of the slice. The test set has **15,301 slices**.
4. **Labels.** BraTS labels {0,1,2,4} → {0,1,2,3}: background, NCR/NET, edema, enhancing tumour.
5. **Crop.** Centre crop/pad to 240×240 (a no-op for 240×240 BraTS slices).
6. **Noise.** Rician noise with **σ = 0.08** on the [0,1] slice (≈22 dB PSNR) simulates fast single-acquisition protocols. This is the noise level for the noisy and denoised segmentation evaluation; values are clipped to [0,1] after adding noise.
7. **Denoiser fine-tuning.** Each T1-pretrained denoiser is fine-tuned on the 5% subset (few-shot transfer, ℓ1 loss, AdamW lr 5×10⁻⁵, 15 epochs) on clean/noisy T1ce slice pairs generated with the Rician model of `common/rician_noise.py`.
8. **Segmentation network.** A 2-D SegResNet (MONAI) trained on clean T1ce slices (best val Dice 0.5216) is used **frozen** to score clean, noisy and denoised inputs. Its training used random flips and 90° rotations.

---

## 8. Load-time normalisation and augmentation (all paired datasets)

Code: [`preprocessing/common/intensity_normalization.py`](preprocessing/common/intensity_normalization.py), identical to the dataset classes in the training and evaluation scripts.

- The `.npz` files store **raw scanner-unit RSS magnitudes**. No normalisation happens at build time.
- At load time each pair is divided by the **99th percentile of the target slice** (+1e-8), and both input and target are clipped to **[0,1]**. The same rule is used for training, validation and test, and for all methods (PraFormer, competitors, ablations).
- **Augmentation:**
  - `train_final.py` (T1) and `run_loo_all.py` (real LOO) apply independent random horizontal and vertical flips (p = 0.5) to training pairs.
  - The T2 and knee transfer scripts use **no augmentation**.
- **Metrics** are computed on these [0,1] images:
  - PSNR with data range 1
  - torchmetrics SSIM with an 11×11 Gaussian window, σ = 1.5, data range 1
  - AlexNet-LPIPS on images mapped to [−1,1], single channel replicated to 3
  - FID (torchmetrics, Inception) on 8-bit images

---

## 9. Which run uses which data

| Run / result | Script | Train data | Model-selection data | Reported on |
|---|---|---|---|---|
| PraFormer T1 1→8 (paper checkpoint, epoch 67) | `DC/Restormer_SWT/train_final.py` | `1-8_pairs_corrected_single/train` | val of the dataset at training time (2026-04, i.e. the *old* real-1→3 val) | `…/test` (synthetic 1→8) via `Re-evaluation/re_evaluate_all.py` |
| PraFormer T1 1→8 retrain (running, 150 ep, patience 20) | `train_final.py` with `SWT_PATIENCE=20 SWT_MIN_EPOCHS=0` | `1-8_pairs_corrected_single/train` | `…/val` (synthetic 1→8) | `…/test` → `New_Results/T1_1-8_retrain_e150_p20/` |
| Competitors (NAFNet, Restormer, Pureformer, FSQ-VQVAE, DMID, DnCNN, MWCNN, BM3D) | `competing_methods/*`, `train_dncnn.py`, `train_mwcnn.py`, `eval_bm3d.py` | same train | own val | same test, same normalisation and metrics |
| Ablations | `New_Results/Ablation_Study_Final/`, `Generalizations/Ablation_Study/{no_refinement,uniform_weights}` | same train | val | same test |
| Real 1→2 LOO: zero-shot / few-shot (10%, 15 ep) / full-train (scratch, 50 ep) | `DC/Restormer_SWT/run_loo_all.py` | `processed_loo/train` (few/full) | `processed_loo/val` | `processed_loo/test` |
| T1→T2: zero-shot / few-shot (10% = 1,584 slices, 15 ep) / full-train (all T2 train, 50 ep, initialised from T1) | `T2-Results/updated/run_t2_zs_fs.py`, `T2-Results/run_t2_fulltrain_only.py` (re-running on server-85 in `~/new_work_2D`) | `1-8_T2_pairs_corrected_single/train` | few-shot: 10% of T2 val (216 slices, seed 42); full-train: full T2 val | T2 test |
| T1→knee: zero-shot / few-shot (10%, 15 ep, lr 2e-5) | `Knee-Results/run_knee_cross_organ.py` (re-running on server-85) | 10% of `1-8_pairs_knee_mri/train` | 10% of knee val | all 20,256 knee test pairs |
| Downstream segmentation | `Downstream-finally/seg_t1ce_downstream.py` | BraTS T1ce, 5% of train patients (ℓ1, 15 ep) | — | 253 test patients, 15,301 slices, σ = 0.08 |

---

## 10. Released preprocessing pipeline

Folder [`preprocessing/`](preprocessing/) contains the scripts exactly as used. Paths inside them are absolute paths on the original machines; edit `RAW_DATA_ROOT` / `OUTPUT_ROOT` before running.

| File | Produces |
|---|---|
| `m4raw/1-8_buildpairs_corrected_single.py` | T1 synthetic 1→8 pairs + split file (step 1) |
| `m4raw/regenerate_val_test.py` | T1 val/test as synthetic 1→8 with the same patient lists (step 2; train copied) |
| `m4raw/1-8_buildpairs_T2_corrected_single.py`, `m4raw/regenerate_T2_val_test.py` | same for T2 |
| `m4raw/split_info_T1_T2_1to8.txt` | patient IDs of the 110/15/33 split (T1 and T2) |
| `m4raw/buildpairs.py` | `processed/`: real per-repetition slices + 3-scan mean |
| `m4raw/build_loo_dataset.py` | `processed_loo/`: real 1→2 leave-one-out pairs |
| `knee/1-8_buildpairs_corrected_single_knee.py`, `knee/split_info_knee.txt` | knee synthetic 1→8 pairs and split |
| `brats/seg_t1ce_downstream.py` | BraTS T1ce slice extraction, normalisation, noise, fine-tuning and segmentation evaluation |
| `common/rician_noise.py` | standalone σ estimator, Rician forward model and 8-NSA pair construction (bit-exact with the builders) |
| `common/intensity_normalization.py` | load-time 99th-percentile normalisation and flip augmentation |

Reproduction order for M4Raw:

```bash
python m4raw/1-8_buildpairs_corrected_single.py   # T1 1->8 (train; original val/test)
python m4raw/regenerate_val_test.py               # T1 val/test -> synthetic 1->8
python m4raw/1-8_buildpairs_T2_corrected_single.py
python m4raw/regenerate_T2_val_test.py
python m4raw/buildpairs.py                        # real repetitions -> processed/
python m4raw/build_loo_dataset.py                 # processed/ -> processed_loo/
python knee/1-8_buildpairs_corrected_single_knee.py
```

Dependencies: `numpy`, `h5py`, `tqdm` (builders); `nibabel`, `monai`, `torch` (BraTS script).

---

## 11. Known caveats (for the paper text)

1. **Clean reference.** The clean reference averages 3 **magnitude** RSS images. The introduction describes complex-domain NSA averaging; the reference is a magnitude average.
2. **Noise model.** The Rician model is applied to the 4-coil RSS magnitude image with a single σ. Strictly, multi-coil RSS noise is non-central-χ, so this is an approximation.
3. **Input inside target.** In the synthetic 1→8 sets each input is one of the 8 averaged realisations (§4.3). This is intended and should be stated explicitly in the paper.
4. **Knee references.** See [§6](#6-fastmri-knee-synthetic-1-nsa--8-nsa). Of the 364 knee patients, 213 use a single image as "clean", and 138 average a PD with a PD-FS volume.
5. **T2 few-shot validation.** It uses a 10% subset of T2 val (216 slices); the paper now states this.
6. **Model-selection set (to be updated when the retrain finishes).** The paper's T1 checkpoint (2026-04) was selected on the old real-1→3 validation set; the val set was regenerated as synthetic on 2026-05-19. The T1 retrain started 2026-12-14 (`New_Results/T1_1-8_retrain_e150_p20/`) was verified to use only the synthetic 1→8 `train` (15,840), `val` (2,160, model selection) and `test` (4,752, final evaluation only) splits of `1-8_pairs_corrected_single`. *Result: pending.*
