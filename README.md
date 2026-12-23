# PraFormer: A Lightweight Subband-Specialized Wavelet-Domain Transformer for High-Fidelity MRI Restoration from a Single Acquisition

PraFormer (0.83M parameters) restores a high-NSA-equivalent MRI slice from a single 1-NSA acquisition. It decomposes the input with a **Stationary Wavelet Transform (SWT)** and processes each frequency subband with a specialised branch.

## Architecture

1. **Stage 1 – SWT decomposition:** single-level Haar SWT (stride 1) into four full-resolution subbands (LL, LH, HL, HH), each normalised by its standard deviation.
2. **Stage 2 – three branches:**
   - **Branch 1 – LL Encoder:** LL Feature Encoder + Sobel Edge Extractor, fused into the shared anatomical context tensor A
   - **Branch 2 – Mid-Frequency Transformer:** 4 Cross-Restormer Blocks for the LH/HL bands (self-attention, cross-attention to A, gated FFN)
   - **Branch 3 – Edge-Enhanced HH Gate:** multi-scale dilated convolutions and an LL-guided sigmoid mask from A for the HH band
3. **Stage 3 – adjoint SWT synthesis:** the subbands are de-normalised with the input statistics and recombined into x̂.
4. **Stage 4 – residual refinement:** y = x̂ + f_θ([x̂; x]), a three-layer CNN on x̂ concatenated with the input.

## Project Structure

```
PraFormer/
├── model/
│   ├── full_model.py          # HierarchicalRestormer (PraFormer, Stages 1-4)
│   ├── ll_encoder.py          # Branch 1: LL Encoder
│   ├── mid_transformer.py     # Branch 2: Mid-Frequency Transformer (LH/HL)
│   ├── restormer_block.py     # Cross-Restormer Block (CrossRestormerBlock, CrossMDTA, GatedDconvFFN)
│   └── hh_gate.py             # Branch 3: Edge-Enhanced HH Gate
├── config.py                  # Model and training configuration (paper values)
├── dataset.py                 # Paired .npz dataset loader (p99 scaling, flips)
├── dwt_utils.py               # SWT analysis and adjoint synthesis
├── losses.py                  # Adaptive band loss + image-domain losses
├── edge_loss.py               # Sobel edge + FFT high-frequency loss
├── train.py                   # Train PraFormer (synthetic T1 1-NSA -> 8-NSA)
├── evaluate.py                # Test-set PSNR / SSIM / LPIPS / FID
├── requirements.txt
├── Dataset.md                 # Datasets, splits and how they are built
├── configs/
│   ├── praformer_t1_optuna.json     # main model (Table 1)
│   ├── optuna_search_praformer.json # hyperparameter search
│   ├── praformer_t1_presearch.json  # T1 checkpoint used for the transfer runs
│   ├── transfer.json                # LOO, T2, knee and segmentation settings
│   ├── baselines/                   # one file per competing method
│   └── ablations/                   # one file per ablation variant
├── preprocessing/
│   ├── m4raw/                 # M4Raw T1/T2 synthetic 1->8 pairs and real 1->2 LOO pairs
│   ├── knee/                  # fastMRI knee synthetic 1->8 pairs
│   └── common/                # Rician noise model, load-time normalisation
└── experiments/               # Scripts for every experiment (see experiments/README.md)
    ├── t1_synthetic/          # Optuna search + main T1 training           (Table 1)
    ├── real_loo_1to2/         # real 1->2 NSA leave-one-out                (Table 1)
    ├── baselines/             # BM3D, DnCNN, MWCNN, FSQ-VQVAE, DMID, NAFNet, Restormer, Pureformer (Table 1)
    ├── ablations/             # factorial ablation                          (Table 3)
    ├── segmentation/          # BraTS T1ce downstream segmentation         (Table 4)
    ├── knee/                  # T1 brain -> knee transfer                  (Table 5)
    └── t1_to_t2/              # T1 -> T2 transfer                          (Table 6)
```

## Installation

```bash
git clone https://github.com/Vinamra3215/PraFormer.git
cd PraFormer
pip install -r requirements.txt
```

## Configuration

All hyperparameters are defined in `config.py`. They are the values used in the paper. The training hyperparameters and loss weights were selected with Optuna on the synthetic 1-NSA → 8-NSA data (see `configs/optuna_search_praformer.json`).

| Parameter | Value | Description |
|---|---|---|
| `LEARNING_RATE` | 6.46e-4 | Peak AdamW learning rate (β = 0.9, 0.999) |
| `WEIGHT_DECAY` | 2.57e-3 | AdamW weight decay |
| `BATCH_SIZE` | 2 | Mini-batch size |
| `GRAD_ACCUM` | 2 | Gradient accumulation steps (effective batch = 4) |
| `NUM_EPOCHS` | 100 | Maximum epochs: 5-epoch linear warm-up, then cosine annealing over 95 |
| `WARMUP_EPOCHS` | 5 | Linear warm-up from 0.01× to 1× the peak rate |
| `PATIENCE` | 20 | Early-stopping patience on validation PSNR, monitored from epoch 1 |
| `MID_DIM` | 96 | Transformer hidden dimension |
| `NUM_TRANSFORMER_BLOCKS` | 4 | Number of Cross-Restormer Blocks |
| `SWT_LEVEL` | 1 | SWT decomposition level |

### Loss Weights

| Loss Component | Weight |
|---|---|
| Image L1 (Charbonnier) | 1.0 |
| Image SSIM (λs) | 0.600 |
| Image LPIPS (λp) | 0.058 |
| Edge Loss (λe) | 0.242 |
| Band Weights (LL/LH/HL/HH) | Adaptive (init 0.25 each) |

## Dataset

The model expects paired `.npz` files with keys `input` (noisy) and `target` (clean/averaged), organised as:

```
data_root/
├── train/
│   ├── 0001.npz
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

Each `.npz` file should contain 2D MRI slices (H×W). The dataset loader divides input and target by the 99th percentile of the target, clips both to [0, 1], and applies random horizontal and vertical flips to training pairs.

## Training

```bash
# Set data and output paths
export SWT_DATA_ROOT=/path/to/your/data
export SWT_OUTPUT_ROOT=/path/to/output

# Train
python train.py
```

Training features:
- AdamW, peak learning rate 6.46e-4, weight decay 2.57e-3
- 5-epoch linear warm-up, then cosine annealing to zero (stepped once per epoch)
- Mixed precision (FP16 autocast with dynamic loss scaling)
- Gradient accumulation over 2 mini-batches of 2 (effective batch size 4)
- Adaptive band-weight rebalancing after every epoch
- Validation PSNR after every epoch; the best checkpoint is kept
- Early stopping after 20 epochs without improvement (patience 20, from epoch 1)
- Periodic visualisation every 5 epochs

## Evaluation

```bash
python evaluate.py
```

Computes PSNR, SSIM, LPIPS and FID on the test set using the best checkpoint, with the paper's protocol:
- Outputs and targets are compared on the [0, 1] scale of the dataset loader (99th percentile of the target, clipped).
- PSNR uses data range 1.
- SSIM uses torchmetrics (11×11 Gaussian window, σ = 1.5).
- LPIPS uses AlexNet on inputs mapped to [−1, 1].
- FID is computed on 8-bit images.

## Reproducing the paper's experiments

| Paper | Experiment | Scripts |
|---|---|---|
| Table 1 (upper) | synthetic T1 1-NSA → 8-NSA, PraFormer and 8 competing methods | `train.py`, `experiments/t1_synthetic/`, `experiments/baselines/` |
| Table 1 (lower) | real 1-NSA → 2-NSA leave-one-out | `experiments/real_loo_1to2/` |
| Table 3 | factorial ablation | `experiments/ablations/` |
| Table 4 | BraTS T1ce downstream segmentation | `experiments/segmentation/` |
| Table 5 | T1 brain → knee transfer | `experiments/knee/` |
| Table 6 | T1 → T2 transfer | `experiments/t1_to_t2/` |

Data preparation is described in [`Dataset.md`](Dataset.md). The `configs/` folder holds the settings of each run. See [`experiments/README.md`](experiments/README.md) for the commands.
