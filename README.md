# PraFormer: Hierarchical MRI Denoising via Stationary Wavelet Transform and Restormer

A lightweight (0.83M parameters) MRI denoising model that combines **Stationary Wavelet Transform (SWT)** decomposition with a **Restormer**-based hierarchical architecture for effective noise removal in MRI images.

## Architecture

PraFormer decomposes each input slice into four SWT sub-bands (LL, LH, HL, HH) and processes them with specialised sub-networks:

- **Branch 1 – LL Encoder**: LL Feature Encoder + Sobel Edge Extractor, fused into the shared context tensor A
- **Branch 2 – Mid-Frequency Transformer**: 4 Cross-Restormer Blocks for the LH/HL bands, with LL-guided cross-attention to A
- **Branch 3 – Edge-Enhanced HH Gate**: multi-scale dilated convolutions and an LL-guided sigmoid mask from A for the HH band
- **Refinement CNN**: residual refinement in the image domain

The sub-band outputs are de-normalised and recombined via the adjoint SWT synthesis, followed by the lightweight refinement CNN.

## Project Structure

```
PraFormer/
├── model/
│   ├── full_model.py        # HierarchicalRestormer (main model)
│   ├── ll_encoder.py        # Branch 1: LL Encoder
│   ├── mid_transformer.py   # Branch 2: Mid-Frequency Transformer (LH/HL)
│   ├── restormer_block.py   # Cross-Restormer Block (CrossRestormerBlock, CrossMDTA, GatedDconvFFN)
│   └── hh_gate.py           # Branch 3: Edge-Enhanced HH Gate
├── config.py                # Model & training configuration
├── dataset.py               # MRI paired dataset loader
├── dwt_utils.py             # Stationary Wavelet Transform (SWT) processor
├── losses.py                # Adaptive band loss + image-domain losses
├── edge_loss.py             # Sobel edge + FFT high-frequency consistency loss
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
├── requirements.txt         # Dependencies
├── configs/                 # Training settings for every run in the paper
├── experiments/             # Scripts for the paper's experiments (see experiments/README.md)
├── preprocessing/           # Dataset builders (see Dataset.md)
└── README.md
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
| `DROPOUT` | 0.1 | Dropout rate |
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
- Outputs and targets are rescaled by the target maximum and clipped to [0, 1].
- PSNR uses data range 1.
- SSIM uses torchmetrics (11×11 Gaussian window, σ = 1.5).
- LPIPS uses AlexNet on inputs mapped to [−1, 1].
- FID is computed on 8-bit images.

## Reproducing the paper's experiments

The `experiments/` folder holds the scripts that produced every result in the paper:
- main T1 model and its hyperparameter search
- real 1→2 NSA leave-one-out
- T1→T2 transfer
- fastMRI knee transfer
- BraTS T1ce segmentation
- all baselines and ablations

The `configs/` folder holds the training settings for each run. See [`experiments/README.md`](experiments/README.md) for the commands.

