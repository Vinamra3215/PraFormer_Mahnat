"""
Shared training setup for every ablation variant in Table 3.

All variants use identical hyperparameters: the Optuna-selected configuration of
the full model (config.py / train.py, paper Section 5.1). Only the component named
by the variant is removed; everything else, including the adaptive band weighting
(Eq. 13), is kept. The one exception is the "Uniform Band Weighting" variant, whose
only change is that the band weights stay fixed at 0.25.
"""
import random

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

# ── Optuna-selected hyperparameters (identical to config.py) ─────────────────
BATCH_SIZE    = 2
GRAD_ACCUM    = 2          # effective batch = 4
NUM_EPOCHS    = 100
LR            = 6.462962873044856e-4
WEIGHT_DECAY  = 2.5673545130057303e-3
WARMUP_EPOCHS = 5          # linear warm-up from 0.01x, then cosine over the remaining 95 epochs
PATIENCE      = 20         # epochs without a new best validation PSNR
MIN_EPOCHS    = 0          # early stopping is monitored from the first epoch
SEED          = 42

# Loss weights (Eq. total loss): lambda_1, lambda_e, lambda_s, lambda_p
IMAGE_L1_WEIGHT    = 1.0
EDGE_LOSS_WEIGHT   = 0.24234413153658713
IMAGE_SSIM_WEIGHT  = 0.6003681017550004
IMAGE_LPIPS_WEIGHT = 0.05763013899139803
INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}


def apply_to_config(cfg):
    """Write the shared loss settings onto a model/loss config object."""
    cfg.IMAGE_L1_WEIGHT = IMAGE_L1_WEIGHT
    cfg.EDGE_LOSS_WEIGHT = EDGE_LOSS_WEIGHT
    cfg.IMAGE_SSIM_WEIGHT = IMAGE_SSIM_WEIGHT
    cfg.IMAGE_LPIPS_WEIGHT = IMAGE_LPIPS_WEIGHT
    cfg.INITIAL_BAND_WEIGHTS = dict(INITIAL_BAND_WEIGHTS)
    cfg.WARMUP_EPOCHS = WARMUP_EPOCHS
    return cfg


def random_flips(inp, tgt):
    """Training augmentation: independent horizontal / vertical flips (p = 0.5)."""
    if random.random() > 0.5:
        inp = np.flip(inp, -1).copy(); tgt = np.flip(tgt, -1).copy()
    if random.random() > 0.5:
        inp = np.flip(inp, -2).copy(); tgt = np.flip(tgt, -2).copy()
    return inp, tgt


def make_optimizer_and_scheduler(model):
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                         total_iters=WARMUP_EPOCHS)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine],
                                                milestones=[WARMUP_EPOCHS])
    return optimizer, scheduler


def train_one_epoch(model, loader, criterion, swt_proc, optimizer, scaler, device,
                    uses_bands=True, adaptive_weights=True, desc=""):
    """One epoch, as in train_final.py: AMP, gradient accumulation, no gradient clipping.

    uses_bands       : the model returns SWT bands and criterion is AdaptiveBandLoss
                       (returns (loss, dict)); otherwise criterion returns a tensor.
    adaptive_weights : update the band weights from this epoch's band losses (Eq. 13).
    """
    model.train()
    total, n = 0.0, 0
    band_sums = {"LL": 0.0, "LH": 0.0, "HL": 0.0, "HH": 0.0}
    optimizer.zero_grad()
    for step, (inputs, targets, _) in enumerate(tqdm(loader, desc=desc, leave=False)):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda"):
            if uses_bands:
                outputs, pred_bands, _ = model(inputs, return_bands=True)
                with torch.no_grad():
                    target_bands, _ = swt_proc.forward_transform(targets)
                loss, parts = criterion(pred_bands, target_bands,
                                        pred_image=outputs, target_image=targets)
            else:
                outputs = model(inputs)
                loss, parts = criterion(outputs, targets), {}
            loss = loss / GRAD_ACCUM
        scaler.scale(loss).backward()
        if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(loader):
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad()
        total += loss.item() * GRAD_ACCUM; n += 1
        for k in band_sums:
            if k in parts:
                band_sums[k] += parts[k].item()
    if uses_bands and adaptive_weights:
        criterion.update_weights({k: v / max(n, 1) for k, v in band_sums.items()})
    return total / max(n, 1)


@torch.no_grad()
def validation_psnr(model, loader, psnr_fn, device):
    """Mean per-slice PSNR on the validation set (same normalisation as the evaluation)."""
    model.eval()
    vals = []
    for vi, vt, vs in loader:
        vi, vt = vi.to(device), vt.to(device)
        sv = vs.view(-1, 1, 1, 1).to(device)
        vo = model(vi)
        op = (vo * sv).clamp(0); tp = (vt * sv).clamp(0)
        mx = tp.flatten(1).max(1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
        on = (op / mx).clamp(0, 1); tn = (tp / mx).clamp(0, 1)
        for b in range(vi.shape[0]):
            vals.append(psnr_fn(on[b:b+1], tn[b:b+1]).item())
    return float(np.mean(vals))


def should_stop(patience_counter, epoch):
    return patience_counter >= PATIENCE and epoch > MIN_EPOCHS
