"""
PraFormer Training Script
Train the HierarchicalRestormer model on paired MRI data.

Usage:
    export SWT_DATA_ROOT=/path/to/data
    export SWT_OUTPUT_ROOT=/path/to/output
    python train.py
"""
import os, sys, glob, random, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchmetrics.image import PeakSignalNoiseRatio

from config import Config
from dataset import MRIDataset
from model.full_model import HierarchicalRestormer
from losses import AdaptiveBandLoss
from dwt_utils import SWTProcessor

# ── Setup ─────────────────────────────────────────────────────────────────────
random.seed(Config.SEED)
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)
device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")

CKPT_DIR = os.path.join(Config.OUTPUT_ROOT, "checkpoints")
VIS_DIR = os.path.join(Config.OUTPUT_ROOT, "visualization")
for d in [CKPT_DIR, VIS_DIR]:
    os.makedirs(d, exist_ok=True)


# ── Validation PSNR (same normalisation as the test evaluation) ──────────────
def normalise_pair(out, tgt, scale):
    """Undo the p99 scaling, divide by the target maximum and clip to [0, 1]."""
    scale_v = scale.view(-1, 1, 1, 1).to(out.device)
    out_phys = (out * scale_v).clamp(0)
    tgt_phys = (tgt * scale_v).clamp(0)
    mx = tgt_phys.flatten(1).max(dim=1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
    return (out_phys / mx).clamp(0, 1), (tgt_phys / mx).clamp(0, 1)


# ── Visualization ─────────────────────────────────────────────────────────────
def save_epoch_vis(model, val_loader, epoch, vis_dir, n=4):
    model.eval()
    os.makedirs(os.path.join(vis_dir, f"epoch_{epoch:03d}"), exist_ok=True)
    with torch.no_grad():
        batch = next(iter(val_loader))
        inp, tgt = batch[0][:n].to(device), batch[1][:n].to(device)
        out = model(inp).clamp(0, 1)
        for i in range(min(n, inp.shape[0])):
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, img, title in zip(axes,
                [inp[i, 0].cpu(), out[i, 0].cpu(), tgt[i, 0].cpu()],
                ['Input (Noisy)', 'Output (Denoised)', 'Target']):
                ax.imshow(img, cmap='gray'); ax.set_title(title); ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f"epoch_{epoch:03d}", f"sample_{i}.png"), dpi=100)
            plt.close()


# ── Training ──────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  PraFormer Training")
    print(f"  Data:   {Config.DATA_ROOT}")
    print(f"  Output: {Config.OUTPUT_ROOT}")
    print("=" * 70, flush=True)

    # Data
    train_ds = MRIDataset('train')
    val_ds = MRIDataset('val')
    train_loader = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=Config.BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Model
    model = HierarchicalRestormer(Config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    # Loss, optimiser, scheduler
    criterion = AdaptiveBandLoss(Config).to(device)
    swt_proc = SWTProcessor(level=Config.SWT_LEVEL).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE,
                            betas=(0.9, 0.999), weight_decay=Config.WEIGHT_DECAY)
    # 5-epoch linear warm-up from 0.01x to 1x the peak rate, then cosine annealing
    # to zero over the remaining epochs; stepped once per epoch.
    warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                               total_iters=Config.WARMUP_EPOCHS)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.NUM_EPOCHS - Config.WARMUP_EPOCHS)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                                                milestones=[Config.WARMUP_EPOCHS])
    # Mixed precision (FP16 autocast with dynamic loss scaling)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)

    # Training state
    best_psnr = -1
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, Config.NUM_EPOCHS + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        band_losses = {'LL': 0.0, 'LH': 0.0, 'HL': 0.0, 'HH': 0.0}
        optimizer.zero_grad()

        for step, (inp, tgt, _) in enumerate(tqdm(train_loader, desc=f"  E{epoch}/{Config.NUM_EPOCHS}", leave=False)):
            inp, tgt = inp.to(device), tgt.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out, pred_bands, _ = model(inp, return_bands=True)
                with torch.no_grad():
                    tgt_bands, _ = swt_proc.forward_transform(tgt)
                loss, loss_dict = criterion(pred_bands, tgt_bands,
                                            pred_image=out, target_image=tgt)
                loss = loss / Config.GRAD_ACCUM
            scaler.scale(loss).backward()

            if (step + 1) % Config.GRAD_ACCUM == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * Config.GRAD_ACCUM
            n_batches += 1
            for k in band_losses:
                if k in loss_dict:
                    band_losses[k] += loss_dict[k].item()

        scheduler.step()

        # Re-balance the band weights from this epoch's average band losses
        criterion.update_weights({k: v / n_batches for k, v in band_losses.items()})

        # Validation PSNR on the full validation set
        model.eval()
        val_psnr = []
        with torch.no_grad():
            for inp, tgt, scale in val_loader:
                inp, tgt = inp.to(device), tgt.to(device)
                o_n, t_n = normalise_pair(model(inp), tgt, scale)
                for b in range(inp.shape[0]):
                    val_psnr.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())
        mean_psnr = float(np.mean(val_psnr))

        lr = optimizer.param_groups[0]['lr']
        print(f"  E {epoch:3d} | Loss={total_loss / n_batches:.4f} | "
              f"Val PSNR={mean_psnr:.2f} | LR={lr:.2e}", flush=True)

        # Keep the checkpoint with the highest validation PSNR
        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "best_psnr": best_psnr,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "band_weights": criterion.weights,
            }, os.path.join(CKPT_DIR, "best_model.pth"))
            print(f"    -> Best (PSNR={mean_psnr:.4f})", flush=True)
        else:
            no_improve += 1

        # Visualization
        if epoch % Config.VISUALIZATION_INTERVAL == 0:
            save_epoch_vis(model, val_loader, epoch, VIS_DIR)

        history.append({"epoch": epoch, "loss": total_loss / n_batches,
                        "val_psnr": mean_psnr, "lr": lr})

        # Early stopping: no new best validation PSNR for PATIENCE epochs
        if no_improve >= Config.PATIENCE and epoch > Config.MIN_EPOCHS:
            print(f"\n  Early stopping at epoch {epoch} (best={best_epoch})", flush=True)
            break

    # Save training history
    with open(os.path.join(Config.OUTPUT_ROOT, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  Training complete. Best epoch: {best_epoch} | PSNR: {best_psnr:.4f}")
    print(f"  Checkpoint: {os.path.join(CKPT_DIR, 'best_model.pth')}")
    print(f"{'=' * 70}", flush=True)


if __name__ == "__main__":
    main()
