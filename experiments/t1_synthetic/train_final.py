"""
Restormer_SWT — Full Retrain + Evaluation Pipeline
150 epochs, early stopping on val PSNR, epoch-5 visualizations,
full val+test evaluation with PSNR/SSIM/LPIPS/FID.

Output:
  .../Restormer_SWT_T1_1-8_final/
    ├── checkpoints/best_model.pth
    ├── visualization/   (every 5th epoch)
    ├── summary.txt      (training PSNR/SSIM/LPIPS)
    └── evaluation/
        ├── val/   visualization/ + summary.txt (PSNR/SSIM/LPIPS/FID)
        └── test/  visualization/ + summary.txt (PSNR/SSIM/LPIPS/FID)
"""
import os, sys, glob, random, time, json, datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchmetrics.image import (PeakSignalNoiseRatio,
                                 StructuralSimilarityIndexMeasure,
                                 FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_ROOT   = os.environ.get("SWT_DATA_ROOT",
    "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single")
OUTPUT_ROOT = os.environ.get("SWT_OUTPUT_ROOT",
    "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Our_Model_final")

CKPT_DIR     = os.path.join(OUTPUT_ROOT, "checkpoints")
VIS_EPOCH    = os.path.join(OUTPUT_ROOT, "visualization")
EVAL_VAL_DIR = os.path.join(OUTPUT_ROOT, "evaluation", "val")
EVAL_TST_DIR = os.path.join(OUTPUT_ROOT, "evaluation", "test")
VIS_VAL      = os.path.join(EVAL_VAL_DIR, "visualization")
VIS_TST      = os.path.join(EVAL_TST_DIR, "visualization")

for d in [CKPT_DIR, VIS_EPOCH, EVAL_VAL_DIR, EVAL_TST_DIR, VIS_VAL, VIS_TST]:
    os.makedirs(d, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
BATCH_SIZE    = 2
GRAD_ACCUM    = int(os.environ.get("SWT_GRAD_ACCUM", 4))     # effective batch = 2 * GRAD_ACCUM
NUM_EPOCHS    = int(os.environ.get("SWT_NUM_EPOCHS", 150))
LR            = float(os.environ.get("SWT_LR", 2e-4))
WEIGHT_DECAY  = float(os.environ.get("SWT_WD", 1e-4))
SEED          = 42
PATIENCE      = int(os.environ.get("SWT_PATIENCE", 30))     # early-stopping patience (epochs without val-PSNR improvement)
MIN_EPOCHS    = int(os.environ.get("SWT_MIN_EPOCHS", 30))   # early stopping only allowed after this epoch (paper run: 30)
VIS_EVERY     = 5    # save vis every N epochs
NUM_VIS       = 10   # random images in eval visualization
WARMUP_EPOCHS = 5
NUM_VIS_EPOCH = 4    # images per epoch visualization

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Import model components (add to sys.path) ────────────────────────────────
MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

from model.full_model import HierarchicalRestormer
from dwt_utils import SWTProcessor
from losses import AdaptiveBandLoss

# Create a config object matching the original Config class
class Config:
    BASE_DIR = MODEL_SRC
    DATA_ROOT = DATA_ROOT
    OUTPUT_ROOT = OUTPUT_ROOT
    CHECKPOINT_DIR = CKPT_DIR
    VISUALIZATION_DIR = VIS_EPOCH
    DEVICE = str(device)
    BATCH_SIZE = BATCH_SIZE
    LEARNING_RATE = LR
    NUM_EPOCHS = NUM_EPOCHS
    IN_CHANNELS = 1
    NUM_GPUS = 1
    SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4
    MID_DIM = 96
    DROPOUT = 0.1
    VISUALIZATION_INTERVAL = VIS_EVERY
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6
    EDGE_LOSS_WEIGHT = float(os.environ.get("SWT_EDGE_W", 0.15))
    IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = float(os.environ.get("SWT_SSIM_W", 0.4))
    IMAGE_LPIPS_WEIGHT = float(os.environ.get("SWT_LPIPS_W", 0.05))
    WARMUP_EPOCHS = WARMUP_EPOCHS


# ── Dataset ───────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, split='train'):
        self.data_dir = os.path.join(DATA_ROOT, split)
        self.files = sorted(glob.glob(os.path.join(self.data_dir, "*.npz")))
        self.augment = (split == 'train')
        print(f"  {split}: {len(self.files)} files  [{self.data_dir}]")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data.get('input',  data.get('low_nsa')).astype(np.float32)
        tgt = data.get('target', data.get('high_nsa')).astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = (inp / scale).clip(0, 1)
        tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            if random.random() > 0.5:
                inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5:
                inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
        if inp_n.ndim == 2:
            inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return torch.from_numpy(inp_n), torch.from_numpy(tgt_n), torch.tensor(scale, dtype=torch.float32)


# ── Visualization helper ─────────────────────────────────────────────────────
def make_comparison_fig(inp_np, tgt_np, out_np, psnr_v, ssim_v, lpips_v, title=""):
    """Create a 3-panel figure with Input | Target | Generated + metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
    for ax in axes:
        ax.set_facecolor('#1a1a2e')

    def norm(arr):
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo + 1e-8)

    inp_d, tgt_d, out_d = norm(inp_np), norm(tgt_np), norm(out_np)

    panels = [
        (inp_d,  "Input (1-NSA)"),
        (tgt_d,  "Target (8-NSA)"),
        (out_d,  f"Generated\nPSNR={psnr_v:.2f} | SSIM={ssim_v:.4f} | LPIPS={lpips_v:.4f}"),
    ]
    for ax, (img, lbl) in zip(axes, panels):
        ax.imshow(img, cmap='gray')
        ax.set_title(lbl, color='white', fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')

    if title:
        fig.suptitle(title, color='#e0e0ff', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


@torch.no_grad()
def save_epoch_vis(model, val_loader, psnr_fn, ssim_fn, lpips_fn, epoch, vis_dir, n=4):
    """Save n comparison images from val set for this epoch."""
    model.eval()
    done = 0
    for inp, tgt, scale in val_loader:
        inp, tgt = inp.to(device), tgt.to(device)
        scale_v = scale.view(-1,1,1,1).to(device)
        out = model(inp)
        # Normalize to [0,1]
        out_phys = (out * scale_v).clamp(0)
        tgt_phys = (tgt * scale_v).clamp(0)
        inp_phys = (inp * scale_v).clamp(0)
        mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n = (out_phys/mx).clamp(0,1)
        i_n = (inp_phys/mx).clamp(0,1)
        t_n = (tgt_phys/mx).clamp(0,1)

        for b in range(inp.shape[0]):
            if done >= n: return
            done += 1
            p = psnr_fn(o_n[b:b+1], t_n[b:b+1]).item()
            s = ssim_fn(o_n[b:b+1], t_n[b:b+1]).item()
            o3 = o_n[b:b+1].repeat(1,3,1,1)*2-1
            t3 = t_n[b:b+1].repeat(1,3,1,1)*2-1
            lp = lpips_fn(o3, t3).mean().item()
            fig = make_comparison_fig(
                i_n[b,0].cpu().numpy(), t_n[b,0].cpu().numpy(), o_n[b,0].cpu().numpy(),
                p, s, lp, title=f"Restormer_SWT — Epoch {epoch}")
            fig.savefig(os.path.join(vis_dir, f"epoch{epoch:03d}_sample{done}.png"),
                        dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)


# ── Val/Test evaluation with all metrics ──────────────────────────────────────
@torch.no_grad()
def evaluate_full(model, loader, psnr_fn, ssim_fn, lpips_fn, fid_fn,
                  vis_dir="", split_name=""):
    model.eval()
    fid_fn.reset()
    psnr_in, psnr_out, ssim_in, ssim_out, lpips_in, lpips_out = [],[],[],[],[],[]
    vis = 0
    vis_indices = set(random.sample(range(min(len(loader.dataset), 500)), min(NUM_VIS, len(loader.dataset))))
    sample_idx = 0

    for inp, tgt, scale in tqdm(loader, desc=f"  Eval [{split_name}]"):
        inp, tgt = inp.to(device), tgt.to(device)
        scale_v = scale.view(-1,1,1,1).to(device)
        out = model(inp)

        out_phys = (out * scale_v).clamp(0)
        tgt_phys = (tgt * scale_v).clamp(0)
        inp_phys = (inp * scale_v).clamp(0)
        mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n = (out_phys/mx).clamp(0,1)
        i_n = (inp_phys/mx).clamp(0,1)
        t_n = (tgt_phys/mx).clamp(0,1)

        # FID
        o_uint8 = (o_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8)
        t_uint8 = (t_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8)
        fid_fn.update(t_uint8, real=True)
        fid_fn.update(o_uint8, real=False)

        for b in range(inp.shape[0]):
            p_in  = psnr_fn(i_n[b:b+1], t_n[b:b+1]).item()
            p_out = psnr_fn(o_n[b:b+1], t_n[b:b+1]).item()
            s_in  = ssim_fn(i_n[b:b+1], t_n[b:b+1]).item()
            s_out = ssim_fn(o_n[b:b+1], t_n[b:b+1]).item()
            i3 = i_n[b:b+1].float().repeat(1,3,1,1)*2-1
            o3 = o_n[b:b+1].float().repeat(1,3,1,1)*2-1
            t3 = t_n[b:b+1].float().repeat(1,3,1,1)*2-1
            lp_in  = lpips_fn(i3, t3).mean().item()
            lp_out = lpips_fn(o3, t3).mean().item()

            psnr_in.append(p_in); psnr_out.append(p_out)
            ssim_in.append(s_in); ssim_out.append(s_out)
            lpips_in.append(lp_in); lpips_out.append(lp_out)

            if sample_idx in vis_indices and vis_dir:
                vis += 1
                fig = make_comparison_fig(
                    i_n[b,0].cpu().numpy(), t_n[b,0].cpu().numpy(), o_n[b,0].cpu().numpy(),
                    p_out, s_out, lp_out,
                    title=f"Restormer_SWT — {split_name.capitalize()} Sample {vis}")
                fig.savefig(os.path.join(vis_dir, f"vis_{vis:02d}.png"),
                            dpi=150, facecolor=fig.get_facecolor())
                plt.close(fig)
            sample_idx += 1

    fid_score = fid_fn.compute().item()
    return {
        "psnr_in":  np.mean(psnr_in),  "psnr_out":  np.mean(psnr_out),
        "ssim_in":  np.mean(ssim_in),  "ssim_out":  np.mean(ssim_out),
        "lpips_in": np.mean(lpips_in), "lpips_out": np.mean(lpips_out),
        "fid": fid_score,
        "psnr_in_std":  np.std(psnr_in),  "psnr_out_std":  np.std(psnr_out),
        "ssim_in_std":  np.std(ssim_in),  "ssim_out_std":  np.std(ssim_out),
        "lpips_in_std": np.std(lpips_in), "lpips_out_std": np.std(lpips_out),
    }


def write_eval_summary(path, model_name, split, results, extra=""):
    with open(path, "w") as f:
        f.write(f"{model_name} — {split} Evaluation\n{'='*60}\n")
        if extra:
            f.write(extra + "\n")
        f.write(f"\nMetric          Input               Output\n")
        f.write(f"{'-'*60}\n")
        for m, label in [("psnr","PSNR (dB)"), ("ssim","SSIM"), ("lpips","LPIPS")]:
            f.write(f"{label:<16} {results[f'{m}_in']:.4f} ± {results[f'{m}_in_std']:.4f}   "
                    f"{results[f'{m}_out']:.4f} ± {results[f'{m}_out_std']:.4f}\n")
        f.write(f"\nFID:            {results['fid']:.4f}\n")
    print(f"  -> {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("="*65)
    print("Restormer_SWT — Full Retrain + Evaluation")
    print(f"Training on T1 brain MRI — up to {NUM_EPOCHS} epochs")
    print(f"Early stopping: patience={PATIENCE} on val PSNR (after epoch {MIN_EPOCHS})")
    print(f"HP: lr={LR} wd={WEIGHT_DECAY} grad_accum={GRAD_ACCUM} edge={Config.EDGE_LOSS_WEIGHT} ssim={Config.IMAGE_SSIM_WEIGHT} lpips={Config.IMAGE_LPIPS_WEIGHT}")
    print("="*65)

    # Model
    cfg = Config()
    model = HierarchicalRestormer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    # Loss + SWT processor
    criterion  = AdaptiveBandLoss(cfg).to(device)
    swt_target = SWTProcessor(level=cfg.SWT_LEVEL).to(device)

    # Datasets
    train_ds = MRIDataset('train')
    val_ds   = MRIDataset('val')
    test_ds  = MRIDataset('test')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # Metrics
    psnr_fn  = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn  = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    fid_fn   = FrechetInceptionDistance(normalize=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                               total_iters=WARMUP_EPOCHS)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                                                milestones=[WARMUP_EPOCHS])
    scaler = torch.amp.GradScaler()

    best_psnr = 0
    best_epoch = 0
    patience_counter = 0
    history = []
    epoch_psnr_list, epoch_ssim_list, epoch_lpips_list = [], [], []

    # ── Training Loop ─────────────────────────────────────────────────────────
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        eloss = 0; n = 0
        epoch_band_losses = {'LL': 0, 'LH': 0, 'HL': 0, 'HH': 0}
        t0 = time.time()

        for batch_idx, (inputs, targets, scale) in enumerate(tqdm(train_loader, desc=f"E{epoch}/{NUM_EPOCHS}", leave=False)):
            inputs  = inputs.to(device)
            targets = targets.to(device)

            with torch.amp.autocast(device_type='cuda'):
                outputs, pred_bands, _ = model(inputs, return_bands=True)
                with torch.no_grad():
                    target_bands, _ = swt_target.forward_transform(targets)
                loss, b_losses = criterion(pred_bands, target_bands,
                                           pred_image=outputs, target_image=targets)
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (batch_idx + 1) % GRAD_ACCUM == 0 or (batch_idx + 1) == len(train_loader):
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad()

            eloss += loss.item() * GRAD_ACCUM; n += 1
            for k in epoch_band_losses:
                if k in b_losses:
                    epoch_band_losses[k] += b_losses[k].item()

        scheduler.step()

        # Update adaptive band weights
        avg_band = {k: v/n for k,v in epoch_band_losses.items()}
        criterion.update_weights(avg_band)

        torch.cuda.empty_cache()

        # ── Epoch val metrics ─────────────────────────────────────────────
        model.eval()
        ep_psnr, ep_ssim, ep_lpips = [], [], []
        with torch.no_grad():
            for inp_b, tgt_b, sc_b in val_loader:
                inp_b, tgt_b = inp_b.to(device), tgt_b.to(device)
                sc_v = sc_b.view(-1,1,1,1).to(device)
                out_b = model(inp_b)
                out_phys = (out_b * sc_v).clamp(0)
                tgt_phys = (tgt_b * sc_v).clamp(0)
                mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
                o_n = (out_phys/mx).clamp(0,1)
                t_n = (tgt_phys/mx).clamp(0,1)
                for b in range(inp_b.shape[0]):
                    ep_psnr.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())
                    ep_ssim.append(ssim_fn(o_n[b:b+1], t_n[b:b+1]).item())
                    o3 = o_n[b:b+1].float().repeat(1,3,1,1)*2-1
                    t3 = t_n[b:b+1].float().repeat(1,3,1,1)*2-1
                    ep_lpips.append(lpips_fn(o3, t3).mean().item())

        # ── Also compute train metrics on a subset ────────────────────────
        train_psnr_list = []
        with torch.no_grad():
            for i, (inp_b, tgt_b, sc_b) in enumerate(train_loader):
                if i >= 20: break  # ~160 samples
                inp_b, tgt_b = inp_b.to(device), tgt_b.to(device)
                sc_v = sc_b.view(-1,1,1,1).to(device)
                out_b = model(inp_b)
                out_phys = (out_b * sc_v).clamp(0)
                tgt_phys = (tgt_b * sc_v).clamp(0)
                mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
                o_n = (out_phys/mx).clamp(0,1)
                t_n = (tgt_phys/mx).clamp(0,1)
                for b in range(inp_b.shape[0]):
                    train_psnr_list.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())

        ep_psnr_m  = np.mean(ep_psnr)
        ep_ssim_m  = np.mean(ep_ssim)
        ep_lpips_m = np.mean(ep_lpips)
        train_psnr_m = np.mean(train_psnr_list)
        epoch_psnr_list.append(ep_psnr_m)
        epoch_ssim_list.append(ep_ssim_m)
        epoch_lpips_list.append(ep_lpips_m)

        elapsed = time.time() - t0
        print(f"  E{epoch}: loss={eloss/n:.5f}  "
              f"train_PSNR={train_psnr_m:.2f}  val_PSNR={ep_psnr_m:.2f}  "
              f"val_SSIM={ep_ssim_m:.4f}  val_LPIPS={ep_lpips_m:.4f}  ({elapsed:.0f}s)")

        history.append({
            "epoch": epoch, "loss": eloss/n,
            "train_psnr": round(train_psnr_m, 4),
            "val_psnr": round(ep_psnr_m, 4),
            "val_ssim": round(ep_ssim_m, 6),
            "val_lpips": round(ep_lpips_m, 6),
        })

        # ── Best model + early stopping ───────────────────────────────────
        if ep_psnr_m > best_psnr:
            best_psnr = ep_psnr_m
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_psnr": best_psnr,
                "best_ssim": ep_ssim_m, "best_lpips": ep_lpips_m,
                "band_weights": criterion.weights,
            }, os.path.join(CKPT_DIR, "best_model.pth"))
            print(f"  -> Best model saved (val PSNR={best_psnr:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE and epoch > MIN_EPOCHS:
                print(f"\n  ⚠️ Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                print(f"     Best val PSNR={best_psnr:.2f} at epoch {best_epoch}")
                break

        # ── Epoch visualizations ──────────────────────────────────────────
        if epoch % VIS_EVERY == 0:
            print(f"  Saving epoch {epoch} visualizations...")
            save_epoch_vis(model, val_loader, psnr_fn, ssim_fn, lpips_fn,
                           epoch, VIS_EPOCH, n=NUM_VIS_EPOCH)

        torch.cuda.empty_cache()

    # ── Training Summary ──────────────────────────────────────────────────────
    actual_epochs = len(history)
    best_idx = int(np.argmax(epoch_psnr_list))
    summary_path = os.path.join(OUTPUT_ROOT, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Restormer_SWT — Training Summary\n{'='*60}\n")
        f.write(f"Parameters:      {n_params:,} ({n_params/1e6:.2f}M)\n")
        f.write(f"Total epochs:    {actual_epochs}/{NUM_EPOCHS}\n")
        f.write(f"Best epoch:      {history[best_idx]['epoch']}\n")
        if actual_epochs < NUM_EPOCHS:
            f.write(f"Early stopped:   Yes (patience={PATIENCE})\n")
        f.write(f"\nBest Val PSNR  (dB): {max(epoch_psnr_list):.4f}\n")
        f.write(f"Best Val SSIM:       {epoch_ssim_list[best_idx]:.6f}\n")
        f.write(f"Best Val LPIPS:      {epoch_lpips_list[best_idx]:.6f}\n\n")
        f.write("Epoch,Loss,TrainPSNR,ValPSNR,ValSSIM,ValLPIPS\n")
        for h in history:
            f.write(f"{h['epoch']},{h['loss']:.6f},{h['train_psnr']:.4f},"
                    f"{h['val_psnr']:.4f},{h['val_ssim']:.6f},{h['val_lpips']:.6f}\n")
    print(f"\n  Training summary -> {summary_path}")

    with open(os.path.join(OUTPUT_ROOT, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Load best model ───────────────────────────────────────────────────────
    ckpt = torch.load(os.path.join(CKPT_DIR, "best_model.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    torch.cuda.empty_cache()
    extra_info = (f"Best epoch: {ckpt['epoch']}  |  Params: {n_params/1e6:.2f}M  |  "
                  f"Trained {actual_epochs} epochs")

    # ── Val Evaluation (PSNR/SSIM/LPIPS/FID) ──────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Val Evaluation (best epoch={ckpt['epoch']})")
    fid_fn.reset()
    val_results = evaluate_full(model, val_loader, psnr_fn, ssim_fn, lpips_fn,
                                fid_fn, vis_dir=VIS_VAL, split_name="val")
    write_eval_summary(os.path.join(EVAL_VAL_DIR, "summary.txt"),
                       "Restormer_SWT", "Validation", val_results, extra_info)
    with open(os.path.join(EVAL_VAL_DIR, "results.json"), "w") as f:
        json.dump(val_results, f, indent=2)
    print(f"  Val  PSNR={val_results['psnr_out']:.4f}  SSIM={val_results['ssim_out']:.4f}  "
          f"LPIPS={val_results['lpips_out']:.4f}  FID={val_results['fid']:.4f}")

    # ── Test Evaluation (PSNR/SSIM/LPIPS/FID) ─────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Test Evaluation")
    torch.cuda.empty_cache()
    fid_fn.reset()
    test_results = evaluate_full(model, test_loader, psnr_fn, ssim_fn, lpips_fn,
                                 fid_fn, vis_dir=VIS_TST, split_name="test")
    write_eval_summary(os.path.join(EVAL_TST_DIR, "summary.txt"),
                       "Restormer_SWT", "Test", test_results, extra_info)
    with open(os.path.join(EVAL_TST_DIR, "results.json"), "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"  Test PSNR={test_results['psnr_out']:.4f}  SSIM={test_results['ssim_out']:.4f}  "
          f"LPIPS={test_results['lpips_out']:.4f}  FID={test_results['fid']:.4f}")

    print("\n" + "="*65)
    print("DONE. All outputs saved.")
    print(f"  Output root  : {OUTPUT_ROOT}")
    print(f"  Train summary: {summary_path}")
    print(f"  Val summary  : {os.path.join(EVAL_VAL_DIR, 'summary.txt')}")
    print(f"  Test summary : {os.path.join(EVAL_TST_DIR, 'summary.txt')}")
    print(f"  Epoch vis    : {VIS_EPOCH}")
    print("="*65)


if __name__ == "__main__":
    main()
