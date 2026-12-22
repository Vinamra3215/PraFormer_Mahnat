#!/usr/bin/env python3
"""
Cross-Organ Generalization: T1 Brain → Knee MRI
=================================================
Two experiments (sequential on GPU 1):
1. Zero-shot:  T1 brain checkpoint → directly evaluate on Knee test set
2. Few-shot:   Fine-tune T1 checkpoint on 10% Knee train for 15 epochs → test
"""
import os, sys, glob, random, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import GradScaler, autocast
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_SRC   = "/home/B24CM1068/new_work_2D/code"
T1_CKPT     = "/home/B24CM1068/new_work_2D/ckpt/best_model.pth"
KNEE_DATA   = "/home/B24CM1068/new_work_2D/data/knee"
OUTPUT_ROOT = "/home/B24CM1068/new_work_2D/Knee-Results/updated"
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

from model.full_model import HierarchicalRestormer

# ── Config class (original train_final.py hyperparameters) ────────────────────
WEIGHT_DECAY = 1e-4

class Cfg:
    BASE_DIR = MODEL_SRC; DATA_ROOT = KNEE_DATA; OUTPUT_ROOT = OUTPUT_ROOT
    CHECKPOINT_DIR = OUTPUT_ROOT; VISUALIZATION_DIR = OUTPUT_ROOT
    DEVICE = str(device); BATCH_SIZE = 2
    LEARNING_RATE = 2e-4 * 0.1  # Original LR=2e-4, scaled 0.1x for cross-organ
    NUM_EPOCHS = 15; IN_CHANNELS = 1; NUM_GPUS = 1; SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4; MID_DIM = 96
    DROPOUT = 0.1
    VISUALIZATION_INTERVAL = 999
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6
    EDGE_LOSS_WEIGHT = 0.15
    IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = 0.4
    IMAGE_LPIPS_WEIGHT = 0.05
    WARMUP_EPOCHS = 5


# ── Dataset ───────────────────────────────────────────────────────────────────
# Training-time augmentation (Section 4.4): independent random horizontal and
# vertical flips, p = 0.5 each, applied identically to input and target.
def random_flips(inp, tgt):
    if random.random() > 0.5: inp = np.fliplr(inp).copy(); tgt = np.fliplr(tgt).copy()
    if random.random() > 0.5: inp = np.flipud(inp).copy(); tgt = np.flipud(tgt).copy()
    return inp, tgt

class PairedDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        self.augment = augment
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data.get("input", data.get("low_nsa")).astype(np.float32)
        tgt = data.get("target", data.get("high_nsa")).astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp = (inp / scale).clip(0, 1)
        tgt = (tgt / scale).clip(0, 1)
        if self.augment:
            inp, tgt = random_flips(inp, tgt)
        return torch.from_numpy(inp).unsqueeze(0), torch.from_numpy(tgt).unsqueeze(0)


# ── Loss ──────────────────────────────────────────────────────────────────────
import lpips as lpips_module
lpips_fn = lpips_module.LPIPS(net='alex').to(device).eval()
for _p in lpips_fn.parameters(): _p.requires_grad = False
# SSIM/LPIPS identical to T1 training & evaluation (losses.py / train_final.py):
# torchmetrics SSIM (Gaussian 11x11, sigma 1.5, data_range=1) and AlexNet LPIPS on [-1, 1].
from torchmetrics.image import StructuralSimilarityIndexMeasure
ssim_loss_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
ssim_metric_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

class CombinedLoss(nn.Module):
    def __init__(self, l1_w, ssim_w, lpips_w, edge_w):
        super().__init__()
        self.l1_w = l1_w; self.ssim_w = ssim_w; self.lpips_w = lpips_w; self.edge_w = edge_w
        self.l1 = nn.L1Loss()

    def _ssim(self, x, y):
        return ssim_loss_fn(x.clamp(0, 1), y.clamp(0, 1))

    def _edge(self, x, y):
        sx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
        sy = sx.transpose(2,3)
        ex = torch.sqrt(torch.nn.functional.conv2d(x,sx,padding=1)**2 + torch.nn.functional.conv2d(x,sy,padding=1)**2 + 1e-8)
        ey = torch.sqrt(torch.nn.functional.conv2d(y,sx,padding=1)**2 + torch.nn.functional.conv2d(y,sy,padding=1)**2 + 1e-8)
        return self.l1(ex, ey)

    def forward(self, pred, target):
        loss = self.l1_w * self.l1(pred, target)
        loss += self.ssim_w * (1 - self._ssim(pred, target))
        loss += self.edge_w * self._edge(pred, target)
        if self.lpips_w > 0:
            p3 = pred.clamp(0,1).float().repeat(1,3,1,1)*2-1
            t3 = target.clamp(0,1).float().repeat(1,3,1,1)*2-1
            loss += self.lpips_w * lpips_fn(p3, t3).mean()
        return loss


# ── Metrics ───────────────────────────────────────────────────────────────────
from torchmetrics.image.fid import FrechetInceptionDistance

def compute_psnr(pred, target):
    mse = torch.mean((pred - target)**2)
    return (10 * torch.log10(1.0 / (mse + 1e-10))).item()

def compute_ssim_val(pred, target):
    return ssim_metric_fn(pred, target).item()

def compute_lpips_val(pred, target):
    p3 = pred.float().repeat(1,3,1,1)*2-1
    t3 = target.float().repeat(1,3,1,1)*2-1
    return lpips_fn(p3, t3).mean().item()


# ── Evaluate ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, label="test"):
    model.eval()
    psnr_in, psnr_out, ssim_in, ssim_out, lpips_in, lpips_out = [], [], [], [], [], []
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    for inp, tgt in tqdm(loader, desc=f"  Eval ({label})", leave=False):
        inp, tgt = inp.to(device), tgt.to(device)
        out = model(inp).clamp(0, 1)

        for b in range(inp.shape[0]):
            psnr_in.append(compute_psnr(inp[b:b+1], tgt[b:b+1]))
            psnr_out.append(compute_psnr(out[b:b+1], tgt[b:b+1]))
            ssim_in.append(compute_ssim_val(inp[b:b+1], tgt[b:b+1]))
            ssim_out.append(compute_ssim_val(out[b:b+1], tgt[b:b+1]))
            lpips_in.append(compute_lpips_val(inp[b:b+1], tgt[b:b+1]))
            lpips_out.append(compute_lpips_val(out[b:b+1], tgt[b:b+1]))

        # FID
        tgt3 = tgt.repeat(1,3,1,1)
        out3 = out.repeat(1,3,1,1)
        fid.update(tgt3, real=True)
        fid.update(out3, real=False)

    fid_val = fid.compute().item()
    return {
        "psnr_in": np.mean(psnr_in), "psnr_in_std": np.std(psnr_in),
        "psnr_out": np.mean(psnr_out), "psnr_out_std": np.std(psnr_out),
        "ssim_in": np.mean(ssim_in), "ssim_in_std": np.std(ssim_in),
        "ssim_out": np.mean(ssim_out), "ssim_out_std": np.std(ssim_out),
        "lpips_in": np.mean(lpips_in), "lpips_in_std": np.std(lpips_in),
        "lpips_out": np.mean(lpips_out), "lpips_out_std": np.std(lpips_out),
        "fid": fid_val, "n_samples": len(psnr_in),
    }


def write_summary(path, title, results, extra=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{title}\n{'='*60}\n")
        if extra: f.write(f"{extra}\n\n")
        f.write(f"Samples: {results['n_samples']}\n\n")
        f.write(f"{'Metric':<24} {'Input':>20} {'Output':>20}\n")
        f.write(f"{'-'*64}\n")
        f.write(f"{'PSNR (dB)':<24} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   "
                f"{results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}\n")
        f.write(f"{'SSIM':<24} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   "
                f"{results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}\n")
        f.write(f"{'LPIPS':<24} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   "
                f"{results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}\n")
        f.write(f"\nFID: {results['fid']:.4f}\n")
    print(f"  -> {path}")


# ── Training loop ─────────────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, num_epochs, patience, out_dir, label):
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    criterion = CombinedLoss(Cfg.IMAGE_L1_WEIGHT, Cfg.IMAGE_SSIM_WEIGHT,
                              Cfg.IMAGE_LPIPS_WEIGHT, Cfg.EDGE_LOSS_WEIGHT)
    optimizer = optim.AdamW(model.parameters(), lr=Cfg.LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=patience//3,
                                                      factor=0.5, min_lr=1e-7)

    best_psnr = -1; best_epoch = 0; no_improve = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0
        for inp, tgt in tqdm(train_loader, desc=f"  E{epoch}/{num_epochs}", leave=False):
            inp, tgt = inp.to(device), tgt.to(device)
            optimizer.zero_grad()
            out = model(inp)
            loss = criterion(out, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        # Validation
        model.eval()
        val_psnr = []
        with torch.no_grad():
            for inp, tgt in val_loader:
                inp, tgt = inp.to(device), tgt.to(device)
                out = model(inp).clamp(0, 1)
                for b in range(inp.shape[0]):
                    val_psnr.append(compute_psnr(out[b:b+1], tgt[b:b+1]))
        mean_psnr = np.mean(val_psnr)
        scheduler.step(mean_psnr)

        lr = optimizer.param_groups[0]['lr']
        print(f"  E{epoch:3d} | Loss={epoch_loss/len(train_loader):.4f} | Val PSNR={mean_psnr:.2f} | LR={lr:.2e}", flush=True)

        if mean_psnr > best_psnr:
            best_psnr = mean_psnr; best_epoch = epoch; no_improve = 0
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "best_psnr": best_psnr},
                       os.path.join(out_dir, "checkpoints", "best_model.pth"))
            print(f"    -> Best (PSNR={best_psnr:.4f})", flush=True)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    Early stopping at epoch {epoch}", flush=True)
                break

    print(f"  Training complete: best epoch={best_epoch}, best PSNR={best_psnr:.4f}", flush=True)
    return best_epoch, best_psnr


# ══════════════════════════════════════════════════════════════════════════════
def main():
    start = time.time()
    print("="*70)
    print("  Cross-Organ Generalization: T1 Brain → Knee MRI")
    print(f"  T1 checkpoint: {T1_CKPT}")
    print(f"  Knee dataset: {KNEE_DATA}")
    print(f"  Output: {OUTPUT_ROOT}")
    print(f"  GPU: 1")
    print("="*70, flush=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Load datasets
    test_ds = PairedDataset(os.path.join(KNEE_DATA, "test"))
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    print(f"  Knee test: {len(test_ds)} files", flush=True)

    n_params = None

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. ZERO-SHOT: T1 Brain checkpoint directly on Knee test
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*70}")
    print("  [1/2] ZERO-SHOT: T1 Brain → Knee (no training)")
    print(f"{'='*70}", flush=True)

    # Zero-shot already done, skip to few-shot
    if os.path.exists(os.path.join(OUTPUT_ROOT, "zero-shot", "summary.txt")):
        print("  Zero-shot already completed, skipping...", flush=True)
        n_params = sum(p.numel() for p in HierarchicalRestormer(Cfg).parameters())
    else:
        zs_dir = os.path.join(OUTPUT_ROOT, "zero-shot")
        model = HierarchicalRestormer(Cfg).to(device)
        ckpt = torch.load(T1_CKPT, map_location=device, weights_only=False)
        sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
        model.load_state_dict(sd)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

        results = evaluate(model, test_loader, "zero-shot")
        write_summary(os.path.join(zs_dir, "summary.txt"),
                      "Restormer-SWT (Zero-Shot T1 Brain→Knee) -- Test Evaluation",
                      results, f"Params: {n_params/1e6:.2f}M  |  No Knee training")
        with open(os.path.join(zs_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Zero-shot: PSNR={results['psnr_out']:.4f} SSIM={results['ssim_out']:.4f} "
              f"LPIPS={results['lpips_out']:.4f} FID={results['fid']:.4f}", flush=True)
        del model; torch.cuda.empty_cache()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. FEW-SHOT: Fine-tune T1 ckpt on 10% Knee train for 15 epochs
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*70}")
    print("  [2/2] FEW-SHOT: T1 Brain→Knee (10% train, 15 epochs)")
    print(f"{'='*70}", flush=True)

    fs_dir = os.path.join(OUTPUT_ROOT, "few-shot-10%")
    full_train_ds = PairedDataset(os.path.join(KNEE_DATA, "train"), augment=True)
    full_val_ds = PairedDataset(os.path.join(KNEE_DATA, "val"))

    # 10% subset
    # server-85: train/val folders hold only the seed-42 10% subset; restore the
    # exact original Subset order (computed with RandomState(42) on the full lists).
    _pos_t = {os.path.basename(f): i for i, f in enumerate(full_train_ds.files)}
    _pos_v = {os.path.basename(f): i for i, f in enumerate(full_val_ds.files)}
    train_idx = np.array([_pos_t[l.strip()] for l in open(os.path.join(KNEE_DATA, "train_subset_order.txt")) if l.strip()])
    val_idx = np.array([_pos_v[l.strip()] for l in open(os.path.join(KNEE_DATA, "val_subset_order.txt")) if l.strip()])
    fs_train_ds = Subset(full_train_ds, train_idx)
    fs_val_ds = Subset(full_val_ds, val_idx)
    print(f"  10% train: {len(fs_train_ds)} | 10% val: {len(fs_val_ds)}", flush=True)

    fs_train_loader = DataLoader(fs_train_ds, batch_size=Cfg.BATCH_SIZE, shuffle=True,
                                  num_workers=4, pin_memory=True, drop_last=True)
    fs_val_loader = DataLoader(fs_val_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    model = HierarchicalRestormer(Cfg).to(device)
    ckpt = torch.load(T1_CKPT, map_location=device, weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(sd)

    best_ep, best_psnr = train_model(model, fs_train_loader, fs_val_loader,
                                      num_epochs=15, patience=15, out_dir=fs_dir, label="few-shot")

    # Load best and evaluate
    ckpt = torch.load(os.path.join(fs_dir, "checkpoints", "best_model.pth"),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    # server-85: the knee test set is copied last; wait for the copy marker, then
    # (re)build the test loader and check it is complete (20,256 slices).
    _marker = os.path.join(KNEE_DATA, "TEST_COPY_DONE")
    while not os.path.exists(_marker):
        print("  waiting for knee test copy to finish...", flush=True); time.sleep(300)
    test_ds = PairedDataset(os.path.join(KNEE_DATA, "test"))
    assert len(test_ds) == 20256, f"knee test incomplete: {len(test_ds)}"
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    print(f"  Knee test (final eval): {len(test_ds)} files", flush=True)
    results = evaluate(model, test_loader, "few-shot")
    write_summary(os.path.join(fs_dir, "summary.txt"),
                  "Restormer-SWT (Few-Shot 10% T1 Brain→Knee) -- Test Evaluation",
                  results, f"Best epoch: {best_ep}  |  Params: {n_params/1e6:.2f}M  |  "
                           f"10% train ({len(fs_train_ds)} samples)  |  15 epochs")
    with open(os.path.join(fs_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Few-shot: PSNR={results['psnr_out']:.4f} SSIM={results['ssim_out']:.4f} "
          f"LPIPS={results['lpips_out']:.4f} FID={results['fid']:.4f}", flush=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Final Summary
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    total = time.time() - start
    print(f"\n{'='*70}")
    print(f"  CROSS-ORGAN COMPLETE ({total/3600:.1f} hours)")
    print(f"{'='*70}")
    print(f"  All results saved to: {OUTPUT_ROOT}")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()
