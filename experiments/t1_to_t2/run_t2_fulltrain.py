#!/usr/bin/env python3
"""T2 Full-Train only -- FP16 AMP (autocast + GradScaler, as in T1 train_final.py) on GPU0 (A6000). Otherwise identical recipe."""
import os, sys, glob, random, time, json
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
import matplotlib; matplotlib.use('Agg')
from tqdm import tqdm

MODEL_SRC = "/home/B24CM1068/new_work_2D/code"
T1_CKPT   = "/home/B24CM1068/new_work_2D/ckpt/best_model.pth"
T2_DATA   = "/home/B24CM1068/new_work_2D/data/T2"
OUTPUT    = "/home/B24CM1068/new_work_2D/T2-Results/updated_amp"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda")
sys.path.insert(0, MODEL_SRC)
from model.full_model import HierarchicalRestormer

# ── Original train_final.py hyperparameters ───────────────────────────────────
WEIGHT_DECAY = 1e-4

class Cfg:
    BASE_DIR = MODEL_SRC; DATA_ROOT = T2_DATA; OUTPUT_ROOT = OUTPUT
    CHECKPOINT_DIR = OUTPUT; VISUALIZATION_DIR = OUTPUT
    DEVICE = str(device); BATCH_SIZE = 2
    LEARNING_RATE = 2e-4; NUM_EPOCHS = 50
    IN_CHANNELS = 1; NUM_GPUS = 1; SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4; MID_DIM = 96
    DROPOUT = 0.1; VISUALIZATION_INTERVAL = 999
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6; EDGE_LOSS_WEIGHT = 0.15
    IMAGE_L1_WEIGHT = 1.0; IMAGE_SSIM_WEIGHT = 0.4
    IMAGE_LPIPS_WEIGHT = 0.05; WARMUP_EPOCHS = 5

# Training-time augmentation (Section 4.4): independent random horizontal and
# vertical flips, p = 0.5 each, applied identically to input and target.
def random_flips(inp, tgt):
    if random.random() > 0.5: inp = np.fliplr(inp).copy(); tgt = np.fliplr(tgt).copy()
    if random.random() > 0.5: inp = np.flipud(inp).copy(); tgt = np.flipud(tgt).copy()
    return inp, tgt

class PairedDataset(Dataset):
    def __init__(self, d, augment=False):
        self.files = sorted(glob.glob(os.path.join(d, "*.npz")))
        self.augment = augment
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        data = np.load(self.files[i])
        inp = data.get("input", data.get("low_nsa")).astype(np.float32)
        tgt = data.get("target", data.get("high_nsa")).astype(np.float32)
        s = np.percentile(tgt, 99) + 1e-8
        inp, tgt = (inp/s).clip(0,1), (tgt/s).clip(0,1)
        if self.augment: inp, tgt = random_flips(inp, tgt)
        return torch.from_numpy(inp).unsqueeze(0), torch.from_numpy(tgt).unsqueeze(0)

import lpips as lpips_module
lpips_fn = lpips_module.LPIPS(net='alex').to(device).eval()
from torchmetrics.image.fid import FrechetInceptionDistance
# SSIM/LPIPS identical to T1 training & evaluation (losses.py / train_final.py):
# torchmetrics SSIM (Gaussian 11x11, sigma 1.5, data_range=1) and AlexNet LPIPS on [-1, 1].
from torchmetrics.image import StructuralSimilarityIndexMeasure
ssim_loss_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
ssim_metric_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
for _p in lpips_fn.parameters(): _p.requires_grad = False

def compute_psnr(p, t): return (10*torch.log10(1.0/(torch.mean((p-t)**2)+1e-10))).item()
def compute_ssim_val(p, t): return ssim_metric_fn(p, t).item()
def compute_lpips_val(p, t): return lpips_fn(p.float().repeat(1,3,1,1)*2-1, t.float().repeat(1,3,1,1)*2-1).mean().item()

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__(); self.l1 = nn.L1Loss()
    def forward(self, pred, target):
        loss = Cfg.IMAGE_L1_WEIGHT * self.l1(pred, target)
        # SSIM (same as T1 losses.py)
        loss += Cfg.IMAGE_SSIM_WEIGHT * (1 - ssim_loss_fn(pred.clamp(0,1), target.clamp(0,1)))
        # Edge
        sx_k=torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],dtype=pred.dtype,device=pred.device).view(1,1,3,3)
        sy_k=sx_k.transpose(2,3)
        ep=torch.sqrt(torch.nn.functional.conv2d(pred,sx_k,padding=1)**2+torch.nn.functional.conv2d(pred,sy_k,padding=1)**2+1e-8)
        et=torch.sqrt(torch.nn.functional.conv2d(target,sx_k,padding=1)**2+torch.nn.functional.conv2d(target,sy_k,padding=1)**2+1e-8)
        loss += Cfg.EDGE_LOSS_WEIGHT * self.l1(ep, et)
        if Cfg.IMAGE_LPIPS_WEIGHT > 0:
            loss += Cfg.IMAGE_LPIPS_WEIGHT * lpips_fn(pred.clamp(0,1).float().repeat(1,3,1,1)*2-1,
                                                      target.clamp(0,1).float().repeat(1,3,1,1)*2-1).mean()
        return loss

@torch.no_grad()
def evaluate(model, loader, label):
    model.eval()
    psnr_in,psnr_out,ssim_in,ssim_out,lpips_in,lpips_out = [],[],[],[],[],[]
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    for inp,tgt in tqdm(loader,desc=f"  Eval ({label})",leave=False):
        inp,tgt = inp.to(device),tgt.to(device); out = model(inp).clamp(0,1)
        for b in range(inp.shape[0]):
            psnr_in.append(compute_psnr(inp[b:b+1],tgt[b:b+1])); psnr_out.append(compute_psnr(out[b:b+1],tgt[b:b+1]))
            ssim_in.append(compute_ssim_val(inp[b:b+1],tgt[b:b+1])); ssim_out.append(compute_ssim_val(out[b:b+1],tgt[b:b+1]))
            lpips_in.append(compute_lpips_val(inp[b:b+1],tgt[b:b+1])); lpips_out.append(compute_lpips_val(out[b:b+1],tgt[b:b+1]))
        fid.update(tgt.repeat(1,3,1,1),real=True); fid.update(out.repeat(1,3,1,1),real=False)
    return {"psnr_in":np.mean(psnr_in),"psnr_in_std":np.std(psnr_in),"psnr_out":np.mean(psnr_out),"psnr_out_std":np.std(psnr_out),
            "ssim_in":np.mean(ssim_in),"ssim_in_std":np.std(ssim_in),"ssim_out":np.mean(ssim_out),"ssim_out_std":np.std(ssim_out),
            "lpips_in":np.mean(lpips_in),"lpips_in_std":np.std(lpips_in),"lpips_out":np.mean(lpips_out),"lpips_out_std":np.std(lpips_out),
            "fid":fid.compute().item(),"n_samples":len(psnr_in)}

def main():
    print("="*70); print("  T2 Full-Train ONLY (zero-shot & few-shot already done)"); print("="*70, flush=True)
    ft_dir = os.path.join(OUTPUT, "full-train"); os.makedirs(os.path.join(ft_dir,"checkpoints"), exist_ok=True)

    train_ds = PairedDataset(os.path.join(T2_DATA,"train"), augment=True); val_ds = PairedDataset(os.path.join(T2_DATA,"val"))
    test_ds = PairedDataset(os.path.join(T2_DATA,"test"))
    train_loader = DataLoader(train_ds, batch_size=Cfg.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}", flush=True)

    model = HierarchicalRestormer(Cfg).to(device)
    ckpt = torch.load(T1_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("state_dict", ckpt))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    criterion = CombinedLoss()
    optimizer = optim.AdamW(model.parameters(), lr=Cfg.LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=8, factor=0.5, min_lr=1e-7)
    scaler = GradScaler("cuda")
    best_psnr = -1; best_epoch = 0; no_improve = 0

    for epoch in range(1, 51):
        model.train(); epoch_loss = 0
        for inp,tgt in tqdm(train_loader, desc=f"  E{epoch}/50", leave=False):
            inp,tgt = inp.to(device), tgt.to(device); optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16):
                out = model(inp); loss = criterion(out, tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); epoch_loss += loss.item()

        model.eval(); val_psnr = []
        with torch.no_grad():
            for inp,tgt in val_loader:
                inp,tgt = inp.to(device),tgt.to(device); out = model(inp).clamp(0,1)
                for b in range(inp.shape[0]): val_psnr.append(compute_psnr(out[b:b+1],tgt[b:b+1]))
        mp = np.mean(val_psnr); scheduler.step(mp)
        print(f"  E{epoch:3d} | Loss={epoch_loss/len(train_loader):.4f} | Val PSNR={mp:.2f} | LR={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if mp > best_psnr:
            best_psnr = mp; best_epoch = epoch; no_improve = 0
            torch.save({"epoch":epoch,"state_dict":model.state_dict(),"best_psnr":best_psnr}, os.path.join(ft_dir,"checkpoints","best_model.pth"))
            print(f"    -> Best (PSNR={best_psnr:.4f})", flush=True)
        else:
            no_improve += 1
            if no_improve >= 25: print(f"    Early stopping at epoch {epoch}", flush=True); break

    # Evaluate
    ckpt = torch.load(os.path.join(ft_dir,"checkpoints","best_model.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    results = evaluate(model, test_loader, "full-train")
    os.makedirs(ft_dir, exist_ok=True)
    with open(os.path.join(ft_dir,"summary.txt"),"w") as f:
        f.write(f"Restormer-SWT (Full-Train T1→T2) -- Test Evaluation\n{'='*60}\n")
        f.write(f"Best epoch: {best_epoch}  |  Params: {n_params/1e6:.2f}M  |  Full train ({len(train_ds)} samples)  |  50 epochs  |  patience 25\n\n")
        f.write(f"Samples: {results['n_samples']}\n\n")
        f.write(f"{'Metric':<24} {'Input':>20} {'Output':>20}\n{'-'*64}\n")
        f.write(f"{'PSNR (dB)':<24} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   {results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}\n")
        f.write(f"{'SSIM':<24} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   {results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}\n")
        f.write(f"{'LPIPS':<24} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   {results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}\n")
        f.write(f"\nFID: {results['fid']:.4f}\n")
    with open(os.path.join(ft_dir,"results.json"),"w") as f: json.dump(results, f, indent=2)
    print(f"  Full-train: PSNR={results['psnr_out']:.4f} SSIM={results['ssim_out']:.4f} LPIPS={results['lpips_out']:.4f} FID={results['fid']:.4f}", flush=True)
    print(f"\n{'='*70}\n  T2 FULL-TRAIN COMPLETE\n{'='*70}", flush=True)

if __name__ == "__main__": main()
