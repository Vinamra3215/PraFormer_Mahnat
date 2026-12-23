#!/usr/bin/env python3
"""T1 -> T2 transfer: zero-shot and few-shot (10% of T2 train/val, 15 epochs). Full-train: run_t2_fulltrain.py."""
import os, sys, glob, json, random, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from torch import optim
from tqdm import tqdm

MODEL_SRC = "/home/B24CM1068/new_work_2D/code"
T1_CKPT = "/home/B24CM1068/new_work_2D/ckpt/best_model.pth"
T2_DATA = "/home/B24CM1068/new_work_2D/data/T2"
OUTPUT = "/home/B24CM1068/new_work_2D/T2-Results/updated"

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda")
sys.path.insert(0, MODEL_SRC)
from model.full_model import HierarchicalRestormer

# Transfer hyperparameters
DROPOUT = 0.1; L1_W = 1.0; SSIM_W = 0.4; LPIPS_W = 0.05; EDGE_W = 0.15
LR = 2e-4; WD = 1e-4

class Cfg:
    BASE_DIR = MODEL_SRC; DATA_ROOT = T2_DATA; OUTPUT_ROOT = OUTPUT
    CHECKPOINT_DIR = OUTPUT; VISUALIZATION_DIR = OUTPUT
    DEVICE = str(device); BATCH_SIZE = 2; LEARNING_RATE = LR
    NUM_EPOCHS = 15; IN_CHANNELS = 1; NUM_GPUS = 1; SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4; MID_DIM = 96; DROPOUT = DROPOUT
    VISUALIZATION_INTERVAL = 999
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6; EDGE_LOSS_WEIGHT = EDGE_W
    IMAGE_L1_WEIGHT = L1_W; IMAGE_SSIM_WEIGHT = SSIM_W
    IMAGE_LPIPS_WEIGHT = LPIPS_W; WARMUP_EPOCHS = 5

# Training-time augmentation (Section 4.4): independent random horizontal and
# vertical flips, p = 0.5 each, applied identically to input and target.
def random_flips(inp, tgt):
    if random.random() > 0.5: inp = np.fliplr(inp).copy(); tgt = np.fliplr(tgt).copy()
    if random.random() > 0.5: inp = np.flipud(inp).copy(); tgt = np.flipud(tgt).copy()
    return inp, tgt

class PairedDataset(Dataset):
    def __init__(self, d):
        self.files = sorted(glob.glob(os.path.join(d, "*.npz")))
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        data = np.load(self.files[i])
        inp = data.get("input", data.get("low_nsa")).astype(np.float32)
        tgt = data.get("target", data.get("high_nsa")).astype(np.float32)
        s = np.percentile(tgt, 99) + 1e-8
        return torch.from_numpy((inp/s).clip(0,1)).unsqueeze(0), torch.from_numpy((tgt/s).clip(0,1)).unsqueeze(0)

import lpips as lpips_module
lpips_fn = lpips_module.LPIPS(net='alex').to(device).eval()
from torchmetrics.image.fid import FrechetInceptionDistance
# SSIM/LPIPS identical to T1 training & evaluation (losses.py / train_final.py):
# torchmetrics SSIM (Gaussian 11x11, sigma 1.5, data_range=1) and AlexNet LPIPS on [-1, 1].
from torchmetrics.image import StructuralSimilarityIndexMeasure
ssim_loss_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
ssim_metric_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
for _p in lpips_fn.parameters(): _p.requires_grad = False

import torch.nn as nn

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
            p3 = pred.clamp(0,1).float().repeat(1,3,1,1)*2-1; t3 = target.clamp(0,1).float().repeat(1,3,1,1)*2-1
            loss += self.lpips_w * lpips_fn(p3, t3).mean()
        return loss

def compute_psnr(p, t): return (10*torch.log10(1.0/(torch.mean((p-t)**2)+1e-10))).item()
def compute_ssim_val(p, t): return ssim_metric_fn(p, t).item()
def compute_lpips_val(p, t): return lpips_fn(p.float().repeat(1,3,1,1)*2-1, t.float().repeat(1,3,1,1)*2-1).mean().item()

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
    return {"psnr_in":float(np.mean(psnr_in)),"psnr_in_std":float(np.std(psnr_in)),
            "psnr_out":float(np.mean(psnr_out)),"psnr_out_std":float(np.std(psnr_out)),
            "ssim_in":float(np.mean(ssim_in)),"ssim_in_std":float(np.std(ssim_in)),
            "ssim_out":float(np.mean(ssim_out)),"ssim_out_std":float(np.std(ssim_out)),
            "lpips_in":float(np.mean(lpips_in)),"lpips_in_std":float(np.std(lpips_in)),
            "lpips_out":float(np.mean(lpips_out)),"lpips_out_std":float(np.std(lpips_out)),
            "fid":float(fid.compute().item()),"n_samples":len(psnr_in)}

def save_results(results, out_dir, label, extra_info=""):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(f"Restormer-SWT ({label}) -- Test Evaluation\n{'='*60}\n{extra_info}\n")
        f.write(f"Samples: {results['n_samples']}\n\n")
        f.write(f"{'Metric':<24} {'Input':>20} {'Output':>20}\n{'-'*64}\n")
        f.write(f"{'PSNR (dB)':<24} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   {results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}\n")
        f.write(f"{'SSIM':<24} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   {results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}\n")
        f.write(f"{'LPIPS':<24} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   {results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}\n")
        f.write(f"\nFID: {results['fid']:.4f}\n")
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

def main():
    test_ds = PairedDataset(os.path.join(T2_DATA, "test"))
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    # ── ZERO-SHOT ──
    print("="*70)
    print("  [1/2] ZERO-SHOT: T1 → T2 (no training)")
    print("="*70, flush=True)
    model = HierarchicalRestormer(Cfg).to(device)
    ckpt = torch.load(T1_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)
    r = evaluate(model, test_loader, "zero-shot")
    save_results(r, os.path.join(OUTPUT, "zero-shot"), "Zero-Shot T1→T2",
                 f"Params: {n_params/1e6:.2f}M  |  No T2 training\n")
    print(f"  Zero-shot: PSNR={r['psnr_out']:.4f} SSIM={r['ssim_out']:.4f} LPIPS={r['lpips_out']:.4f} FID={r['fid']:.4f}", flush=True)

    # ── FEW-SHOT ──
    print("="*70)
    print("  [2/2] FEW-SHOT: T1 → T2 (10% training, 15 epochs)")
    print("="*70, flush=True)
    model = HierarchicalRestormer(Cfg).to(device)
    ckpt = torch.load(T1_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    all_train = sorted(glob.glob(os.path.join(T2_DATA, "train", "*.npz")))
    all_val = sorted(glob.glob(os.path.join(T2_DATA, "val", "*.npz")))
    n10_train = max(1, len(all_train)//10); n10_val = max(1, len(all_val)//10)
    rng = np.random.RandomState(42)
    sub_train = list(rng.choice(all_train, n10_train, replace=False))
    sub_val = list(rng.choice(all_val, n10_val, replace=False))
    print(f"  10% train: {n10_train} | 10% val: {n10_val}", flush=True)

    class SubsetDataset(Dataset):
        def __init__(self, files, augment=False):
            self.files = files; self.augment = augment
        def __len__(self): return len(self.files)
        def __getitem__(self, i):
            data = np.load(self.files[i])
            inp = data.get("input", data.get("low_nsa")).astype(np.float32)
            tgt = data.get("target", data.get("high_nsa")).astype(np.float32)
            s = np.percentile(tgt, 99) + 1e-8
            inp, tgt = (inp/s).clip(0,1), (tgt/s).clip(0,1)
            if self.augment: inp, tgt = random_flips(inp, tgt)
            return torch.from_numpy(inp).unsqueeze(0), torch.from_numpy(tgt).unsqueeze(0)

    train_loader = DataLoader(SubsetDataset(sub_train, augment=True), batch_size=2, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(SubsetDataset(sub_val), batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    out_dir = os.path.join(OUTPUT, "few-shot-10%")
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)

    criterion = CombinedLoss(L1_W, SSIM_W, LPIPS_W, EDGE_W)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best_psnr = -1; best_epoch = 0

    for epoch in range(1, 16):
        model.train(); epoch_loss = 0
        for inp, tgt in tqdm(train_loader, desc=f"  E{epoch}/15", leave=False):
            inp, tgt = inp.to(device), tgt.to(device)
            optimizer.zero_grad()
            out = model(inp); loss = criterion(out, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step(); epoch_loss += loss.item()

        model.eval(); val_psnr = []
        with torch.no_grad():
            for inp, tgt in val_loader:
                inp, tgt = inp.to(device), tgt.to(device)
                out = model(inp).clamp(0,1)
                for b in range(inp.shape[0]):
                    val_psnr.append(compute_psnr(out[b:b+1], tgt[b:b+1]))
        vp = np.mean(val_psnr)
        print(f"  E {epoch} | Loss={epoch_loss/len(train_loader):.4f} | Val PSNR={vp:.2f} | LR={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if vp > best_psnr:
            best_psnr = vp; best_epoch = epoch
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "best_psnr": best_psnr},
                        os.path.join(out_dir, "checkpoints", "best_model.pth"))
            print(f"    -> Best (PSNR={vp:.4f})", flush=True)

    # Load best and evaluate
    ckpt = torch.load(os.path.join(out_dir, "checkpoints", "best_model.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    r = evaluate(model, test_loader, "few-shot")
    save_results(r, out_dir, "Few-Shot 10% T1→T2",
                 f"Best epoch: {best_epoch}  |  Params: {n_params/1e6:.2f}M  |  10% train ({n10_train} samples)  |  15 epochs\n")
    print(f"  Few-shot: PSNR={r['psnr_out']:.4f} SSIM={r['ssim_out']:.4f} LPIPS={r['lpips_out']:.4f} FID={r['fid']:.4f}", flush=True)
    print(f"\n{'='*70}\n  DONE\n{'='*70}", flush=True)

if __name__ == "__main__": main()
