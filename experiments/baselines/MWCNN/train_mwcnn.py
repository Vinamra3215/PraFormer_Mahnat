"""
MWCNN — Train + Evaluate on Synthetic 1→8 NSA Dataset
======================================================
Trains the MWCNN baseline on the same data as PraFormer,
then evaluates on test set with full metrics + visualizations.
"""
import os, sys, glob, random, time, json
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchmetrics.image import (PeakSignalNoiseRatio,
                                 StructuralSimilarityIndexMeasure,
                                 FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Import our adapted MWCNN
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mwcnn_model import MWCNN

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_ROOT  = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single"
OUTPUT_DIR = "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/MWCNN_1-8"
CKPT_DIR   = os.path.join(OUTPUT_DIR, "checkpoints")
VIS_DIR    = os.path.join(OUTPUT_DIR, "visualization")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
SEED        = 42
BATCH_SIZE  = 4
NUM_EPOCHS  = 50
LR          = 2e-4
PATIENCE    = 15
WARMUP      = 3
NUM_VIS     = 10

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset ───────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, split='train'):
        self.data_dir = os.path.join(DATA_ROOT, split)
        self.files = sorted(glob.glob(os.path.join(self.data_dir, "*.npz")))
        self.augment = (split == 'train')
        print(f"  {split}: {len(self.files)} files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data['input'].astype(np.float32)
        tgt = data['target'].astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = np.clip(inp / scale, 0, 1)
        tgt_n = np.clip(tgt / scale, 0, 1)
        if self.augment:
            if random.random() > 0.5:
                inp_n = np.fliplr(inp_n).copy()
                tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5:
                inp_n = np.flipud(inp_n).copy()
                tgt_n = np.flipud(tgt_n).copy()
        if inp_n.ndim == 2:
            inp_n = inp_n[np.newaxis]
            tgt_n = tgt_n[np.newaxis]
        return (torch.from_numpy(inp_n), torch.from_numpy(tgt_n),
                torch.tensor(scale, dtype=torch.float32))


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, tag="test"):
    model.eval()
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    for p in lpips_fn.parameters():
        p.requires_grad = False
    fid_fn = FrechetInceptionDistance(normalize=False).to(device)
    fid_fn.reset()

    psnr_in, psnr_out, ssim_in, ssim_out = [], [], [], []
    lpips_in_list, lpips_out_list = [], []

    vis_indices = set(random.sample(range(min(len(loader.dataset), 500)),
                                     min(NUM_VIS, len(loader.dataset))))
    vis_count = 0; si = 0

    for inp, tgt, scale in tqdm(loader, desc=f"  Eval [{tag}]"):
        inp, tgt = inp.to(device), tgt.to(device)
        sv = scale.view(-1, 1, 1, 1).to(device)
        out = model(inp)

        # Denormalize for metrics
        op = (out * sv).clamp(0); tp = (tgt * sv).clamp(0); ip = (inp * sv).clamp(0)
        mx = tp.flatten(1).max(dim=1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
        on = (op / mx).clamp(0, 1); tn = (tp / mx).clamp(0, 1); inn = (ip / mx).clamp(0, 1)

        # FID
        ou8 = (on.repeat(1, 3, 1, 1) * 255).to(torch.uint8)
        tu8 = (tn.repeat(1, 3, 1, 1) * 255).to(torch.uint8)
        fid_fn.update(tu8, real=True); fid_fn.update(ou8, real=False)

        for b in range(inp.shape[0]):
            pi = psnr_fn(inn[b:b+1], tn[b:b+1]).item()
            po = psnr_fn(on[b:b+1], tn[b:b+1]).item()
            si2 = ssim_fn(inn[b:b+1], tn[b:b+1]).item()
            so = ssim_fn(on[b:b+1], tn[b:b+1]).item()

            i3 = inn[b:b+1].repeat(1, 3, 1, 1) * 2 - 1
            o3 = on[b:b+1].repeat(1, 3, 1, 1) * 2 - 1
            t3 = tn[b:b+1].repeat(1, 3, 1, 1) * 2 - 1
            li = lpips_fn(i3, t3).mean().item()
            lo = lpips_fn(o3, t3).mean().item()

            psnr_in.append(pi); psnr_out.append(po)
            ssim_in.append(si2); ssim_out.append(so)
            lpips_in_list.append(li); lpips_out_list.append(lo)

            if si in vis_indices:
                vis_count += 1
                fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
                for ax, (img, lbl) in zip(axes, [
                    (inn[b, 0].cpu().numpy(), "Input (1-NSA)"),
                    (tn[b, 0].cpu().numpy(), "Target (8-NSA)"),
                    (on[b, 0].cpu().numpy(), f"MWCNN Output\nPSNR={po:.2f} SSIM={so:.4f}")]):
                    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
                    ax.set_title(lbl, color='white', fontsize=11, fontweight='bold')
                    ax.axis('off'); ax.set_facecolor('#1a1a2e')
                fig.suptitle(f"MWCNN 1→8 NSA — Sample #{vis_count}", color='#e0e0ff',
                             fontsize=13, fontweight='bold')
                plt.tight_layout(rect=[0, 0, 1, 0.95])
                fig.savefig(os.path.join(VIS_DIR, f"vis_{vis_count:02d}.png"),
                            dpi=150, facecolor=fig.get_facecolor())
                plt.close(fig)
            si += 1

    fid = fid_fn.compute().item()
    results = {
        "method": "MWCNN", "dataset": "synthetic_1to8_NSA",
        "psnr_in": float(np.mean(psnr_in)), "psnr_out": float(np.mean(psnr_out)),
        "ssim_in": float(np.mean(ssim_in)), "ssim_out": float(np.mean(ssim_out)),
        "lpips_in": float(np.mean(lpips_in_list)), "lpips_out": float(np.mean(lpips_out_list)),
        "fid": fid,
        "psnr_in_std": float(np.std(psnr_in)), "psnr_out_std": float(np.std(psnr_out)),
        "ssim_in_std": float(np.std(ssim_in)), "ssim_out_std": float(np.std(ssim_out)),
        "lpips_in_std": float(np.std(lpips_in_list)), "lpips_out_std": float(np.std(lpips_out_list)),
        "n_samples": len(psnr_in),
    }
    return results


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    print("=" * 70)
    print("MWCNN Training — Synthetic 1→8 NSA")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 70)

    # Data
    train_ds = MRIDataset('train')
    val_ds   = MRIDataset('val')
    test_ds  = MRIDataset('test')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=2, shuffle=False,
                              num_workers=4, pin_memory=True)

    # Model
    model = MWCNN(in_channels=1, n_feats=64).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  MWCNN params: {n_params:,} ({n_params/1e6:.2f}M)")

    # Loss: L1 + SSIM (same approach as other baselines)
    l1_loss = nn.L1Loss()
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    ws = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01,
                                      end_factor=1.0, total_iters=WARMUP)
    cs = optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                               T_max=max(1, NUM_EPOCHS - WARMUP))
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[ws, cs],
                                                 milestones=[WARMUP])
    scaler = torch.amp.GradScaler()
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)

    best_psnr = 0; best_epoch = 0; patience_counter = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        eloss = 0; n = 0
        t0 = time.time()

        for inputs, targets, scale in tqdm(train_loader,
                desc=f"  MWCNN E{epoch}/{NUM_EPOCHS}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(inputs)
                loss = l1_loss(outputs, targets) + 0.4 * (1 - ssim_metric(outputs, targets))
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            eloss += loss.item(); n += 1

        scheduler.step()
        torch.cuda.empty_cache()

        # Val PSNR
        model.eval()
        val_psnrs = []
        with torch.no_grad():
            for ib, tb, sb in val_loader:
                ib, tb = ib.to(device), tb.to(device)
                sv = sb.view(-1, 1, 1, 1).to(device)
                ob = model(ib)
                op2 = (ob * sv).clamp(0); tp2 = (tb * sv).clamp(0)
                mx2 = tp2.flatten(1).max(dim=1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
                on2 = (op2 / mx2).clamp(0, 1); tn2 = (tp2 / mx2).clamp(0, 1)
                for b in range(ib.shape[0]):
                    val_psnrs.append(psnr_fn(on2[b:b+1], tn2[b:b+1]).item())

        vp = np.mean(val_psnrs)
        print(f"  MWCNN E{epoch}: loss={eloss/n:.5f} val_PSNR={vp:.2f} ({time.time()-t0:.0f}s)")

        if vp > best_psnr:
            best_psnr = vp; best_epoch = epoch; patience_counter = 0
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "best_psnr": best_psnr},
                       os.path.join(CKPT_DIR, "best_model.pth"))
            print(f"    -> Best model saved (PSNR={best_psnr:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE and epoch > 10:
                print(f"    Early stopping at epoch {epoch}")
                break
        torch.cuda.empty_cache()

    # Load best and evaluate
    print(f"\n{'='*70}")
    print(f"Loading best model (epoch {best_epoch}, val_PSNR={best_psnr:.2f})")
    ckpt = torch.load(os.path.join(CKPT_DIR, "best_model.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    results = evaluate(model, test_loader, tag="MWCNN")

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    summary = f"""MWCNN — Synthetic 1→8 NSA Results
{'='*60}
  Params: {n_params:,} ({n_params/1e6:.2f}M)
  Best epoch: {best_epoch}
  Input (1-NSA):  PSNR={results['psnr_in']:.2f}±{results['psnr_in_std']:.2f}  SSIM={results['ssim_in']:.4f}  LPIPS={results['lpips_in']:.4f}
  MWCNN Output:   PSNR={results['psnr_out']:.2f}±{results['psnr_out_std']:.2f}  SSIM={results['ssim_out']:.4f}  LPIPS={results['lpips_out']:.4f}  FID={results['fid']:.2f}
"""
    with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as f:
        f.write(summary)
    print(summary)
    print("DONE.")


if __name__ == "__main__":
    train()
