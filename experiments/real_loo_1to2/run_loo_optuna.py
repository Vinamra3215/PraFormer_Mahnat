"""
PraFormer -- real 1->2 NSA leave-one-out (LOO): zero-shot / few-shot / full-train
using the Optuna-tuned synthetic 1->8 checkpoint (best epoch 65).

  zs : Optuna 1->8 checkpoint applied directly to LOO test (no training)
  fs : init from Optuna 1->8 checkpoint; fine-tune on 10% of LOO train, checkpoint
       selected on 10% of LOO val; 15 epochs (no early stopping)
  ft : from scratch (random init, NOT the 1->8 checkpoint); 100% LOO train, full LOO val;
       up to 100 epochs, early stopping patience 20 on val PSNR (monitored from epoch 1)
All settings use the Optuna-tuned loss weights / weight decay / grad accumulation of the
1->8 model. Evaluation = identical to run_loo_all.py (target-p99 [0,1], torchmetrics
SSIM, AlexNet LPIPS on [-1,1], uint8 FID) on the full LOO test split (1,488 slices).
Usage: python run_loo_optuna.py --mode {zs,fs,ft} --gpu N
"""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True, choices=["zs","fs","ft"])
ap.add_argument("--gpu", required=True); ARGS = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
import glob, random, time, json
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchmetrics.image import (PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure,
                                FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT          = "/home/B24CM1068/new_work_2D"
LOO_DATA_ROOT = f"{ROOT}/data/processed_loo"
OUTPUT_BASE   = f"{ROOT}/LOO-1to2/results"
SYNTH_CKPT    = f"{ROOT}/ckpt/optuna_1to8_best_e65.pth"
MODEL_SRC     = f"{ROOT}/LOO-1to2/code"

SEED = 42; NUM_VIS = 10
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda")
sys.path.insert(0, MODEL_SRC)
from model.full_model import HierarchicalRestormer
from dwt_utils import SWTProcessor
from losses import AdaptiveBandLoss

# Optuna-tuned (1->8 validation set) hyperparameters
LR_TUNED     = 0.0006462962873044856
WEIGHT_DECAY = 0.0025673545130057303
GRAD_ACCUM   = 2

class Config:
    BASE_DIR = MODEL_SRC
    IN_CHANNELS = 1; SWT_LEVEL = 1; NUM_TRANSFORMER_BLOCKS = 4
    MID_DIM = 96; DROPOUT = 0.1; NUM_GPUS = 1
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6; IMAGE_L1_WEIGHT = 1.0
    EDGE_LOSS_WEIGHT = 0.24234413153658713
    IMAGE_SSIM_WEIGHT = 0.6003681017550004
    IMAGE_LPIPS_WEIGHT = 0.05763013899139803
    WARMUP_EPOCHS = 5
    DEVICE = str(device)

class LOODataset(Dataset):
    def __init__(self, split='train', augment=None, files=None):
        self.files = files if files is not None else sorted(glob.glob(os.path.join(LOO_DATA_ROOT, split, "*.npz")))
        self.augment = augment if augment is not None else (split == 'train')
        print(f"  LOO {split}: {len(self.files)} files", flush=True)
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data['input'].astype(np.float32); tgt = data['target'].astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = (inp / scale).clip(0, 1); tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            if random.random() > 0.5: inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5: inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
        if inp_n.ndim == 2: inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return torch.from_numpy(inp_n), torch.from_numpy(tgt_n), torch.tensor(scale, dtype=torch.float32)

# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, psnr_fn, ssim_fn, lpips_fn, fid_fn,
             vis_dir="", tag=""):
    model.eval(); fid_fn.reset()
    psnr_in, psnr_out, ssim_in, ssim_out = [], [], [], []
    lpips_in, lpips_out = [], []
    vis = 0
    vis_indices = set(random.sample(range(min(len(loader.dataset), 500)),
                                     min(NUM_VIS, len(loader.dataset))))
    si = 0

    for inp, tgt, scale in tqdm(loader, desc=f"  Eval [{tag}]"):
        inp, tgt = inp.to(device), tgt.to(device)
        sv = scale.view(-1, 1, 1, 1).to(device)
        out = model(inp)

        op = (out * sv).clamp(0); tp = (tgt * sv).clamp(0); ip = (inp * sv).clamp(0)
        mx = tp.flatten(1).max(dim=1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
        on = (op / mx).clamp(0, 1); tn = (tp / mx).clamp(0, 1); inn = (ip / mx).clamp(0, 1)

        ou8 = (on.repeat(1, 3, 1, 1).clamp(0, 1) * 255).to(torch.uint8)
        tu8 = (tn.repeat(1, 3, 1, 1).clamp(0, 1) * 255).to(torch.uint8)
        fid_fn.update(tu8, real=True); fid_fn.update(ou8, real=False)

        for b in range(inp.shape[0]):
            pi = psnr_fn(inn[b:b+1], tn[b:b+1]).item()
            po = psnr_fn(on[b:b+1], tn[b:b+1]).item()
            si2 = ssim_fn(inn[b:b+1], tn[b:b+1]).item()
            so = ssim_fn(on[b:b+1], tn[b:b+1]).item()
            i3 = inn[b:b+1].float().repeat(1, 3, 1, 1) * 2 - 1
            o3 = on[b:b+1].float().repeat(1, 3, 1, 1) * 2 - 1
            t3 = tn[b:b+1].float().repeat(1, 3, 1, 1) * 2 - 1
            li = lpips_fn(i3, t3).mean().item()
            lo = lpips_fn(o3, t3).mean().item()

            psnr_in.append(pi); psnr_out.append(po)
            ssim_in.append(si2); ssim_out.append(so)
            lpips_in.append(li); lpips_out.append(lo)

            if si in vis_indices and vis_dir:
                vis += 1
                fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
                for ax, (img, lbl) in zip(axes, [
                    (inn[b, 0].cpu().numpy(), "Input (1-NSA)"),
                    (tn[b, 0].cpu().numpy(), "Target (2-NSA LOO)"),
                    (on[b, 0].cpu().numpy(), f"Output\nPSNR={po:.2f} SSIM={so:.4f}")]):
                    vmin, vmax = img.min(), img.max()
                    ax.imshow((img - vmin) / (vmax - vmin + 1e-8), cmap='gray')
                    ax.set_title(lbl, color='white', fontsize=11, fontweight='bold')
                    ax.axis('off'); ax.set_facecolor('#1a1a2e')
                fig.suptitle(f"LOO 1→2 NSA — {tag} #{vis}", color='#e0e0ff',
                             fontsize=13, fontweight='bold')
                plt.tight_layout(rect=[0, 0, 1, 0.95])
                fig.savefig(os.path.join(vis_dir, f"vis_{vis:02d}.png"),
                            dpi=150, facecolor=fig.get_facecolor())
                plt.close(fig)
            si += 1

    fid = fid_fn.compute().item()
    return {
        "psnr_in": np.mean(psnr_in), "psnr_out": np.mean(psnr_out),
        "ssim_in": np.mean(ssim_in), "ssim_out": np.mean(ssim_out),
        "lpips_in": np.mean(lpips_in), "lpips_out": np.mean(lpips_out),
        "fid": fid,
        "psnr_in_std": np.std(psnr_in), "psnr_out_std": np.std(psnr_out),
        "ssim_in_std": np.std(ssim_in), "ssim_out_std": np.std(ssim_out),
        "lpips_in_std": np.std(lpips_in), "lpips_out_std": np.std(lpips_out),
        "n_samples": len(psnr_in),
    }


# ── Training loop ─────────────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, cfg, num_epochs, lr,
                output_dir, tag, warmup=5, patience=20):
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

    criterion = AdaptiveBandLoss(cfg).to(device)
    swt_target = SWTProcessor(level=cfg.SWT_LEVEL).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    ws = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                      total_iters=warmup)
    cs = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs - warmup))
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[ws, cs],
                                                 milestones=[warmup])
    scaler = torch.amp.GradScaler()

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    best_psnr = 0; best_epoch = 0; patience_counter = 0; stop_epoch = num_epochs
    grad_accum = GRAD_ACCUM

    for epoch in range(1, num_epochs + 1):
        model.train()
        eloss = 0; n = 0; ebl = {'LL': 0, 'LH': 0, 'HL': 0, 'HH': 0}
        t0 = time.time()

        for bi, (inputs, targets, scale) in enumerate(tqdm(train_loader,
                desc=f"  {tag} E{epoch}/{num_epochs}", leave=False)):
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.amp.autocast(device_type='cuda'):
                outputs, pred_bands, _ = model(inputs, return_bands=True)
                with torch.no_grad():
                    target_bands, _ = swt_target.forward_transform(targets)
                loss, bl = criterion(pred_bands, target_bands,
                                     pred_image=outputs, target_image=targets)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if (bi + 1) % grad_accum == 0 or (bi + 1) == len(train_loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            eloss += loss.item() * grad_accum; n += 1
            for k in ebl:
                if k in bl: ebl[k] += bl[k].item()

        scheduler.step()
        criterion.update_weights({k: v / max(n, 1) for k, v in ebl.items()})
        torch.cuda.empty_cache()

        # Quick val PSNR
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
        last_epoch = epoch
        print(f"  {tag} E{epoch}: loss={eloss/n:.5f} val_PSNR={vp:.2f} ({time.time()-t0:.0f}s)")

        if vp > best_psnr:
            best_psnr = vp; best_epoch = epoch; patience_counter = 0
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "best_psnr": best_psnr},
                       os.path.join(output_dir, "checkpoints", "best_model.pth"))
            print(f"    -> Best model saved (PSNR={best_psnr:.2f})")
        else:
            patience_counter += 1
            if patience is not None and patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch} (no val-PSNR improvement for {patience} epochs)")
                stop_epoch = epoch
                break
        torch.cuda.empty_cache()

    # Load best checkpoint
    ckpt = torch.load(os.path.join(output_dir, "checkpoints", "best_model.pth"),
                      map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    print(f"  {tag}: Best epoch {ckpt['epoch']}, PSNR={ckpt['best_psnr']:.2f}")
    return model, {"best_epoch": int(ckpt['epoch']), "best_val_psnr": float(ckpt['best_psnr']),
                   "epochs_run": int(last_epoch), "early_stopped": last_epoch < num_epochs}



def write_summary(out_dir, title, res, info):
    with open(os.path.join(out_dir, "results.json"), "w") as f: json.dump({**res, **info}, f, indent=2)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(f"PraFormer LOO real 1->2 NSA -- {title}\n{'='*64}\n")
        for k, v in info.items(): f.write(f"{k}: {v}\n")
        f.write(f"\nSamples: {res['n_samples']}\n\n{'Metric':<12}{'Input':>22}{'Output':>22}\n{'-'*56}\n")
        for m, lab in [("psnr","PSNR (dB)"),("ssim","SSIM"),("lpips","LPIPS")]:
            f.write(f"{lab:<12}{res[m+'_in']:>12.4f} +/- {res[m+'_in_std']:.4f}{res[m+'_out']:>12.4f} +/- {res[m+'_out_std']:.4f}\n")
        f.write(f"\nFID: {res['fid']:.4f}\n")
    print(f"  [{title}] PSNR={res['psnr_out']:.4f}+/-{res['psnr_out_std']:.4f} SSIM={res['ssim_out']:.4f} "
          f"LPIPS={res['lpips_out']:.4f} FID={res['fid']:.2f}  {info}", flush=True)

def main():
    mode = ARGS.mode; cfg = Config()
    print("="*70); print(f"PraFormer LOO 1->2 | mode={mode} | GPU {ARGS.gpu} ({torch.cuda.get_device_name(0)})")
    print(f"LOO data: {LOO_DATA_ROOT}\n1->8 ckpt: {SYNTH_CKPT}"); print("="*70, flush=True)
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False
    fid_fn = FrechetInceptionDistance(normalize=False).to(device)
    test_ds = LOODataset('test', augment=False)
    assert len(test_ds) == 1488, len(test_ds)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, num_workers=4, pin_memory=True)

    def load_synth(model):
        ck = torch.load(SYNTH_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"  Loaded Optuna 1->8 checkpoint, epoch {ck['epoch']} (val PSNR {ck['best_psnr']:.4f})", flush=True)
        return ck["epoch"]

    model = HierarchicalRestormer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}", flush=True)

    if mode == "zs":
        out = os.path.join(OUTPUT_BASE, "zero_shot"); os.makedirs(os.path.join(out, "visualization"), exist_ok=True)
        ep = load_synth(model)
        res = evaluate(model, test_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, os.path.join(out, "visualization"), "zero-shot")
        write_summary(out, "Zero-shot", res, {"init": f"Optuna 1->8 checkpoint (epoch {ep})", "training": "none"})

    elif mode == "fs":
        out = os.path.join(OUTPUT_BASE, "few_shot"); os.makedirs(os.path.join(out, "visualization"), exist_ok=True)
        ep = load_synth(model)
        rng = random.Random(SEED)
        tr_all = sorted(glob.glob(os.path.join(LOO_DATA_ROOT, "train", "*.npz")))
        va_all = sorted(glob.glob(os.path.join(LOO_DATA_ROOT, "val", "*.npz")))
        tr = sorted(rng.sample(tr_all, max(1, len(tr_all)//10)))
        va = sorted(rng.sample(va_all, max(1, len(va_all)//10)))
        for name, lst in [("train", tr), ("val", va)]:
            open(os.path.join(out, f"{name}_subset.txt"), "w").write("\n".join(os.path.basename(x) for x in lst))
        tr_loader = DataLoader(LOODataset('train', True, tr), batch_size=2, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        va_loader = DataLoader(LOODataset('val', False, va), batch_size=2, shuffle=False, num_workers=4, pin_memory=True)
        model, tinfo = train_model(model, tr_loader, va_loader, cfg, num_epochs=15, lr=5e-5,
                                   output_dir=out, tag="few-shot", warmup=2, patience=None)
        res = evaluate(model, test_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, os.path.join(out, "visualization"), "few-shot")
        write_summary(out, "Few-shot (10% train / 10% val, 15 epochs)", res,
                      {"init": f"Optuna 1->8 checkpoint (epoch {ep})", "train_slices": len(tr), "val_slices": len(va),
                       "lr": 5e-5, "weight_decay": WEIGHT_DECAY, "grad_accum": GRAD_ACCUM, **tinfo})

    else:
        out = os.path.join(OUTPUT_BASE, "full_train"); os.makedirs(os.path.join(out, "visualization"), exist_ok=True)
        tr_loader = DataLoader(LOODataset('train', True), batch_size=2, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        va_loader = DataLoader(LOODataset('val', False), batch_size=2, shuffle=False, num_workers=4, pin_memory=True)
        print("  Fresh random init (no 1->8 checkpoint)", flush=True)
        model, tinfo = train_model(model, tr_loader, va_loader, cfg, num_epochs=100, lr=LR_TUNED,
                                   output_dir=out, tag="full-train", warmup=5, patience=20)
        res = evaluate(model, test_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, os.path.join(out, "visualization"), "full-train")
        write_summary(out, "Full-train (from scratch, <=100 epochs, patience 20)", res,
                      {"init": "random (from scratch)", "lr": LR_TUNED, "weight_decay": WEIGHT_DECAY,
                       "grad_accum": GRAD_ACCUM, "max_epochs": 100, "patience": 20, **tinfo})
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
