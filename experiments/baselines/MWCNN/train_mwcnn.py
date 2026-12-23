"""
MWCNN — Optuna HP Search + Train + Evaluate on Synthetic 1→8 NSA Dataset
=========================================================================
Trains the MWCNN baseline on the same data as PraFormer,
then evaluates on test set with full metrics + visualizations.

Phase 1: Optuna search with the same protocol as PraFormer
         (experiments/t1_synthetic/optuna_tune_1to8.py): TPE (seed 42, 8 startup trials),
         median pruning, 24 trials x 4 epochs on a random 20% of the 1-8 training pairs,
         objective = best PSNR on the full 1-8 validation set. Trial 0 = the default settings.
Phase 2: full training with the best trial's hyperparameters, then test evaluation.
"""
import os, sys, glob, random, time, json
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import optuna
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
BATCH_SIZE  = 4      # default (Optuna trial 0)
NUM_EPOCHS  = 50
LR          = 2e-4   # default (Optuna trial 0)
WEIGHT_DECAY = 1e-4  # default (Optuna trial 0)
PATIENCE    = 15
# Optuna search (same protocol as PraFormer)
N_TRIALS    = 24
TUNE_EPOCHS = 4
TUNE_FRAC   = 0.20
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
def validate_psnr(model, val_loader, psnr_fn):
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
    return float(np.mean(val_psnrs))


def fit(hp, train_loader, val_loader, num_epochs, trial=None, ckpt_path=None, tag="MWCNN"):
    """Train one MWCNN; returns (model, best_val_psnr, best_epoch).
    With `trial`, reports val PSNR each epoch for median pruning (no early stopping)."""
    model = MWCNN(in_channels=1, n_feats=64).to(device)
    # Loss: L1 + 0.4 (1 - SSIM)
    l1_loss = nn.L1Loss()
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    # Optimizer + scheduler (warm-up, then cosine annealing)
    optimizer = optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    warm = min(WARMUP, max(1, num_epochs - 1))
    ws = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01,
                                      end_factor=1.0, total_iters=warm)
    cs = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs - warm))
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[ws, cs],
                                                 milestones=[warm])
    scaler = torch.amp.GradScaler()
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)

    best_psnr = 0; best_epoch = 0; patience_counter = 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        eloss = 0; n = 0
        t0 = time.time()
        for inputs, targets, scale in tqdm(train_loader,
                desc=f"  {tag} E{epoch}/{num_epochs}", leave=False):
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

        vp = validate_psnr(model, val_loader, psnr_fn)
        print(f"  {tag} E{epoch}: loss={eloss/n:.5f} val_PSNR={vp:.2f} ({time.time()-t0:.0f}s)", flush=True)

        if trial is not None:
            trial.report(vp, epoch)
            if trial.should_prune():
                del model, optimizer; torch.cuda.empty_cache()
                raise optuna.TrialPruned()

        if vp > best_psnr:
            best_psnr = vp; best_epoch = epoch; patience_counter = 0
            if ckpt_path is not None:
                torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                            "best_psnr": best_psnr, "hyperparameters": hp}, ckpt_path)
                print(f"    -> Best model saved (PSNR={best_psnr:.2f})")
        elif trial is None:
            patience_counter += 1
            if patience_counter >= PATIENCE and epoch > 10:
                print(f"    Early stopping at epoch {epoch}")
                break
        torch.cuda.empty_cache()
    return model, best_psnr, best_epoch


def tune(train_ds, val_loader):
    """Optuna search, same protocol as PraFormer; returns the best hyperparameters."""
    rng = np.random.RandomState(SEED)
    idx = np.sort(rng.choice(len(train_ds), int(len(train_ds) * TUNE_FRAC), replace=False))
    tune_ds = Subset(train_ds, idx)
    print(f"  Optuna: {N_TRIALS} trials x {TUNE_EPOCHS} epochs | train subset "
          f"{len(tune_ds)} / {len(train_ds)} | val {len(val_loader.dataset)} (full)", flush=True)

    def objective(trial):
        hp = {"lr": trial.suggest_float("lr", 5e-5, 1e-3, log=True),
              "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
              "batch_size": trial.suggest_categorical("batch_size", [2, 4, 8])}
        loader = DataLoader(tune_ds, batch_size=hp["batch_size"], shuffle=True,
                            num_workers=4, pin_memory=True, drop_last=True)
        model, best_psnr, _ = fit(hp, loader, val_loader, TUNE_EPOCHS, trial=trial,
                                  tag=f"T{trial.number}")
        del model; torch.cuda.empty_cache()
        return best_psnr

    study = optuna.create_study(
        direction="maximize", study_name="mwcnn_hp",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.enqueue_trial({"lr": LR, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE})
    study.optimize(objective, n_trials=N_TRIALS, gc_after_trial=True)
    best = study.best_trial
    with open(os.path.join(OUTPUT_DIR, "optuna_trials.json"), "w") as f:
        json.dump({"best_trial": best.number, "best_val_psnr": best.value, "best_hp": best.params,
                   "trials": [{"number": t.number, "state": str(t.state), "value": t.value,
                               "params": t.params} for t in study.trials]}, f, indent=2)
    print(f"  Best trial #{best.number}: val PSNR={best.value:.4f} {best.params}", flush=True)
    return dict(best.params)


def train():
    print("=" * 70)
    print("MWCNN — Optuna search + training — Synthetic 1→8 NSA")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 70)

    # Data
    train_ds = MRIDataset('train')
    val_ds   = MRIDataset('val')
    test_ds  = MRIDataset('test')
    val_loader   = DataLoader(val_ds, batch_size=4, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=2, shuffle=False,
                              num_workers=4, pin_memory=True)

    # Phase 1: hyperparameter search
    hp = tune(train_ds, val_loader)

    # Phase 2: full training with the selected hyperparameters
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    ckpt_path = os.path.join(CKPT_DIR, "best_model.pth")
    model, best_psnr, best_epoch = fit(hp, train_loader, val_loader, NUM_EPOCHS, ckpt_path=ckpt_path)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  MWCNN params: {n_params:,} ({n_params/1e6:.2f}M)")

    # Load best and evaluate
    print(f"\n{'='*70}")
    print(f"Loading best model (epoch {best_epoch}, val_PSNR={best_psnr:.2f})")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    results = evaluate(model, test_loader, tag="MWCNN")
    results["hyperparameters"] = hp

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    summary = f"""MWCNN — Synthetic 1→8 NSA Results
{'='*60}
  Params: {n_params:,} ({n_params/1e6:.2f}M)
  Hyperparameters (Optuna): {hp}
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
