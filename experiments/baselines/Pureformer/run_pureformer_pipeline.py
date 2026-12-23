#!/usr/bin/env python3
"""
Pureformer — Optuna HP Search + Full Training + Evaluation
==========================================================
Competing method pipeline on GPU 0.
  Phase 1: Baseline → Phase 2: Optuna (24 trials, 4 epochs, 20% subset)
  Phase 3: Full training (50 epochs, patience=20)
  Phase 4: Evaluation on val + test (PSNR/SSIM/LPIPS/FID)
"""
import os, sys, glob, random, time, json, datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchmetrics.image import (PeakSignalNoiseRatio,
                                 StructuralSimilarityIndexMeasure,
                                 FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

MODEL_SRC    = "/home/B24CM1068/Vinamra_and_Parneeka/competing_methods/Pureformer"
DATA_ROOT    = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single"
OUTPUT_ROOT  = "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/Pureformer"

CKPT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints")
VIS_TRAIN = os.path.join(OUTPUT_ROOT, "visualization")
VAL_DIR = os.path.join(OUTPUT_ROOT, "val")
VAL_VIS = os.path.join(VAL_DIR, "visualization")
TEST_DIR = os.path.join(OUTPUT_ROOT, "test")
TEST_VIS = os.path.join(TEST_DIR, "visualization")
HP_DIR = os.path.join(OUTPUT_ROOT, "hp_tuning")
LOG_DIR = os.path.join(OUTPUT_ROOT, "logs")

for d in [CKPT_DIR, VIS_TRAIN, VAL_DIR, VAL_VIS, TEST_DIR, TEST_VIS, HP_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)
from pureformer_arch import Pureformer

SEED = 42
GPU_ID = 0
# Same Optuna protocol as PraFormer (experiments/t1_synthetic/optuna_tune_1to8.py):
# TPE (seed 42, 8 startup trials), median pruning, 24 trials x 4 epochs on a random 20% of
# the 1-8 training pairs, objective = best PSNR on the full 1-8 validation set.
TUNE_EPOCHS = 4; TUNE_FRAC = 0.20; N_TRIALS = 24; PATIENCE_TUNE = 6
NUM_EPOCHS = 50; PATIENCE = 20; VIS_EVERY = 5; NUM_VIS_EVAL = 10

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"[{datetime.datetime.now()}] Pureformer pipeline on GPU {GPU_ID}")
if torch.cuda.is_available(): print(f"  Device: {torch.cuda.get_device_name(0)}")

class MRIDataset(Dataset):
    def __init__(self, split='train'):
        self.data_dir = os.path.join(DATA_ROOT, split)
        self.files = sorted(glob.glob(os.path.join(self.data_dir, "*.npz")))
        self.augment = (split == 'train')
        print(f"  {split}: {len(self.files)} files")
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data.get('input', data.get('low_nsa')).astype(np.float32)
        tgt = data.get('target', data.get('high_nsa')).astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = (inp / scale).clip(0, 1); tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            if random.random() > 0.5: inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5: inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
        if inp_n.ndim == 2: inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return torch.from_numpy(inp_n), torch.from_numpy(tgt_n), torch.tensor(scale, dtype=torch.float32)

def make_composite(inp_np, tgt_np, out_np, psnr_v, ssim_v, lpips_v, title=""):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
    for ax in axes: ax.set_facecolor('#1a1a2e')
    def norm(a): lo,hi=a.min(),a.max(); return (a-lo)/(hi-lo+1e-8)
    for ax,(img,lbl) in zip(axes,[(norm(inp_np),"Input (1-NSA)"),(norm(tgt_np),"Target (8-NSA)"),(norm(out_np),"Generated Output")]):
        ax.imshow(img, cmap='gray'); ax.set_title(lbl, color='white', fontsize=12, fontweight='bold', pad=8); ax.axis('off')
    fig.text(0.5, 0.95, f"PSNR: {psnr_v:.2f} dB  |  SSIM: {ssim_v:.4f}  |  LPIPS: {lpips_v:.4f}",
             ha='center', va='center', color='#e0e0ff', fontsize=13, fontfamily='monospace', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#252545', edgecolor='#8080c0', linewidth=1.5))
    if title: fig.text(0.5, 0.02, title, ha='center', va='center', color='#a0a0c0', fontsize=10)
    plt.tight_layout(rect=[0, 0.04, 1, 0.92]); return fig

@torch.no_grad()
def validate_model(model, val_loader, psnr_fn, ssim_fn, lpips_fn):
    model.eval(); psnrs, ssims, lpipses = [], [], []
    for inp, tgt, sc in val_loader:
        inp, tgt = inp.to(device), tgt.to(device); sc_v = sc.view(-1,1,1,1).to(device)
        out = model(inp); out_p = (out*sc_v).clamp(0); tgt_p = (tgt*sc_v).clamp(0)
        mx = tgt_p.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n = (out_p/mx).clamp(0,1); t_n = (tgt_p/mx).clamp(0,1)
        for b in range(inp.shape[0]):
            psnrs.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())
            ssims.append(ssim_fn(o_n[b:b+1], t_n[b:b+1]).item())
            o3=o_n[b:b+1].float().repeat(1,3,1,1)*2-1; t3=t_n[b:b+1].float().repeat(1,3,1,1)*2-1
            lpipses.append(lpips_fn(o3,t3).mean().item())
    return {"psnr":float(np.mean(psnrs)),"ssim":float(np.mean(ssims)),"lpips":float(np.mean(lpipses))}

def run_trial(hp, train_loader, val_loader, psnr_fn, ssim_fn, lpips_fn, trial=None, label=""):
    model = Pureformer(inp_channels=1, out_channels=1, dim=hp.get("dim",32),
                       num_blocks=hp.get("num_blocks",[4,6,6,8]), num_refinement_blocks=hp.get("num_refinement_blocks",4),
                       heads=hp.get("heads",[1,2,4,8]), ffn_expansion_factor=hp.get("ffn_expansion_factor",2.66),
                       bias=False, LayerNorm_type='WithBias').to(device)
    optimizer = optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay",1e-4))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TUNE_EPOCHS)
    l1_fn = nn.L1Loss(); scaler = torch.amp.GradScaler()
    best_psnr = 0.0; best_metrics = {}; patience_ctr = 0
    for epoch in range(1, TUNE_EPOCHS + 1):
        model.train(); eloss = 0; n = 0
        for inputs, targets, _ in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(inputs); loss = l1_fn(outputs, targets)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            eloss += loss.item(); n += 1
        scheduler.step(); torch.cuda.empty_cache()
        metrics = validate_model(model, val_loader, psnr_fn, ssim_fn, lpips_fn)
        val_psnr = metrics["psnr"]
        print(f"  [{label}] E{epoch}/{TUNE_EPOCHS} loss={eloss/n:.5f} val_PSNR={val_psnr:.2f} val_SSIM={metrics['ssim']:.4f} val_LPIPS={metrics['lpips']:.4f}", flush=True)
        if trial is not None:
            trial.report(val_psnr, epoch)
            if trial.should_prune(): print(f"  [{label}] PRUNED at epoch {epoch}", flush=True); raise optuna.TrialPruned()
        if val_psnr > best_psnr: best_psnr = val_psnr; best_metrics = metrics.copy(); best_metrics["best_epoch"] = epoch; patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE_TUNE and epoch > 4: print(f"  [{label}] Early stop at epoch {epoch}", flush=True); break
    del model, optimizer, scheduler, scaler; torch.cuda.empty_cache()
    return best_psnr, best_metrics

def create_objective(train_subset, val_loader, psnr_fn, ssim_fn, lpips_fn):
    def objective(trial):
        hp = {
            "lr": trial.suggest_float("lr", 5e-5, 5e-4, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16]),
            "dim": trial.suggest_categorical("dim", [32, 48]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            "ffn_expansion_factor": trial.suggest_float("ffn_expansion_factor", 2.0, 3.0),
            "num_blocks": [4,6,6,8], "num_refinement_blocks": 4, "heads": [1,2,4,8],
        }
        bs = hp["batch_size"]
        trial_loader = DataLoader(train_subset, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        label = f"T{trial.number}"
        print(f"\n{'='*60}\n  Trial {trial.number}: lr={hp['lr']:.6f} bs={bs} dim={hp['dim']} wd={hp['weight_decay']:.6f} ffn={hp['ffn_expansion_factor']:.2f}", flush=True)
        try:
            best_psnr, _ = run_trial(hp, trial_loader, val_loader, psnr_fn, ssim_fn, lpips_fn, trial=trial, label=label)
        except (torch.cuda.OutOfMemoryError, ValueError, RuntimeError) as e:
            print(f"  [{label}] Error: {type(e).__name__}: {e} — skipping", flush=True); torch.cuda.empty_cache(); raise optuna.TrialPruned()
        return best_psnr
    return objective

@torch.no_grad()
def evaluate_split(model, loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, vis_dir, split_name, n_vis=10):
    model.eval(); fid_fn.reset()
    psnr_in,psnr_out,ssim_in,ssim_out,lpips_in,lpips_out = [],[],[],[],[],[]
    vis_count = 0; total = len(loader.dataset)
    vis_indices = set(random.sample(range(min(total,500)), min(n_vis, total))); sample_idx = 0
    for inp, tgt, sc in tqdm(loader, desc=f"  Eval [{split_name}]"):
        inp, tgt = inp.to(device), tgt.to(device); sc_v = sc.view(-1,1,1,1).to(device)
        out = model(inp)
        out_p=(out*sc_v).clamp(0); tgt_p=(tgt*sc_v).clamp(0); inp_p=(inp*sc_v).clamp(0)
        mx = tgt_p.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n=(out_p/mx).clamp(0,1); i_n=(inp_p/mx).clamp(0,1); t_n=(tgt_p/mx).clamp(0,1)
        fid_fn.update((o_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8), real=False)
        fid_fn.update((t_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8), real=True)
        for b in range(inp.shape[0]):
            p_in=psnr_fn(i_n[b:b+1],t_n[b:b+1]).item(); p_out=psnr_fn(o_n[b:b+1],t_n[b:b+1]).item()
            s_in=ssim_fn(i_n[b:b+1],t_n[b:b+1]).item(); s_out=ssim_fn(o_n[b:b+1],t_n[b:b+1]).item()
            i3=i_n[b:b+1].float().repeat(1,3,1,1)*2-1; o3=o_n[b:b+1].float().repeat(1,3,1,1)*2-1; t3=t_n[b:b+1].float().repeat(1,3,1,1)*2-1
            lp_in=lpips_fn(i3,t3).mean().item(); lp_out=lpips_fn(o3,t3).mean().item()
            psnr_in.append(p_in); psnr_out.append(p_out); ssim_in.append(s_in); ssim_out.append(s_out)
            lpips_in.append(lp_in); lpips_out.append(lp_out)
            if sample_idx in vis_indices and vis_dir:
                vis_count += 1
                fig = make_composite(i_n[b,0].cpu().numpy(), t_n[b,0].cpu().numpy(), o_n[b,0].cpu().numpy(), p_out, s_out, lp_out, title=f"Pureformer — {split_name.capitalize()} Sample {vis_count}")
                fig.savefig(os.path.join(vis_dir, f"vis_{vis_count:02d}.png"), dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)
            sample_idx += 1
    fid_score = fid_fn.compute().item()
    return {"psnr_in":np.mean(psnr_in),"psnr_out":np.mean(psnr_out),"ssim_in":np.mean(ssim_in),"ssim_out":np.mean(ssim_out),
            "lpips_in":np.mean(lpips_in),"lpips_out":np.mean(lpips_out),"fid":fid_score,
            "psnr_in_std":np.std(psnr_in),"psnr_out_std":np.std(psnr_out),"ssim_in_std":np.std(ssim_in),"ssim_out_std":np.std(ssim_out),
            "lpips_in_std":np.std(lpips_in),"lpips_out_std":np.std(lpips_out),"n_samples":len(psnr_out)}

def write_eval_summary(path, split, results, hp_info=""):
    with open(path, "w") as f:
        f.write(f"Pureformer -- {split} Evaluation\n{'='*60}\n")
        if hp_info: f.write(hp_info + "\n\n")
        f.write(f"Samples: {results.get('n_samples','?')}\n\n")
        f.write(f"{'Metric':<16} {'Input':>20} {'Output':>20}\n{'-'*60}\n")
        for m,label in [("psnr","PSNR (dB)"),("ssim","SSIM"),("lpips","LPIPS")]:
            f.write(f"{label:<16} {results[f'{m}_in']:.4f} +/- {results[f'{m}_in_std']:.4f}   {results[f'{m}_out']:.4f} +/- {results[f'{m}_out_std']:.4f}\n")
        f.write(f"\nFID:            {results['fid']:.4f}\n")

def main():
    start_time = time.time()
    print("="*70); print("  Pureformer (CVPR 2024 / NTIRE 2025) — Full Pipeline")
    print(f"  HP Tuning → Training (50 epochs, patience=20) → Evaluation")
    print(f"  Output: {OUTPUT_ROOT}"); print("="*70, flush=True)

    full_train_ds = MRIDataset('train'); val_ds = MRIDataset('val'); test_ds = MRIDataset('test')
    rng = np.random.RandomState(SEED)
    subset_idx = np.sort(rng.choice(len(full_train_ds), size=int(len(full_train_ds) * TUNE_FRAC),
                                      replace=False)).tolist()
    train_subset = Subset(full_train_ds, subset_idx)
    print(f"  HP tuning subset: {len(train_subset)} / {len(full_train_ds)}")
    tune_loader = DataLoader(train_subset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False

    # PHASE 1: BASELINE
    baseline_hp = {"lr": 2e-4, "batch_size": 4, "dim": 32, "weight_decay": 1e-4, "ffn_expansion_factor": 2.66,
                   "num_blocks": [4,6,6,8], "num_refinement_blocks": 4, "heads": [1,2,4,8]}
    baseline_file = os.path.join(HP_DIR, "baseline_results.json")
    if os.path.exists(baseline_file):
        print(f"\n  PHASE 1: Baseline already exists — loading", flush=True)
        with open(baseline_file) as f: bl = json.load(f)
        baseline_psnr = bl["best_val_psnr"]; baseline_metrics = bl["metrics"]
    else:
        print(f"\n{'='*70}\n  PHASE 1: Baseline (default HP)\n{'='*70}", flush=True)
        baseline_psnr, baseline_metrics = run_trial(baseline_hp, tune_loader, val_loader, psnr_fn, ssim_fn, lpips_fn, label="BASELINE")
        with open(baseline_file, "w") as f: json.dump({"hyperparameters": baseline_hp, "metrics": baseline_metrics, "best_val_psnr": baseline_psnr}, f, indent=2, default=str)
    print(f"\n  BASELINE: PSNR={baseline_psnr:.4f}  SSIM={baseline_metrics.get('ssim',0):.4f}  LPIPS={baseline_metrics.get('lpips',0):.4f}", flush=True)

    # PHASE 2: OPTUNA
    print(f"\n{'='*70}\n  PHASE 2: Optuna TPE Search ({N_TRIALS} trials)\n{'='*70}", flush=True)
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED, n_startup_trials=8), pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=1), study_name="pureformer_hp")
    study.enqueue_trial({"lr": 2e-4, "batch_size": 4, "dim": 32, "weight_decay": 1e-4, "ffn_expansion_factor": 2.66})
    objective = create_objective(train_subset, val_loader, psnr_fn, ssim_fn, lpips_fn)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_trial = study.best_trial; best_hp = best_trial.params.copy()
    best_hp["num_blocks"] = [4,6,6,8]; best_hp["num_refinement_blocks"] = 4; best_hp["heads"] = [1,2,4,8]
    print(f"\n{'='*70}\n  BEST TRIAL: #{best_trial.number} — PSNR={best_trial.value:.4f}")
    for k,v in best_hp.items(): print(f"    {k}: {v}")
    print("="*70, flush=True)
    with open(os.path.join(HP_DIR, "best_hp.json"), "w") as f: json.dump({"best_trial": best_trial.number, "best_val_psnr": best_trial.value, "hyperparameters": best_hp, "baseline_psnr": baseline_psnr}, f, indent=2, default=str)
    with open(os.path.join(HP_DIR, "all_trials.json"), "w") as f: json.dump([{"number":t.number,"value":t.value,"state":str(t.state),"params":t.params} for t in study.trials], f, indent=2, default=str)

    # PHASE 3: FULL TRAINING
    print(f"\n{'='*70}\n  PHASE 3: Full Training ({NUM_EPOCHS} epochs, patience={PATIENCE})\n{'='*70}", flush=True)
    batch_size = best_hp.get("batch_size", 8)
    train_loader = DataLoader(full_train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    model = Pureformer(inp_channels=1, out_channels=1, dim=best_hp.get("dim",32),
                       num_blocks=best_hp["num_blocks"], num_refinement_blocks=best_hp["num_refinement_blocks"],
                       heads=best_hp["heads"], ffn_expansion_factor=best_hp.get("ffn_expansion_factor",2.66),
                       bias=False, LayerNorm_type='WithBias').to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    with open(os.path.join(OUTPUT_ROOT, "hyperparameters_used.json"), "w") as f: json.dump(best_hp, f, indent=2, default=str)
    optimizer = optim.AdamW(model.parameters(), lr=best_hp["lr"], weight_decay=best_hp.get("weight_decay",1e-4))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    l1_fn = nn.L1Loss(); scaler = torch.amp.GradScaler()
    best_psnr=0; best_epoch=0; patience_counter=0; history=[]; best_ssim=0; best_lpips=1.0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train(); eloss=0; n=0; t0=time.time()
        for inputs, targets, _ in tqdm(train_loader, desc=f"E{epoch}/{NUM_EPOCHS}", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda'): outputs = model(inputs); loss = l1_fn(outputs, targets)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            eloss += loss.item(); n += 1
        scheduler.step(); torch.cuda.empty_cache()
        metrics = validate_model(model, val_loader, psnr_fn, ssim_fn, lpips_fn)
        ep_psnr=metrics["psnr"]; ep_ssim=metrics["ssim"]; ep_lpips=metrics["lpips"]; elapsed=time.time()-t0
        print(f"  E{epoch}: loss={eloss/n:.5f}  val_PSNR={ep_psnr:.2f}  val_SSIM={ep_ssim:.4f}  val_LPIPS={ep_lpips:.4f}  ({elapsed:.0f}s)", flush=True)
        history.append({"epoch":epoch,"loss":round(eloss/n,6),"val_psnr":round(ep_psnr,4),"val_ssim":round(ep_ssim,6),"val_lpips":round(ep_lpips,6)})
        if ep_psnr > best_psnr:
            best_psnr=ep_psnr; best_ssim=ep_ssim; best_lpips=ep_lpips; best_epoch=epoch; patience_counter=0
            torch.save({"epoch":epoch,"state_dict":model.state_dict(),"best_psnr":best_psnr,"hyperparameters":best_hp}, os.path.join(CKPT_DIR,"best_model.pth"))
            print(f"  -> Best model (PSNR={best_psnr:.2f})", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE: print(f"\n  Early stopping at epoch {epoch}", flush=True); break
        if epoch % VIS_EVERY == 0:
            model.eval()
            with torch.no_grad():
                inp_v,tgt_v,sc_v = next(iter(val_loader)); inp_v,tgt_v = inp_v.to(device),tgt_v.to(device); sc_vv=sc_v.view(-1,1,1,1).to(device)
                out_v=model(inp_v); out_p=(out_v*sc_vv).clamp(0); tgt_p=(tgt_v*sc_vv).clamp(0); inp_p=(inp_v*sc_vv).clamp(0)
                mx=tgt_p.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6); b=0
                o_n=(out_p[b:b+1]/mx[b:b+1]).clamp(0,1); i_n=(inp_p[b:b+1]/mx[b:b+1]).clamp(0,1); t_n=(tgt_p[b:b+1]/mx[b:b+1]).clamp(0,1)
                p=psnr_fn(o_n,t_n).item(); s=ssim_fn(o_n,t_n).item()
                o3=o_n.repeat(1,3,1,1)*2-1; t3=t_n.repeat(1,3,1,1)*2-1; lp=lpips_fn(o3,t3).mean().item()
                fig=make_composite(i_n[0,0].cpu().numpy(),t_n[0,0].cpu().numpy(),o_n[0,0].cpu().numpy(),p,s,lp,title=f"Pureformer — Epoch {epoch}")
                fig.savefig(os.path.join(VIS_TRAIN,f"epoch_{epoch:03d}.png"),dpi=150,facecolor=fig.get_facecolor()); plt.close(fig)
        torch.cuda.empty_cache()

    summary_path = os.path.join(OUTPUT_ROOT, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Pureformer -- Training Summary\n{'='*60}\nParameters: {n_params:,} ({n_params/1e6:.2f}M)\nTotal epochs: {len(history)}/{NUM_EPOCHS}\nBest epoch: {best_epoch}\n")
        if len(history)<NUM_EPOCHS: f.write(f"Early stopped: Yes (patience={PATIENCE})\n")
        f.write(f"\nBest Val PSNR: {best_psnr:.4f} dB\nBest Val SSIM: {best_ssim:.6f}\nBest Val LPIPS: {best_lpips:.6f}\n\nHyperparameters:\n{json.dumps(best_hp, indent=2, default=str)}\n\nEpoch,Loss,ValPSNR,ValSSIM,ValLPIPS\n")
        for h in history: f.write(f"{h['epoch']},{h['loss']:.6f},{h['val_psnr']:.4f},{h['val_ssim']:.6f},{h['val_lpips']:.6f}\n")
    with open(os.path.join(OUTPUT_ROOT, "train_history.json"), "w") as f: json.dump(history, f, indent=2)

    # PHASE 4: EVALUATION
    ckpt = torch.load(os.path.join(CKPT_DIR,"best_model.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"]); torch.cuda.empty_cache()
    fid_fn = FrechetInceptionDistance(normalize=False).to(device)
    hp_info = f"Best epoch: {ckpt['epoch']}  |  Params: {n_params/1e6:.2f}M"

    print(f"\n{'='*65}\n  VALIDATION EVALUATION\n{'='*65}", flush=True); fid_fn.reset()
    val_results = evaluate_split(model, val_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, vis_dir=VAL_VIS, split_name="val", n_vis=NUM_VIS_EVAL)
    write_eval_summary(os.path.join(VAL_DIR, "summary.txt"), "Validation", val_results, hp_info)
    with open(os.path.join(VAL_DIR, "results.json"), "w") as f: json.dump({k:float(v) for k,v in val_results.items()}, f, indent=2)
    print(f"  Val  PSNR={val_results['psnr_out']:.4f}  SSIM={val_results['ssim_out']:.4f}  LPIPS={val_results['lpips_out']:.4f}  FID={val_results['fid']:.4f}", flush=True)

    print(f"\n{'='*65}\n  TEST EVALUATION\n{'='*65}", flush=True); torch.cuda.empty_cache(); fid_fn.reset()
    test_results = evaluate_split(model, test_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, vis_dir=TEST_VIS, split_name="test", n_vis=NUM_VIS_EVAL)
    write_eval_summary(os.path.join(TEST_DIR, "summary.txt"), "Test", test_results, hp_info)
    with open(os.path.join(TEST_DIR, "results.json"), "w") as f: json.dump({k:float(v) for k,v in test_results.items()}, f, indent=2)
    print(f"  Test PSNR={test_results['psnr_out']:.4f}  SSIM={test_results['ssim_out']:.4f}  LPIPS={test_results['lpips_out']:.4f}  FID={test_results['fid']:.4f}", flush=True)

    total_time = time.time() - start_time
    print(f"\n{'='*65}\n  Pureformer COMPLETE ({total_time/3600:.1f} hours)\n  Output: {OUTPUT_ROOT}\n{'='*65}", flush=True)

if __name__ == "__main__":
    main()
