"""
Optuna hyper-parameter search for PraFormer on the synthetic 1-NSA -> 8-NSA T1 dataset.

* Data: 1-8_pairs_corrected_single/{train,val}. The TEST split is never loaded.
* Architecture is fixed (0.83 M parameters, as in the paper); only training
  hyper-parameters are searched: learning rate, weight decay, edge / SSIM / LPIPS
  loss weights, and gradient accumulation (effective batch = 2 x accum).
* Each trial trains on a fixed random 20 % of the training pairs (seed 42) for
  TRIAL_EPOCHS epochs. The LR schedule is a per-iteration linear warm-up over the
  first 10 % of steps followed by cosine decay to 0. Every epoch it is evaluated on the
  FULL validation set with the same normalisation and metrics as train_final.py.
* Objective: best validation PSNR over the trial's epochs (= the model-selection
  criterion of train_final.py). SSIM / LPIPS are stored as trial attributes.
* Trial 0 is the current configuration (baseline), evaluated under the same budget.
* Study is stored in SQLite, so the search can be resumed.
"""
import os, sys, glob, json, math, random, argparse, time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=1)
parser.add_argument("--n_trials", type=int, default=24)
parser.add_argument("--trial_epochs", type=int, default=4)
parser.add_argument("--train_frac", type=float, default=0.20)
parser.add_argument("--timeout_h", type=float, default=16.0)
parser.add_argument("--out", default="/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Optuna_1to8")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import optuna
from torchmetrics.image import StructuralSimilarityIndexMeasure
import lpips as lpips_lib

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
sys.path.insert(0, MODEL_SRC)
from model.full_model import HierarchicalRestormer
from dwt_utils import SWTProcessor
from losses import AdaptiveBandLoss

DATA_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single"
SEED = 42
BATCH_SIZE = 2
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda")

BASELINE = {"lr": 2e-4, "weight_decay": 1e-4, "edge_w": 0.15, "ssim_w": 0.4,
            "lpips_w": 0.05, "grad_accum": 4}


class MRIDataset(Dataset):  # identical to train_final.py
    def __init__(self, split, augment):
        self.files = sorted(glob.glob(os.path.join(DATA_ROOT, split, "*.npz")))
        self.augment = augment
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        inp = d["input"].astype(np.float32); tgt = d["target"].astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = (inp / scale).clip(0, 1); tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            if random.random() > 0.5: inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5: inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
        return (torch.from_numpy(inp_n[None]), torch.from_numpy(tgt_n[None]),
                torch.tensor(scale, dtype=torch.float32))


train_full = MRIDataset("train", augment=True)
rng = np.random.RandomState(SEED)
train_idx = np.sort(rng.choice(len(train_full), int(len(train_full) * args.train_frac), replace=False))
train_ds = Subset(train_full, train_idx)
val_ds = MRIDataset("val", augment=False)
print(f"train subset: {len(train_ds)} / {len(train_full)} pairs | val: {len(val_ds)} pairs (full)", flush=True)
assert "test" not in train_full.files[0] and len(val_ds) == 2160

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(device)
lpips_metric = lpips_lib.LPIPS(net="alex", verbose=False).to(device).eval()
for p in lpips_metric.parameters(): p.requires_grad = False


class ModelCfg:
    IN_CHANNELS = 1; SWT_LEVEL = 1; NUM_TRANSFORMER_BLOCKS = 4; MID_DIM = 96; DROPOUT = 0.1


def loss_cfg(hp):
    class C:
        DEVICE = "cuda"
        INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
        EPSILON = 1e-6
        EDGE_LOSS_WEIGHT = hp["edge_w"]; IMAGE_L1_WEIGHT = 1.0
        IMAGE_SSIM_WEIGHT = hp["ssim_w"]; IMAGE_LPIPS_WEIGHT = hp["lpips_w"]
    return C


@torch.no_grad()
def validate(model, loader):
    """Same normalisation as train_final.py epoch validation; per-image metrics."""
    model.eval(); ps, ss, lp = [], [], []
    for inp, tgt, sc in loader:
        inp, tgt = inp.to(device), tgt.to(device); sc = sc.view(-1, 1, 1, 1).to(device)
        out = model(inp).float()
        out_phys = (out * sc).clamp(0); tgt_phys = (tgt * sc).clamp(0)
        mx = tgt_phys.flatten(1).max(1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
        o = (out_phys / mx).clamp(0, 1); t = (tgt_phys / mx).clamp(0, 1)
        mse = ((o - t) ** 2).flatten(1).mean(1).clamp(min=1e-12)
        ps.append((10 * torch.log10(1.0 / mse)).cpu())
        ss.append(ssim_metric(o, t).cpu())
        lp.append(lpips_metric(o.repeat(1, 3, 1, 1) * 2 - 1, t.repeat(1, 3, 1, 1) * 2 - 1).flatten().cpu())
    return torch.cat(ps).mean().item(), torch.cat(ss).mean().item(), torch.cat(lp).mean().item()


def objective(trial):
    hp = {
        "lr": trial.suggest_float("lr", 5e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "edge_w": trial.suggest_float("edge_w", 0.0, 0.3),
        "ssim_w": trial.suggest_float("ssim_w", 0.1, 0.8),
        "lpips_w": trial.suggest_float("lpips_w", 0.0, 0.15),
        "grad_accum": trial.suggest_categorical("grad_accum", [2, 4, 8]),
    }
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    g = torch.Generator(); g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
                              pin_memory=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    model = HierarchicalRestormer(ModelCfg).to(device)
    criterion = AdaptiveBandLoss(loss_cfg(hp)).to(device)
    swt_target = SWTProcessor(level=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    steps_per_epoch = math.ceil(len(train_loader) / hp["grad_accum"])
    total = steps_per_epoch * args.trial_epochs; warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (0.01 + 0.99 * s / warm) if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler()

    best = (-1.0, None, None, 0)
    t0 = time.time()
    for epoch in range(1, args.trial_epochs + 1):
        model.train(); band_sum = {k: 0.0 for k in ("LL", "LH", "HL", "HH")}; n = 0
        opt.zero_grad()
        for bi, (inp, tgt, _) in enumerate(train_loader):
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda"):
                out, pred_bands, _ = model(inp, return_bands=True)
                with torch.no_grad():
                    tgt_bands, _ = swt_target.forward_transform(tgt)
                loss, parts = criterion(pred_bands, tgt_bands, pred_image=out, target_image=tgt)
                loss = loss / hp["grad_accum"]
            if not torch.isfinite(loss):
                raise optuna.TrialPruned("non-finite loss")
            scaler.scale(loss).backward()
            if (bi + 1) % hp["grad_accum"] == 0 or (bi + 1) == len(train_loader):
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            for k in band_sum: band_sum[k] += parts[k].item()
            n += 1
        criterion.update_weights({k: v / n for k, v in band_sum.items()})
        psnr, ssim, lp = validate(model, val_loader)
        print(f"  trial {trial.number} ep {epoch}: val PSNR {psnr:.4f} SSIM {ssim:.4f} LPIPS {lp:.4f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        if psnr > best[0]: best = (psnr, ssim, lp, epoch)
        trial.report(psnr, epoch)
        if trial.should_prune():
            trial.set_user_attr("val_ssim", best[1]); trial.set_user_attr("val_lpips", best[2])
            raise optuna.TrialPruned()
    trial.set_user_attr("val_ssim", best[1]); trial.set_user_attr("val_lpips", best[2])
    trial.set_user_attr("best_epoch", best[3])
    del model; torch.cuda.empty_cache()
    return best[0]


storage = f"sqlite:///{args.out}/study.db"
study = optuna.create_study(
    study_name="praformer_1to8", storage=storage, load_if_exists=True, direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
if len(study.trials) == 0:
    study.enqueue_trial(BASELINE)
remaining = args.n_trials - len([t for t in study.trials if t.state.is_finished()])
study.optimize(objective, n_trials=max(0, remaining), timeout=args.timeout_h * 3600,
               gc_after_trial=True)

# ── Summary ──────────────────────────────────────────────────────────────────
done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
base = next((t for t in done if all(abs(t.params[k] - BASELINE[k]) < 1e-12 for k in BASELINE)), None)
best = study.best_trial
rows = sorted(done, key=lambda t: -t.value)
with open(os.path.join(args.out, "summary.txt"), "w") as f:
    f.write(f"Optuna search on 1-8_pairs_corrected_single (train {args.train_frac:.0%} subset, full val)\n")
    f.write(f"trial budget: {args.trial_epochs} epochs | trials: {len(study.trials)} "
            f"(complete {len(done)}, pruned {sum(t.state==optuna.trial.TrialState.PRUNED for t in study.trials)})\n")
    f.write("objective: best val PSNR\n\n")
    f.write(f"{'#':>3} {'valPSNR':>8} {'SSIM':>7} {'LPIPS':>7}  params\n")
    for t in rows:
        f.write(f"{t.number:>3} {t.value:8.4f} {t.user_attrs.get('val_ssim',0):7.4f} "
                f"{t.user_attrs.get('val_lpips',0):7.4f}  {json.dumps(t.params)}\n")
    f.write(f"\nBASELINE trial: {base.number if base else 'n/a'}  val PSNR {base.value if base else float('nan'):.4f}\n")
    f.write(f"BEST trial: {best.number}  val PSNR {best.value:.4f}\n{json.dumps(best.params, indent=2)}\n")
result = {"best_params": best.params, "best_value": best.value, "best_trial": best.number,
          "baseline_value": base.value if base else None,
          "changed": (base is None) or (best.number != base.number)}
json.dump(result, open(os.path.join(args.out, "best_params.json"), "w"), indent=2)
print(open(os.path.join(args.out, "summary.txt")).read(), flush=True)
