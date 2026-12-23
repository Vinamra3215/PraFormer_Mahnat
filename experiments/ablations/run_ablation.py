import os, sys, glob, random, time, argparse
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

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

from ablation_models import ABLATION_MODELS, ABLATION_NAMES
from dwt_utils import SWTProcessor
from losses import AdaptiveBandLoss          # the Full Model's loss (adaptive band weights)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_setup as P                       # shared Optuna-selected hyperparameters

T1_DATA = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single"
ABLATION_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/Generalizations/Ablation_Study"

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


class ModelConfig:
    BASE_DIR = MODEL_SRC
    DEVICE = "cuda"
    IN_CHANNELS = 1
    SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4
    MID_DIM = 96
    DROPOUT = 0.1
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6
    EDGE_LOSS_WEIGHT = P.EDGE_LOSS_WEIGHT
    IMAGE_L1_WEIGHT = P.IMAGE_L1_WEIGHT
    IMAGE_SSIM_WEIGHT = P.IMAGE_SSIM_WEIGHT
    IMAGE_LPIPS_WEIGHT = P.IMAGE_LPIPS_WEIGHT
    WARMUP_EPOCHS = P.WARMUP_EPOCHS


class MRIDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.augment = augment
        self.files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        print(f"  Dataset: {data_dir} -> {len(self.files)} files")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        inp = data.get('input', data.get('low_nsa')).astype(np.float32)
        tgt = data.get('target', data.get('high_nsa')).astype(np.float32)
        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = (inp / scale).clip(0, 1)
        tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            inp_n, tgt_n = P.random_flips(inp_n, tgt_n)
        if inp_n.ndim == 2:
            inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return (torch.from_numpy(inp_n), torch.from_numpy(tgt_n),
                torch.tensor(scale, dtype=torch.float32))


def _save_vis(inp, tgt, out, p_in, p_out, s_out, lp_out, split, num, vis_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
    for ax in axes: ax.set_facecolor('#1a1a2e')
    panels = [
        (inp, f"Input\nPSNR={p_in:.2f}"),
        (tgt, "Target (8-NSA)"),
        (out, f"Output\nPSNR={p_out:.2f} | SSIM={s_out:.4f}"),
    ]
    for ax, (img, lbl) in zip(axes, panels):
        ax.imshow(img, cmap='gray')
        ax.set_title(lbl, color='white', fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')
    fig.suptitle(f"Restormer_SWT Ablation -- {split} Sample {num}",
                color='#e0e0ff', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(vis_dir, f"vis_{num:02d}.png"),
                dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.no_grad()
def evaluate(model, loader, device, split_name, vis_dir, n_vis=10):
    model.eval()
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    fid_fn = FrechetInceptionDistance(normalize=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False
    fid_fn.reset()

    psnr_in, psnr_out, ssim_in, ssim_out, lpips_in, lpips_out = [],[],[],[],[],[]
    os.makedirs(vis_dir, exist_ok=True)

    vis_indices = set(random.sample(range(min(len(loader.dataset), 500)),
                                     min(n_vis, len(loader.dataset))))
    sample_idx = 0; vis_count = 0

    for inp, tgt, scale in tqdm(loader, desc=f"  Eval {split_name}"):
        inp, tgt = inp.to(device), tgt.to(device)
        scale_v = scale.view(-1,1,1,1).to(device)

        with torch.amp.autocast(device_type='cuda'):
            out = model(inp)

        out_phys = (out * scale_v).clamp(0)
        tgt_phys = (tgt * scale_v).clamp(0)
        inp_phys = (inp * scale_v).clamp(0)
        mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n = (out_phys/mx).clamp(0,1)
        i_n = (inp_phys/mx).clamp(0,1)
        t_n = (tgt_phys/mx).clamp(0,1)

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

            if sample_idx in vis_indices:
                vis_count += 1
                _save_vis(i_n[b,0].cpu().numpy(), t_n[b,0].cpu().numpy(),
                          o_n[b,0].cpu().numpy(), p_in, p_out, s_out, lp_out,
                          split_name, vis_count, vis_dir)
            sample_idx += 1

    fid_score = fid_fn.compute().item()
    return {
        "psnr_in": np.mean(psnr_in), "psnr_out": np.mean(psnr_out),
        "ssim_in": np.mean(ssim_in), "ssim_out": np.mean(ssim_out),
        "lpips_in": np.mean(lpips_in), "lpips_out": np.mean(lpips_out),
        "fid": fid_score,
        "psnr_in_std": np.std(psnr_in), "psnr_out_std": np.std(psnr_out),
        "ssim_in_std": np.std(ssim_in), "ssim_out_std": np.std(ssim_out),
        "lpips_in_std": np.std(lpips_in), "lpips_out_std": np.std(lpips_out),
        "n_samples": len(psnr_out),
    }


def write_eval_summary(path, name, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"Restormer_SWT Ablation -- {name} Evaluation\n{'='*60}\n\n")
        f.write(f"{'Metric':<16} {'Input':<24} {'Output':<24}\n")
        f.write(f"{'-'*64}\n")
        for m, label in [("psnr","PSNR (dB)"), ("ssim","SSIM"), ("lpips","LPIPS")]:
            f.write(f"{label:<16} {results[f'{m}_in']:.4f} +/- {results[f'{m}_in_std']:.4f}   "
                    f"{results[f'{m}_out']:.4f} +/- {results[f'{m}_out_std']:.4f}\n")
        f.write(f"\nFID:            {results['fid']:.4f}\n")
        f.write(f"Samples:        {results['n_samples']}\n")
    print(f"  -> {path}")


def train_ablation(variant_key, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = torch.device("cuda")
    cfg = ModelConfig()

    variant_name = ABLATION_NAMES[variant_key]
    output_dir = os.path.join(ABLATION_ROOT, variant_key)
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "visualizations"), exist_ok=True)

    print("=" * 65)
    print(f"ABLATION: {variant_name} ({variant_key})")
    print(f"Output: {output_dir}")
    print(f"GPU: {gpu} ({torch.cuda.get_device_name(0)})")
    print("=" * 65)

    model_cls = ABLATION_MODELS[variant_key]
    model = model_cls(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} ({n_params/1e6:.2f}M)")

    P.apply_to_config(cfg)
    train_ds = MRIDataset(os.path.join(T1_DATA, "train"), augment=True)
    val_ds = MRIDataset(os.path.join(T1_DATA, "val"))
    train_loader = DataLoader(train_ds, batch_size=P.BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=P.BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Identical shared setup (shared_setup.py) for every variant; adaptive band weighting is kept.
    optimizer, scheduler = P.make_optimizer_and_scheduler(model)
    criterion = AdaptiveBandLoss(cfg).to(device)
    swt_target = SWTProcessor(level=cfg.SWT_LEVEL).to(device)
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    scaler = torch.amp.GradScaler('cuda')

    best_psnr = -1.0
    best_epoch = 0
    patience_counter = 0
    summary_lines = []

    for epoch in range(1, P.NUM_EPOCHS + 1):
        avg_loss = P.train_one_epoch(model, train_loader, criterion, swt_target, optimizer,
                                     scaler, device, uses_bands=True, adaptive_weights=True,
                                     desc=f"Epoch {epoch}/{P.NUM_EPOCHS}")
        scheduler.step()
        vp = P.validation_psnr(model, val_loader, psnr_fn, device)
        line = (f"Epoch {epoch:3d} | Loss={avg_loss:.4f} | PSNR={vp:.2f} | "
                f"LR={optimizer.param_groups[0]['lr']:.2e}")
        print(line, flush=True)
        summary_lines.append(line)

        if vp > best_psnr:
            best_psnr = vp
            best_epoch = epoch
            patience_counter = 0
            ckpt = {"epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "best_psnr": best_psnr,
                    "band_weights": dict(criterion.weights)}
            torch.save(ckpt, os.path.join(output_dir, "checkpoints", "best_model.pth"))
            print(f"  -> Best model saved (PSNR={best_psnr:.2f})")
        else:
            patience_counter += 1
            if P.should_stop(patience_counter, epoch):
                print(f"  Early stopping at epoch {epoch}")
                break
        torch.cuda.empty_cache()

    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write(f"Restormer_SWT Ablation -- {variant_name}\n{'='*60}\n")
        f.write(f"Params: {n_params:,} ({n_params/1e6:.2f}M)\n")
        f.write(f"Best Epoch: {best_epoch} | Best Val PSNR: {best_psnr:.4f}\n\n")
        for line in summary_lines:
            f.write(line + "\n")

    print(f"\nTraining done. Loading best checkpoint for evaluation...")
    ckpt = torch.load(os.path.join(output_dir, "checkpoints", "best_model.pth"),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    for split in ["val", "test"]:
        ds = MRIDataset(os.path.join(T1_DATA, split))
        loader = DataLoader(ds, batch_size=P.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
        eval_dir = os.path.join(output_dir, "evaluation", split)
        vis_dir = os.path.join(eval_dir, "visualizations")
        results = evaluate(model, loader, device, f"{variant_key}_{split}", vis_dir)
        write_eval_summary(os.path.join(eval_dir, "summary.txt"),
                           f"{variant_name} {split.capitalize()}", results)
        print(f"  {split}: PSNR={results['psnr_out']:.4f}  SSIM={results['ssim_out']:.4f}  "
              f"LPIPS={results['lpips_out']:.4f}  FID={results['fid']:.4f}")

    print(f"\n{'='*65}")
    print(f"ABLATION COMPLETE: {variant_name}")
    print(f"Results at: {output_dir}")
    print(f"{'='*65}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(ABLATION_MODELS.keys()), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    train_ablation(args.variant, args.gpu)
