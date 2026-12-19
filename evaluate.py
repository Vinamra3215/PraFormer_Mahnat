"""
PraFormer Evaluation Script
Evaluate the trained model on the test set with PSNR, SSIM, LPIPS, and FID.

Usage:
    export SWT_DATA_ROOT=/path/to/data
    export SWT_OUTPUT_ROOT=/path/to/output
    python evaluate.py
"""
import os, sys, glob, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import lpips as lpips_lib
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance

from config import Config
from dataset import MRIDataset
from model.full_model import HierarchicalRestormer

device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")


# ── Metrics ───────────────────────────────────────────────────────────────────
# Protocol used in the paper:
#   - undo the p99 scaling, divide by the target maximum and clip to [0, 1]
#   - PSNR with data range 1
#   - SSIM: torchmetrics (11x11 Gaussian window, sigma = 1.5, data range 1)
#   - LPIPS: AlexNet, 3-channel inputs mapped to [-1, 1]
#   - FID: torchmetrics (2048-d Inception features) on 8-bit images
psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
lpips_fn = lpips_lib.LPIPS(net='alex', verbose=False).to(device).eval()
for p in lpips_fn.parameters():
    p.requires_grad = False


def compute_lpips(pred, target):
    p3 = pred.float().repeat(1, 3, 1, 1) * 2 - 1
    t3 = target.float().repeat(1, 3, 1, 1) * 2 - 1
    return lpips_fn(p3, t3).mean().item()


def to_uint8(x):
    return (x.repeat(1, 3, 1, 1).clamp(0, 1) * 255).to(torch.uint8)


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, split_name="test"):
    model.eval()
    psnr_in, psnr_out = [], []
    ssim_in, ssim_out = [], []
    lpips_in, lpips_out = [], []
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    for inp, tgt, scale in tqdm(loader, desc=f"  Evaluating ({split_name})", leave=False):
        inp, tgt = inp.to(device), tgt.to(device)
        out = model(inp)

        scale_v = scale.view(-1, 1, 1, 1).to(device)
        out_phys = (out * scale_v).clamp(0)
        inp_phys = (inp * scale_v).clamp(0)
        tgt_phys = (tgt * scale_v).clamp(0)
        mx = tgt_phys.flatten(1).max(dim=1).values.view(-1, 1, 1, 1).clamp(min=1e-6)
        o_n = (out_phys / mx).clamp(0, 1)
        i_n = (inp_phys / mx).clamp(0, 1)
        t_n = (tgt_phys / mx).clamp(0, 1)

        fid.update(to_uint8(t_n), real=True)
        fid.update(to_uint8(o_n), real=False)

        for b in range(inp.shape[0]):
            psnr_in.append(psnr_fn(i_n[b:b+1], t_n[b:b+1]).item())
            psnr_out.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())
            ssim_in.append(ssim_fn(i_n[b:b+1], t_n[b:b+1]).item())
            ssim_out.append(ssim_fn(o_n[b:b+1], t_n[b:b+1]).item())
            lpips_in.append(compute_lpips(i_n[b:b+1], t_n[b:b+1]))
            lpips_out.append(compute_lpips(o_n[b:b+1], t_n[b:b+1]))

    results = {
        "n_samples": len(psnr_in),
        "psnr_in": float(np.mean(psnr_in)), "psnr_in_std": float(np.std(psnr_in)),
        "psnr_out": float(np.mean(psnr_out)), "psnr_out_std": float(np.std(psnr_out)),
        "ssim_in": float(np.mean(ssim_in)), "ssim_in_std": float(np.std(ssim_in)),
        "ssim_out": float(np.mean(ssim_out)), "ssim_out_std": float(np.std(ssim_out)),
        "lpips_in": float(np.mean(lpips_in)), "lpips_in_std": float(np.std(lpips_in)),
        "lpips_out": float(np.mean(lpips_out)), "lpips_out_std": float(np.std(lpips_out)),
        "fid": float(fid.compute().item()),
    }
    return results


def main():
    ckpt_path = os.path.join(Config.OUTPUT_ROOT, "checkpoints", "best_model.pth")
    eval_dir = os.path.join(Config.OUTPUT_ROOT, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    print("=" * 70)
    print("  PraFormer Evaluation")
    print(f"  Checkpoint: {ckpt_path}")
    print("=" * 70, flush=True)

    # Load model
    model = HierarchicalRestormer(Config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_epoch = ckpt.get("epoch", "?")
    best_psnr = ckpt.get("best_psnr", "?")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"  Best epoch: {best_epoch} | Val PSNR: {best_psnr}", flush=True)

    # Evaluate on test set
    test_ds = MRIDataset('test')
    test_loader = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False,
                             num_workers=4, pin_memory=True)
    results = evaluate(model, test_loader, "test")

    # Print results
    print(f"\n  {'Metric':<16} {'Input':>20} {'Output':>20}")
    print(f"  {'-'*56}")
    print(f"  {'PSNR (dB)':<16} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   "
          f"{results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}")
    print(f"  {'SSIM':<16} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   "
          f"{results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}")
    print(f"  {'LPIPS':<16} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   "
          f"{results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}")
    print(f"\n  FID: {results['fid']:.4f}")

    # Save results
    with open(os.path.join(eval_dir, "summary.txt"), "w") as f:
        f.write(f"PraFormer -- Test Evaluation\n{'='*60}\n")
        f.write(f"Best epoch: {best_epoch}  |  Params: {n_params/1e6:.2f}M\n\n")
        f.write(f"Samples: {results['n_samples']}\n\n")
        f.write(f"{'Metric':<24} {'Input':>20} {'Output':>20}\n{'-'*64}\n")
        f.write(f"{'PSNR (dB)':<24} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   "
                f"{results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}\n")
        f.write(f"{'SSIM':<24} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   "
                f"{results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}\n")
        f.write(f"{'LPIPS':<24} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   "
                f"{results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}\n")
        f.write(f"\nFID: {results['fid']:.4f}\n")

    with open(os.path.join(eval_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Results saved to {eval_dir}")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()
