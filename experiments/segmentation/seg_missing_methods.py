#!/usr/bin/env python3
"""
Downstream T1ce segmentation for the methods missing from the table: DnCNN, MWCNN, BM3D.

Reuses the two scripts that produced the existing segmentation results, so the
patient split, fine-tuning data, fine-tuning loop, test noise and Dice evaluation
are exactly theirs:
  - seg_t1ce_downstream.py : 5% train patients, 15 epochs, L1, AdamW lr 5e-5 / wd 1e-5,
                             batch 8, AMP (finetune_denoiser)
  - eval_with_std.py       : per-slice Dice on the 253 test patients (evaluate_method,
                             compute_stats), saved to per_slice_dice/<method>.npy

Only the model builders are added:
  - DnCNN (17 layers) predicts the noise residual; it is wrapped so that it returns
    the denoised image (input - residual), like the other denoisers.
  - MWCNN (n_feats 64) returns the denoised image.
  - BM3D has no training. As in the Table 2 BM3D evaluation (eval_bm3d.py),
    sigma_psd = std(noisy - clean) for each slice, ALL_STAGES.

Usage:
  python seg_missing_methods.py --gpu 0 --methods DnCNN MWCNN
  python seg_missing_methods.py --gpu 1 --methods BM3D --workers 48
"""
import os, sys, random, argparse, glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--methods", nargs="+", required=True, choices=["DnCNN", "MWCNN", "BM3D"])
ap.add_argument("--workers", type=int, default=48, help="CPU processes for BM3D")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
if "BM3D" in args.methods:   # one BLAS thread per BM3D worker process
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"

import numpy as np
import torch
import torch.nn as nn
import nibabel as nib
from tqdm import tqdm
from monai.networks.nets import SegResNet

import seg_t1ce_downstream as D   # fine-tuning (same file that fine-tuned the other denoisers)
import eval_with_std as E         # per-slice evaluation (same file that produced the ± std)

DNCNN_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/DnCNN"
MWCNN_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
BASE_CKPTS = {   # 1-NSA -> 8-NSA checkpoints used for Table 2
    "DnCNN": "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/DnCNN_1-8/checkpoints/best_model.pth",
    "MWCNN": "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/MWCNN_1-8/checkpoints/best_model.pth",
}
OUTPUT_ROOT = D.OUTPUT_ROOT
SAVE_DIR = os.path.join(OUTPUT_ROOT, "per_slice_dice")
FT_PCT, FT_EPOCHS = 0.05, 15     # as used for the other denoisers (log_gpu0/1.txt)


class DnCNNDenoiser(nn.Module):
    """DnCNN predicts the noise; return input - noise (the denoised image)."""
    def __init__(self):
        super().__init__()
        sys.path.insert(0, DNCNN_SRC)
        from models import DnCNN
        self.net = DnCNN(channels=1, num_of_layers=17)

    def forward(self, x):
        return x - self.net(x)


def build_new(name, device):
    if name == "DnCNN":
        return DnCNNDenoiser().to(device)
    if name == "MWCNN":
        sys.path.insert(0, MWCNN_SRC)
        from mwcnn_model import MWCNN
        return MWCNN(in_channels=1, n_feats=64).to(device)
    raise ValueError(name)


def load_new(name, ckpt_path, device):
    """Strict loading. Base checkpoints hold the bare DnCNN; fine-tuned ones hold the wrapper."""
    model = build_new(name, device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = sd.get("state_dict", sd)
    if name == "DnCNN" and not any(k.startswith("net.") for k in sd):
        model.net.load_state_dict(sd, strict=True)
    else:
        model.load_state_dict(sd, strict=True)
    model.eval()
    return model


# Route the original scripts' builders to the new models (others unchanged).
_orig_D_load = D.load_model
D.load_model = lambda name, p, dev: load_new(name, p, dev) if name in ("DnCNN", "MWCNN") else _orig_D_load(name, p, dev)


def seed_all():
    random.seed(D.SEED); np.random.seed(D.SEED); torch.manual_seed(D.SEED)


def split():
    """Same patient split as both original scripts (seed 42, 70/10/20)."""
    random.seed(D.SEED)
    pats = sorted(glob.glob(os.path.join(D.BRATS_ROOT, "BraTS2021_*")))
    random.shuffle(pats)
    n = len(pats)
    return pats[:int(0.7 * n)], pats[int(0.8 * n):]


def load_segresnet(device):
    seg = SegResNet(spatial_dims=2, in_channels=1, out_channels=D.NUM_CLASSES,
                    init_filters=48, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
                    dropout_prob=0.2).to(device)
    ck = torch.load(D.SEGRESNET_CKPT, map_location=device, weights_only=False)
    seg.load_state_dict(ck["state_dict"]); seg.eval()
    for p in seg.parameters(): p.requires_grad = False
    print(f"SegResNet loaded (epoch {ck['epoch']})", flush=True)
    return seg


# ── BM3D: same slice loop and noise draws as E.evaluate_method ──────────────
def _bm3d_one(a):
    import bm3d
    noisy, clean = a
    sigma = float(np.std(noisy - clean))
    return np.clip(bm3d.bm3d(noisy, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES), 0, 1).astype(np.float32)


def evaluate_bm3d(seg_model, test_pats, device, pool):
    all_dice = []
    for pd in tqdm(test_pats, desc="  Eval BM3D"):
        pid = os.path.basename(pd)
        t1ce_path = os.path.join(pd, f"{pid}_t1ce.nii.gz")
        seg_path = os.path.join(pd, f"{pid}_seg.nii.gz")
        if not os.path.exists(t1ce_path) or not os.path.exists(seg_path):
            continue
        vol = nib.load(t1ce_path).get_fdata().astype(np.float32)
        seg = nib.load(seg_path).get_fdata().astype(np.float32)
        p99 = np.percentile(vol, 99) + 1e-8
        items = []
        for z in range(vol.shape[2]):
            s = seg[:, :, z]
            if s.max() == 0 or (s > 0).sum() / s.size < 0.001:
                continue
            sl = E.center_crop((vol[:, :, z] / p99).clip(0, 1))
            mapped = np.zeros_like(s, dtype=np.int64)
            for old, new in E.LABEL_MAP.items():
                mapped[s == old] = new
            mapped = E.center_crop(mapped)
            sigma = E.estimate_sigma(sl * 100) / 100.0
            noisy = E.add_rician(sl, sigma).clip(0, 1)
            items.append((noisy.astype(np.float32), sl.astype(np.float32), mapped))
        if not items:
            continue
        den = pool.map(_bm3d_one, [(n, c) for n, c, _ in items])
        with torch.no_grad():
            for d, (_, _, mapped) in zip(den, items):
                inp = torch.from_numpy(d).float()[None, None].to(device)
                pred = seg_model(inp).argmax(dim=1)[0]
                gt = torch.from_numpy(mapped).long().to(device)
                dice = []
                for c in range(1, E.NUM_CLASSES):
                    pc, gc = (pred == c).float(), (gt == c).float()
                    dice.append((2 * (pc * gc).sum() / (pc.sum() + gc.sum() + 1e-8)).item())
                all_dice.append(dice)
    return np.array(all_dice)


def main():
    pool = None
    if "BM3D" in args.methods:   # fork the CPU workers before CUDA is initialised
        from multiprocessing import get_context
        pool = get_context("fork").Pool(args.workers)
    device = torch.device("cuda")
    train_pats, test_pats = split()
    ft_pats = train_pats[:max(1, int(len(train_pats) * FT_PCT))]
    print(f"Train={len(train_pats)} | Fine-tune ({FT_PCT*100:.0f}%)={len(ft_pats)} | Test={len(test_pats)}", flush=True)
    seg_model = load_segresnet(device)
    os.makedirs(SAVE_DIR, exist_ok=True)

    learned = [m for m in args.methods if m != "BM3D"]
    if learned:
        np.random.seed(D.SEED)   # same fine-tuning noise draws as the original run
        ft_ds = D.T1ceSliceDataset(ft_pats, for_seg=False, augment=True)
        for name in learned:
            print(f"\nFine-tuning {name} ({FT_EPOCHS} epochs)...", flush=True)
            seed_all()
            D.finetune_denoiser(name, BASE_CKPTS[name], ft_ds, device, OUTPUT_ROOT, epochs=FT_EPOCHS)
        del ft_ds

    for name in args.methods:
        npy = os.path.join(SAVE_DIR, f"{name}.npy")
        if os.path.exists(npy):
            print(f"{name}: per-slice Dice already at {npy}, skipping"); continue
        print(f"\nEvaluating {name}...", flush=True)
        np.random.seed(E.SEED)   # same state a fresh eval_with_std.py run starts from
        if name == "BM3D":
            arr = evaluate_bm3d(seg_model, test_pats, device, pool)
        else:
            den = load_new(name, os.path.join(OUTPUT_ROOT, "denoisers", name, "best_model.pth"), device)
            arr = E.evaluate_method(seg_model, den, test_pats, device, name, mode="denoised")
            del den; torch.cuda.empty_cache()
        np.save(npy, arr)
        s = E.compute_stats(arr)
        print(f"  {name}: NCR {s['NCR_mean']:.4f}±{s['NCR_std']:.4f}  ED {s['ED_mean']:.4f}±{s['ED_std']:.4f}  "
              f"ET {s['ET_mean']:.4f}±{s['ET_std']:.4f}  Mean {s['Mean_mean']:.4f}±{s['Mean_std']:.4f}  N={s['n']}", flush=True)
    if pool is not None:
        pool.close(); pool.join()


if __name__ == "__main__":
    main()
