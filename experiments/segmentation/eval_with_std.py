#!/usr/bin/env python3
"""
Re-evaluate ALL downstream segmentation methods and compute both MEAN and STD
of per-slice Dice scores.

Saves:
  - per_slice_dice/  : .npy arrays with per-slice [NCR, ED, ET] Dice for each method
  - summary_with_std.txt : final summary table with mean ± std
"""
import os, sys, glob, random, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import matplotlib; matplotlib.use('Agg')
from tqdm import tqdm
from monai.networks.nets import SegResNet

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
COMP_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/competing_methods"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

BRATS_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/segmentation_dataset_with_ground_truth_masks"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Downstream-finally"
SEGRESNET_CKPT = "/home/B24CM1068/Vinamra_Parneeka_root/Generalizations/Segmentation_T1ce/segresnet_ckpt/best_model.pth"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
NUM_CLASSES = 4
CROP_SIZE = 240

# Checkpoint paths (same as seg_t1ce_downstream.py)
OUR_CKPT_FT = os.path.join(OUTPUT_ROOT, "denoisers", "Ours", "best_model.pth")
COMPETING_CKPTS_FT = {
    "NAFNet":     os.path.join(OUTPUT_ROOT, "denoisers", "NAFNet", "best_model.pth"),
    "Restormer":  os.path.join(OUTPUT_ROOT, "denoisers", "Restormer", "best_model.pth"),
    "Pureformer": os.path.join(OUTPUT_ROOT, "denoisers", "Pureformer", "best_model.pth"),
    "FSQ_VQVAE":  os.path.join(OUTPUT_ROOT, "denoisers", "FSQ_VQVAE", "best_model.pth"),
    "DMID":       os.path.join(OUTPUT_ROOT, "denoisers", "DMID", "best_model.pth"),
    "DnCNN":      os.path.join(OUTPUT_ROOT, "denoisers", "DnCNN", "best_model.pth"),
    "MWCNN":      os.path.join(OUTPUT_ROOT, "denoisers", "MWCNN", "best_model.pth"),
}

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def add_rician(clean, sigma):
    n1 = np.random.normal(0, sigma, clean.shape)
    n2 = np.random.normal(0, sigma, clean.shape)
    return np.sqrt((clean + n1)**2 + n2**2).astype(np.float32)

def estimate_sigma(img, bg_pct=10):
    th = np.percentile(img, bg_pct)
    bg = img[img <= th]
    if len(bg) == 0 or np.mean(bg) < 1e-8:
        return np.std(img) * 0.1
    return max(np.mean(bg) / np.sqrt(np.pi / 2.0), 1e-8)

def center_crop(img, size=CROP_SIZE):
    h, w = img.shape[:2]
    sh, sw = max(0,(h-size)//2), max(0,(w-size)//2)
    c = img[sh:sh+size, sw:sw+size]
    if c.shape[0]<size or c.shape[1]<size:
        c = np.pad(c, ((0,size-c.shape[0]),(0,size-c.shape[1])))
    return c


# ══════════════════════════════════════════════════════════════════════════════
# Model Builders (same as seg_t1ce_downstream.py)
# ══════════════════════════════════════════════════════════════════════════════
class OurConfig:
    BASE_DIR = MODEL_SRC; DEVICE = "cuda"; IN_CHANNELS = 1; SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4; MID_DIM = 96; DROPOUT = 0.1
    INITIAL_BAND_WEIGHTS = {"LL":0.25,"LH":0.25,"HL":0.25,"HH":0.25}
    EPSILON = 1e-6; EDGE_LOSS_WEIGHT = 0.15; IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = 0.4; IMAGE_LPIPS_WEIGHT = 0.05; WARMUP_EPOCHS = 5

def build_model(name, device):
    if name == "Ours":
        from model.full_model import HierarchicalRestormer
        cfg = OurConfig(); cfg.DEVICE = device
        return HierarchicalRestormer(cfg).to(device)
    elif name == "NAFNet":
        sys.path.insert(0, os.path.join(COMP_SRC, "NAFNet"))
        from nafnet_arch import NAFNet
        return NAFNet(img_channel=1, width=48, middle_blk_num=1,
                      enc_blk_nums=[2,2,4,8], dec_blk_nums=[2,2,2,2]).to(device)
    elif name == "FSQ_VQVAE":
        sys.path.insert(0, os.path.join(COMP_SRC, "FSQ_VQVAE"))
        from fsq_vqvae_arch import FSQ_VQVAE
        return FSQ_VQVAE(in_ch=1, base_ch=48, levels=[8,8,8,8,8],
                         num_res_blocks=3).to(device)
    elif name == "DMID":
        sys.path.insert(0, os.path.join(COMP_SRC, "DMID"))
        from dmid_arch import ConditionalUNet
        return ConditionalUNet(in_ch=2, out_ch=1, base_ch=64,
                               ch_mult=(1,2,4,4), num_res_blocks=2, dropout=0.1).to(device)
    elif name == "Restormer":
        sys.path.insert(0, os.path.join(COMP_SRC, "Restormer"))
        from restormer_arch import Restormer
        return Restormer(inp_channels=1, out_channels=1, dim=48,
                         num_blocks=[4,6,6,8], num_refinement_blocks=4,
                         heads=[1,2,4,8], ffn_expansion_factor=2.1202306016876,
                         bias=False, LayerNorm_type='WithBias').to(device)
    elif name == "Pureformer":
        sys.path.insert(0, os.path.join(COMP_SRC, "Pureformer"))
        from pureformer_arch import Pureformer
        return Pureformer(inp_channels=1, out_channels=1, dim=48,
                          num_blocks=[4,6,6,8], num_refinement_blocks=4,
                          heads=[1,2,4,8], ffn_expansion_factor=2.631832981515177,
                          bias=False, LayerNorm_type='WithBias').to(device)
    elif name == "DnCNN":
        sys.path.insert(0, os.path.join(COMP_SRC, "DnCNN"))
        from models import DnCNN

        class DnCNNDenoiser(DnCNN):
            """DnCNN predicts the noise; return input - noise (the denoised image)."""
            def forward(self, x):
                return x - super().forward(x)
        return DnCNNDenoiser(channels=1, num_of_layers=17).to(device)
    elif name == "MWCNN":
        sys.path.insert(0, os.path.join(COMP_SRC, "MWCNN"))
        from mwcnn_model import MWCNN
        return MWCNN(in_channels=1, n_feats=64).to(device)
    else:
        raise ValueError(f"Unknown model: {name}")

def load_model(name, ckpt_path, device):
    model = build_model(name, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    if name in ("DnCNN", "MWCNN"):
        sd = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=True)
    else:
        model.load_state_dict(sd, strict=False)
    model.eval()
    return model

def get_dmid_diffusion(device):
    sys.path.insert(0, os.path.join(COMP_SRC, "DMID"))
    from dmid_arch import GaussianDiffusion
    return GaussianDiffusion(T=1000, device=device)


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation — returns FULL per-slice array (not just means)
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_method(seg_model, denoiser, test_pats, device, name,
                    diffusion=None, mode="denoised"):
    """
    mode: "clean" | "noisy" | "denoised"
    Returns: np.array of shape (N_slices, 3) with per-slice Dice for [NCR, ED, ET]
    """
    all_dice = []
    for pd in tqdm(test_pats, desc=f"  Eval {name}", leave=True):
        pid = os.path.basename(pd)
        t1ce_path = os.path.join(pd, f"{pid}_t1ce.nii.gz")
        seg_path = os.path.join(pd, f"{pid}_seg.nii.gz")
        if not os.path.exists(t1ce_path) or not os.path.exists(seg_path):
            continue
        vol = nib.load(t1ce_path).get_fdata().astype(np.float32)
        seg = nib.load(seg_path).get_fdata().astype(np.float32)
        p99 = np.percentile(vol, 99) + 1e-8

        for z in range(vol.shape[2]):
            s = seg[:,:,z]
            if s.max() == 0 or (s > 0).sum() / s.size < 0.001:
                continue
            sl = center_crop((vol[:,:,z] / p99).clip(0, 1))
            mapped = np.zeros_like(s, dtype=np.int64)
            for old, new in LABEL_MAP.items():
                mapped[s == old] = new
            mapped = center_crop(mapped)

            sigma = estimate_sigma(sl * 100) / 100.0
            noisy = add_rician(sl, sigma).clip(0, 1)

            with torch.no_grad():
                if mode == "clean":
                    inp_seg = torch.from_numpy(sl).float().unsqueeze(0).unsqueeze(0).to(device)
                elif mode == "noisy":
                    inp_seg = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0).to(device)
                else:  # denoised
                    inp_t = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0).to(device)
                    with torch.amp.autocast('cuda'):
                        if diffusion is not None:
                            denoised = diffusion.ddim_sample(
                                denoiser, cond=inp_t, shape=inp_t.shape, steps=50)
                        else:
                            denoised = denoiser(inp_t)
                            if isinstance(denoised, tuple):
                                denoised = denoised[0]
                        inp_seg = denoised.float().clamp(0, 1)

                pred = seg_model(inp_seg.float()).argmax(dim=1)[0]
                gt = torch.from_numpy(mapped).long().to(device)
                dice = []
                for c in range(1, NUM_CLASSES):
                    pc, gc = (pred == c).float(), (gt == c).float()
                    dice.append((2 * (pc * gc).sum() / (pc.sum() + gc.sum() + 1e-8)).item())
                all_dice.append(dice)

    return np.array(all_dice)  # shape: (N, 3)


# ── BM3D (no training): same slices and noise draws as evaluate_method ──────
def _bm3d_one(args):
    import bm3d
    from threadpoolctl import threadpool_limits
    noisy, clean = args
    sigma = float(np.std(noisy - clean))   # as in the Table 2 BM3D evaluation
    with threadpool_limits(1):
        out = bm3d.bm3d(noisy, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
    return np.clip(out, 0, 1).astype(np.float32)


def evaluate_bm3d(seg_model, test_pats, device, pool):
    all_dice = []
    for pd in tqdm(test_pats, desc="  Eval BM3D", leave=True):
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
            s = seg[:,:,z]
            if s.max() == 0 or (s > 0).sum() / s.size < 0.001:
                continue
            sl = center_crop((vol[:,:,z] / p99).clip(0, 1))
            mapped = np.zeros_like(s, dtype=np.int64)
            for old, new in LABEL_MAP.items():
                mapped[s == old] = new
            mapped = center_crop(mapped)
            sigma = estimate_sigma(sl * 100) / 100.0
            noisy = add_rician(sl, sigma).clip(0, 1)
            items.append((noisy.astype(np.float32), sl.astype(np.float32), mapped))
        if not items:
            continue
        den = pool.map(_bm3d_one, [(n, c) for n, c, _ in items])
        with torch.no_grad():
            for d, (_, _, mapped) in zip(den, items):
                inp_seg = torch.from_numpy(d).float().unsqueeze(0).unsqueeze(0).to(device)
                pred = seg_model(inp_seg).argmax(dim=1)[0]
                gt = torch.from_numpy(mapped).long().to(device)
                dice = []
                for c in range(1, NUM_CLASSES):
                    pc, gc = (pred == c).float(), (gt == c).float()
                    dice.append((2 * (pc * gc).sum() / (pc.sum() + gc.sum() + 1e-8)).item())
                all_dice.append(dice)
    return np.array(all_dice)


def compute_stats(arr):
    """Given (N, 3) array, return dict with mean/std per class and overall."""
    return {
        "NCR_mean": np.mean(arr[:, 0]),  "NCR_std": np.std(arr[:, 0]),
        "ED_mean":  np.mean(arr[:, 1]),  "ED_std":  np.std(arr[:, 1]),
        "ET_mean":  np.mean(arr[:, 2]),  "ET_std":  np.std(arr[:, 2]),
        "Mean_mean": np.mean(arr),       "Mean_std": np.std(arr.mean(axis=1)),
        "n": len(arr),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--workers", type=int, default=48, help="CPU processes for BM3D")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")

    save_dir = os.path.join(OUTPUT_ROOT, "per_slice_dice")
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 70, flush=True)
    print("DOWNSTREAM SEGMENTATION — MEAN ± STD EVALUATION", flush=True)
    print(f"GPU: {args.gpu}", flush=True)
    print("=" * 70, flush=True)

    # ── Split (same seed as original) ─────────────────────────────────────────
    all_patients = sorted(glob.glob(os.path.join(BRATS_ROOT, "BraTS2021_*")))
    random.shuffle(all_patients)
    n = len(all_patients)
    test_pats = all_patients[int(0.8 * n):]
    print(f"Total patients: {n} | Test: {len(test_pats)}")

    # ── Load frozen SegResNet ─────────────────────────────────────────────────
    print("\nLoading SegResNet...", flush=True)
    seg_model = SegResNet(spatial_dims=2, in_channels=1, out_channels=NUM_CLASSES,
                          init_filters=48, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
                          dropout_prob=0.2).to(device)
    ckpt = torch.load(SEGRESNET_CKPT, map_location=device, weights_only=False)
    seg_model.load_state_dict(ckpt["state_dict"])
    seg_model.eval()
    for p in seg_model.parameters():
        p.requires_grad = False
    print(f"SegResNet loaded (epoch {ckpt['epoch']}, Dice={ckpt['best_dice']:.4f})")

    # ── Evaluate all methods ──────────────────────────────────────────────────
    methods_order = ["Clean", "Noisy", "Ours", "NAFNet", "Restormer", "Pureformer", "FSQ_VQVAE", "DMID",
                     "DnCNN", "MWCNN", "BM3D"]
    all_results = {}

    for method in methods_order:
        npy_path = os.path.join(save_dir, f"{method}.npy")

        # Check if already computed
        if os.path.exists(npy_path):
            print(f"\n  {method}: Loading cached per-slice dice from {npy_path}")
            arr = np.load(npy_path)
        else:
            print(f"\n{'='*50}")
            print(f"  Evaluating: {method}")
            print(f"{'='*50}", flush=True)

            if method in ("DnCNN", "MWCNN", "BM3D"):   # evaluated in a separate run, each starting from the seed
                np.random.seed(SEED)

            if method == "Clean":
                arr = evaluate_method(seg_model, None, test_pats, device, method, mode="clean")
            elif method == "BM3D":
                from multiprocessing import get_context
                with get_context("fork").Pool(args.workers) as pool:
                    arr = evaluate_bm3d(seg_model, test_pats, device, pool)
            elif method == "Noisy":
                arr = evaluate_method(seg_model, None, test_pats, device, method, mode="noisy")
            else:
                ckpt_path = OUR_CKPT_FT if method == "Ours" else COMPETING_CKPTS_FT.get(method)
                if ckpt_path is None or not os.path.exists(ckpt_path):
                    print(f"  SKIP {method}: no checkpoint at {ckpt_path}")
                    continue
                denoiser = load_model(method, ckpt_path, device)
                diffusion = get_dmid_diffusion(device) if method == "DMID" else None
                arr = evaluate_method(seg_model, denoiser, test_pats, device, method,
                                      diffusion=diffusion, mode="denoised")
                del denoiser
                torch.cuda.empty_cache()

            # Save per-slice array
            np.save(npy_path, arr)
            print(f"  Saved {arr.shape[0]} per-slice Dice to {npy_path}")

        stats = compute_stats(arr)
        all_results[method] = stats
        print(f"  {method}: Mean Dice = {stats['Mean_mean']:.4f} ± {stats['Mean_std']:.4f} "
              f"(N={stats['n']})")

    # ── Write summary with std ────────────────────────────────────────────────
    summary_path = os.path.join(OUTPUT_ROOT, "summary_with_std.txt")
    with open(summary_path, "w") as f:
        f.write("T1ce Segmentation — Denoiser Comparison with Mean ± STD\n")
        f.write("=" * 90 + "\n\n")
        f.write("Fine-tuned on BraTS T1ce (5% patients, 15 epochs)\n")
        f.write("Evaluated via frozen SegResNet\n")
        f.write(f"Test slices: {all_results.get('Clean', all_results.get('Noisy', {})).get('n', '?')}\n\n")

        header = f"{'Method':<15} {'NCR/NET':<20} {'Edema':<20} {'Enhancing':<20} {'Mean Dice':<20} {'Slices':<8}"
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        for method in methods_order:
            if method not in all_results:
                continue
            r = all_results[method]
            f.write(f"{method:<15} "
                    f"{r['NCR_mean']:.4f}±{r['NCR_std']:.4f}  "
                    f"{r['ED_mean']:.4f}±{r['ED_std']:.4f}  "
                    f"{r['ET_mean']:.4f}±{r['ET_std']:.4f}  "
                    f"{r['Mean_mean']:.4f}±{r['Mean_std']:.4f}  "
                    f"{r['n']}\n")

        f.write("\n" + "=" * 90 + "\n")

        if "Clean" in all_results and "Noisy" in all_results:
            c_dice = all_results["Clean"]["Mean_mean"]
            n_dice = all_results["Noisy"]["Mean_mean"]
            f.write(f"Clean Dice: {c_dice:.4f} ± {all_results['Clean']['Mean_std']:.4f}\n")
            f.write(f"Noisy Dice: {n_dice:.4f} ± {all_results['Noisy']['Mean_std']:.4f}\n")
            f.write(f"Degradation: {c_dice - n_dice:.4f} ({(c_dice - n_dice) / c_dice * 100:.1f}%)\n")
            f.write(f"\nRecovery Rates:\n")
            for method in methods_order:
                if method in ("Clean", "Noisy") or method not in all_results:
                    continue
                rec = (all_results[method]["Mean_mean"] - n_dice) / (c_dice - n_dice + 1e-8) * 100
                f.write(f"  {method}: {rec:.1f}%\n")

    print(f"\n{'='*70}")
    print(f"Summary saved to: {summary_path}")
    print(f"Per-slice arrays in: {save_dir}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
