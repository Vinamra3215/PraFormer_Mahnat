"""
BM3D Baseline Evaluation on Synthetic 1-8 NSA Dataset
"""
import os, glob, json, random, time
import numpy as np
import bm3d
import torch
from torchmetrics.image import (PeakSignalNoiseRatio,
                                 StructuralSimilarityIndexMeasure,
                                 FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

DATA_DIR   = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single/test"
OUTPUT_DIR = "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/BM3D_1-8/evaluation/test"
VIS_DIR    = os.path.join(OUTPUT_DIR, "visualization")
os.makedirs(VIS_DIR, exist_ok=True)

SEED = 42; NUM_VIS = 10
random.seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("=" * 70)
    print("BM3D Evaluation — Synthetic 1-8 NSA")
    print("=" * 70)

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    for p in lpips_fn.parameters():
        p.requires_grad = False
    fid_fn = FrechetInceptionDistance(normalize=False).to(device)
    fid_fn.reset()

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.npz")))
    print(f"  Test files: {len(files)}", flush=True)

    vis_indices = set(random.sample(range(min(len(files), 500)),
                                     min(NUM_VIS, len(files))))

    psnr_in, psnr_out, ssim_in, ssim_out = [], [], [], []
    lpips_in_list, lpips_out_list = [], []
    vis_count = 0
    t0 = time.time()

    for idx, fpath in enumerate(tqdm(files, desc="  BM3D eval")):
        data = np.load(fpath)
        inp = data['input'].astype(np.float32)
        tgt = data['target'].astype(np.float32)

        scale = np.percentile(tgt, 99) + 1e-8
        inp_n = np.clip(inp / scale, 0, 1)
        tgt_n = np.clip(tgt / scale, 0, 1)

        noise_est = inp_n - tgt_n
        sigma = float(np.std(noise_est))

        out_n = bm3d.bm3d(inp_n, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES)
        out_n = np.clip(out_n, 0, 1).astype(np.float32)

        inp_t = torch.from_numpy(inp_n[np.newaxis, np.newaxis]).to(device)
        tgt_t = torch.from_numpy(tgt_n[np.newaxis, np.newaxis]).to(device)
        out_t = torch.from_numpy(out_n[np.newaxis, np.newaxis]).to(device)

        pi = psnr_fn(inp_t, tgt_t).item()
        po = psnr_fn(out_t, tgt_t).item()
        si = ssim_fn(inp_t, tgt_t).item()
        so = ssim_fn(out_t, tgt_t).item()

        i3 = inp_t.repeat(1, 3, 1, 1) * 2 - 1
        o3 = out_t.repeat(1, 3, 1, 1) * 2 - 1
        t3 = tgt_t.repeat(1, 3, 1, 1) * 2 - 1
        li = lpips_fn(i3, t3).mean().item()
        lo = lpips_fn(o3, t3).mean().item()

        ou8 = (out_t.repeat(1, 3, 1, 1).clamp(0, 1) * 255).to(torch.uint8)
        tu8 = (tgt_t.repeat(1, 3, 1, 1).clamp(0, 1) * 255).to(torch.uint8)
        fid_fn.update(tu8, real=True)
        fid_fn.update(ou8, real=False)

        psnr_in.append(pi); psnr_out.append(po)
        ssim_in.append(si); ssim_out.append(so)
        lpips_in_list.append(li); lpips_out_list.append(lo)

        if idx in vis_indices:
            vis_count += 1
            fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='#1a1a2e')
            for ax, (img, lbl) in zip(axes, [
                (inp_n, "Input (1-NSA)"),
                (tgt_n, "Target (8-NSA)"),
                (out_n, f"BM3D Output\nPSNR={po:.2f} SSIM={so:.4f}")]):
                ax.imshow(img, cmap='gray', vmin=0, vmax=1)
                ax.set_title(lbl, color='white', fontsize=11, fontweight='bold')
                ax.axis('off'); ax.set_facecolor('#1a1a2e')
            fig.suptitle(f"BM3D 1-8 NSA Sample #{vis_count}", color='#e0e0ff',
                         fontsize=13, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(os.path.join(VIS_DIR, f"vis_{vis_count:02d}.png"),
                        dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)

    fid = fid_fn.compute().item()
    elapsed = time.time() - t0

    results = {
        "method": "BM3D", "dataset": "synthetic_1to8_NSA",
        "psnr_in": float(np.mean(psnr_in)), "psnr_out": float(np.mean(psnr_out)),
        "ssim_in": float(np.mean(ssim_in)), "ssim_out": float(np.mean(ssim_out)),
        "lpips_in": float(np.mean(lpips_in_list)), "lpips_out": float(np.mean(lpips_out_list)),
        "fid": fid,
        "psnr_in_std": float(np.std(psnr_in)), "psnr_out_std": float(np.std(psnr_out)),
        "ssim_in_std": float(np.std(ssim_in)), "ssim_out_std": float(np.std(ssim_out)),
        "lpips_in_std": float(np.std(lpips_in_list)), "lpips_out_std": float(np.std(lpips_out_list)),
        "n_samples": len(files), "elapsed_sec": elapsed,
    }

    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    summary = f"""BM3D — Synthetic 1-8 NSA Results
{'='*60}
  Input (1-NSA):  PSNR={np.mean(psnr_in):.2f}+-{np.std(psnr_in):.2f}  SSIM={np.mean(ssim_in):.4f}  LPIPS={np.mean(lpips_in_list):.4f}
  BM3D Output:    PSNR={np.mean(psnr_out):.2f}+-{np.std(psnr_out):.2f}  SSIM={np.mean(ssim_out):.4f}  LPIPS={np.mean(lpips_out_list):.4f}  FID={fid:.2f}
  Time: {elapsed:.1f}s for {len(files)} samples
"""
    with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as f:
        f.write(summary)

    print(summary)
    print("DONE.")

if __name__ == "__main__":
    main()
