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
from edge_loss import SobelEdgeLoss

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
    EDGE_LOSS_WEIGHT = 0.15
    IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = 0.4
    IMAGE_LPIPS_WEIGHT = 0.05
    WARMUP_EPOCHS = 3


class MRIDataset(Dataset):
    def __init__(self, data_dir):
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
        if inp_n.ndim == 2:
            inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return (torch.from_numpy(inp_n), torch.from_numpy(tgt_n),
                torch.tensor(scale, dtype=torch.float32))


class AblationLoss(nn.Module):
    def __init__(self, config, has_bands=True):
        super().__init__()
        self.has_bands = has_bands
        self.ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(config.DEVICE)
        self.edge_fn = SobelEdgeLoss(fft_weight=0.2)
        self.lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(config.DEVICE)
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

        self.charb_eps = 1e-3
        self.band_weights = config.INITIAL_BAND_WEIGHTS.copy()

    def charbonnier(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.charb_eps ** 2))

    def forward(self, pred_image, target_image, pred_bands=None, target_bands=None):
        total_loss = 0.0

        if self.has_bands and pred_bands and target_bands:
            for band in ['LL', 'LH', 'HL', 'HH']:
                if band in pred_bands and band in target_bands:
                    bloss = self.charbonnier(pred_bands[band], target_bands[band])
                    if band == 'LL':
                        bloss += (1 - self.ssim_fn(pred_bands[band].clamp(0,1),
                                                    target_bands[band].clamp(0,1)))
                    total_loss += self.band_weights[band] * bloss

        img_l1 = self.charbonnier(pred_image, target_image)
        total_loss += 1.0 * img_l1

        pred_c = pred_image.clamp(0, 1)
        tgt_c = target_image.clamp(0, 1)
        img_ssim = 1.0 - self.ssim_fn(pred_c, tgt_c)
        total_loss += 0.4 * img_ssim

        edge_l = self.edge_fn(pred_image, target_image)
        total_loss += 0.15 * edge_l

        with torch.amp.autocast(device_type='cuda', enabled=False):
            p3 = pred_c.float().repeat(1, 3, 1, 1) * 2 - 1
            t3 = tgt_c.float().repeat(1, 3, 1, 1) * 2 - 1
            lp = self.lpips_fn(p3, t3).mean()
        total_loss += 0.05 * lp

        return total_loss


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

    has_bands = variant_key != "no_swt"

    train_ds = MRIDataset(os.path.join(T1_DATA, "train"))
    val_ds = MRIDataset(os.path.join(T1_DATA, "val"))
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True,
                               num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False,
                             num_workers=4, pin_memory=True)

    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01,
                                          end_factor=1.0, total_iters=cfg.WARMUP_EPOCHS)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=47)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer,
                                                 schedulers=[warmup, cosine],
                                                 milestones=[cfg.WARMUP_EPOCHS])

    criterion = AblationLoss(cfg, has_bands=has_bands)
    swt_target = SWTProcessor(level=cfg.SWT_LEVEL).to(device) if has_bands else None
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False

    scaler = torch.amp.GradScaler('cuda')
    best_psnr = -1.0
    best_epoch = 0
    patience_counter = 0
    patience = 15
    num_epochs = 50
    summary_lines = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for inputs, targets, scale in tqdm(train_loader,
                                            desc=f"Epoch {epoch}/{num_epochs}", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                if has_bands:
                    outputs, pred_bands, _ = model(inputs, return_bands=True)
                    with torch.no_grad():
                        target_bands, _ = swt_target.forward_transform(targets)
                    loss = criterion(outputs, targets, pred_bands, target_bands)
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)

        model.eval()
        val_psnr = val_ssim = val_lpips = 0.0
        n_val = 0
        with torch.no_grad():
            for vi, vt, vs in val_loader:
                vi, vt = vi.to(device), vt.to(device)
                sv = vs.view(-1,1,1,1).to(device)
                vo = model(vi)
                op = (vo*sv).clamp(0); tp = (vt*sv).clamp(0)
                mx = tp.flatten(1).max(1).values.view(-1,1,1,1).clamp(min=1e-6)
                on = (op/mx).clamp(0,1); tn = (tp/mx).clamp(0,1)
                val_psnr += psnr_fn(on, tn).item() * vi.size(0)
                val_ssim += ssim_fn(on, tn).item() * vi.size(0)
                ol = on.repeat(1,3,1,1)*2-1; tl = tn.repeat(1,3,1,1)*2-1
                val_lpips += lpips_fn(ol, tl).mean().item() * vi.size(0)
                n_val += vi.size(0)

        vp = val_psnr/n_val; vs_val = val_ssim/n_val; vl = val_lpips/n_val
        line = f"Epoch {epoch:3d} | Loss={avg_loss:.4f} | PSNR={vp:.2f} | SSIM={vs_val:.4f} | LPIPS={vl:.5f}"
        print(line)
        summary_lines.append(line)

        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                si, st, ss = next(iter(val_loader))
                si = si.to(device); st = st.to(device)
                ssv = ss.view(-1,1,1,1).to(device)
                so = model(si)
                sp = (so*ssv).clamp(0); tp = (st*ssv).clamp(0); ip = (si*ssv).clamp(0)
                mx = tp.flatten(1).max(1).values.view(-1,1,1,1).clamp(min=1e-6)
                _save_vis(
                    (ip[0,0]/mx[0,0,0,0]).clamp(0,1).cpu().numpy(),
                    (tp[0,0]/mx[0,0,0,0]).clamp(0,1).cpu().numpy(),
                    (sp[0,0]/mx[0,0,0,0]).clamp(0,1).cpu().numpy(),
                    0, vp, vs_val, vl,
                    f"{variant_key}_Epoch_{epoch}", 1,
                    os.path.join(output_dir, "visualizations"))
                src = os.path.join(output_dir, "visualizations", "vis_01.png")
                dst = os.path.join(output_dir, "visualizations", f"epoch_{epoch:03d}.png")
                if os.path.exists(src):
                    os.rename(src, dst)

        if vp > best_psnr:
            best_psnr = vp
            best_epoch = epoch
            patience_counter = 0
            ckpt = {"epoch": epoch, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "best_psnr": best_psnr}
            torch.save(ckpt, os.path.join(output_dir, "checkpoints", "best_model.pth"))
            print(f"  -> Best model saved (PSNR={best_psnr:.2f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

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
        loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=4, pin_memory=True)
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
