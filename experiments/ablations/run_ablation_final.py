#!/usr/bin/env python3
"""
Final Ablation Study — Exact replica of Our_Model pipeline
==========================================================
Uses IDENTICAL training setup (AdaptiveBandLoss, autocast, same scheduler,
same evaluation pipeline with torchmetrics) as the original model.

Three ablation configs:
  1. no_swt            : Remove SWT decomposition (direct pixel-space)
  2. no_cross_attn_hh  : Remove cross-attention AND HH gating
  3. no_swt_no_refine  : Remove SWT + pixel refinement

Usage:
  python run_ablation_final.py --mode no_swt --gpu 0
  python run_ablation_final.py --mode no_cross_attn_hh --gpu 1
"""
import os, sys, glob, random, time, json, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchmetrics.image import (PeakSignalNoiseRatio,
                                 StructuralSimilarityIndexMeasure,
                                 FrechetInceptionDistance)
import lpips as lpips_lib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_SRC   = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
DATA_ROOT   = "/home/B24CM1068/Vinamra_Parneeka_root/dataset/1-8_pairs_corrected_single"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Ablation_Study_Final"
HP_PATH     = "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Our_Model/hyperparameters_used.json"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
sys.path.insert(0, MODEL_SRC)

with open(HP_PATH) as f: HP = json.load(f)

# ── Match EXACT training config of train_final.py ─────────────────────
NUM_EPOCHS = 30
PATIENCE   = 15
BATCH_SIZE = 2
GRAD_ACCUM = 4            # effective batch = 8
LR         = 2e-4
WARMUP     = 5
WEIGHT_DEC = 1e-4
VIS_EVERY  = 5


# ══════════════════════════════════════════════════════════════════════════════
# SWT Processor (from original codebase)
# ══════════════════════════════════════════════════════════════════════════════
from dwt_utils import SWTProcessor

# ══════════════════════════════════════════════════════════════════════════════
# Original loss (imported directly)
# ══════════════════════════════════════════════════════════════════════════════
from losses import AdaptiveBandLoss
from edge_loss import SobelEdgeLoss

# ══════════════════════════════════════════════════════════════════════════════
# Model Components — with ablation switches
# ══════════════════════════════════════════════════════════════════════════════
class CrossMDTA(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads,1,1))
        self.q_proj=nn.Conv2d(channels,channels,1); self.q_dw=nn.Conv2d(channels,channels,3,padding=1,groups=channels)
        self.k_proj=nn.Conv2d(channels,channels,1); self.k_dw=nn.Conv2d(channels,channels,3,padding=1,groups=channels)
        self.v_proj=nn.Conv2d(channels,channels,1); self.v_dw=nn.Conv2d(channels,channels,3,padding=1,groups=channels)
        self.project_out=nn.Conv2d(channels,channels,1)
    def forward(self, q_x, kv_x):
        b,c,h,w=q_x.shape
        q=self.q_dw(self.q_proj(q_x)).view(b,self.num_heads,c//self.num_heads,-1)
        k=self.k_dw(self.k_proj(kv_x)).view(b,self.num_heads,c//self.num_heads,-1)
        v=self.v_dw(self.v_proj(kv_x)).view(b,self.num_heads,c//self.num_heads,-1)
        q,k=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        attn=(q@k.transpose(-2,-1))*self.temperature; attn=attn.softmax(dim=-1)
        return self.project_out((attn@v).view(b,c,h,w))

class GatedDconvFFN(nn.Module):
    def __init__(self, channels, expansion=2.66):
        super().__init__()
        h=int(channels*expansion)
        self.proj_in=nn.Conv2d(channels,h*2,1); self.dw=nn.Conv2d(h*2,h*2,3,padding=1,groups=h*2)
        self.proj_out=nn.Conv2d(h,channels,1)
    def forward(self, x):
        x=self.dw(self.proj_in(x)); x1,x2=x.chunk(2,dim=1); return self.proj_out(F.gelu(x1)*x2)

class CrossRestormerBlock(nn.Module):
    def __init__(self, channels, num_heads=8, use_cross_attn=True):
        super().__init__()
        self.use_cross_attn = use_cross_attn
        self.norm_sa=nn.LayerNorm(channels); self.self_attn=CrossMDTA(channels,num_heads)
        if use_cross_attn:
            self.norm1=nn.LayerNorm(channels); self.attn=CrossMDTA(channels,num_heads)
        self.norm2=nn.LayerNorm(channels)
        self.ffn=GatedDconvFFN(channels)
    def forward(self, mid_x, ll_x):
        b,c,h,w=mid_x.shape
        n=self.norm_sa(mid_x.flatten(2).transpose(1,2)).transpose(1,2).view(b,c,h,w)
        x=mid_x+self.self_attn(n,n)
        if self.use_cross_attn:
            nm=self.norm1(x.flatten(2).transpose(1,2)).transpose(1,2).view(b,c,h,w)
            x=x+self.attn(nm,ll_x)
        nx=self.norm2(x.flatten(2).transpose(1,2)).transpose(1,2).view(b,c,h,w)
        return x+self.ffn(nx)

class LLEncoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(in_c,out_c,3,padding=1,bias=False),nn.GELU(),
                               nn.Conv2d(out_c,out_c,3,padding=1,bias=False),nn.GELU())
        self.residual=nn.Conv2d(in_c,out_c,1,bias=False)
        sx=torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],dtype=torch.float32)
        sy=torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],dtype=torch.float32)
        sk=torch.stack([sx,sy]).unsqueeze(1).repeat(in_c,1,1,1)
        self.register_buffer('sobel_kernel',sk)
        self.sobel_in_ch=in_c
        self.sobel_proj=nn.Sequential(nn.Conv2d(2*in_c,out_c,1,bias=False),nn.GELU())
        self.fuse=nn.Sequential(nn.Conv2d(out_c*2,out_c,1,bias=False),nn.GELU())
    def forward(self, ll):
        cf=self.cnn(ll)+self.residual(ll)
        with torch.no_grad():
            grad=F.conv2d(ll,self.sobel_kernel,padding=1,groups=self.sobel_in_ch)
        gf=self.sobel_proj(grad)
        return self.fuse(torch.cat([cf,gf],dim=1))

class MidFrequencyTransformer(nn.Module):
    def __init__(self, in_c, dim, num_blocks, use_cross_attn=True):
        super().__init__()
        self.proj_in=nn.Conv2d(in_c*2,dim,3,padding=1)
        self.blocks=nn.ModuleList([CrossRestormerBlock(dim,use_cross_attn=use_cross_attn)
                                   for _ in range(num_blocks)])
        self.proj_out=nn.Conv2d(dim,in_c*2,3,padding=1)
    def forward(self, lh, hl, ll_feat):
        x=self.proj_in(torch.cat([lh,hl],dim=1))
        for blk in self.blocks: x=blk(x,ll_feat)
        x=self.proj_out(x); return torch.chunk(x,2,dim=1)

class EdgeEnhancedHHGate(nn.Module):
    def __init__(self, ll_dim, hh_dim, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.ms_conv=nn.ModuleList([nn.Sequential(
                nn.Conv2d(hh_dim,hh_dim,3,padding=r,dilation=r,groups=hh_dim,bias=False),
                nn.Conv2d(hh_dim,hh_dim,1,bias=False),nn.GELU()) for r in (1,2,4)])
            self.ms_fuse=nn.Sequential(nn.Conv2d(hh_dim*3,hh_dim,1,bias=False),nn.GELU())
            self.mask_net=nn.Sequential(nn.Conv2d(ll_dim,ll_dim//2,3,padding=1,bias=False),nn.GELU(),
                nn.Conv2d(ll_dim//2,hh_dim,3,padding=1,bias=False),nn.GELU(),
                nn.Conv2d(hh_dim,hh_dim,1,bias=False),nn.Sigmoid())
            self.res_scale=nn.Parameter(torch.ones(1,hh_dim,1,1)*0.5)
            self.refine=nn.Sequential(
                nn.Conv2d(hh_dim,hh_dim,3,padding=1,groups=hh_dim,bias=False),
                nn.Conv2d(hh_dim,hh_dim,1,bias=False),nn.GELU(),
                nn.Conv2d(hh_dim,hh_dim,3,padding=1,groups=hh_dim,bias=False),
                nn.Conv2d(hh_dim,hh_dim,1,bias=False))
        else:
            self.passthrough = nn.Sequential(nn.Conv2d(hh_dim,hh_dim,3,padding=1),nn.GELU(),
                                             nn.Conv2d(hh_dim,hh_dim,3,padding=1))
    def forward(self, hh, ll_feat):
        if self.enabled:
            ms=torch.cat([c(hh) for c in self.ms_conv],dim=1); hh_ms=self.ms_fuse(ms)
            mask=self.mask_net(ll_feat); hh_g=hh_ms*mask+hh*self.res_scale
            return hh_g+self.refine(hh_g)
        return hh + self.passthrough(hh)


# ══════════════════════════════════════════════════════════════════════════════
# Ablated Models
# ══════════════════════════════════════════════════════════════════════════════

class AblatedRestormerSWT(nn.Module):
    """
    Supports return_bands=True for SWT-based models (for AdaptiveBandLoss)
    and image-only mode for no_swt variants.
    """
    def __init__(self, config, mode="baseline"):
        super().__init__()
        self.mode = mode
        c = config.IN_CHANNELS
        dim = config.MID_DIM
        nb = config.NUM_TRANSFORMER_BLOCKS

        use_swt    = mode not in ("no_swt", "no_swt_no_refine")
        use_cross  = mode != "no_cross_attn_hh"
        use_hh     = mode != "no_cross_attn_hh"
        use_refine = mode not in ("no_swt_no_refine",)

        self.use_swt = use_swt
        self.use_refine = use_refine

        if use_swt:
            self.swt_proc = SWTProcessor(level=config.SWT_LEVEL)

        self.ll_encoder = LLEncoder(c, dim)
        self.mid_transformer = MidFrequencyTransformer(c, dim, nb, use_cross_attn=use_cross)
        self.hh_gate = EdgeEnhancedHHGate(dim, c, enabled=use_hh)
        self.ll_out_proj = nn.Conv2d(dim, c, 1)

        if use_refine:
            self.refine = nn.Sequential(
                nn.Conv2d(c*2, 64, 3, padding=1), nn.GELU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                nn.Conv2d(64, c, 3, padding=1))

        if not use_swt:
            # Direct pixel-space path (no frequency decomposition)
            self.direct_encoder = nn.Sequential(
                nn.Conv2d(c, dim, 3, padding=1), nn.GELU(),
                nn.Conv2d(dim, dim, 3, padding=1), nn.GELU())
            self.direct_decoder = nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
                nn.Conv2d(dim, c, 3, padding=1))

    def forward(self, x, return_bands=False):
        if not self.use_swt:
            feat = self.direct_encoder(x)
            out = x + self.direct_decoder(feat)
            if self.use_refine:
                out = out + self.refine(torch.cat([out, x], dim=1))
            if return_bands:
                # Return dummy bands for loss compatibility (won't be used)
                return out, None, None
            return out

        norm_bands, stds = self.swt_proc.forward_transform(x)
        ll_feat = self.ll_encoder(norm_bands['LL'])
        ll_out  = self.ll_out_proj(ll_feat)
        lh_r, hl_r = self.mid_transformer(norm_bands['LH'], norm_bands['HL'], ll_feat)
        hh_c = self.hh_gate(norm_bands['HH'], ll_feat)
        restored = {'LL':ll_out,'LH':lh_r,'HL':hl_r,'HH':hh_c}
        swt_out = self.swt_proc.inverse_transform(restored, stds)

        if self.use_refine:
            output = swt_out + self.refine(torch.cat([swt_out, x], dim=1))
        else:
            output = swt_out

        if return_bands:
            return output, restored, norm_bands
        return output


# ══════════════════════════════════════════════════════════════════════════════
# Config (matching Our_Model exactly)
# ══════════════════════════════════════════════════════════════════════════════
class AblationConfig:
    BASE_DIR = MODEL_SRC
    DEVICE = "cuda"
    IN_CHANNELS = 1
    SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4
    MID_DIM = 96
    DROPOUT = 0.1
    INITIAL_BAND_WEIGHTS = {"LL":0.25,"LH":0.25,"HL":0.25,"HH":0.25}
    EPSILON = 1e-6
    EDGE_LOSS_WEIGHT = 0.15
    IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = 0.4
    IMAGE_LPIPS_WEIGHT = 0.05
    WARMUP_EPOCHS = 5


# ══════════════════════════════════════════════════════════════════════════════
# Dataset (IDENTICAL to Our_Model's MRIDataset)
# ══════════════════════════════════════════════════════════════════════════════
class MRIDataset(Dataset):
    def __init__(self, split):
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
        inp_n = (inp / scale).clip(0, 1)
        tgt_n = (tgt / scale).clip(0, 1)
        if self.augment:
            if random.random() > 0.5:
                inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
            if random.random() > 0.5:
                inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
        if inp_n.ndim == 2:
            inp_n = inp_n[np.newaxis]; tgt_n = tgt_n[np.newaxis]
        return torch.from_numpy(inp_n), torch.from_numpy(tgt_n), torch.tensor(scale, dtype=torch.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Image-Only Loss (for no_swt variants that can't use band loss)
# ══════════════════════════════════════════════════════════════════════════════
class ImageOnlyLoss(nn.Module):
    """Same image-level losses as AdaptiveBandLoss but without band component."""
    def __init__(self, config):
        super().__init__()
        from torchmetrics.image import StructuralSimilarityIndexMeasure
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(config.DEVICE)
        self.edge = SobelEdgeLoss(fft_weight=0.2)
        self.lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(config.DEVICE)
        for p in self.lpips_fn.parameters(): p.requires_grad = False
        self.edge_w = config.EDGE_LOSS_WEIGHT
        self.l1_w = config.IMAGE_L1_WEIGHT
        self.ssim_w = config.IMAGE_SSIM_WEIGHT
        self.lpips_w = config.IMAGE_LPIPS_WEIGHT
        self.charb_eps = 1e-3

    def charbonnier(self, pred, target):
        return torch.mean(torch.sqrt((pred - target)**2 + self.charb_eps**2))

    def forward(self, pred_image, target_image):
        loss = self.l1_w * self.charbonnier(pred_image, target_image)
        loss += self.edge_w * self.edge(pred_image, target_image)
        pc = pred_image.clamp(0,1); tc = target_image.clamp(0,1)
        loss += self.ssim_w * (1.0 - self.ssim(pc, tc))
        with torch.amp.autocast(device_type=pred_image.device.type, enabled=False):
            p3 = pc.float().repeat(1,3,1,1)*2-1; t3 = tc.float().repeat(1,3,1,1)*2-1
            loss += self.lpips_w * self.lpips_fn(p3, t3).mean()
        return loss


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation (IDENTICAL to Our_Model's evaluate_full)
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate_full(model, loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, split_name="test"):
    model.eval()
    fid_fn.reset()
    psnr_in, psnr_out, ssim_in, ssim_out, lpips_in, lpips_out = [],[],[],[],[],[]

    for inp, tgt, scale in tqdm(loader, desc=f"  Eval [{split_name}]"):
        inp, tgt = inp.to(device), tgt.to(device)
        scale_v = scale.view(-1,1,1,1).to(device)
        out = model(inp)

        out_phys = (out * scale_v).clamp(0)
        tgt_phys = (tgt * scale_v).clamp(0)
        inp_phys = (inp * scale_v).clamp(0)
        mx = tgt_phys.flatten(1).max(dim=1).values.view(-1,1,1,1).clamp(min=1e-6)
        o_n = (out_phys/mx).clamp(0,1)
        i_n = (inp_phys/mx).clamp(0,1)
        t_n = (tgt_phys/mx).clamp(0,1)

        # FID (uint8 like original)
        o_uint8 = (o_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8)
        t_uint8 = (t_n.repeat(1,3,1,1).clamp(0,1)*255).to(torch.uint8)
        fid_fn.update(t_uint8, real=True)
        fid_fn.update(o_uint8, real=False)

        for b in range(inp.shape[0]):
            psnr_in.append(psnr_fn(i_n[b:b+1], t_n[b:b+1]).item())
            psnr_out.append(psnr_fn(o_n[b:b+1], t_n[b:b+1]).item())
            ssim_in.append(ssim_fn(i_n[b:b+1], t_n[b:b+1]).item())
            ssim_out.append(ssim_fn(o_n[b:b+1], t_n[b:b+1]).item())
            i3 = i_n[b:b+1].float().repeat(1,3,1,1)*2-1
            o3 = o_n[b:b+1].float().repeat(1,3,1,1)*2-1
            t3 = t_n[b:b+1].float().repeat(1,3,1,1)*2-1
            lpips_in.append(lpips_fn(i3, t3).mean().item())
            lpips_out.append(lpips_fn(o3, t3).mean().item())

    return {
        "psnr_in": np.mean(psnr_in), "psnr_out": np.mean(psnr_out),
        "ssim_in": np.mean(ssim_in), "ssim_out": np.mean(ssim_out),
        "lpips_in": np.mean(lpips_in), "lpips_out": np.mean(lpips_out),
        "fid": fid_fn.compute().item(),
        "psnr_in_std": np.std(psnr_in), "psnr_out_std": np.std(psnr_out),
        "ssim_in_std": np.std(ssim_in), "ssim_out_std": np.std(ssim_out),
        "lpips_in_std": np.std(lpips_in), "lpips_out_std": np.std(lpips_out),
        "n_samples": len(psnr_in),
    }


def write_eval_summary(path, model_name, results, extra=""):
    with open(path, "w") as f:
        f.write(f"{model_name} -- Test Evaluation\n{'='*60}\n")
        if extra: f.write(extra + "\n")
        f.write(f"\nSamples: {results['n_samples']}\n\n")
        f.write(f"{'Metric':<24} {'Input':>20} {'Output':>20}\n{'-'*64}\n")
        f.write(f"{'PSNR (dB)':<24} {results['psnr_in']:.4f} +/- {results['psnr_in_std']:.4f}   {results['psnr_out']:.4f} +/- {results['psnr_out_std']:.4f}\n")
        f.write(f"{'SSIM':<24} {results['ssim_in']:.4f} +/- {results['ssim_in_std']:.4f}   {results['ssim_out']:.4f} +/- {results['ssim_out_std']:.4f}\n")
        f.write(f"{'LPIPS':<24} {results['lpips_in']:.4f} +/- {results['lpips_in_std']:.4f}   {results['lpips_out']:.4f} +/- {results['lpips_out_std']:.4f}\n")
        f.write(f"\nFID:            {results['fid']:.4f}\n")
    print(f"  -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main: Train + Evaluate one ablation
# ══════════════════════════════════════════════════════════════════════════════
def main():
    global device
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["no_swt","no_cross_attn_hh","no_swt_no_refine"])
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    mode = args.mode

    out_dir = os.path.join(OUTPUT_ROOT, mode)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    test_dir = os.path.join(out_dir, "test")
    vis_dir  = os.path.join(out_dir, "visualization")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    print("="*65)
    print(f"ABLATION: {mode}  (GPU {args.gpu})")
    print(f"Output: {out_dir}")
    print(f"Training: {NUM_EPOCHS} epochs, patience={PATIENCE}, BS={BATCH_SIZE}, LR={LR:.2e}")
    print("="*65)

    # Config
    cfg = AblationConfig()
    cfg.DEVICE = str(device)

    # Model
    model = AblatedRestormerSWT(cfg, mode=mode).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} ({n_params/1e6:.2f}M)")

    # Datasets (with augmentation like original)
    train_ds = MRIDataset('train')
    val_ds   = MRIDataset('val')
    test_ds  = MRIDataset('test')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # Loss
    uses_bands = model.use_swt
    if uses_bands:
        criterion = AdaptiveBandLoss(cfg)
        swt_target = SWTProcessor(level=cfg.SWT_LEVEL).to(device)
    else:
        criterion = ImageOnlyLoss(cfg)

    # Metrics (IDENTICAL to original)
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = lpips_lib.LPIPS(net="alex", verbose=False).to(device)
    fid_fn   = FrechetInceptionDistance(normalize=False).to(device)
    for p in lpips_fn.parameters(): p.requires_grad = False

    # Optimizer + Scheduler (IDENTICAL to Our_Model)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
    warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01,
                                                end_factor=1.0, total_iters=WARMUP)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer,
                                                 schedulers=[warmup_sched, cosine_sched],
                                                 milestones=[WARMUP])

    best_psnr = -1; best_epoch = 0; patience_counter = 0
    summary_lines = []
    t_start = time.time()

    # ── Training Loop (IDENTICAL to Our_Model) ────────────────────────────────
    for epoch in range(1, NUM_EPOCHS+1):
        model.train()
        epoch_loss = 0; n_batches = 0
        epoch_band_losses = {'LL':0,'LH':0,'HL':0,'HH':0}

        for inputs, targets, scale in tqdm(train_loader, desc=f"E{epoch}/{NUM_EPOCHS}", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            if uses_bands:
                outputs, pred_bands, _ = model(inputs, return_bands=True)
                with torch.no_grad():
                    target_bands, _ = swt_target.forward_transform(targets)
                loss, b_losses = criterion(pred_bands, target_bands,
                                           pred_image=outputs, target_image=targets)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            loss = loss / GRAD_ACCUM
            loss.backward()

            if (n_batches + 1) % GRAD_ACCUM == 0 or (n_batches + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * GRAD_ACCUM; n_batches += 1
            if uses_bands:
                for k in epoch_band_losses:
                    if k in b_losses: epoch_band_losses[k] += b_losses[k].item()

        scheduler.step()
        if uses_bands:
            avg_band = {k: v/max(n_batches,1) for k,v in epoch_band_losses.items()}
            criterion.update_weights(avg_band)

        torch.cuda.empty_cache()

        # ── Validation (same metric computation as Our_Model) ─────────────
        model.eval()
        val_psnr_list = []
        val_ssim_list = []
        val_lpips_list = []
        with torch.no_grad():
            for vi, vt, vs in val_loader:
                vi, vt = vi.to(device), vt.to(device)
                sv = vs.view(-1,1,1,1).to(device)
                vo = model(vi)
                op = (vo*sv).clamp(0); tp = (vt*sv).clamp(0)
                mx = tp.flatten(1).max(1).values.view(-1,1,1,1).clamp(min=1e-6)
                on = (op/mx).clamp(0,1); tn = (tp/mx).clamp(0,1)
                for b in range(vi.shape[0]):
                    val_psnr_list.append(psnr_fn(on[b:b+1], tn[b:b+1]).item())
                    val_ssim_list.append(ssim_fn(on[b:b+1], tn[b:b+1]).item())
                    ol = on[b:b+1].repeat(1,3,1,1)*2-1; tl = tn[b:b+1].repeat(1,3,1,1)*2-1
                    val_lpips_list.append(lpips_fn(ol, tl).mean().item())

        vp = np.mean(val_psnr_list)
        vs_val = np.mean(val_ssim_list)
        vl = np.mean(val_lpips_list)
        lr_now = optimizer.param_groups[0]['lr']

        line = f"  E{epoch:3d} | Loss={epoch_loss/n_batches:.4f} | PSNR={vp:.2f} | SSIM={vs_val:.4f} | LPIPS={vl:.5f} | LR={lr_now:.2e}"
        print(line, flush=True)
        summary_lines.append(line)

        # ── Best + early stopping ─────────────────────────────────────────
        if vp > best_psnr:
            best_psnr = vp; best_epoch = epoch; patience_counter = 0
            torch.save({"epoch":epoch, "state_dict":model.state_dict(),
                        "best_psnr":best_psnr, "best_ssim":vs_val, "best_lpips":vl},
                       os.path.join(ckpt_dir, "best_model.pth"))
            print(f"    -> Best (PSNR={best_psnr:.2f})", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE and epoch > 15:
                print(f"    Early stopping at epoch {epoch}", flush=True)
                break

        torch.cuda.empty_cache()

    total_time = time.time() - t_start
    actual_epochs = len(summary_lines)
    print(f"\n  Training complete: {actual_epochs} epochs, best={best_epoch}, PSNR={best_psnr:.4f} ({total_time/3600:.1f}h)", flush=True)

    # ── Save training summary ─────────────────────────────────────────────────
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(f"Restormer-SWT [{mode}] -- Training Summary\n{'='*60}\n")
        f.write(f"Parameters:      {n_params:,} ({n_params/1e6:.2f}M)\n")
        f.write(f"Total epochs:    {actual_epochs}/{NUM_EPOCHS}\n")
        f.write(f"Best epoch:      {best_epoch}\n")
        if actual_epochs < NUM_EPOCHS: f.write(f"Early stopped:   Yes (patience={PATIENCE})\n")
        f.write(f"\nEpoch,Loss,ValPSNR,ValSSIM,ValLPIPS,LR\n")
        for line in summary_lines:
            f.write(line.strip() + "\n")

    # ── Load best and evaluate on TEST (same as Our_Model) ────────────────────
    print(f"\n{'='*60}")
    print(f"Test Evaluation (best epoch={best_epoch})")
    ckpt = torch.load(os.path.join(ckpt_dir, "best_model.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    torch.cuda.empty_cache()

    test_results = evaluate_full(model, test_loader, psnr_fn, ssim_fn, lpips_fn, fid_fn, "test")
    test_results["n_params"] = n_params
    test_results["best_epoch"] = best_epoch
    test_results["mode"] = mode

    extra_info = f"Best epoch: {best_epoch}  |  Params: {n_params/1e6:.2f}M  |  Trained {actual_epochs} epochs"
    write_eval_summary(os.path.join(test_dir, "summary.txt"),
                       f"Restormer-SWT [{mode}]", test_results, extra_info)
    with open(os.path.join(test_dir, "results.json"), "w") as f:
        json.dump(test_results, f, indent=2)

    print(f"\n  Test: PSNR={test_results['psnr_out']:.4f} SSIM={test_results['ssim_out']:.4f} "
          f"LPIPS={test_results['lpips_out']:.4f} FID={test_results['fid']:.4f}")
    print(f"\n{'='*65}")
    print(f"ABLATION [{mode}] COMPLETE ({total_time/3600:.1f} hours)")
    print(f"  Results: {test_dir}/summary.txt")
    print(f"{'='*65}", flush=True)


if __name__ == "__main__":
    main()
