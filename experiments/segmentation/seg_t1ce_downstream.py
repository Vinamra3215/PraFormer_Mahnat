#!/usr/bin/env python3
"""
BraTS 2021 T1ce downstream segmentation, step 2: few-shot fine-tuning of each T1-pretrained
denoiser on 5% of the T1ce training patients (15 epochs, AdamW lr 5e-5; L1 loss, DMID keeps
its diffusion noise-prediction MSE). Without a validation split, the epoch with the highest
mean training PSNR (lowest training loss for DMID) is kept.
Step 1 (segmenter): train_segresnet.py. Step 3 (evaluation): eval_with_std.py.

Usage:
  python seg_t1ce_downstream.py --gpu 0 --models Ours DMID FSQ_VQVAE
  python seg_t1ce_downstream.py --gpu 1 --models NAFNet Restormer Pureformer
  python seg_t1ce_downstream.py --gpu 0 --models DnCNN MWCNN
"""
import os, sys, glob, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from tqdm import tqdm
from monai.losses import DiceCELoss

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
COMP_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/competing_methods"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

BRATS_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/segmentation_dataset_with_ground_truth_masks"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Downstream-finally"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
NUM_CLASSES = 4
CROP_SIZE = 240

# ── Checkpoint paths (1-8 HP-tuned) ──────────────────────────────────────────
OUR_CKPT = "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/Restormer_SWT_T1_1-8_final/checkpoints/best_model.pth"
COMPETING_CKPTS = {
    "NAFNet":    "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/NAFNet/checkpoints/best_model.pth",
    "FSQ_VQVAE": "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/FSQ_VQVAE/checkpoints/best_model.pth",
    "DMID":      "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/DMID/checkpoints/best_model.pth",
    "Restormer": "/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/Restormer/checkpoints/best_model.pth",
    "Pureformer":"/home/B24CM1068/Vinamra_and_Parneeka_New_Results/competing_methods/Pureformer/checkpoints/best_model.pth",
    "DnCNN":     "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/DnCNN_1-8/checkpoints/best_model.pth",
    "MWCNN":     "/home/B24CM1068/Vinamra_Parneeka_root/Model Output/MWCNN_1-8/checkpoints/best_model.pth",
}

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def estimate_sigma(img, bg_pct=10):
    th = np.percentile(img, bg_pct)
    bg = img[img <= th]
    if len(bg) == 0 or np.mean(bg) < 1e-8:
        return np.std(img) * 0.1
    return max(np.mean(bg) / np.sqrt(np.pi / 2.0), 1e-8)


def add_rician(clean, sigma):
    n1 = np.random.normal(0, sigma, clean.shape)
    n2 = np.random.normal(0, sigma, clean.shape)
    return np.sqrt((clean + n1)**2 + n2**2).astype(np.float32)


def center_crop(img, size=CROP_SIZE):
    h, w = img.shape[:2]
    sh, sw = max(0,(h-size)//2), max(0,(w-size)//2)
    c = img[sh:sh+size, sw:sw+size]
    if c.shape[0]<size or c.shape[1]<size:
        c = np.pad(c, ((0,size-c.shape[0]),(0,size-c.shape[1])))
    return c


# ══════════════════════════════════════════════════════════════════════════════
# Model Builders — dims match the HP-tuned checkpoints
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
        # HP-tuned: width=48
        return NAFNet(img_channel=1, width=48, middle_blk_num=1,
                      enc_blk_nums=[2,2,4,8], dec_blk_nums=[2,2,2,2]).to(device)
    elif name == "FSQ_VQVAE":
        sys.path.insert(0, os.path.join(COMP_SRC, "FSQ_VQVAE"))
        from fsq_vqvae_arch import FSQ_VQVAE
        # HP-tuned: base_ch=48, num_res_blocks=3
        return FSQ_VQVAE(in_ch=1, base_ch=48, levels=[8,8,8,8,8],
                         num_res_blocks=3).to(device)
    elif name == "DMID":
        sys.path.insert(0, os.path.join(COMP_SRC, "DMID"))
        from dmid_arch import ConditionalUNet
        # base_ch=64 (DMID default dims)
        return ConditionalUNet(in_ch=2, out_ch=1, base_ch=64,
                               ch_mult=(1,2,4,4), num_res_blocks=2, dropout=0.1).to(device)
    elif name == "Restormer":
        sys.path.insert(0, os.path.join(COMP_SRC, "Restormer"))
        from restormer_arch import Restormer
        # HP-tuned: dim=48, num_blocks=[4,6,6,8], ffn=2.1202306016876
        return Restormer(inp_channels=1, out_channels=1, dim=48,
                         num_blocks=[4,6,6,8], num_refinement_blocks=4,
                         heads=[1,2,4,8], ffn_expansion_factor=2.1202306016876,
                         bias=False, LayerNorm_type='WithBias').to(device)
    elif name == "Pureformer":
        sys.path.insert(0, os.path.join(COMP_SRC, "Pureformer"))
        from pureformer_arch import Pureformer
        # HP-tuned: dim=48, num_blocks=[4,6,6,8], ffn=2.631832981515177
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
# Dataset
# ══════════════════════════════════════════════════════════════════════════════
class T1ceSliceDataset(Dataset):
    def __init__(self, patient_dirs, for_seg=False, augment=False):
        self.for_seg = for_seg
        self.augment = augment
        self.images = []; self.masks = []; self.noisy = []
        for pd in tqdm(patient_dirs, desc="  Loading T1ce"):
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
                if s.max() > 0 and (s>0).sum()/s.size >= 0.001:
                    sl = center_crop((vol[:,:,z]/p99).clip(0,1))
                    mapped = np.zeros_like(s, dtype=np.int64)
                    for old, new in LABEL_MAP.items():
                        mapped[s==old] = new
                    mapped = center_crop(mapped)
                    if for_seg:
                        self.images.append(sl.astype(np.float16))
                        self.masks.append(mapped.astype(np.int8))
                    else:
                        sigma = estimate_sigma(sl*100)/100.0
                        noisy = add_rician(sl, sigma).clip(0,1)
                        self.images.append(sl.astype(np.float16))
                        self.noisy.append(noisy.astype(np.float16))
        print(f"  Total: {len(self.images)} slices")

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        if self.for_seg:
            img = self.images[idx].astype(np.float32)
            mask = self.masks[idx].astype(np.int64)
            if self.augment:
                if random.random()>0.5: img=np.flip(img,0).copy(); mask=np.flip(mask,0).copy()
                if random.random()>0.5: img=np.flip(img,1).copy(); mask=np.flip(mask,1).copy()
                k=random.randint(0,3)
                if k>0: img=np.rot90(img,k).copy(); mask=np.rot90(mask,k).copy()
            return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(mask)
        else:
            clean = self.images[idx].astype(np.float32)
            noisy = self.noisy[idx].astype(np.float32)
            if self.augment:
                if random.random()>0.5: clean=np.flip(clean,0).copy(); noisy=np.flip(noisy,0).copy()
                if random.random()>0.5: clean=np.flip(clean,1).copy(); noisy=np.flip(noisy,1).copy()
            return torch.from_numpy(noisy).unsqueeze(0), torch.from_numpy(clean).unsqueeze(0)


# ══════════════════════════════════════════════════════════════════════════════
# Fine-tune denoisers
# ══════════════════════════════════════════════════════════════════════════════
def finetune_denoiser(name, ckpt_path, train_ds, device, out_dir, epochs=15):
    ft_ckpt = os.path.join(out_dir, "denoisers", name, "best_model.pth")
    os.makedirs(os.path.dirname(ft_ckpt), exist_ok=True)

    model = load_model(name, ckpt_path, device)
    model.train()

    diffusion = None
    if name == "DMID":
        diffusion = get_dmid_diffusion(device)

    bs = 2 if name == "DMID" else 8
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2,
                        pin_memory=True, drop_last=True)
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    best_psnr = float('-inf')

    for epoch in range(1, epochs+1):
        ep_loss, ep_psnr, nb = 0, 0, 0
        for noisy, clean in tqdm(loader, desc=f"  {name} E{epoch}/{epochs}", leave=False):
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                if name == "DMID":
                    # Diffusion training: predict noise
                    t_rand = torch.randint(0, 1000, (noisy.shape[0],), device=device)
                    noise = torch.randn_like(clean)
                    alpha_bar = diffusion.alpha_bar[t_rand].view(-1,1,1,1)
                    noisy_t = torch.sqrt(alpha_bar) * clean + torch.sqrt(1 - alpha_bar) * noise
                    pred_noise = model(noisy_t, t_rand, noisy)
                    loss = F.mse_loss(pred_noise, noise)
                else:
                    out = model(noisy)
                    if isinstance(out, tuple): out = out[0]
                    loss = F.l1_loss(out, clean)

            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            ep_loss += loss.item()

            # PSNR (for non-DMID models)
            if name != "DMID":
                mse = ((out.detach().clamp(0,1)-clean)**2).mean()
                ep_psnr += (10*torch.log10(1.0/(mse+1e-8))).item()
            else:
                ep_psnr += -loss.item()  # use neg loss as proxy
            nb += 1

        avg_metric = ep_psnr/nb
        print(f"    {name} E{epoch} | Loss={ep_loss/nb:.4f} | Metric={avg_metric:.4f}")
        if avg_metric > best_psnr:
            best_psnr = avg_metric
            torch.save({"epoch":epoch,"state_dict":model.state_dict(),"best_psnr":best_psnr}, ft_ckpt)

    del model; torch.cuda.empty_cache()
    return ft_ckpt


# ══════════════════════════════════════════════════════════════════════════════
# Evaluate segmentation (identical logic, with DMID inference)
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--models", nargs="+", required=True,
                        choices=["Ours","DMID","FSQ_VQVAE","NAFNet","Restormer","Pureformer","DnCNN","MWCNN"])
    parser.add_argument("--ft_pct", type=float, default=0.05,
                        help="Fraction of train patients for fine-tuning (default: 0.05)")
    parser.add_argument("--ft_epochs", type=int, default=15,
                        help="Number of fine-tuning epochs (default: 15)")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("="*65, flush=True)
    print("T1ce downstream segmentation: denoiser fine-tuning", flush=True)
    print(f"Models: {args.models}", flush=True)
    print(f"GPU: {args.gpu}", flush=True)
    print(f"Output: {OUTPUT_ROOT}", flush=True)
    print("="*65, flush=True)

    # Patient-level 70/10/20 split (seed 42), identical in all segmentation scripts
    all_patients = sorted(glob.glob(os.path.join(BRATS_ROOT, "BraTS2021_*")))
    random.shuffle(all_patients)
    n = len(all_patients)
    train_pats = all_patients[:int(0.7*n)]
    val_pats = all_patients[int(0.7*n):int(0.8*n)]
    test_pats = all_patients[int(0.8*n):]
    print(f"Patients: {n} | Train={len(train_pats)} | Val={len(val_pats)} | Test={len(test_pats)}")

    ft_train_pats = train_pats[:max(1, int(len(train_pats)*args.ft_pct))]
    print(f"Fine-tune ({args.ft_pct*100:.0f}%): Train={len(ft_train_pats)}")

    # ── Fine-tune denoisers ──────────────────────────────────────────
    print("\n" + "="*65)
    print(f"Fine-tuning denoisers on T1ce ({args.ft_pct*100:.0f}% data, {args.ft_epochs} epochs)")
    print("="*65)
    ft_ds = T1ceSliceDataset(ft_train_pats, for_seg=False, augment=True)

    all_ckpts = {}
    for name in args.models:
        if name == "Ours":
            all_ckpts[name] = OUR_CKPT
        else:
            all_ckpts[name] = COMPETING_CKPTS[name]

    for name, ckpt_path in all_ckpts.items():
        print(f"\nFine-tuning {name}...", flush=True)
        if name in ("DnCNN", "MWCNN"):   # DnCNN and MWCNN each start from a freshly seeded RNG
            random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        try:
            finetune_denoiser(name, ckpt_path, ft_ds, device, OUTPUT_ROOT, epochs=args.ft_epochs)
        except Exception as e:
            print(f"  ERROR: {name} failed: {e}")
            import traceback; traceback.print_exc()

    print(f"\nFine-tuned checkpoints: {os.path.join(OUTPUT_ROOT, 'denoisers')}")
    print("="*65)

if __name__ == "__main__":
    main()
