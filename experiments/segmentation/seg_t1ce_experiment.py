import os, sys, glob, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
COMP_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/competing_methods"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

BRATS_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/segmentation_dataset_with_ground_truth_masks"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/Generalizations/Segmentation_T1ce"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
NUM_CLASSES = 4
CROP_SIZE = 240

COMPETING_CKPTS = {
    "NAFNet": "/home/B24CM1068/Vinamra_Parneeka_root/competing_methods/NAFNet/checkpoints/best_model.pth",
    "MambaIR": "/home/B24CM1068/Vinamra_Parneeka_root/competing_methods/MambaIR/checkpoints/best_model.pth",
    "FSQ_VQVAE": "/home/B24CM1068/Vinamra_Parneeka_root/competing_methods/FSQ_VQVAE/checkpoints/best_model.pth",
    "IR_SDE": "/home/B24CM1068/Vinamra_Parneeka_root/competing_methods/IR_SDE/checkpoints/best_model.pth",
    "Restormer": "/home/B24CM1068/Vinamra_Parneeka_root/competing_methods/Restormer/checkpoints/best_model.pth",
}
OUR_CKPT = "/home/B24CM1068/Vinamra_Parneeka_root/Generalizations/Our_Model/checkpoints/best_model.pth"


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
        return NAFNet(img_channel=1, width=32, middle_blk_num=1,
                      enc_blk_nums=[2,2,4,8], dec_blk_nums=[2,2,2,2]).to(device)
    elif name == "MambaIR":
        sys.path.insert(0, os.path.join(COMP_SRC, "MambaIR"))
        from mambair_arch import MambaIR
        return MambaIR(img_size=256, in_chans=1, embed_dim=48,
                       depths=(6,6,6,6), d_state=16, mlp_ratio=2.,
                       drop_path_rate=0.1, resi_connection='1conv').to(device)
    elif name == "FSQ_VQVAE":
        sys.path.insert(0, os.path.join(COMP_SRC, "FSQ_VQVAE"))
        from fsq_vqvae_arch import FSQ_VQVAE
        return FSQ_VQVAE(in_ch=1, base_ch=64, levels=[8,8,8,8,8],
                         num_res_blocks=2).to(device)
    elif name == "IR_SDE":
        sys.path.insert(0, os.path.join(COMP_SRC, "IR_SDE"))
        from unet_arch import SDEUNet
        class SDEWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = SDEUNet(in_ch=1, base_ch=32, ch_mult=(1,2,4,8), num_res_blocks=2)
            def forward(self, x):
                return self.net(x, mu=x, t=torch.zeros(x.shape[0], device=x.device))
        return SDEWrapper().to(device)
    elif name == "Restormer":
        sys.path.insert(0, os.path.join(COMP_SRC, "Restormer"))
        from restormer_arch import Restormer
        return Restormer(inp_channels=1, out_channels=1, dim=48,
                         num_blocks=[2,4,4,6], num_refinement_blocks=4,
                         heads=[1,2,4,8], ffn_expansion_factor=2.66,
                         bias=False, LayerNorm_type='WithBias').to(device)


def load_model(name, ckpt_path, device):
    model = build_model(name, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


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


def train_segresnet(train_pats, val_pats, device, out_dir):
    print("\n" + "="*65)
    print("PHASE 1: Training SegResNet on T1ce (full dataset)")
    print("="*65)
    ckpt_path = os.path.join(out_dir, "segresnet_ckpt", "best_model.pth")
    if os.path.exists(ckpt_path):
        print(f"  Checkpoint exists: {ckpt_path}, skipping training")
        return ckpt_path

    os.makedirs(os.path.join(out_dir, "segresnet_ckpt"), exist_ok=True)
    train_ds = T1ceSliceDataset(train_pats, for_seg=True, augment=True)
    val_ds = T1ceSliceDataset(val_pats, for_seg=True, augment=False)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    model = SegResNet(spatial_dims=2, in_channels=1, out_channels=NUM_CLASSES,
                      init_filters=48, blocks_down=(1,2,2,4), blocks_up=(1,1,1), dropout_prob=0.2).to(device)
    criterion = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    scaler = torch.amp.GradScaler('cuda')
    best_dice, patience_cnt = -1.0, 0

    for epoch in range(1, 51):
        model.train(); eloss = 0
        for imgs, masks in tqdm(train_loader, desc=f"SegResNet E{epoch}/50", leave=False):
            imgs, masks = imgs.to(device), masks.to(device).unsqueeze(1)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                loss = criterion(model(imgs), masks)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            eloss += loss.item()
        scheduler.step()

        model.eval(); vd_sum, nv = 0.0, 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs).argmax(dim=1)
                for b in range(imgs.shape[0]):
                    ds = sum((2*(preds[b]==c).float()*(masks[b]==c).float()).sum() /
                             ((preds[b]==c).float().sum()+(masks[b]==c).float().sum()+1e-8)
                             for c in range(1,NUM_CLASSES)) / (NUM_CLASSES-1)
                    vd_sum += ds.item(); nv += 1
        vd = vd_sum/max(nv,1)
        print(f"  SegResNet E{epoch} | Loss={eloss/len(train_loader):.4f} | Dice={vd:.4f}")
        if vd > best_dice:
            best_dice = vd; patience_cnt = 0
            torch.save({"epoch":epoch,"state_dict":model.state_dict(),"best_dice":best_dice}, ckpt_path)
            print(f"    -> Best (Dice={best_dice:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= 15: print("    Early stop"); break
    return ckpt_path


def finetune_denoiser(name, ckpt_path, train_ds, device, out_dir, epochs=15):
    ft_ckpt = os.path.join(out_dir, "denoisers", name, "best_model.pth")
    if os.path.exists(ft_ckpt):
        print(f"  {name}: checkpoint exists, skipping")
        return ft_ckpt
    os.makedirs(os.path.dirname(ft_ckpt), exist_ok=True)
    model = load_model(name, ckpt_path, device)
    model.train()
    bs = 2 if name == "MambaIR" else 8
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-5)
    scaler = torch.amp.GradScaler('cuda')
    best_psnr = 0

    for epoch in range(1, epochs+1):
        ep_loss, ep_psnr, nb = 0, 0, 0
        for noisy, clean in tqdm(loader, desc=f"  {name} E{epoch}/{epochs}", leave=False):
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model(noisy)
                if isinstance(out, tuple): out = out[0]
                loss = F.l1_loss(out, clean)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            ep_loss += loss.item()
            mse = ((out.detach().clamp(0,1)-clean)**2).mean()
            ep_psnr += (10*torch.log10(1.0/(mse+1e-8))).item(); nb += 1

        avg_psnr = ep_psnr/nb
        print(f"    {name} E{epoch} | Loss={ep_loss/nb:.4f} | PSNR={avg_psnr:.2f}")
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save({"epoch":epoch,"state_dict":model.state_dict(),"best_psnr":best_psnr}, ft_ckpt)
    return ft_ckpt


def evaluate_segmentation(seg_model, denoiser, test_pats, device, name):
    all_dice = []
    for pd in tqdm(test_pats, desc=f"  Eval {name}", leave=False):
        pid = os.path.basename(pd)
        t1ce_path = os.path.join(pd, f"{pid}_t1ce.nii.gz")
        seg_path = os.path.join(pd, f"{pid}_seg.nii.gz")
        if not os.path.exists(t1ce_path) or not os.path.exists(seg_path): continue
        vol = nib.load(t1ce_path).get_fdata().astype(np.float32)
        seg = nib.load(seg_path).get_fdata().astype(np.float32)
        p99 = np.percentile(vol, 99) + 1e-8

        for z in range(vol.shape[2]):
            s = seg[:,:,z]
            if s.max()==0 or (s>0).sum()/s.size < 0.001: continue
            sl = center_crop((vol[:,:,z]/p99).clip(0,1))
            mapped = np.zeros_like(s, dtype=np.int64)
            for old, new in LABEL_MAP.items(): mapped[s==old] = new
            mapped = center_crop(mapped)

            sigma = estimate_sigma(sl*100)/100.0
            noisy = add_rician(sl, sigma).clip(0,1)

            with torch.no_grad():
                inp_t = torch.from_numpy(noisy).float().unsqueeze(0).unsqueeze(0).to(device)
                if denoiser is not None:
                    with torch.amp.autocast('cuda'):
                        denoised = denoiser(inp_t)
                        if isinstance(denoised, tuple): denoised = denoised[0]
                        denoised = denoised.float().clamp(0,1)
                else:
                    denoised = torch.from_numpy(sl).float().unsqueeze(0).unsqueeze(0).to(device)
                pred = seg_model(denoised.float()).argmax(dim=1)[0]
                gt = torch.from_numpy(mapped).long().to(device)
                dice = []
                for c in range(1, NUM_CLASSES):
                    pc, gc = (pred==c).float(), (gt==c).float()
                    dice.append((2*(pc*gc).sum()/(pc.sum()+gc.sum()+1e-8)).item())
                all_dice.append(dice)

    arr = np.array(all_dice)
    return {"NCR": np.mean(arr[:,0]), "ED": np.mean(arr[:,1]), "ET": np.mean(arr[:,2]),
            "Mean": np.mean(arr), "n": len(arr)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--phase", type=str, default="all", choices=["seg","finetune","eval","all"])
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("="*65)
    print("T1ce SEGMENTATION EXPERIMENT")
    print(f"Output: {OUTPUT_ROOT}")
    print("="*65)

    all_patients = sorted(glob.glob(os.path.join(BRATS_ROOT, "BraTS2021_*")))
    random.shuffle(all_patients)
    n = len(all_patients)
    train_pats = all_patients[:int(0.7*n)]
    val_pats = all_patients[int(0.7*n):int(0.8*n)]
    test_pats = all_patients[int(0.8*n):]
    print(f"Patients: {n} | Train={len(train_pats)} | Val={len(val_pats)} | Test={len(test_pats)}")

    ft_train_pats = train_pats[:max(1, int(len(train_pats)*0.05))]
    ft_val_pats = val_pats[:max(1, int(len(val_pats)*0.05))]
    print(f"Fine-tune (5%): Train={len(ft_train_pats)} | Val={len(ft_val_pats)}")

    if args.phase in ["seg", "all"]:
        seg_ckpt = train_segresnet(train_pats, val_pats, device, OUTPUT_ROOT)
    else:
        seg_ckpt = os.path.join(OUTPUT_ROOT, "segresnet_ckpt", "best_model.pth")

    if args.phase in ["finetune", "all"]:
        print("\n" + "="*65)
        print("PHASE 2: Fine-tuning 6 denoisers on T1ce (5% data)")
        print("="*65)
        ft_ds = T1ceSliceDataset(ft_train_pats, for_seg=False, augment=True)

        all_ckpts = {"Ours": OUR_CKPT}
        all_ckpts.update(COMPETING_CKPTS)

        for name, ckpt in all_ckpts.items():
            print(f"\nFine-tuning {name}...")
            try:
                finetune_denoiser(name, ckpt, ft_ds, device, OUTPUT_ROOT)
            except Exception as e:
                print(f"  ERROR: {name} failed: {e}")

    if args.phase in ["eval", "all"]:
        print("\n" + "="*65)
        print("PHASE 3: Evaluating all models")
        print("="*65)
        seg_model = SegResNet(spatial_dims=2, in_channels=1, out_channels=NUM_CLASSES,
                              init_filters=48, blocks_down=(1,2,2,4), blocks_up=(1,1,1), dropout_prob=0.2).to(device)
        ckpt = torch.load(seg_ckpt, map_location=device, weights_only=False)
        seg_model.load_state_dict(ckpt["state_dict"])
        seg_model.eval()
        print(f"SegResNet loaded (Dice={ckpt['best_dice']:.4f})")

        results = {}
        print("\n1. Clean T1ce (baseline)...")
        results["Clean"] = evaluate_segmentation(seg_model, None, test_pats, device, "Clean")
        print(f"   Clean Dice: {results['Clean']['Mean']:.4f}")

        model_names = ["Ours", "NAFNet", "MambaIR", "FSQ_VQVAE", "IR_SDE", "Restormer"]
        for name in model_names:
            ft_ckpt = os.path.join(OUTPUT_ROOT, "denoisers", name, "best_model.pth")
            if not os.path.exists(ft_ckpt):
                print(f"\n  {name}: no checkpoint, skipping"); continue
            print(f"\n{model_names.index(name)+2}. {name}...")
            try:
                denoiser = load_model(name, ft_ckpt, device)
                results[name] = evaluate_segmentation(seg_model, denoiser, test_pats, device, name)
                print(f"   {name} Dice: {results[name]['Mean']:.4f}")
                del denoiser; torch.cuda.empty_cache()
            except Exception as e:
                print(f"   ERROR: {e}")

        with open(os.path.join(OUTPUT_ROOT, "results.txt"), "w") as f:
            f.write(f"T1ce Segmentation — Denoiser Comparison\n{'='*70}\n\n")
            f.write(f"{'Method':<15} {'NCR/NET':<10} {'Edema':<10} {'Enhancing':<10} {'Mean':<10} {'Slices':<8}\n")
            f.write("-"*63 + "\n")
            for name in ["Clean"] + model_names:
                if name in results:
                    r = results[name]
                    f.write(f"{name:<15} {r['NCR']:.4f}     {r['ED']:.4f}     {r['ET']:.4f}     {r['Mean']:.4f}     {r['n']}\n")
            if "Clean" in results:
                f.write(f"\n{'='*70}\nRecovery Rates:\n")
                for name in model_names:
                    if name in results:
                        rec = (results[name]['Mean'] - results.get('Noisy',results['Clean'])['Mean']) / \
                              (results['Clean']['Mean'] - results.get('Noisy',results['Clean'])['Mean'] + 1e-8) * 100
                        f.write(f"  {name}: {rec:.1f}%\n")

        print(f"\n{'='*65}")
        print("FINAL RESULTS:")
        print(f"{'Method':<15} {'Mean Dice':<10}")
        print("-"*25)
        for name in ["Clean"] + model_names:
            if name in results:
                print(f"{name:<15} {results[name]['Mean']:.4f}")
        print(f"\nSaved to: {OUTPUT_ROOT}/results.txt")
        print("="*65)


if __name__ == "__main__":
    main()
