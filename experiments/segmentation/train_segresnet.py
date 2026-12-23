#!/usr/bin/env python3
"""
BraTS 2021 T1ce downstream segmentation, step 1: train the 2D SegResNet segmenter on clean
T1ce slices. The best checkpoint (validation Dice) is then frozen and used to evaluate all
denoisers (seg_t1ce_downstream.py fine-tunes them, eval_with_std.py evaluates them).

Usage:
  python train_segresnet.py --gpu 0
"""
import os, glob, random, argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from tqdm import tqdm
from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss

BRATS_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/segmentation_dataset_with_ground_truth_masks"
OUTPUT_ROOT = "/home/B24CM1068/Vinamra_Parneeka_root/Generalizations/Segmentation_T1ce"

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
LABEL_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
NUM_CLASSES = 4
CROP_SIZE = 240


def center_crop(img, size=CROP_SIZE):
    h, w = img.shape[:2]
    sh, sw = max(0,(h-size)//2), max(0,(w-size)//2)
    c = img[sh:sh+size, sw:sw+size]
    if c.shape[0]<size or c.shape[1]<size:
        c = np.pad(c, ((0,size-c.shape[0]),(0,size-c.shape[1])))
    return c


class T1ceSliceDataset(Dataset):
    """Tumour-containing axial T1ce slices (240x240) with their remapped labels."""
    def __init__(self, patient_dirs, augment=False):
        self.augment = augment
        self.images = []; self.masks = []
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
                    self.images.append(sl.astype(np.float16))
                    self.masks.append(mapped.astype(np.int8))
        print(f"  Total: {len(self.images)} slices")

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32)
        mask = self.masks[idx].astype(np.int64)
        if self.augment:
            if random.random()>0.5: img=np.flip(img,0).copy(); mask=np.flip(mask,0).copy()
            if random.random()>0.5: img=np.flip(img,1).copy(); mask=np.flip(mask,1).copy()
            k=random.randint(0,3)
            if k>0: img=np.rot90(img,k).copy(); mask=np.rot90(mask,k).copy()
        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(mask)


def train_segresnet(train_pats, val_pats, device, out_dir):
    print("\n" + "="*65)
    print("Training SegResNet on clean T1ce")
    print("="*65)
    ckpt_path = os.path.join(out_dir, "segresnet_ckpt", "best_model.pth")
    os.makedirs(os.path.join(out_dir, "segresnet_ckpt"), exist_ok=True)
    train_ds = T1ceSliceDataset(train_pats, augment=True)
    val_ds = T1ceSliceDataset(val_pats, augment=False)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Patient-level 70/10/20 split (seed 42), identical in all segmentation scripts
    all_patients = sorted(glob.glob(os.path.join(BRATS_ROOT, "BraTS2021_*")))
    random.shuffle(all_patients)
    n = len(all_patients)
    train_pats = all_patients[:int(0.7*n)]
    val_pats = all_patients[int(0.7*n):int(0.8*n)]
    test_pats = all_patients[int(0.8*n):]
    print(f"Patients: {n} | Train={len(train_pats)} | Val={len(val_pats)} | Test={len(test_pats)}")

    ckpt_path = train_segresnet(train_pats, val_pats, device, OUTPUT_ROOT)
    print(f"SegResNet checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
