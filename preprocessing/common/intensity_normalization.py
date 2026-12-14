"""
Load-time intensity normalisation and augmentation applied to every paired
(.npz with keys 'input'/'target') dataset by the training and evaluation scripts
(train_final.py, run_loo_all.py, Re-evaluation/re_evaluate_all.py,
T2-Results/*.py, Knee-Results/run_knee_cross_organ.py).

The .npz files store raw RSS magnitudes (float32, scanner units); no
normalisation happens at dataset-build time.
"""
import random
import numpy as np


def normalize_pair(inp, tgt):
    """Divide input and target by the 99th percentile of the TARGET slice, clip to [0, 1].

    Returns (inp_n, tgt_n, scale). `scale` is kept so that evaluation can map back
    to scanner units; metrics are computed on the [0, 1] images.
    """
    scale = np.percentile(tgt, 99) + 1e-8
    inp_n = (inp / scale).clip(0, 1)
    tgt_n = (tgt / scale).clip(0, 1)
    return inp_n.astype(np.float32), tgt_n.astype(np.float32), scale


def augment_pair(inp_n, tgt_n):
    """Training-time augmentation used by train_final.py and run_loo_all.py
    (the T2 and knee transfer scripts use no augmentation):
    independent random horizontal and vertical flips, each with p = 0.5,
    applied identically to input and target."""
    if random.random() > 0.5:
        inp_n = np.fliplr(inp_n).copy(); tgt_n = np.fliplr(tgt_n).copy()
    if random.random() > 0.5:
        inp_n = np.flipud(inp_n).copy(); tgt_n = np.flipud(tgt_n).copy()
    return inp_n, tgt_n


def load_pair(npz_path, augment=False):
    data = np.load(npz_path)
    inp = data.get("input", data.get("low_nsa")).astype(np.float32)
    tgt = data.get("target", data.get("high_nsa")).astype(np.float32)
    inp_n, tgt_n, scale = normalize_pair(inp, tgt)
    if augment:
        inp_n, tgt_n = augment_pair(inp_n, tgt_n)
    return inp_n[np.newaxis], tgt_n[np.newaxis], scale
