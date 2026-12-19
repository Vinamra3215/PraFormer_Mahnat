"""
PraFormer Configuration
All hyperparameters used in the paper.
"""
import os


class Config:
    # ── Paths (override via environment variables) ────────────────────────────
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_ROOT = os.environ.get("SWT_DATA_ROOT", os.path.join(BASE_DIR, "data"))
    OUTPUT_ROOT = os.environ.get("SWT_OUTPUT_ROOT", os.path.join(BASE_DIR, "outputs"))
    CHECKPOINT_DIR = os.path.join(OUTPUT_ROOT, "checkpoints")
    VISUALIZATION_DIR = os.path.join(OUTPUT_ROOT, "visualization")

    # ── Device ────────────────────────────────────────────────────────────────
    DEVICE = "cuda"

    # ── Training ──────────────────────────────────────────────────────────────
    # Selected by Optuna on the synthetic 1-NSA -> 8-NSA data (see configs/).
    BATCH_SIZE = 2
    GRAD_ACCUM = 2          # effective batch size = BATCH_SIZE * GRAD_ACCUM = 4
    LEARNING_RATE = 6.462962873044856e-4   # peak learning rate (AdamW)
    WEIGHT_DECAY = 2.5673545130057303e-3
    NUM_EPOCHS = 100        # 5-epoch linear warm-up, then cosine annealing over 95 epochs
    WARMUP_EPOCHS = 5
    PATIENCE = 20           # stop after 20 epochs without a new best validation PSNR
    MIN_EPOCHS = 0          # early stopping is monitored from the first epoch
    SEED = 42

    # ── Model Architecture ────────────────────────────────────────────────────
    IN_CHANNELS = 1
    NUM_GPUS = 1
    SWT_LEVEL = 1
    NUM_TRANSFORMER_BLOCKS = 4
    MID_DIM = 96
    DROPOUT = 0.1

    # ── Loss Weights ──────────────────────────────────────────────────────────
    IMAGE_L1_WEIGHT = 1.0
    IMAGE_SSIM_WEIGHT = 0.6003681017550004
    IMAGE_LPIPS_WEIGHT = 0.05763013899139803
    EDGE_LOSS_WEIGHT = 0.24234413153658713
    INITIAL_BAND_WEIGHTS = {"LL": 0.25, "LH": 0.25, "HL": 0.25, "HH": 0.25}
    EPSILON = 1e-6

    # ── Visualization ─────────────────────────────────────────────────────────
    VISUALIZATION_INTERVAL = 5
    NUM_VIS = 10
    NUM_VIS_EPOCH = 4
