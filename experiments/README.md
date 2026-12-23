# Experiment scripts

These are the scripts for the experiments in the paper. The settings for each run are in [`../configs/`](../configs/). Data preparation is described in [`../Dataset.md`](../Dataset.md) and [`../preprocessing/`](../preprocessing/).

## Before running

The scripts contain absolute paths from our servers. Before running a script, edit the constants at the top of the file:

| Constant | Set it to |
|---|---|
| `MODEL_SRC` (PraFormer scripts) | the repository root (the folder that contains `model/`) |
| `MODEL_SRC` / `COMP_SRC` (baseline scripts) | `experiments/baselines/<Method>/` (holds `*_arch.py`) / `experiments/baselines/` |
| `DATA_ROOT`, `KNEE_DATA`, `BRATS_ROOT`, `DATA_DIR` | your preprocessed data folders (see `Dataset.md`) |
| `OUTPUT_ROOT`, `OUTPUT_DIR`, `OUTPUT`, `ABLATION_ROOT` | where results should be written |
| `T1_CKPT`, `OUR_CKPT`, `SEGRESNET_CKPT` | the checkpoints listed below |

The GPU is chosen with `--gpu`, except in the scripts below:
- `run_t2_zs_fs.py`, `run_t2_fulltrain.py` and `run_knee_cross_organ.py` set `CUDA_VISIBLE_DEVICES="0"` in the file.
- The NAFNet, Restormer, Pureformer, FSQ-VQVAE and DMID pipelines read the GPU from the `GPU_ID` constant.

All evaluation uses the same protocol:
- Each slice is scaled by the target's 99th percentile and clipped to [0, 1].
- PSNR uses data range 1.
- SSIM is the torchmetrics version (11×11 Gaussian, σ = 1.5).
- LPIPS uses AlexNet on inputs mapped to [−1, 1].
- FID is computed on 8-bit images.

## 1. Main model: synthetic T1, 1-NSA → 8-NSA (Table 1)

| Step | Command | Config |
|---|---|---|
| Hyperparameter search (24 TPE trials) | `python experiments/t1_synthetic/optuna_tune_1to8.py --gpu 0 --out <dir>` | `optuna_search_praformer.json` |
| Final training with the best trial | `bash experiments/t1_synthetic/run_optuna_pipeline.sh` (runs search, then training) | `praformer_t1_optuna.json` |

`run_optuna_pipeline.sh` changes into the code folder and runs `optuna_tune_1to8.py` and `train_final.py` from there. Before running it:
- Copy both scripts to the repository root.
- Edit the `cd`, `R` and `OUT` paths and `GPU` in the shell script.

`train_final.py` reads its hyperparameters from `SWT_*` environment variables; the values used are listed under `env` in `praformer_t1_optuna.json`.

The top-level `train.py` and `evaluate.py` use the same settings (`config.py`) and the same evaluation protocol. Training the main model needs only the two commands in the top-level README.

## 2. Real repetitions, leave-one-out 1 → 2 NSA (Table 1, lower block)

**Data.** Build the LOO pairs from the M4Raw T1 repetitions:

```bash
python preprocessing/m4raw/buildpairs.py            # -> processed/
python preprocessing/m4raw/build_loo_dataset.py     # -> processed_loo/{train,val,test}
```

- Input is one repetition (1-NSA). Target is the mean of the other two repetitions (2-NSA).
- No synthetic noise is added.
- The split is by patient: 112 / 15 / 31 patients, giving 5,376 / 720 / 1,488 slices.

**Runs.** All three modes use the same script and can run in parallel on separate GPUs:

```bash
python experiments/real_loo_1to2/run_loo_optuna.py --mode zs --gpu 0   # zero-shot
python experiments/real_loo_1to2/run_loo_optuna.py --mode fs --gpu 1   # few-shot
python experiments/real_loo_1to2/run_loo_optuna.py --mode ft --gpu 2   # full-train
```

| Mode | Initialisation | Training data | Schedule |
|---|---|---|---|
| `zs` zero-shot | Optuna-tuned 1→8 checkpoint (epoch 65) | none | none |
| `fs` few-shot | Optuna-tuned 1→8 checkpoint (epoch 65) | 10% of LOO train (537 slices); 10% of LOO val (72) for checkpoint selection | 15 epochs, lr 5e-5, 2-epoch warm-up then cosine, no early stopping |
| `ft` full-train | random (no 1→8 pre-training) | all of LOO train; all of LOO val | up to 100 epochs, lr 6.46e-4, 5-epoch warm-up then cosine, early stopping with patience 20 from epoch 1 |

All modes use:
- the PraFormer loss with the Optuna-tuned weights
- AdamW (weight decay 2.57e-3), batch 2, gradient accumulation 2
- FP16 mixed precision

The 10% subsets are drawn with a fixed seed (42). The test set is the full LOO test split (1,488 slices). Full settings are under `real_loo_1to2` in `configs/transfer.json`.

**Paths.** Set `ROOT` in the script. The script expects:
- `ROOT/LOO-1to2/code`: a copy of this repository
- `ROOT/ckpt/optuna_1to8_best_e65.pth`: the checkpoint from step 1
- `ROOT/data/processed_loo/{train,val,test}`

Each mode writes its checkpoint, `summary.txt` and `results.json` to `ROOT/LOO-1to2/results/{zero_shot,few_shot,full_train}/`.

## 3. T1 → T2 transfer (Table 6)

```bash
python experiments/t1_to_t2/run_t2_zs_fs.py       # zero-shot + few-shot (10% train/val, 15 epochs)
python experiments/t1_to_t2/run_t2_fulltrain.py   # full T2 training set, 50 epochs, AMP
```

Data: `1-8_T2_pairs_corrected_single` (built by `preprocessing/`). `T1_CKPT` is the PraFormer T1 checkpoint used for all transfer runs (its training settings are in `configs/praformer_t1_presearch.json`). Settings are under `t1_to_t2` in `configs/transfer.json`.

## 4. Brain → knee transfer, fastMRI (Table 5)

```bash
python experiments/knee/run_knee_cross_organ.py   # zero-shot + few-shot (10% train/val, 15 epochs)
```

Data: knee pairs built by `preprocessing/` from fastMRI multicoil knee, split by patient (364 patients; 255 / 38 / 71). The fastMRI data must be obtained from fastMRI under its own license. Settings are under `knee` in `configs/transfer.json`.

## 5. BraTS T1ce downstream segmentation (Table 4)

```bash
# 1) train the SegResNet segmenter on clean T1ce (it is then frozen)
python experiments/segmentation/train_segresnet.py --gpu 0
# 2) fine-tune each learned denoiser on 5% of training patients (44)
python experiments/segmentation/seg_t1ce_downstream.py --gpu 0 \
       --models Ours DMID FSQ_VQVAE NAFNet Restormer Pureformer DnCNN MWCNN
# 3) per-slice Dice and mean ± std table for Clean, Noisy and all methods (BM3D needs no fine-tuning)
python experiments/segmentation/eval_with_std.py --gpu 0 --workers 48
```

The fine-tuning defaults are the paper's settings: 5% of training patients (`--ft_pct 0.05`), 15 epochs (`--ft_epochs 15`).

Test noise: `eval_with_std.py` adds Rician noise to each test slice, with σ estimated per slice from the background intensities of the image (Rayleigh estimator, `estimate_sigma`). The table reports these per-slice Dice results.

Method notes:
- DnCNN predicts the noise, so it is wrapped to return `input − noise`.
- BM3D has no training. It uses `sigma_psd = std(noisy − clean)` per slice, as in the Table 1 BM3D evaluation, and runs on `--workers` CPU processes.

Before running:
- Step 2: set `OUR_CKPT` and the competitor checkpoint paths (`COMPETING_CKPTS`) to the 1→8 models.
- Step 3: set `SEGRESNET_CKPT` to the checkpoint from step 1.

BraTS data must be obtained from BraTS under its own terms.

## 6. Baselines (Table 1)

| Method | Script |
|---|---|
| NAFNet | `baselines/NAFNet/run_nafnet_pipeline.py` |
| Restormer | `baselines/Restormer/run_restormer_pipeline.py` |
| Pureformer | `baselines/Pureformer/run_pureformer_pipeline.py` |
| FSQ-VQVAE | `baselines/FSQ_VQVAE/run_fsq_vqvae_pipeline.py` |
| DMID | `baselines/DMID/run_dmid_pipeline.py` |
| DnCNN | `baselines/DnCNN/train_dncnn.py` |
| MWCNN | `baselines/MWCNN/train_mwcnn.py` |
| BM3D | `baselines/BM3D/eval_bm3d.py` |

All learned baselines use the same 1→8 splits, preprocessing and metrics as PraFormer. Every script (the five pipelines and `train_dncnn.py` / `train_mwcnn.py`) runs the hyperparameter search, the final training and the test evaluation in sequence. The search uses the same Optuna protocol as PraFormer (`configs/optuna_search_praformer.json`):
- TPE sampler (seed 42, 8 startup trials) with median pruning (5 startup trials, 1 warm-up epoch)
- 24 trials of 4 epochs each on a random 20% of the 1→8 training pairs (seed 42)
- objective: best PSNR on the full 1→8 validation set; the test set is never used
- trial 0 is each method's default setting; the search space is method-specific

`configs/baselines/<M>.json` lists each method's search space and training settings. BM3D has no learned parameters and is not tuned.

`baselines/DnCNN/models.py` comes from DnCNN-PyTorch and is GPL-3.0.

## 7. Ablations (Table 3)

| Variant | Command | Config |
|---|---|---|
| w/o Cross-Attention | `python experiments/ablations/run_ablation.py --variant no_cross_attn --gpu 0` | `ablations/no_cross_attn.json` |
| w/o HH Gate | `... --variant no_hh_gate` | `ablations/no_hh_gate.json` |
| w/o Cross-Attn & HH Gate | `... --variant no_cross_no_gate` | `ablations/no_cross_no_gate.json` |
| w/o Refinement | `... --variant no_refinement` | `ablations/no_refinement.json` |
| Uniform band weighting | `python experiments/ablations/train_uniform_weights.py` | `ablations/uniform_weights.json` |
| w/o SWT | `python experiments/ablations/run_ablation_final.py --mode no_swt --gpu 0` | `ablations/no_swt.json` |
| w/o SWT + Refinement | `... --mode no_swt_no_refine` | `ablations/no_swt_no_refine.json` |

All variants share one training setup, defined in `experiments/ablations/shared_setup.py`: the Optuna-selected hyperparameters of the full model (identical to `config.py`):
- AdamW, lr 6.46e-4, weight decay 2.57e-3
- batch 2 with gradient accumulation 2 (effective batch 4), AMP
- up to 100 epochs: 5-epoch warm-up, then cosine annealing
- early stopping on validation PSNR, patience 20, monitored from the first epoch
- loss weights λe = 0.242, λs = 0.600, λp = 0.058

Each variant removes only the component it names and keeps adaptive band weighting. The exception is "Uniform Band Weighting", whose only change is fixed band weights of 0.25. Variants without SWT use the image-domain losses only.
