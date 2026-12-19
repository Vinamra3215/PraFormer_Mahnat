#!/bin/bash
# Optuna HPO on 1-8 (train subset + full val) -> if best != current, retrain 100 ep / patience 20 and evaluate.
set -u
cd /home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT
PY=.venv/bin/python
R=/home/B24CM1068/Vinamra_and_Parneeka_New_Results/Optuna_1to8
GPU=1
echo "[$(date)] Optuna search start"
$PY -u optuna_tune_1to8.py --gpu $GPU --n_trials 24 --trial_epochs 4 --train_frac 0.20 --timeout_h 16 --out $R > $R/optuna.log 2>&1
echo "[$(date)] Optuna search finished (exit $?)"
[ -f $R/best_params.json ] || { echo "no best_params.json, stopping"; exit 1; }
CHANGED=$($PY -c "import json;print(json.load(open('$R/best_params.json'))['changed'])")
if [ "$CHANGED" != "True" ]; then
  echo "[$(date)] Best trial is the current configuration -> no retrain needed"; exit 0
fi
eval $($PY -c "
import json;p=json.load(open('$R/best_params.json'))['best_params']
print(f'export SWT_LR={p[\"lr\"]} SWT_WD={p[\"weight_decay\"]} SWT_EDGE_W={p[\"edge_w\"]} SWT_SSIM_W={p[\"ssim_w\"]} SWT_LPIPS_W={p[\"lpips_w\"]} SWT_GRAD_ACCUM={p[\"grad_accum\"]}')")
OUT=/home/B24CM1068/Vinamra_and_Parneeka_New_Results/T1_1-8_optuna_e100_p20
mkdir -p $OUT
echo "[$(date)] Retrain with tuned HPs: lr=$SWT_LR wd=$SWT_WD edge=$SWT_EDGE_W ssim=$SWT_SSIM_W lpips=$SWT_LPIPS_W accum=$SWT_GRAD_ACCUM -> $OUT"
CUDA_VISIBLE_DEVICES=$GPU SWT_NUM_EPOCHS=100 SWT_PATIENCE=20 SWT_MIN_EPOCHS=0 SWT_OUTPUT_ROOT=$OUT \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -u train_final.py > $OUT/train.log 2>&1
echo "[$(date)] Retrain + evaluation finished (exit $?)"
