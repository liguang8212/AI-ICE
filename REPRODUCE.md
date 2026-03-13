## Reproducibility Guide

---

### 1) Environment Setup
```bash
cd /path/to/ICE-Multitask

# Recommended: use a dedicated environment
conda create -n env_ice python=3.10 -y
conda activate env_ice

pip install -r requirements.txt
```

---

### 2) Set Common Paths
```bash
export PROJECT_ROOT="/path/to/ICE-Multitask"
cd "${PROJECT_ROOT}"

export CSV_FILE="/path/to/your_dataset.csv"
export CHECKPOINT_ROOT="./outputs/checkpoints"

# Set this after training:
export MODEL_PATH="./outputs/checkpoints/<your_run_dir>/best.pth"
```

---

### 3) Training (Multi-task: Segmentation + Classification)
```bash
python scripts/train_with_logging.py \
  --csv_file "${CSV_FILE}" \
  --use_predefined_split true \
  --batch_size 32 \
  --sequence_length 5 \
  --seg_ratio 0.8 \
  --epochs 300 \
  --random_seed 42 \
  --dice_ce_alpha 0.5 \
  --output_dir "${CHECKPOINT_ROOT}"
```

After training, model checkpoints are saved under:
`./outputs/checkpoints/multitask_*/`

---

### 4) Inference and Basic Evaluation (Internal / External)
```bash
# Internal validation (val split)
python scripts/inference_and_metrics.py \
  --csv_file "${CSV_FILE}" \
  --model_path "${MODEL_PATH}" \
  --output_dir ./outputs/metrics/infer_val \
  --split_mode predefined \
  --target_split val \
  --save_seg_npz

# External validation (test split)
python scripts/inference_and_metrics.py \
  --csv_file "${CSV_FILE}" \
  --model_path "${MODEL_PATH}" \
  --output_dir ./outputs/metrics/infer_test \
  --split_mode predefined \
  --target_split test \
  --save_seg_npz
```

Inference outputs include:
- `segmentation_probabilities.npz` (predictions/targets; add `--save_seg_probs` to store probabilities)
- `classification_predictions.csv`
- `metrics_report.txt`

---

### 5) Locate Latest Inference Outputs (No Timestamp Editing Needed)
```bash
export VAL_INFER_DIR=$(python -c "import glob; xs=sorted(glob.glob('./outputs/metrics/infer_val/inference_*')); print(xs[-1])")
export TEST_INFER_DIR=$(python -c "import glob; xs=sorted(glob.glob('./outputs/metrics/infer_test/inference_*')); print(xs[-1])")

export VAL_SEG_NPZ="${VAL_INFER_DIR}/segmentation_probabilities.npz"
export TEST_SEG_NPZ="${TEST_INFER_DIR}/segmentation_probabilities.npz"
export VAL_CLF_CSV="${VAL_INFER_DIR}/classification_predictions.csv"
export TEST_CLF_CSV="${TEST_INFER_DIR}/classification_predictions.csv"
```

---

### 6) Segmentation Dice-Threshold AUC (Internal / External)
```bash
python scripts/seg_auc_dice_threshold.py \
  --npz_path "${VAL_SEG_NPZ}" \
  --output_dir ./outputs/metrics/auc_seg_internal \
  --title "Internal Test"

python scripts/seg_auc_dice_threshold.py \
  --npz_path "${TEST_SEG_NPZ}" \
  --output_dir ./outputs/metrics/auc_seg_external \
  --title "External Test"
```

---

### 7) Classification AUC (Internal / External)
```bash
python scripts/clf_auc_calculate.py \
  --csv_path "${VAL_CLF_CSV}" \
  --output_dir ./outputs/metrics/auc_clf_internal \
  --title "Internal Test"

python scripts/clf_auc_calculate.py \
  --csv_path "${TEST_CLF_CSV}" \
  --output_dir ./outputs/metrics/auc_clf_external \
  --title "External Test"
```

---

### 8) Occlusion Experiment (Classification)
```bash
python scripts/occlusion_experiment.py \
  --csv_file "${CSV_FILE}" \
  --model_path "${MODEL_PATH}" \
  --output_dir ./outputs/metrics/occlusion_out \
  --split_mode predefined
```

If you want the ResUNet baseline (without LSTM), add:
```bash
--no_lstm
```

---

### 9) Grad-CAM (Classification Visualization)
```bash
python scripts/gradcam_multitask.py \
  --csv_file "${CSV_FILE}" \
  --model_path "${MODEL_PATH}" \
  --output_dir ./outputs/metrics/gradcam_val \
  --target_split val \
  --split_mode predefined \
  --max_samples 200
```

For baseline without LSTM, add:
```bash
--no_lstm
```

---

### 10) Expert Comparison (NIfTI)
```bash
python scripts/expert_auc_calculate.py \
  --pred_nifti /path/to/pred.nii.gz \
  --gt_nifti /path/to/gt.nii.gz \
  --output_dir ./outputs/metrics/expert_out \
  --title "Expert Annotation Comparison"
```

---
