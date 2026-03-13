# AI-ICE

This repository provides a multi-task deep learning framework for intracardiac echocardiography (ICE) video analysis used in our related study.

License: MIT (see `LICENSE`).

The project jointly supports:
- **Anatomical segmentation**: pixel-wise labeling of 12 anatomical structures (+ background).
- **View classification**: 5-class ICE view recognition (`HomeView`, `LPV view`, `LAA view`, `LV view`, `Other view`).

## Project Overview

### Core pipeline
- Input ICE frames are preprocessed (region cropping) and optionally augmented.
- A shared ResUNet-style encoder extracts spatial features.
- A unidirectional LSTM models temporal context across frame sequences.
- Two task heads run jointly:
  - segmentation decoder for anatomy masks,
  - classifier for ICE view prediction.

### Training objective
- Segmentation loss uses a Dice + CrossEntropy combination:
  - `Loss = alpha * DiceLoss + (1 - alpha) * CrossEntropyLoss`
- Classification loss uses CrossEntropy.
- Multi-task training is controlled by task weights (for segmentation/classification balance).

## Figures

**Model architecture**  
![AI-ICE model architecture](figures/AI-ICE-model_structure.png)

**Grad-CAM examples**  
![Grad-CAM results](figures/Grad-CAM-results.png)

**Occlusion robustness**  
![Occlusion results](figures/occlusion_results.png)

## Repository Structure

```text
ICE-Multitask/
├── models/                       # Model definitions
├── datasets/                     # Datasets and samplers
├── losses/                       # Loss functions
├── metrics/                      # Metric computation
├── utils/                        # Utilities
├── scripts/                      # Training/evaluation/inference entry points
├── figures/                      # Architecture/results figures
├── start_training_with_logging.sh
├── README.md
├── REPRODUCE.md
├── data/
└── outputs/
    ├── checkpoints/              # Training outputs
    └── metrics/                  # Inference/analysis outputs
```

## Data Interface

Expected CSV columns:
- `file_name`: path to input image (`.png`)
- `seg_label`: path to segmentation mask (`.png`), or `none` if missing
- `clf_label`: view class label (5 classes)
- `split`: `train` / `val` / `test`

Example:
```csv
file_name,seg_label,clf_label,split
/path/to/image.png,/path/to/mask.png,Other,train
/path/to/image2.png,none,LV,val
```

## Quick Start

### 1) Environment
```bash
cd /path/to/ICE-Multitask

# Use your existing env_ice or create one
conda create -n env_ice python=3.10 -y
conda activate env_ice
pip install -r requirements.txt
```

### 2) Training (with periodic validation)
```bash
# Option A: default launcher
chmod +x start_training_with_logging.sh
./start_training_with_logging.sh

# Option B: explicit command
python scripts/train_with_logging.py \
  --csv_file /path/to/your_dataset.csv \
  --use_predefined_split true \
  --batch_size 32 \
  --sequence_length 5 \
  --seg_ratio 0.8 \
  --eval_interval 2 \
  --epochs 300 \
  --output_dir ./outputs/checkpoints
```

Notes:
- Validation runs every `eval_interval` epochs (default `2`).
- The `test` split is reserved for independent evaluation.

### 3) Monitoring
```bash
tensorboard --logdir ./outputs/checkpoints
```

### 4) NIfTI Example Inference
```bash
python scripts/infer_nifti_multitask.py \
  --input_path ./data/sample_data_nifti \
  --model_path ./outputs/checkpoints/multi_task_lstm/sample_model_weight.pth \
  --output_dir ./outputs/metrics/nifti_demo \
  --class_names "HomeView,LPV view,LAA view,LV view,Other view"
```

Outputs include:
- `classification_predictions.csv`
- colored segmentation visualizations
- per-volume predicted mask NIfTI files

Example triplet visualizations:

![NIfTI inference triplet 1](data/sample_data_inference_results/segmentation_visualizations/sample_data_01/slice_0000.png)
![NIfTI inference triplet 2](data/sample_data_inference_results/segmentation_visualizations/sample_data_02/slice_0000.png)
![NIfTI inference triplet 3](data/sample_data_inference_results/segmentation_visualizations/sample_data_03/slice_0000.png)

## Data Availability

Due to privacy protection and institutional regulations, the original ICE videos and patient-level raw data are **not publicly available**.

To reproduce experiments externally:
- you must prepare your own de-identified ICE dataset;
- organize image/mask paths and labels into the CSV schema above;
- ensure class names and split definitions are consistent with this repository.

The repository includes only code and lightweight example artifacts for pipeline demonstration.

## Common Configuration

Frequently adjusted flags (see `scripts/train_with_logging.py` for full defaults):
- Data: `--batch_size`, `--sequence_length`, `--seg_ratio`, `--num_workers`, `--use_predefined_split`
- Model: `--backbone` (`resnet50` / `resnet101`), `--use_lstm`, `--lstm_hidden_dim`, `--lstm_num_layers`
- Training: `--epochs`, `--learning_rate`, `--weight_decay`, `--seg_weight`, `--clf_weight`, `--dice_ce_alpha`, `--use_amp`
- Validation: `--eval_interval`

## Outputs

Training outputs are saved in `outputs/checkpoints/multitask_*/`:
- `best.pth`, `latest.pth`
- `config.json`
- `logs/` (TensorBoard)
- `training_log.txt`

Inference and analysis outputs are saved in `outputs/metrics/`.

## Reproducibility and Evaluation

`REPRODUCE.md` documents the end-to-end pipeline for:
- internal / external evaluation
- segmentation and classification AUC analysis
- occlusion robustness experiments
- Grad-CAM generation
- expert comparison workflow
- consolidated report generation

## Citation

```bibtex
@misc{multitask_ultrasound,
  title={A Deep Learning System for Real-Time Labeling of Anatomies and Views in Intracardiac Echocardiography During Atrial Fibrillation Ablation},
  author={Guang LI, Jinchen LI. et al},
  year={2025}
}
```

