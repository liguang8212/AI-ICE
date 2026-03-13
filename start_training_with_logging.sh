#!/bin/bash

# Enhanced multitask training launch script - with detailed logging
# Usage: ./start_training_with_logging.sh
set -euo pipefail

echo "Starting enhanced multitask training (with detailed logging)"
echo "========================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# Set CUDA device (if multiple GPUs)
export CUDA_VISIBLE_DEVICES=0

# Check environment
echo "Checking Python environment..."
echo "Python version: $(python --version)"
echo "Current directory: $(pwd)"
export PYTHONNOUSERSITE=1
echo "PYTHONNOUSERSITE: ${PYTHONNOUSERSITE}"

# Experiment config
RANDOM_SEED=42  # Fixed random seed for reproducibility

CSV_FILE="${PROJECT_ROOT}/data/sample_data.csv"
BATCH_SIZE=32  # Batch size
SEQUENCE_LENGTH=5
SEG_RATIO=0.8  
SEG_ONLY_TRAIN=false
VAL_SPLIT=0.1
NUM_WORKERS=8
BACKBONE="resnet50"
LSTM_HIDDEN_DIM=256
NUM_SEG_CLASSES=13
EPOCHS=300
LEARNING_RATE=1e-4
LR_MIN=1e-6
WEIGHT_DECAY=2e-4
SEG_WEIGHT=2.0  # Segmentation loss weight
CLF_WEIGHT=0.2  # Classification loss weight
EVAL_INTERVAL=2
OUTPUT_DIR="${PROJECT_ROOT}/outputs/checkpoints"
SEG_CLASS_WEIGHTS="0.05 0.1 0.15 0.15 0.15 0.15 0.2 0.15 0.2 0.2 0.3 0.3 0.2"
RESUME=''
USE_PREDEFINED_SPLIT=true  # Use train/val when CSV has split column (test for separate eval)
USE_AMP=true
USE_LSTM=true
SEGMENTATION_ONLY=false

# Medical data augmentation parameters
USE_MEDICAL_AUGMENTATION=true  # Enable medical data augmentation
AUGMENTATION_LEVEL="medium"    # Augmentation level: light, medium, strong
TASK_TYPE="segmentation"               # Task type: both, classification, segmentation

echo "Training parameters:"
echo "  Random seed: $RANDOM_SEED"
echo "  Data file: $CSV_FILE"
echo "  Batch size: $BATCH_SIZE"
echo "  Sequence length: $SEQUENCE_LENGTH"
echo "  Segmentation ratio: $SEG_RATIO"
echo "  Seg-only train: $SEG_ONLY_TRAIN"
echo "  Validation split: $VAL_SPLIT"
echo "  Num workers: $NUM_WORKERS"
echo "  Backbone: $BACKBONE"
echo "  LSTM hidden dim: $LSTM_HIDDEN_DIM"
echo "  Num seg classes: $NUM_SEG_CLASSES"
echo "  Epochs: $EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  LR min: $LR_MIN"
echo "  Weight decay: $WEIGHT_DECAY"
echo "  Seg loss weight: $SEG_WEIGHT"
echo "  Clf loss weight: $CLF_WEIGHT"
echo "  Eval interval: $EVAL_INTERVAL"
echo "  Output dir: $OUTPUT_DIR"
echo "  Seg class weights: $SEG_CLASS_WEIGHTS"
echo "  Resume: ${RESUME:-<none>}"
echo "  Medical augmentation: $USE_MEDICAL_AUGMENTATION"
echo "  Augmentation level: $AUGMENTATION_LEVEL"
echo "  Task type: $TASK_TYPE"
echo "  Predefined split: $USE_PREDEFINED_SPLIT"
echo "  Mixed precision: $USE_AMP"
echo "  Use LSTM: $USE_LSTM"
echo "  Segmentation only: $SEGMENTATION_ONLY"
echo ""

# Create output directory
mkdir -p $OUTPUT_DIR

# Start training
echo "Training start time: $(date)"
echo "========================================================"

python -s "${PROJECT_ROOT}/scripts/train_with_logging.py" \
    --random_seed $RANDOM_SEED \
    --csv_file $CSV_FILE \
    --batch_size $BATCH_SIZE \
    --sequence_length $SEQUENCE_LENGTH \
    --seg_ratio $SEG_RATIO \
    --seg_only_train $SEG_ONLY_TRAIN \
    --val_split $VAL_SPLIT \
    --num_workers $NUM_WORKERS \
    --use_predefined_split $USE_PREDEFINED_SPLIT \
    --use_amp $USE_AMP \
    --backbone $BACKBONE \
    --lstm_hidden_dim $LSTM_HIDDEN_DIM \
    --use_lstm $USE_LSTM \
    --segmentation_only $SEGMENTATION_ONLY \
    --num_seg_classes $NUM_SEG_CLASSES \
    --epochs $EPOCHS \
    --learning_rate $LEARNING_RATE \
    --lr_min $LR_MIN \
    --weight_decay $WEIGHT_DECAY \
    --seg_weight $SEG_WEIGHT \
    --clf_weight $CLF_WEIGHT \
    --eval_interval $EVAL_INTERVAL \
    --output_dir $OUTPUT_DIR \
    $(if [ -n "$RESUME" ]; then echo "--resume $RESUME"; fi) \
    --seg_class_weights $SEG_CLASS_WEIGHTS \
    --use_medical_augmentation $USE_MEDICAL_AUGMENTATION \
    --augmentation_level $AUGMENTATION_LEVEL \
    --task_type $TASK_TYPE

echo ""
echo "Training end time: $(date)"
echo "========================================================"
echo "Training complete!"
echo ""
echo "Result files:"
echo "  Output dir: $OUTPUT_DIR/multitask_*"
echo "  Main log: $OUTPUT_DIR/multitask_*/training_log.txt"
echo "  Config: $OUTPUT_DIR/multitask_*/config.json"
echo "  TensorBoard: tensorboard --logdir $OUTPUT_DIR/multitask_*/logs"
echo ""
echo "Quick view:"
echo "  head -50 $OUTPUT_DIR/multitask_*/training_log.txt"
echo "  tail -20 $OUTPUT_DIR/multitask_*/training_log.txt"
echo ""
echo "Training done. Check log files for model tuning analysis." 
