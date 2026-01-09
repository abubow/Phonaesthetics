#!/bin/bash
# ============================================================
#  Popularity Prediction Model - Training Script
# ============================================================
#  This script trains the multi-modal popularity prediction
#  model using audio, lyrics, and structured features.
# ============================================================

echo ""
echo "============================================================"
echo "           POPULARITY PREDICTION MODEL - TRAINING           "
echo "============================================================"
echo ""

# Check for Python
if ! command -v python &> /dev/null; then
    echo "ERROR: Python is not installed or not in PATH"
    exit 1
fi

# Check for CUDA
echo "Checking CUDA availability..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
echo ""

# Set default values
DATA_PATH="${DATA_PATH:-../../0.dataset/processed/csv/final_verified_full_features.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/experiment_1}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-50}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
NUM_LAYERS="${NUM_LAYERS:-4}"
NUM_HEADS="${NUM_HEADS:-8}"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Starting training with the following configuration:"
echo "  Data Path: $DATA_PATH"
echo "  Output Dir: $OUTPUT_DIR"
echo "  Batch Size: $BATCH_SIZE"
echo "  Epochs: $EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Hidden Dim: $HIDDEN_DIM"
echo "  Num Layers: $NUM_LAYERS"
echo "  Num Heads: $NUM_HEADS"
echo ""

# Run training
python train.py \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --learning_rate "$LEARNING_RATE" \
    --hidden_dim "$HIDDEN_DIM" \
    --num_layers "$NUM_LAYERS" \
    --num_heads "$NUM_HEADS" \
    --use_amp \
    --early_stopping_patience 10

echo ""
echo "============================================================"
echo "  TRAINING COMPLETE"
echo "============================================================"
echo ""
echo "Check outputs in: $OUTPUT_DIR"
echo "  - checkpoints/: Model weights"
echo "  - visualizations/: Training plots"
echo "  - training_report.txt: Summary"
echo ""

