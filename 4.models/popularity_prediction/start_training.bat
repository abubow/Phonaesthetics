@echo off
REM ============================================================
REM  Enhanced Popularity Prediction Model - Training Script
REM ============================================================
REM  This script trains the multi-modal popularity prediction
REM  model with improved regularization and augmentation.
REM ============================================================

echo.
echo ============================================================
echo   POPULARITY PREDICTION MODEL - ENHANCED TRAINING
echo ============================================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check for CUDA
echo Checking CUDA availability...
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
echo.

REM Set default values (improved for better generalization)
set DATA_PATH=../../0.dataset/processed/csv/final_verified_full_features.csv
set OUTPUT_DIR=outputs/experiment_2
set BATCH_SIZE=16
set EPOCHS=100
set LEARNING_RATE=0.0003
set HIDDEN_DIM=512
set NUM_LAYERS=16
set NUM_HEADS=32
set DROPOUT=0.2
set WEIGHT_DECAY=0.01
set WARMUP_EPOCHS=5

REM Create output directory
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

echo Starting training with the following configuration:
echo   Data Path: %DATA_PATH%
echo   Output Dir: %OUTPUT_DIR%
echo   Batch Size: %BATCH_SIZE%
echo   Epochs: %EPOCHS%
echo   Learning Rate: %LEARNING_RATE%
echo   Hidden Dim: %HIDDEN_DIM%
echo   Num Layers: %NUM_LAYERS%
echo   Num Heads: %NUM_HEADS%
echo   Dropout: %DROPOUT%
echo   Weight Decay: %WEIGHT_DECAY%
echo   Warmup Epochs: %WARMUP_EPOCHS%
echo.
echo Augmentations: SpecAugment, Mixup, Label Smoothing
echo.

REM Run training with enhanced regularization
python train.py ^
    --data_path %DATA_PATH% ^
    --output_dir %OUTPUT_DIR% ^
    --batch_size %BATCH_SIZE% ^
    --epochs %EPOCHS% ^
    --learning_rate %LEARNING_RATE% ^
    --hidden_dim %HIDDEN_DIM% ^
    --num_layers %NUM_LAYERS% ^
    --num_heads %NUM_HEADS% ^
    --dropout %DROPOUT% ^
    --weight_decay %WEIGHT_DECAY% ^
    --warmup_epochs %WARMUP_EPOCHS% ^
    --use_augmentation ^
    --use_mixup ^
    --mixup_alpha 0.2 ^
    --label_smoothing 0.1 ^
    --use_amp ^
    --early_stopping_patience 15

echo.
echo ============================================================
echo   TRAINING COMPLETE
echo ============================================================
echo.
echo Check outputs in: %OUTPUT_DIR%
echo   - checkpoints/: Model weights
echo   - visualizations/: Training plots
echo   - training_report.txt: Summary
echo.

pause
