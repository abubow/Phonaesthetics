@echo off
REM ============================================================
REM  Popularity Prediction Model - Training Script
REM ============================================================
REM  This script trains the multi-modal popularity prediction
REM  model using audio, lyrics, and structured features.
REM ============================================================

echo.
echo ============================================================
echo   POPULARITY PREDICTION MODEL - TRAINING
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

REM Set default values
set DATA_PATH=../../0.dataset/processed/csv/final_verified_full_features.csv
set OUTPUT_DIR=outputs/experiment_1
set BATCH_SIZE=16
set EPOCHS=50
set LEARNING_RATE=0.0001
set HIDDEN_DIM=256
set NUM_LAYERS=4
set NUM_HEADS=8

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
echo.

REM Run training
python train.py ^
    --data_path %DATA_PATH% ^
    --output_dir %OUTPUT_DIR% ^
    --batch_size %BATCH_SIZE% ^
    --epochs %EPOCHS% ^
    --learning_rate %LEARNING_RATE% ^
    --hidden_dim %HIDDEN_DIM% ^
    --num_layers %NUM_LAYERS% ^
    --num_heads %NUM_HEADS% ^
    --use_amp ^
    --early_stopping_patience 10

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

