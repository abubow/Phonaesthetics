@echo off
REM Simple training starter with all fixes applied

echo ==========================================
echo Starting Training with GPU
echo ==========================================

REM Fix OpenMP conflict
set KMP_DUPLICATE_LIB_OK=TRUE

REM Activate conda environment
call conda activate dalas-project-env

REM Check if activation worked
python --version
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Could not activate conda environment
    pause
    exit /b 1
)

echo.
echo Environment activated successfully!
echo.

REM Check GPU
echo Checking GPU availability...
python check_gpu.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo WARNING: GPU check had issues
    echo.
)

echo.
echo ==========================================
echo Starting Training (6GB GPU Optimized)
echo ==========================================
echo Configuration:
echo   - Dataset: final_verified_full_features.csv
echo   - Output: outputs/experiment_4
echo   - Batch Size: 4
echo   - Epochs: 100
echo   - LR: 3e-4
echo   - Hidden Dim: 512
echo   - Base Channels: 64
echo   - Max Lyrics Length: 512 (tokens)
echo   - Max Mel Frames: 512 (frames, ~12s audio)
echo   - Diffusion Steps: 1000
echo   - Sampling Steps: 50
echo   - Num Workers: 4
echo   - AMP: Enabled (FP16)
echo.
echo Training will start in 5 seconds...
echo Press Ctrl+C to cancel
timeout /t 5

REM Start training
python train.py ^
    --data_path ../0.dataset/processed/csv/final_verified_full_features.csv ^
    --output_dir outputs/experiment_4 ^
    --batch_size 4 ^
    --epochs 100 ^
    --learning_rate 0.0003 ^
    --hidden_dim 512 ^
    --base_channels 64 ^
    --max_lyrics_length 512 ^
    --max_mel_frames 512 ^
    --diffusion_steps 1000 ^
    --sampling_steps 50 ^
    --num_workers 4 ^
    --use_amp

@REM where lyrics length means the maximum length of the lyrics in characters
@REM and mel frames means the maximum length of the mel spectrogram in frames

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ==========================================
    echo TRAINING COMPLETED SUCCESSFULLY!
    echo ==========================================
    echo.
    echo Check your results at: outputs\experiment_4\visualizations\
) else (
    echo.
    echo ==========================================
    echo TRAINING FAILED
    echo ==========================================
    echo.
    echo Check the error messages above for details.
)

pause


