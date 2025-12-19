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
echo Starting Training
echo ==========================================
echo Configuration:
echo   - Dataset: final_verified_full_features.csv
echo   - Batch Size: 8
echo   - Epochs: 50
echo   - Hidden Dim: 512
echo   - Output: outputs/experiment_2
echo   - Max Lyrics Length: 5000
echo   - Max Mel Frames: 5000
echo   - Num Workers: 12
echo.
echo Training will start in 5 seconds...
echo Press Ctrl+C to cancel
timeout /t 5

REM Start training
python train.py ^
    --data_path ../0.dataset/processed/csv/final_verified_full_features.csv ^
    --output_dir outputs/experiment_2 ^
    --batch_size 8 ^
    --epochs 50 ^
    --learning_rate 0.001 ^
    --hidden_dim 512 ^
    --max_lyrics_length 4096 ^
    --max_mel_frames 2048 ^
    --num_workers 12

@REM where lyrics length means the maximum length of the lyrics in characters
@REM and mel frames means the maximum length of the mel spectrogram in frames

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ==========================================
    echo TRAINING COMPLETED SUCCESSFULLY!
    echo ==========================================
    echo.
    echo Check your results at: outputs\experiment_2\visualizations\
) else (
    echo.
    echo ==========================================
    echo TRAINING FAILED
    echo ==========================================
    echo.
    echo Check the error messages above for details.
)

pause


