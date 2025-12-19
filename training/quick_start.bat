@echo off
REM Quick start script for training multi-modal audio generation model

REM Fix OpenMP library conflicts
set KMP_DUPLICATE_LIB_OK=TRUE

echo ==========================================
echo Multi-Modal Audio Generation - Quick Start
echo ==========================================

REM Step 1: Verify dataset
echo.
echo Step 1: Verifying dataset...
python verify_dataset.py

if %ERRORLEVEL% NEQ 0 (
    echo X Dataset verification failed
    pause
    exit /b 1
)

echo OK Dataset verified

REM Step 2: Train model
echo.
echo Step 2: Training model (small configuration)...
echo This will take 2-4 hours on GPU, or 1-2 days on CPU
echo.

python train.py ^
  --batch_size 8 ^
  --epochs 50 ^
  --hidden_dim 256 ^
  --max_lyrics_length 256 ^
  --max_mel_frames 256 ^
  --num_workers 2 ^
  --output_dir outputs/quick_start

if %ERRORLEVEL% NEQ 0 (
    echo X Training failed
    pause
    exit /b 1
)

echo OK Training complete

REM Step 3: Test inference
echo.
echo Step 3: Testing inference...

python inference.py ^
  --checkpoint outputs/quick_start/checkpoint_best.pt ^
  --tokenizer outputs/quick_start/tokenizer.pkl ^
  --lyrics "This is a test song with amazing melodies" ^
  --features random ^
  --output outputs/quick_start/test_generation.wav ^
  --duration 5.0

if %ERRORLEVEL% NEQ 0 (
    echo X Inference failed
    pause
    exit /b 1
)

echo.
echo ==========================================
echo OK SETUP COMPLETE
echo ==========================================
echo.
echo Your model is trained and ready!
echo.
echo Generated test audio: outputs\quick_start\test_generation.wav
echo Model checkpoint: outputs\quick_start\checkpoint_best.pt
echo.
echo To generate more audio, run:
echo   python inference.py --checkpoint outputs\quick_start\checkpoint_best.pt --tokenizer outputs\quick_start\tokenizer.pkl --lyrics "Your lyrics" --features random --output myaudio.wav
echo.
pause

