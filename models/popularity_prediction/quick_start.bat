@echo off
REM ============================================================
REM  Popularity Prediction Model - Quick Start
REM ============================================================
REM  This script sets up the environment and runs a quick test.
REM ============================================================

echo.
echo ============================================================
echo   POPULARITY PREDICTION MODEL - QUICK START
echo ============================================================
echo.

REM Check Python version
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Install requirements
echo.
echo Installing requirements...
pip install -r requirements.txt
if errorlevel 1 (
    echo WARNING: Some packages may have failed to install
)

echo.
echo ============================================================
echo   CHECKING ENVIRONMENT
echo ============================================================
echo.

REM Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'cuDNN version: {torch.backends.cudnn.version() if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo ============================================================
echo   TESTING MODEL
echo ============================================================
echo.

REM Test model creation
python -c "from model import PopularityPredictionModel, count_parameters; model = PopularityPredictionModel(vocab_size=1000, feature_dim=13, hidden_dim=128, num_layers=2, num_heads=4); print(f'Model created successfully!'); print(f'Parameters: {count_parameters(model):,}')"
if errorlevel 1 (
    echo ERROR: Model test failed
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   SETUP COMPLETE
echo ============================================================
echo.
echo You can now:
echo   1. Train a model:     start_training.bat
echo   2. Make predictions:  predict.bat ^<audio_file^> [lyrics_file]
echo.
echo For custom training configurations, edit start_training.bat
echo or run train.py directly with custom arguments.
echo.

pause

