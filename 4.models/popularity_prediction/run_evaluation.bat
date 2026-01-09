@echo off
REM Simple script to evaluate the trained model
REM Usage: run_evaluation.bat [model_path] [data_path]

setlocal

REM Default paths (adjust these to your setup)
set DEFAULT_MODEL=outputs\experiment_2\checkpoints\checkpoint_best.pt
set DEFAULT_DATA=..\..\0.dataset\processed\csv\final_verified_full_features.csv

REM Use provided arguments or defaults
if "%~1"=="" (
    set MODEL_PATH=%DEFAULT_MODEL%
) else (
    set MODEL_PATH=%~1
)

if "%~2"=="" (
    set DATA_PATH=%DEFAULT_DATA%
) else (
    set DATA_PATH=%~2
)

echo ========================================
echo Model Evaluation Script
echo ========================================
echo.
echo Model: %MODEL_PATH%
echo Data:  %DATA_PATH%
echo.

REM Activate conda environment if it exists
if exist "%CONDA_DEFAULT_ENV%" (
    echo Using conda environment: %CONDA_DEFAULT_ENV%
) else (
    echo Activating conda environment...
    call conda activate dalas-project-env 2>nul
    if errorlevel 1 (
        echo Warning: Could not activate conda environment
        echo Continuing anyway...
    )
)

echo.
echo Running evaluation...
echo.

python run_evaluation.py --model_path "%MODEL_PATH%" --data_path "%DATA_PATH%"

if errorlevel 1 (
    echo.
    echo ========================================
    echo ERROR: Evaluation failed!
    echo ========================================
    pause
    exit /b 1
) else (
    echo.
    echo ========================================
    echo Evaluation completed successfully!
    echo ========================================
)

pause

