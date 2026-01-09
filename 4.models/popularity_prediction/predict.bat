@echo off
REM ============================================================
REM  Popularity Prediction - Inference Script
REM ============================================================
REM  Predict the popularity of a song given its audio and lyrics.
REM ============================================================

echo.
echo ============================================================
echo   POPULARITY PREDICTION - INFERENCE
echo ============================================================
echo.

REM Check arguments
if "%~1"=="" (
    echo Usage: predict.bat ^<audio_file^> [lyrics_file] [--explain]
    echo.
    echo Arguments:
    echo   audio_file   Path to the audio file ^(.wav, .mp3, etc.^)
    echo   lyrics_file  Optional path to lyrics text file
    echo   --explain    Show detailed prediction explanation
    echo.
    echo Example:
    echo   predict.bat song.wav lyrics.txt --explain
    echo.
    pause
    exit /b 1
)

set AUDIO_FILE=%~1
set LYRICS_FILE=%~2
set EXPLAIN_FLAG=%~3

set CHECKPOINT=outputs/experiment_1/checkpoints/checkpoint_best.pt

REM Check if checkpoint exists
if not exist "%CHECKPOINT%" (
    echo ERROR: Model checkpoint not found at %CHECKPOINT%
    echo Please train the model first using start_training.bat
    pause
    exit /b 1
)

echo Audio File: %AUDIO_FILE%
if not "%LYRICS_FILE%"=="" (
    echo Lyrics File: %LYRICS_FILE%
)
echo.

REM Run prediction
if "%EXPLAIN_FLAG%"=="--explain" (
    python inference.py --checkpoint "%CHECKPOINT%" --audio "%AUDIO_FILE%" --lyrics "%LYRICS_FILE%" --explain
) else if "%LYRICS_FILE%"=="--explain" (
    python inference.py --checkpoint "%CHECKPOINT%" --audio "%AUDIO_FILE%" --explain
) else (
    python inference.py --checkpoint "%CHECKPOINT%" --audio "%AUDIO_FILE%" --lyrics "%LYRICS_FILE%"
)

echo.
pause

