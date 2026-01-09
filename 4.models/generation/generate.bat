@echo off
REM Quick Music Generation Launcher
REM ================================

set KMP_DUPLICATE_LIB_OK=TRUE
call conda activate dalas-project-env

echo.
echo ==========================================
echo   MUSIC GENERATION
echo ==========================================
echo.

python generate_music.py %*

pause

