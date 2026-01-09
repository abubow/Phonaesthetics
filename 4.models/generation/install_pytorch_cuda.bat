@echo off
REM Install PyTorch with CUDA support for RTX 3050
REM Your GPU supports CUDA 12.9, but PyTorch works best with CUDA 11.8 or 12.1

echo ==========================================
echo Installing PyTorch with CUDA Support
echo ==========================================
echo.
echo Your GPU: NVIDIA GeForce RTX 3050 (6GB)
echo Driver CUDA Version: 12.9
echo.
echo Installing PyTorch with CUDA 12.1 support...
echo (This is compatible with your CUDA 12.9 driver)
echo.

REM Uninstall CPU-only version first
echo Step 1: Uninstalling CPU-only PyTorch...
pip uninstall torch torchvision torchaudio -y

echo.
echo Step 2: Installing PyTorch with CUDA support...
echo Trying CUDA 12.4 (latest stable)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo CUDA 12.4 failed, trying CUDA 12.1...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo CUDA 12.1 failed, trying CUDA 11.8 (more compatible)...
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        
        if %ERRORLEVEL% NEQ 0 (
            echo.
            echo All CUDA versions failed. Trying default PyTorch installation...
            echo This will install the latest stable version with CUDA support.
            pip install torch torchvision torchaudio
        )
    )
)

echo.
echo ==========================================
echo Installation Complete!
echo ==========================================
echo.
echo Verifying GPU support...
python check_gpu.py

echo.
echo If GPU is now detected, you're ready to train!
echo Run: quick_start.bat
pause

