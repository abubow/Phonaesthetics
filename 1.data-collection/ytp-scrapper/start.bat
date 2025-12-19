@echo off
echo ===================================
echo YouTube Audio Downloader
echo ===================================
echo.

REM Check if binary exists
if not exist "downloader.exe" (
    echo Building the program...
    go build -o downloader.exe main.go
    if errorlevel 1 (
        echo.
        echo ERROR: Build failed. Make sure Go is installed.
        echo Visit: https://golang.org/dl/
        pause
        exit /b 1
    )
    echo Build successful!
    echo.
)

REM Check dependencies
echo Checking dependencies...
yt-dlp --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: yt-dlp not found!
    echo Install with: winget install yt-dlp
    echo Or visit: https://github.com/yt-dlp/yt-dlp#installation
    pause
    exit /b 1
)

ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: ffmpeg not found!
    echo Install with: winget install ffmpeg
    echo Or visit: https://ffmpeg.org/download.html
    pause
    exit /b 1
)

echo All dependencies found!
echo.

REM Ask user for mode
echo Select mode:
echo 1. Test run (first 10 songs, dry-run)
echo 2. Conservative (2 workers, 10s delay)
echo 3. Balanced (3 workers, 5s delay) [RECOMMENDED]
echo 4. Fast (10 workers, 3s delay)
echo 5. Resume previous download
echo.
set /p MODE="Enter choice (1-5): "

if "%MODE%"=="1" (
    echo Starting TEST MODE...
    downloader.exe -dry-run -concurrent 1
) else if "%MODE%"=="2" (
    echo Starting CONSERVATIVE MODE...
    downloader.exe -concurrent 2 -delay 3 -quality 192
) else if "%MODE%"=="3" (
    echo Starting BALANCED MODE...
    downloader.exe -concurrent 3 -delay 5 -quality 192
) else if "%MODE%"=="4" (
    echo Starting FAST MODE...
    echo WARNING: This may trigger rate limits!
    timeout /t 3
    downloader.exe -concurrent 10 -delay 3 -quality 192
) else if "%MODE%"=="5" (
    echo Resuming previous download...
    downloader.exe
) else (
    echo Invalid choice. Using BALANCED mode...
    downloader.exe -concurrent 3 -delay 5 -quality 192
)

echo.
echo ===================================
echo Download session completed!
echo Check download.log for details
echo ===================================
pause
