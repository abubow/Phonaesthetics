#!/bin/bash

echo "==================================="
echo "YouTube Audio Downloader"
echo "==================================="
echo

# Check if binary exists
if [ ! -f "downloader" ]; then
    echo "Building the program..."
    go build -o downloader main.go
    if [ $? -ne 0 ]; then
        echo
        echo "ERROR: Build failed. Make sure Go is installed."
        echo "Visit: https://golang.org/dl/"
        exit 1
    fi
    chmod +x downloader
    echo "Build successful!"
    echo
fi

# Check dependencies
echo "Checking dependencies..."
if ! command -v yt-dlp &> /dev/null; then
    echo
    echo "ERROR: yt-dlp not found!"
    echo "Install with:"
    echo "  macOS: brew install yt-dlp"
    echo "  Linux: pip install yt-dlp"
    echo "  Or visit: https://github.com/yt-dlp/yt-dlp#installation"
    exit 1
fi

if ! command -v ffmpeg &> /dev/null; then
    echo
    echo "ERROR: ffmpeg not found!"
    echo "Install with:"
    echo "  macOS: brew install ffmpeg"
    echo "  Linux: sudo apt install ffmpeg"
    echo "  Or visit: https://ffmpeg.org/download.html"
    exit 1
fi

echo "All dependencies found!"
echo

# Ask user for mode
echo "Select mode:"
echo "1. Test run (first 10 songs, dry-run)"
echo "2. Conservative (2 workers, 10s delay)"
echo "3. Balanced (3 workers, 5s delay) [RECOMMENDED]"
echo "4. Fast (5 workers, 3s delay)"
echo "5. Resume previous download"
echo
read -p "Enter choice (1-5): " MODE

case $MODE in
    1)
        echo "Starting TEST MODE..."
        ./downloader -dry-run -concurrent 1
        ;;
    2)
        echo "Starting CONSERVATIVE MODE..."
        ./downloader -concurrent 2 -delay 10 -quality 192
        ;;
    3)
        echo "Starting BALANCED MODE..."
        ./downloader -concurrent 3 -delay 5 -quality 192
        ;;
    4)
        echo "Starting FAST MODE..."
        echo "WARNING: This may trigger rate limits!"
        sleep 3
        ./downloader -concurrent 5 -delay 3 -quality 192
        ;;
    5)
        echo "Resuming previous download..."
        ./downloader
        ;;
    *)
        echo "Invalid choice. Using BALANCED mode..."
        ./downloader -concurrent 3 -delay 5 -quality 192
        ;;
esac

echo
echo "==================================="
echo "Download session completed!"
echo "Check download.log for details"
echo "==================================="
