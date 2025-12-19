# YouTube Audio Downloader (Go Implementation)

A robust, concurrent YouTube audio downloader written in Go for bulk downloading songs from your dataset.

## Features

✅ **Concurrent Downloads**: Multiple parallel downloads with configurable workers  
✅ **Rate Limiting**: Built-in delays to avoid YouTube throttling  
✅ **Resume Support**: Automatically saves progress and can resume interrupted downloads  
✅ **Retry Logic**: Configurable retry attempts for failed downloads  
✅ **Smart Skip**: Skips already downloaded files  
✅ **Safety Checks**: Validates dependencies, CSV format, and file names  
✅ **Detailed Logging**: Comprehensive logs and progress reports  
✅ **Batch Processing**: Saves progress periodically to handle crashes  
✅ **Statistics**: Real-time progress tracking and final summary  
✅ **Cross-Platform**: Works on Windows, Linux, and macOS  

## Prerequisites

### 1. Install Go
Download and install Go from [golang.org](https://golang.org/dl/) (version 1.21 or higher)

### 2. Install yt-dlp
```bash
# Windows (with winget)
winget install yt-dlp

# Windows (with chocolatey)
choco install yt-dlp

# macOS
brew install yt-dlp

# Linux
sudo wget https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp -O /usr/local/bin/yt-dlp
sudo chmod a+rx /usr/local/bin/yt-dlp

# Or with pip (all platforms)
pip install yt-dlp
```

### 3. Install FFmpeg
```bash
# Windows (with winget)
winget install ffmpeg

# Windows (with chocolatey)
choco install ffmpeg

# macOS
brew install ffmpeg

# Linux (Ubuntu/Debian)
sudo apt update && sudo apt install ffmpeg

# Linux (Fedora)
sudo dnf install ffmpeg
```

Verify installations:
```bash
yt-dlp --version
ffmpeg -version
go version
```

## Installation

1. Navigate to the project directory:
```bash
cd data-collection/ytp-scrapper
```

2. Build the program:
```bash
go build -o downloader main.go
```

Or run directly without building:
```bash
go run main.go [flags]
```

## Usage

### Basic Usage
```bash
# Download with default settings
./downloader

# Windows
downloader.exe
```

### Command-Line Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-input` | `songs_to_download.csv` | Input CSV file path |
| `-output` | `downloads` | Output directory for MP3 files |
| `-log` | `download.log` | Log file path |
| `-concurrent` | `3` | Number of concurrent downloads |
| `-delay` | `5` | Delay in seconds between downloads |
| `-batch` | `100` | Batch size for progress saving |
| `-quality` | `192` | Audio quality in kbps (128, 192, 256, 320) |
| `-retries` | `3` | Maximum retry attempts per song |
| `-skip-existing` | `true` | Skip already downloaded files |
| `-dry-run` | `false` | Test run without downloading |

### Examples

```bash
# Conservative mode (slower but safer)
./downloader -concurrent 2 -delay 10 -quality 320

# Fast mode (more aggressive)
./downloader -concurrent 5 -delay 3 -quality 192

# Test run to see what would be downloaded
./downloader -dry-run

# Resume interrupted download
./downloader
# (automatically detects download_progress.json and resumes)

# Custom input/output
./downloader -input my_songs.csv -output my_music

# High quality with more retries
./downloader -quality 320 -retries 5 -delay 8
```

## CSV Format

Your input CSV must have these columns (in order):
```csv
track_id,lyrics_file,artist,song
5jYgyQfiILSK1jP1I1AOCF, - .txt,Artist Name,Song Title
...
```

## How It Works

1. **Validation**: Checks if yt-dlp and FFmpeg are installed
2. **CSV Loading**: Reads and validates the input CSV file
3. **Resume Detection**: Checks for previous progress file
4. **Worker Pool**: Spawns concurrent workers for parallel downloads
5. **Rate Limiting**: Controls download speed to avoid bans
6. **Download**: Uses yt-dlp to search YouTube and download best audio
7. **Retry Logic**: Automatically retries failed downloads
8. **Progress Tracking**: Saves progress every batch (default: 100 songs)
9. **Reporting**: Generates detailed logs and CSV report

## Output Files

- `downloads/`: Directory containing all downloaded MP3 files
  - Files named as: `Artist - Song Title.mp3`
- `download.log`: Detailed log of all operations
- `download_progress.json`: Resume state (auto-generated)
- `downloads/download_report.csv`: Final summary CSV with status of each song

## Progress Tracking

The program shows real-time progress every 30 seconds:
```
[2024-12-10 15:30:00] [PROGRESS] 45.2% - Success: 1130, Failed: 23, Skipped: 15, In Progress: 3
```

## Resuming Downloads

If the program is interrupted (crash, Ctrl+C, etc.):
1. Simply run it again with the same flags
2. It automatically detects `download_progress.json`
3. Skips completed songs and resumes pending/failed ones

To start fresh:
```bash
# Delete progress file to start over
rm download_progress.json
```

## Error Handling

The program handles various errors gracefully:
- ❌ Song not found on YouTube → Logged as failed
- ❌ Network timeout → Retries with exponential backoff
- ❌ Invalid characters in filename → Auto-sanitized
- ❌ Disk full → Stops gracefully with progress saved
- ❌ Rate limited → Waits and retries

## Performance Estimates

Based on typical conditions:
- **Conservative** (2 workers, 10s delay): ~50-80 songs/hour
- **Balanced** (3 workers, 5s delay): ~100-150 songs/hour  
- **Aggressive** (5 workers, 3s delay): ~200-300 songs/hour

For 24,871 songs:
- Conservative: ~12-16 days
- Balanced: ~7-10 days
- Aggressive: ~3-5 days

**Recommendation**: Start with balanced settings, increase speed if no errors.

## Storage Requirements

Approximate storage for 24,871 songs:
- 192 kbps (default): ~125 GB
- 128 kbps (low): ~85 GB
- 320 kbps (high): ~200 GB

## Troubleshooting

### "yt-dlp not found"
- Ensure yt-dlp is installed and in your PATH
- Try: `yt-dlp --version`
- Reinstall if needed

### "ffmpeg not found"
- Ensure FFmpeg is installed and in your PATH
- Try: `ffmpeg -version`
- Reinstall if needed

### "Too many requests" or rate limiting
- Increase `-delay` to 10-15 seconds
- Decrease `-concurrent` to 2 or 1
- Wait 1-2 hours before retrying

### Downloads failing frequently
- Check your internet connection
- Increase `-retries` to 5
- Increase `-delay` to reduce rate
- Some songs may not be available on YouTube

### Progress not saving
- Check disk space
- Ensure write permissions in directory
- Look for errors in `download.log`

### Windows path issues
- Use double quotes for paths with spaces
- Example: `./downloader -input "my folder/songs.csv"`

## Advanced Usage

### Filtering by Artist
```bash
# Create a subset CSV for testing
head -n 100 songs_to_download.csv > test_songs.csv
./downloader -input test_songs.csv -output test_downloads
```

### Monitoring Progress
```bash
# In another terminal, watch the log file
tail -f download.log

# Or check the progress file
cat download_progress.json | grep -c '"status":"success"'
```

### Running in Background (Linux/Mac)
```bash
nohup ./downloader &> downloader_output.txt &

# Check progress
tail -f downloader_output.txt
```

### Running as Windows Service
Use [NSSM](https://nssm.cc/) to run as a background service

## Safety Features

1. **Filename Sanitization**: Removes invalid characters for cross-platform compatibility
2. **Duplicate Prevention**: Skips existing files to avoid re-downloading
3. **Atomic Writes**: Progress saved atomically to prevent corruption
4. **Graceful Shutdown**: Handles Ctrl+C cleanly with progress saved
5. **Memory Efficient**: Streams data instead of loading everything into memory
6. **Path Validation**: Checks all paths before operations
7. **CSV Validation**: Validates header and required fields

## Legal Notice

⚠️ **Important**: This tool is for educational and personal research purposes only.

- Downloading copyrighted content may violate YouTube's Terms of Service
- Ensure you have the right to download the content
- For academic research, consider using official APIs or open datasets:
  - [Free Music Archive (FMA)](https://github.com/mdeff/fma)
  - [Million Song Dataset](http://millionsongdataset.com/)
  - [Spotify Web API](https://developer.spotify.com/documentation/web-api) (for audio features)

## Contributing

Feel free to submit issues or pull requests for:
- Bug fixes
- Performance improvements
- Additional safety checks
- Better error handling

## License

MIT License - See repository for details

## Support

For issues:
1. Check the troubleshooting section
2. Review `download.log` for detailed errors
3. Open an issue with logs and error messages
