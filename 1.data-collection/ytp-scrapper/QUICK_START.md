# Quick Start Guide

## TL;DR - Get Started in 3 Steps

### 1. Install Prerequisites
```bash
# Check if you have everything (run each command)
go version          # Should show Go 1.21+
yt-dlp --version    # Should show yt-dlp version
ffmpeg -version     # Should show FFmpeg version
```

**Don't have them?**
- **Go**: https://golang.org/dl/
- **yt-dlp**: `winget install yt-dlp` (Windows) or `brew install yt-dlp` (Mac)
- **FFmpeg**: `winget install ffmpeg` (Windows) or `brew install ffmpeg` (Mac)

### 2. Run the Program
```bash
# Windows - Double-click start.bat, OR:
start.bat

# Mac/Linux:
chmod +x start.sh
./start.sh
```

### 3. Choose Your Mode
- **Option 1**: Test run (dry-run, no actual downloads)
- **Option 3**: Balanced mode (RECOMMENDED for first-time users)

That's it! The program will start downloading.

---

## Command-Line Options (Advanced)

If you prefer more control:

```bash
# Build first (one-time)
go build -o downloader main.go

# Basic run
./downloader

# Custom settings
./downloader -concurrent 3 -delay 5 -quality 192

# Test with dry run
./downloader -dry-run

# Resume interrupted download
./downloader
# (automatically detects progress file)
```

### Most Useful Flags

| What You Want | Command |
|---------------|---------|
| Test without downloading | `-dry-run` |
| Faster downloads (risky) | `-concurrent 5 -delay 3` |
| Safer downloads (slower) | `-concurrent 2 -delay 10` |
| Higher quality audio | `-quality 320` |
| Use different CSV file | `-input myfile.csv` |
| Change output folder | `-output my_music` |

---

## What to Expect

### First Run
```
=== YouTube Audio Downloader ===
Checking dependencies...
yt-dlp version: 2024.12.06
FFmpeg version: 6.0
Loading songs from CSV...
Loaded 24871 valid songs from CSV
Starting 3 workers...
[INFO] Downloading: Artist Name - Song Title
[SUCCESS] Downloaded: Artist Name - Song Title
```

### Progress Updates (every 30 seconds)
```
[PROGRESS] 15.3% - Success: 3820, Failed: 45, Skipped: 12, In Progress: 3
```

### When Complete
```
=== Download Complete ===
Total: 24871
Success: 23456 (94.3%)
Failed: 1234 (5.0%)
Skipped: 181 (0.7%)

Check download.log for detailed logs
Check downloads/download_report.csv for download report
```

---

## Files Created

After running, you'll see:
```
ytp-scrapper/
├── downloads/              # All your MP3 files here
│   ├── Artist - Song.mp3
│   ├── ...
│   └── download_report.csv # Summary CSV
├── download.log            # Detailed logs
├── download_progress.json  # Resume state
└── downloader.exe          # Compiled program
```

---

## Common Issues

### "yt-dlp not found"
➜ Install yt-dlp (see step 1 above)

### "Too many requests" / Downloads failing
➜ You're going too fast! Use: `./downloader -concurrent 2 -delay 10`

### Want to start over?
```bash
# Delete progress file
rm download_progress.json
# Run again
./downloader
```

### Want to resume?
➜ Just run `./downloader` again - it auto-resumes!

---

## Performance Guide

| Speed Mode | Workers | Delay | Est. Time for 24k Songs |
|------------|---------|-------|-------------------------|
| 🐌 Safe | 2 | 10s | ~12-16 days |
| ⚖️ Balanced | 3 | 5s | ~7-10 days |
| 🚀 Fast | 5 | 3s | ~3-5 days |

**Recommendation**: Start with Balanced. If no errors after 100+ songs, try Fast.

---

## Need Help?

1. Check `download.log` for error details
2. Read full `README.md` for comprehensive docs
3. Try test mode first: `./downloader -dry-run`
4. Start with small batch: Edit CSV to have only 10 songs for testing

---

## Pro Tips

✅ Run overnight for long downloads  
✅ Check `downloads/` folder regularly for progress  
✅ Monitor `download.log` with `tail -f download.log` (Mac/Linux)  
✅ Increase storage space - you'll need ~125GB for full dataset  
✅ Resume feature is your friend - crashes are recoverable  
✅ Failed downloads are normal (5-10% failure rate is typical)  

---

Happy downloading! 🎵
