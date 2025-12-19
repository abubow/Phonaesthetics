# Multi-Modal Music Dataset Preprocessing

Complete 3-stage pipeline for processing multi-modal music data (CSV features, audio files, lyrics).

## Quick Start

### Setup Your Data Structure

```
0.dataset/
├── raw/
│   ├── csv/
│   │   └── SpotifyFeatures.csv
│   ├── audio/           # MP3/M4A/OPUS files
│   │   ├── Artist - Song.mp3
│   │   └── ...
│   └── lyrics/          # TXT files
│       ├── Artist - Song.txt
│       └── ...
└── processed/           # Output will go here
    ├── csv/
    ├── audio/           # Converted to WAV
    └── lyrics/
```

### Run Complete Pipeline

```bash
cd preprocessing
target\release\preprocessing.exe all
```

That's it! Default paths are already configured.

## What It Does

### Stage 1: Multi-Modal Filtering
- ✅ Matches CSV rows with available audio and lyrics
- ✅ Removes songs longer than 10 minutes (outliers)
- ✅ Filters to only complete entries (all 3 modalities present)

### Stage 2: Audio Conversion & Cleaning
- ✅ Converts all audio to WAV (22.05kHz, mono) using FFmpeg
- ✅ Removes songs with "[No Lyrics]" markers
- ✅ Removes partial/failed downloads (.part files)
- ✅ Ensures data consistency (if audio missing, remove from CSV)
- ✅ Adds file paths to CSV (`audio_path`, `lyrics_path` columns)

### Stage 3: PCA Dimensionality Reduction
- ✅ Reduces 13 numeric features to 8 PCA components
- ✅ Preserves 90%+ variance
- ✅ Keeps metadata columns (track_id, artist, track, genre)

## Output Files

```
0.dataset/processed/
├── csv/
│   ├── filtered.csv              # After stage 1
│   ├── final.csv                 # After stage 2 (with file paths)
│   └── spotify_features_reduced.csv  # Final reduced dataset
├── audio/
│   ├── artist - song.wav         # All converted to WAV
│   └── ...
├── lyrics/
│   ├── artist - song.txt         # Only songs with content
│   └── ...
└── processing_report.json        # Detailed statistics
```

## Custom Options

### Custom Paths

```bash
target\release\preprocessing.exe all ^
    --input-dir C:\path\to\raw ^
    --output-dir C:\path\to\processed
```

### Adjust Outlier Threshold

```bash
# Keep songs up to 15 minutes
target\release\preprocessing.exe all --max-duration-ms 900000
```

### More PCA Components

```bash
target\release\preprocessing.exe all --max-components 12 --min-variance 0.95
```

## Individual Commands

### Just PCA Reduction

```bash
target\release\preprocessing.exe reduce ^
    --csv-path path\to\file.csv ^
    --output-dir output
```

### Just Lyrics Cleaning

```bash
target\release\preprocessing.exe clean ^
    --lyrics-dir path\to\lyrics ^
    --output-dir output
```

## Requirements

- **FFmpeg**: Must be installed and in PATH for audio conversion
  ```bash
  # Test if available
  ffmpeg -version
  ```

## Example Output

```
============================================================
PROCESSING COMPLETE
============================================================

📊 STAGE 1: Multi-Modal Filtering
  CSV rows: 232726 → 312
  Audio files: 315
  Lyrics files: 24907

🎵 STAGE 2: Audio Conversion & Cleaning
  Audio converted to WAV: 298
  Audio failed: 14
  Lyrics removed (no content): 8
  Entries removed (missing data): 6

✨ STAGE 3: PCA Reduction
  Components: 8
  Variance preserved: 92.45%

🎯 FINAL DATASET
  Complete entries: 298
  Output: 0.dataset/processed
============================================================
```

## File Naming Convention

**IMPORTANT**: All files must follow the format:
```
Artist - Song.{mp3|txt}
```

Examples:
- ✅ `Taylor Swift - Shake It Off.mp3`
- ✅ `Ed Sheeran - Shape of You.txt`
- ❌ `TaylorSwift_ShakeItOff.mp3` (wrong format)
- ❌ `Shape of You - Ed Sheeran.mp3` (reversed order)

## Troubleshooting

### "FFmpeg not found"
Install FFmpeg:
- Windows: `winget install FFmpeg` or download from ffmpeg.org
- Verify: `ffmpeg -version`

### "No entries matched"
Check your file naming:
1. Ensure format is "Artist - Song.ext"
2. Check CSV has matching `artist_name` and `track_name`
3. Verify audio and lyrics directories are correct

### Files not matching
The tool uses case-insensitive matching and normalizes spaces. If files still don't match:
- Check for special characters in filenames
- Ensure CSV artist/track names match audio filenames exactly

## Performance

- **Speed**: ~30-60 seconds for 300 songs
- **Memory**: ~500MB-1GB
- **Disk**: Original audio + WAV files (temp) → final WAV only

## Advanced

### Custom CSV columns
The tool expects these columns in your CSV:
- `track_id`, `artist_name`, `track_name`, `genre`
- `popularity`, `acousticness`, `danceability`, `duration_ms`, `energy`
- `instrumentalness`, `liveness`, `loudness`, `speechiness`, `tempo`, `valence`
- `mode`, `time_signature`, `key`

### Output CSV columns
Final CSV includes:
- All metadata columns
- `audio_path`: Full path to WAV file
- `lyrics_path`: Full path to lyrics TXT file
- `component_01` through `component_08`: PCA components

## Integration

Use the processed data in your models:

```python
import pandas as pd
import librosa

# Load data
df = pd.read_csv('0.dataset/processed/csv/spotify_features_reduced.csv')

# Each row has everything you need
for _, row in df.iterrows():
    # Load audio
    audio, sr = librosa.load(row['audio_path'])
    
    # Load lyrics
    with open(row['lyrics_path']) as f:
        lyrics = f.read()
    
    # Use PCA features
    features = row[['component_01', 'component_02', ...]].values
    
    # Train your multi-modal model!
```

## Summary

✅ **Single command** for complete pipeline  
✅ **Automatic data alignment** across modalities  
✅ **Smart filtering** removes incomplete/invalid data  
✅ **Audio normalization** for consistent model input  
✅ **Dimension reduction** for efficient training  
✅ **File paths in CSV** for easy data loading  

Your multi-modal dataset is ready for serious ML! 🎵
