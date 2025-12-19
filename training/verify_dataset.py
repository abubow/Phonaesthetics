"""
Verify and fix the processed dataset to ensure all files exist.
"""
import pandas as pd
from pathlib import Path
import os
from tqdm import tqdm

# Paths
PROCESSED_DIR = Path("../0.dataset/processed")
CSV_PATH = PROCESSED_DIR / "csv" / "final.csv"

def main():
    print("=" * 70)
    print("DATASET VERIFICATION & CLEANUP")
    print("=" * 70)
    
    # Load CSV
    print(f"\nLoading CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"  CSV rows: {len(df)}")
    
    # First, count actual files on disk
    audio_dir = PROCESSED_DIR / "audio"
    lyrics_dir = PROCESSED_DIR / "lyrics"
    
    actual_audio_files = set()
    actual_lyrics_files = set()
    
    print("\nCounting actual files on disk...")
    for f in audio_dir.glob("*.wav"):
        actual_audio_files.add(f.name.lower())
    for f in lyrics_dir.glob("*.txt"):
        actual_lyrics_files.add(f.name.lower())
    
    print(f"  Audio files on disk: {len(actual_audio_files)}")
    print(f"  Lyrics files on disk: {len(actual_lyrics_files)}")
    
    # Check which CSV rows have existing files
    valid_indices = []
    missing_audio = 0
    missing_lyrics = 0
    missing_both = 0
    
    print("\nVerifying CSV entries against actual files...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Checking files"):
        audio_path = Path(row['audio_path'])
        lyrics_path = Path(row['lyrics_path'])
        
        audio_exists = audio_path.exists() and audio_path.is_file()
        lyrics_exists = lyrics_path.exists() and lyrics_path.is_file()
        
        if audio_exists and lyrics_exists:
            valid_indices.append(idx)
        else:
            if not audio_exists and not lyrics_exists:
                missing_both += 1
            elif not audio_exists:
                missing_audio += 1
            elif not lyrics_exists:
                missing_lyrics += 1
    
    print(f"\n📊 File Verification Results:")
    print(f"  Valid entries (both files exist): {len(valid_indices)}")
    print(f"  Missing audio only: {missing_audio}")
    print(f"  Missing lyrics only: {missing_lyrics}")
    print(f"  Missing both: {missing_both}")
    print(f"  Total missing: {missing_audio + missing_lyrics + missing_both}")
    
    if len(valid_indices) == 0:
        print("\n❌ ERROR: No valid entries found!")
        print("\nDebugging info:")
        print(f"  CSV path: {CSV_PATH.absolute()}")
        print(f"  Audio dir: {audio_dir.absolute()}")
        print(f"  Lyrics dir: {lyrics_dir.absolute()}")
        print(f"\n  Sample CSV path from first row:")
        print(f"    Audio: {df.iloc[0]['audio_path']}")
        print(f"    Exists: {Path(df.iloc[0]['audio_path']).exists()}")
        return
    
    # Check for duplicates
    df_valid = df.iloc[valid_indices]
    unique_audio = df_valid['audio_path'].nunique()
    unique_lyrics = df_valid['lyrics_path'].nunique()
    duplicates = len(df_valid) - unique_audio
    
    print(f"\n📊 Duplicate Check:")
    print(f"  Total valid rows: {len(df_valid)}")
    print(f"  Unique audio files: {unique_audio}")
    print(f"  Unique lyrics files: {unique_lyrics}")
    print(f"  Duplicate rows: {duplicates}")
    
    if duplicates > 0:
        print(f"\n⚠️  Found {duplicates} duplicate entries!")
        print(f"  (Same song appears in multiple genres)")
        print(f"  Removing duplicates, keeping first occurrence...")
    
    # Filter to valid entries and remove duplicates
    df_valid = df.iloc[valid_indices]
    
    # Remove duplicates based on audio_path AND track_id (keep first occurrence)
    df_clean = df_valid.drop_duplicates(subset=['audio_path'], keep='first')
    df_clean = df_clean.drop_duplicates(subset=['track_id'], keep='first').reset_index(drop=True)
    
    print(f"\n✅ Cleaned dataset:")
    print(f"   Original rows: {len(df)}")
    print(f"   After removing missing files: {len(df_valid)}")
    print(f"   After removing duplicates: {len(df_clean)}")
    print(f"   Final unique songs: {len(df_clean)}")
    
    # Save cleaned dataset
    output_path = PROCESSED_DIR / "csv" / "final_verified.csv"
    df_clean.to_csv(output_path, index=False)
    
    print(f"✅ Saved cleaned dataset: {output_path}")
    print(f"   Rows: {len(df_clean)}")
    
    # Also save a version with all original features (not just PCA)
    print("\nCreating full features version...")
    
    # Load the original filtered CSV which has all features
    filtered_csv = PROCESSED_DIR / "csv" / "filtered.csv"
    if filtered_csv.exists():
        df_full = pd.read_csv(filtered_csv)
        
        # Merge with df_clean to get the file paths and ensure same set of songs
        # Keep only the track_ids that are in df_clean
        verified_track_ids = set(df_clean['track_id'])
        df_full_verified = df_full[df_full['track_id'].isin(verified_track_ids)].copy()
        
        # Add file paths from df_clean
        path_lookup = df_clean[['track_id', 'audio_path', 'lyrics_path']].set_index('track_id')
        df_full_verified = df_full_verified.merge(path_lookup, on='track_id', how='left')
        
        # Remove duplicates (in case there are still any)
        df_full_verified = df_full_verified.drop_duplicates(subset=['track_id'], keep='first').reset_index(drop=True)
        
        output_full = PROCESSED_DIR / "csv" / "final_verified_full_features.csv"
        df_full_verified.to_csv(output_full, index=False)
        
        print(f"✅ Saved full features dataset: {output_full}")
        print(f"   Rows: {len(df_full_verified)}")
        print(f"   Columns: {len(df_full_verified.columns)}")
    else:
        print(f"⚠️  Warning: {filtered_csv} not found, skipping full features version")
    
    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)
    print(f"\n📁 Use these files for training:")
    print(f"   - Full features: {output_full if filtered_csv.exists() else 'N/A'}")
    print(f"   - Valid entries after cleanup: {len(df_clean)}")
    print(f"\n⚠️  NOTE: {len(df) - len(df_clean)} songs were removed because:")
    print(f"   - Files missing: {len(df) - len(valid_indices)}")
    print(f"   - Duplicates: {len(valid_indices) - len(df_clean)}")
    print(f"   This is normal - some audio files may be corrupted or duplicated across genres")

if __name__ == "__main__":
    main()
