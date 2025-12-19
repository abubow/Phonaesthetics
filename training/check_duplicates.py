import pandas as pd
from pathlib import Path

df = pd.read_csv("../0.dataset/processed/csv/final.csv")

print(f"Total rows: {len(df)}")
print(f"Unique audio paths: {df['audio_path'].nunique()}")
print(f"Unique lyrics paths: {df['lyrics_path'].nunique()}")
print(f"Unique track_ids: {df['track_id'].nunique()}")

duplicates = len(df) - df['audio_path'].nunique()
print(f"\nDuplicate entries: {duplicates}")

if duplicates > 0:
    # Show which files are duplicated
    dup_audio = df[df.duplicated('audio_path', keep=False)].sort_values('audio_path')
    print(f"\nShowing first 10 duplicate audio paths:")
    print(dup_audio[['track_id', 'artist_name', 'track_name', 'audio_path']].head(20))



