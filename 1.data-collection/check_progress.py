"""
Script to check the progress of lyrics scraping and show statistics.
"""

import os
import pandas as pd
from collections import Counter

def check_scraping_progress():
    """Check the progress of lyrics scraping"""
    
    # Read the dataset
    df = pd.read_csv('../SpotifyFeatures.csv')
    total_songs = len(df)
    
    # Check lyrics folder
    lyrics_folder = "lyrics"
    if not os.path.exists(lyrics_folder):
        print("Lyrics folder does not exist yet.")
        return
    
    # Count saved raw response files (both .txt and .html)
    lyrics_files = [f for f in os.listdir(lyrics_folder) if f.endswith(('.txt', '.html'))]
    saved_lyrics = len(lyrics_files)
    
    # Calculate progress
    progress_percentage = (saved_lyrics / total_songs) * 100
    
    print(f"Raw Response Scraping Progress Report")
    print(f"=" * 40)
    print(f"Total songs in dataset: {total_songs:,}")
    print(f"Raw response files saved: {saved_lyrics:,}")
    print(f"Progress: {progress_percentage:.2f}%")
    print(f"Remaining: {total_songs - saved_lyrics:,} songs")
    
    if saved_lyrics > 0:
        print(f"\nSample of saved files:")
        for i, file in enumerate(lyrics_files[:10]):
            print(f"  {i+1}. {file}")
        
        if len(lyrics_files) > 10:
            print(f"  ... and {len(lyrics_files) - 10} more files")
        
        # Check file sizes
        total_size = 0
        for file in lyrics_files:
            file_path = os.path.join(lyrics_folder, file)
            total_size += os.path.getsize(file_path)
        
        print(f"\nTotal size of lyrics folder: {total_size / (1024*1024):.2f} MB")
        print(f"Average file size: {total_size / saved_lyrics / 1024:.2f} KB")
    
    # Check for any errors or issues
    print(f"\nLyrics folder location: {os.path.abspath(lyrics_folder)}")

def show_dataset_info():
    """Show information about the dataset"""
    df = pd.read_csv('../SpotifyFeatures.csv')
    
    print(f"\nDataset Information")
    print(f"=" * 40)
    print(f"Total songs: {len(df):,}")
    print(f"Unique artists: {df['artist_name'].nunique():,}")
    print(f"Unique genres: {df['genre'].nunique():,}")
    
    print(f"\nTop 10 genres:")
    genre_counts = df['genre'].value_counts().head(10)
    for genre, count in genre_counts.items():
        print(f"  {genre}: {count:,} songs")
    
    print(f"\nTop 10 artists:")
    artist_counts = df['artist_name'].value_counts().head(10)
    for artist, count in artist_counts.items():
        print(f"  {artist}: {count:,} songs")

if __name__ == "__main__":
    show_dataset_info()
    check_scraping_progress()
