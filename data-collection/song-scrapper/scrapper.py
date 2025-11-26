import os 
import multiprocessing
import subprocess
import glob
import csv
import time

LYRICS_DIR = '../lyrics'
SONGS_DIR = 'songs'
SONGS_CSV = 'songs_to_download.csv'
NUM_WORKERS = 3
DELAY_ON_SUCCESS = 2  # seconds to wait after successful download
DELAY_ON_FAILURE = 0.05  # seconds to wait after failed download

def extract_track_id(lyrics_file):
    """Extract track ID from lyrics file."""
    try:
        with open(lyrics_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('Song ID:'):
                    return line.split('Song ID:')[1].strip()
    except Exception as e:
        print(f"Error reading {lyrics_file}: {e}")
    return None

def load_songs_from_csv():
    """Load list of songs to download from CSV file if it exists."""
    if not os.path.exists(SONGS_CSV):
        return None
    
    songs_to_download = []
    try:
        with open(SONGS_CSV, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                track_id = row.get('track_id', '').strip()
                if track_id:
                    songs_to_download.append(track_id)
        return songs_to_download
    except Exception as e:
        print(f"Error reading {SONGS_CSV}: {e}")
        return None

def save_songs_to_csv(songs_to_download, lyrics_info=None):
    """Save list of songs to download to CSV file."""
    try:
        with open(SONGS_CSV, 'w', encoding='utf-8', newline='') as f:
            fieldnames = ['track_id']
            if lyrics_info:
                fieldnames.extend(['lyrics_file', 'artist', 'song'])
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, track_id in enumerate(songs_to_download):
                row = {'track_id': track_id}
                if lyrics_info and i < len(lyrics_info):
                    row.update(lyrics_info[i])
                writer.writerow(row)
        print(f"Saved {len(songs_to_download)} songs to {SONGS_CSV}")
    except Exception as e:
        print(f"Error saving to {SONGS_CSV}: {e}")

def get_existing_downloaded_songs():
    """Get set of track IDs that have already been downloaded."""
    existing_songs = set()
    audio_extensions = ['.mp3', '.m4a', '.flac', '.opus']
    if os.path.exists(SONGS_DIR):
        for file in os.listdir(SONGS_DIR):
            # Check if file is an audio file
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                # Extract track_id from filename (format: track_id.ext)
                track_id = os.path.splitext(file)[0]
                existing_songs.add(track_id)
    return existing_songs

def scan_lyrics_folder():
    """Scan lyrics folder and extract track IDs that need to be downloaded."""
    # Ensure songs directory exists
    os.makedirs(SONGS_DIR, exist_ok=True)
    
    # Get all existing downloaded songs
    existing_songs = get_existing_downloaded_songs()
    
    # Get all lyrics files
    lyrics_files = glob.glob(os.path.join(LYRICS_DIR, '*.txt'))
    
    songs_to_download = []
    lyrics_info = []
    
    for lyrics_file in lyrics_files:
        track_id = extract_track_id(lyrics_file)
        if track_id and track_id not in existing_songs:
            songs_to_download.append(track_id)
            
            # Extract additional info from lyrics file
            info = {'lyrics_file': os.path.basename(lyrics_file)}
            try:
                with open(lyrics_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.startswith('Artist:'):
                            info['artist'] = line.split('Artist:')[1].strip()
                        elif line.startswith('Song:'):
                            info['song'] = line.split('Song:')[1].strip()
                            break
            except:
                pass
            lyrics_info.append(info)
    
    return songs_to_download, lyrics_info

def get_songs_to_download():
    """Get list of track IDs from CSV if it exists, otherwise scan lyrics folder."""
    # Try to load from CSV first
    songs_to_download = load_songs_from_csv()
    
    if songs_to_download is not None:
        print(f"Loaded {len(songs_to_download)} songs from {SONGS_CSV}")
        # Filter out songs that have been downloaded since CSV was created
        existing_songs = get_existing_downloaded_songs()
        songs_to_download = [track_id for track_id in songs_to_download 
                           if track_id not in existing_songs]
        print(f"After filtering downloaded songs: {len(songs_to_download)} songs remaining")
    else:
        # Scan lyrics folder and create CSV
        print("CSV not found, scanning lyrics folder...")
        songs_to_download, lyrics_info = scan_lyrics_folder()
        if songs_to_download:
            save_songs_to_csv(songs_to_download, lyrics_info)
    
    return songs_to_download

def run_spotdl(song_id):
    """Download a song using spotdl. Returns True on success, False on failure."""
    try:
        # Get list of files before download to identify the new file
        current_dir = os.getcwd()
        files_before = set(os.listdir(current_dir))
        
        # Download the song - spotdl will download to current directory
        result = subprocess.run(['spotdl', 'https://open.spotify.com/track/' + song_id], 
                              capture_output=True, text=True)
        print(result)

        if result.returncode != 0:
            print(f"Error downloading {song_id}: {result.stderr}")
            time.sleep(DELAY_ON_FAILURE)
            return False
        
        # Get list of files after download
        files_after = set(os.listdir(current_dir))
        
        # Find the newly downloaded file (audio files)
        new_files = files_after - files_before
        audio_extensions = ['.mp3', '.m4a', '.flac', '.opus']
        
        downloaded_file = None
        for file in new_files:
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                downloaded_file = file
                break
        
        if downloaded_file:
            # Rename to track_id format and move to songs directory
            file_ext = os.path.splitext(downloaded_file)[1]
            dest_path = os.path.join(SONGS_DIR, song_id + file_ext)
            os.rename(downloaded_file, dest_path)
            print(f"Downloaded: {song_id}")
            time.sleep(DELAY_ON_SUCCESS)
            return True
        else:
            print(f"Warning: Could not find downloaded file for {song_id}")
            time.sleep(DELAY_ON_FAILURE)
            return False
            
    except Exception as e:
        print(f"Error processing {song_id}: {e}")
        time.sleep(DELAY_ON_FAILURE)
        return False

if __name__ == '__main__':
    songs_to_download = get_songs_to_download()
    songs_to_download.reverse()
    print(f"Found {len(songs_to_download)} songs to download")
    
    if songs_to_download:
        with multiprocessing.Pool(NUM_WORKERS) as pool:
            pool.map(run_spotdl, songs_to_download)
    else:
        print("All songs already downloaded!")