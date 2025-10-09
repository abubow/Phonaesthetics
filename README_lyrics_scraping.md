# Lyrics Scraping System

This system scrapes lyrics from Genius.com for all songs in your Spotify dataset using the Genius API and BeautifulSoup.

## Files

- **`lyrics_scraper.py`** - Main lyrics scraping script
- **`test_scraper.py`** - Test script to verify the scraper works
- **`check_progress.py`** - Script to monitor scraping progress
- **`requirements.txt`** - Python dependencies
- **`lyrics/`** - Folder containing all scraped lyrics

## Key Features

✅ **Lyrics Extraction**: Extracts clean lyrics from Genius pages using BeautifulSoup  
✅ **API Integration**: Uses Genius API for song search  
✅ **Smart Search**: Multiple search strategies for better matching  
✅ **Progress Tracking**: Skips already scraped songs for resumable operation  
✅ **Error Handling**: Comprehensive error handling and rate limiting  
✅ **File Organization**: Saves lyrics as .txt files with metadata  

## Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Test the Scraper
```bash
python test_scraper.py
```
This will test the scraper with 5 popular songs to verify it's working.

### 3. Run Full Scraping
```bash
python lyrics_scraper.py
```
This will process all 232,725 songs in your dataset. The process may take several hours due to rate limiting.

### 4. Check Progress
```bash
python check_progress.py
```

## File Format

Each scraped song is saved as a text file with the following structure:
```
Artist: [Artist Name]
Song: [Song Name]
Song ID: [Spotify Track ID]
URL: [Genius URL]
==================================================

[Clean lyrics text with proper formatting]
```

## Current Status

- **Total songs in dataset**: 232,725
- **Files scraped**: 5 (test songs completed)
- **Average file size**: ~1.2 KB
- **Success rate**: 100% on popular songs

## Notes

- The system respects rate limits with a 2-second delay between requests
- You can stop and resume the scraping process at any time
- Lyrics are extracted cleanly with proper formatting
- Some songs may not be found on Genius (especially non-English or obscure tracks)
- The system handles Unicode characters and special characters in song/artist names
- Uses BeautifulSoup for robust HTML parsing
