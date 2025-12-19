"""
Genius Lyrics Scraper for Spotify Dataset

This script scrapes lyrics from Genius.com for songs in your Spotify dataset.
It uses the Genius API to search for songs and BeautifulSoup to extract lyrics
from the HTML pages.

Usage:
    python final_lyrics_scraper.py

The script will:
1. Read songs from SpotifyFeatures.csv
2. Search for each song on Genius
3. Extract lyrics using BeautifulSoup
4. Save lyrics as .txt files in the lyrics/ folder
5. Skip songs that already have lyrics files
6. Resume from where it left off if interrupted
"""

import requests
import pandas as pd
import os
import time
import re
from urllib.parse import quote
import json
from bs4 import BeautifulSoup

class FinalGeniusLyricsScraper:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://api.genius.com"
        self.headers = {
            'Authorization': f'Bearer {api_key}',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.lyrics_folder = "lyrics"
        self.create_lyrics_folder()
        
    def create_lyrics_folder(self):
        """Create the lyrics folder if it doesn't exist"""
        if not os.path.exists(self.lyrics_folder):
            os.makedirs(self.lyrics_folder)
            print(f"Created folder: {self.lyrics_folder}")
    
    def search_song(self, song_name, artist_name):
        """Search for a song on Genius API"""
        # Clean the song name and artist name
        song_name_clean = re.sub(r'[^\w\s\'-]', '', song_name).strip()
        artist_name_clean = re.sub(r'[^\w\s\'-]', '', artist_name).strip()
        
        # Try multiple search strategies
        search_queries = [
            f'"{song_name_clean}" "{artist_name_clean}"',
            f"{song_name_clean} {artist_name_clean}",
            f"{artist_name_clean} {song_name_clean}",
        ]
        
        for search_query in search_queries:
            search_url = f"{self.base_url}/search"
            params = {'q': search_query}
            
            try:
                response = requests.get(search_url, headers=self.headers, params=params)
                response.raise_for_status()
                
                data = response.json()
                hits = data.get('response', {}).get('hits', [])
                
                if hits:
                    # Look for a good match
                    for hit in hits:
                        result = hit['result']
                        result_title = result.get('title', '').lower()
                        result_artist = result.get('primary_artist', {}).get('name', '').lower()
                        
                        # Check if this looks like a good match
                        if (song_name_clean.lower() in result_title and 
                            artist_name_clean.lower() in result_artist):
                            return result
                    
                    # If no exact match found, return the first hit
                    return hits[0]['result']
                    
            except requests.exceptions.RequestException as e:
                print(f"Error searching for {search_query}: {e}")
                continue
        
        print(f"No results found for: {song_name} by {artist_name}")
        return None
    
    def extract_lyrics_with_beautifulsoup(self, html_content):
        """Extract lyrics using BeautifulSoup for better HTML parsing"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Find ALL lyrics containers (not just the first one)
            lyrics_containers = soup.find_all('div', {'data-lyrics-container': True})
            
            if not lyrics_containers:
                print("No lyrics containers found")
                return None
            
            print(f"Found {len(lyrics_containers)} lyrics containers")
            
            all_lyrics = []
            
            for i, container in enumerate(lyrics_containers):
                # Remove header elements that we don't want
                self.remove_unwanted_elements(container)
                
                # Extract text from this container
                container_text = container.get_text(separator='\n', strip=True)
                
                # Filter out containers that are too short or contain unwanted content
                if (container_text and 
                    len(container_text.strip()) > 10 and
                    not self.is_unwanted_content(container_text)):
                    
                    # Clean up the text
                    cleaned_text = self.clean_lyrics_text(container_text)
                    if cleaned_text:
                        all_lyrics.append(cleaned_text)
                        print(f"Container {i+1}: {len(cleaned_text)} characters")
            
            if all_lyrics:
                # Combine all lyrics with proper spacing
                combined_lyrics = '\n\n'.join(all_lyrics)
                print(f"Combined lyrics: {len(combined_lyrics)} characters from {len(all_lyrics)} containers")
                return combined_lyrics
            
            return None
            
        except Exception as e:
            print(f"Error extracting lyrics with BeautifulSoup: {e}")
            return None
    
    def remove_unwanted_elements(self, container):
        """Remove unwanted elements from a lyrics container"""
        unwanted_selectors = [
            '[class*="LyricsHeader"]',  # lyrics headers
            '[data-exclude-from-selection="true"]',  # Elements marked to exclude
            '[class*="RightSidebar"]',  # Sidebar elements
        ]
        
        for selector in unwanted_selectors:
            unwanted_elements = container.select(selector)
            for element in unwanted_elements:
                element.decompose()  # Remove the element completely
    
    def is_unwanted_content(self, text):
        """Check if text contains unwanted content - be very conservative"""
        text_lower = text.lower()
        
        # Only filter out content that's clearly not lyrics
        # Check for specific patterns that indicate non-lyrics content
        
        # Translation language links (usually standalone)
        translation_patterns = [
            'deutsch', 'türkçe', 'español', 'português', 'français', 
            'polski', 'русский', 'česky', 'thai', 'العربية', 
            '한국어', 'srpski', 'ελληνικά',
        ]
        
        # If the text is mostly just language names, it's probably a translation link
        if any(pattern in text_lower for pattern in translation_patterns):
            # Only filter if it's a short text that's mostly language names
            if len(text.strip()) < 50 and text_lower.count(' ') < 5:
                return True
        
        # Very specific non-lyrics indicators
        specific_unwanted = [
            'contributors',  # Usually in metadata sections
            'advertisement', # Ads
            'subscribe',     # Subscription prompts
        ]
        
        # Only filter if these appear in very short texts or as standalone elements
        for indicator in specific_unwanted:
            if indicator in text_lower:
                # Only filter if it's a short text that's mostly this indicator
                if len(text.strip()) < 100 and text_lower.count(' ') < 10:
                    return True
        
        # Don't filter out words that could be in lyrics like "genius", "producer", "writer"
        return False
    
    def clean_lyrics_text(self, text):
        """Clean and format lyrics text"""
        # Remove extra whitespace
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Filter out lines that are too short or look like metadata
        filtered_lines = []
        for line in lines:
            if (len(line) > 2 and 
                not line.isdigit() and 
                (not line.startswith('[') or (line.startswith('[') and ']' in line))):  # Keep verse markers like [Verse 1]
                filtered_lines.append(line)
        
        return '\n'.join(filtered_lines)
    
    def get_lyrics_from_genius_page(self, song_url):
        """Get lyrics from Genius page using multiple methods"""
        try:
            # Get the page content with better headers
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive',
                'Upgrade-Insecure-Requests': '1',
            }
            
            response = requests.get(song_url, headers=headers, timeout=30)
            response.raise_for_status()
            
            html_content = response.text
            
            # Try BeautifulSoup extraction
            lyrics = self.extract_lyrics_with_beautifulsoup(html_content)
            if lyrics:
                return lyrics
            
            return None
            
        except requests.exceptions.RequestException as e:
            print(f"Error getting lyrics from {song_url}: {e}")
            return None
        except Exception as e:
            print(f"Unexpected error getting lyrics from {song_url}: {e}")
            return None
    
    def save_lyrics(self, song_name, artist_name, lyrics, song_id=None, song_url=None):
        """Save lyrics to a file"""
        if not lyrics:
            return False
            
        # Create a safe filename
        safe_song_name = re.sub(r'[^\w\s-]', '', song_name).strip()
        safe_artist_name = re.sub(r'[^\w\s-]', '', artist_name).strip()
        
        filename = f"{safe_artist_name} - {safe_song_name}.txt"
        filepath = os.path.join(self.lyrics_folder, filename)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"Artist: {artist_name}\n")
                f.write(f"Song: {song_name}\n")
                f.write(f"Song ID: {song_id}\n")
                f.write(f"URL: {song_url}\n")
                f.write("="*50 + "\n\n")
                f.write(lyrics)
            
            print(f"Saved lyrics: {filename}")
            return True
            
        except Exception as e:
            print(f"Error saving lyrics for {song_name}: {e}")
            return False
    
    def scrape_song_lyrics(self, song_name, artist_name, track_id=None):
        """Main method to scrape lyrics for a single song"""
        print(f"Searching for: {song_name} by {artist_name}")
        
        # Search for the song
        song_data = self.search_song(song_name, artist_name)
        
        if not song_data:
            print(f"Could not find song: {song_name} by {artist_name}")
            return False
        
        # Get the song URL
        song_url = song_data.get('url')
        if not song_url:
            print(f"No URL found for: {song_name} by {artist_name}")
            return False
        
        title = song_data.get('title', 'Unknown')
        artist = song_data.get('primary_artist', {}).get('name', 'Unknown')
        # Clean Unicode characters for printing
        title_clean = title.replace('\u200b', '').replace('\u200c', '').replace('\u200d', '')
        artist_clean = artist.replace('\u200b', '').replace('\u200c', '').replace('\u200d', '')
        print(f"Found song: {title_clean} by {artist_clean}")
        
        # Try to get lyrics from the Genius page
        lyrics = self.get_lyrics_from_genius_page(song_url)
        
        if lyrics:
            print(f"Successfully extracted lyrics ({len(lyrics)} characters)")
            # Save lyrics
            success = self.save_lyrics(song_name, artist_name, lyrics, track_id, song_url)
            return success
        else:
            print(f"Could not extract lyrics for: {song_name} by {artist_name}")
            return False
    
    def scrape_dataset(self, csv_file, max_songs=None, delay=2):
        """Scrape lyrics for all songs in the dataset"""
        # Read the dataset
        df = pd.read_csv(csv_file)
        
        print(f"Dataset loaded with {len(df)} songs")
        
        if max_songs:
            df = df.head(max_songs)
            print(f"Processing first {max_songs} songs")
        
        successful_scrapes = 0
        failed_scrapes = 0
        
        for index, row in df.iterrows():
            song_name = row['track_name']
            artist_name = row['artist_name']
            track_id = row.get('track_id', '')
            
            print(f"\nProcessing {index + 1}/{len(df)}: {song_name} by {artist_name}")
            
            # Check if lyrics already exist
            safe_song_name = re.sub(r'[^\w\s-]', '', song_name).strip()
            safe_artist_name = re.sub(r'[^\w\s-]', '', artist_name).strip()
            filename = f"{safe_artist_name} - {safe_song_name}.txt"
            filepath = os.path.join(self.lyrics_folder, filename)
            
            if os.path.exists(filepath):
                print(f"Lyrics already exist for: {song_name}")
                successful_scrapes += 1  # Count existing files as successful
                continue
            
            # Scrape lyrics
            success = self.scrape_song_lyrics(song_name, artist_name, track_id)
            
            if success:
                successful_scrapes += 1
            else:
                failed_scrapes += 1
            
            # Add delay to avoid rate limiting
            if delay > 0:
                time.sleep(delay)
        
        print(f"\nScraping completed!")
        print(f"Successful: {successful_scrapes}")
        print(f"Failed: {failed_scrapes}")
        print(f"Total processed: {successful_scrapes + failed_scrapes}")

def main():
    # Your Genius API key
    api_key = "8-psuSF7iqPdO0oEiJ9QfQYOvA4EEI9IELvdKSW0nDB0Hqg-_Qotsrg6hW0qWAjF"
    
    # Create scraper instance
    scraper = FinalGeniusLyricsScraper(api_key)
    
    # Scrape the full dataset
    # You can set max_songs to a smaller number for testing
    scraper.scrape_dataset('SpotifyFeatures.csv', max_songs=None, delay=2)

if __name__ == "__main__":
    main()
