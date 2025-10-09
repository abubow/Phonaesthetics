"""
Test the final lyrics scraper with a few popular songs.
"""

from lyrics_scraper import FinalGeniusLyricsScraper

def test_scraper():
    """Test the scraper with a few well-known songs"""
    api_key = "8-psuSF7iqPdO0oEiJ9QfQYOvA4EEI9IELvdKSW0nDB0Hqg-_Qotsrg6hW0qWAjF"
    scraper = FinalGeniusLyricsScraper(api_key)
    
    # Test songs that should be found on Genius
    test_songs = [
        ("Shape of You", "Ed Sheeran"),
        ("Blinding Lights", "The Weeknd"),
        ("Someone Like You", "Adele"),
        ("Bohemian Rhapsody", "Queen"),
        ("Hotel California", "Eagles")
    ]
    
    successful = 0
    failed = 0
    
    for song_name, artist_name in test_songs:
        print(f"\n{'='*60}")
        print(f"Testing: {song_name} by {artist_name}")
        print(f"{'='*60}")
        
        success = scraper.scrape_song_lyrics(song_name, artist_name)
        
        if success:
            print("SUCCESS: Lyrics scraped and saved!")
            successful += 1
        else:
            print("FAILED: Could not scrape lyrics")
            failed += 1
        
        # Add delay between requests
        import time
        time.sleep(3)
    
    print(f"\n{'='*60}")
    print(f"FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful/(successful+failed)*100:.1f}%")

if __name__ == "__main__":
    test_scraper()
