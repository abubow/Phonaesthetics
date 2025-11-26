package main

import (
	"fmt"
	"log"
	"time"
)

func quickTest() {
	config := ScraperConfig{
		APIKey:     "8-psuSF7iqPdO0oEiJ9QfQYOvA4EEI9IELvdKSW0nDB0Hqg-_Qotsrg6hW0qWAjF",
		MaxWorkers: 2,    // Very low for testing
		DelayMs:    1000, // Slower for testing
		CSVFile:    "../SpotifyFeatures.csv",
		OutputDir:  "lyrics",
		ResumeFrom: 0,
		BatchSize:  5,
	}

	scraper := NewLyricsScraper(config)

	// Test with just 3 songs
	fmt.Println("Testing Go lyrics scraper with first 3 songs...")

	// Load songs and limit to first 3 for testing
	songs, err := scraper.loadSongs()
	if err != nil {
		log.Fatal(err)
	}

	// Process only first 3 songs
	for i := 0; i < 3 && i < len(songs); i++ {
		song := songs[i]
		fmt.Printf("Testing: %s by %s\n", song.TrackName, song.ArtistName)

		if err := scraper.processSong(song); err != nil {
			fmt.Printf("Error: %v\n", err)
		} else {
			fmt.Println("Success!")
		}

		// Add delay between tests
		time.Sleep(3 * time.Second)
	}

	fmt.Println("Test completed!")
}
