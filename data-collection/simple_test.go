package main

import (
	"fmt"
)

func simpleTest() {
	config := ScraperConfig{
		APIKey:     "8-psuSF7iqPdO0oEiJ9QfQYOvA4EEI9IELvdKSW0nDB0Hqg-_Qotsrg6hW0qWAjF",
		MaxWorkers: 1,
		DelayMs:    1000,
		CSVFile:    "../SpotifyFeatures.csv",
		OutputDir:  "lyrics",
		ResumeFrom: 0,
		BatchSize:  1,
	}

	scraper := NewLyricsScraper(config)

	// Test with a well-known song
	song := Song{
		TrackName:  "Shape of You",
		ArtistName: "Ed Sheeran",
		TrackID:    "test",
	}

	fmt.Printf("Testing: %s by %s\n", song.TrackName, song.ArtistName)

	if err := scraper.processSong(song); err != nil {
		fmt.Printf("Error: %v\n", err)
	} else {
		fmt.Println("Success!")
	}
}
