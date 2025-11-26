package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/PuerkitoBio/goquery"
)

// Song represents a song from the CSV
type Song struct {
	Genre            string
	ArtistName       string
	TrackName        string
	TrackID          string
	Popularity       int
	Acousticness     float64
	Danceability     float64
	DurationMs       int
	Energy           float64
	Instrumentalness float64
	Key              string
	Liveness         float64
	Loudness         float64
	Mode             string
	Speechiness      float64
	Tempo            float64
	TimeSignature    string
	Valence          float64
}

// GeniusSearchResult represents the response from Genius API
type GeniusSearchResult struct {
	Response struct {
		Hits []struct {
			Result struct {
				ID            int    `json:"id"`
				Title         string `json:"title"`
				URL           string `json:"url"`
				PrimaryArtist struct {
					Name string `json:"name"`
				} `json:"primary_artist"`
			} `json:"result"`
		} `json:"hits"`
	} `json:"response"`
}

// ScraperConfig holds configuration for the scraper
type ScraperConfig struct {
	APIKey     string
	MaxWorkers int
	DelayMs    int
	CSVFile    string
	OutputDir  string
	ResumeFrom int
	BatchSize  int
}

// ScraperStats holds statistics about the scraping process
type ScraperStats struct {
	TotalSongs int
	Processed  int
	Successful int
	Failed     int
	Skipped    int
	StartTime  time.Time
	mu         sync.RWMutex
}

// FailedSongsManager manages the CSV file for songs that failed for non-timeout reasons
type FailedSongsManager struct {
	filename    string
	mu          sync.RWMutex
	failedSongs map[string]bool // Track failed songs in memory for quick lookup
}

// NewFailedSongsManager creates a new failed songs manager
func NewFailedSongsManager(filename string) *FailedSongsManager {
	fsm := &FailedSongsManager{
		filename:    filename,
		failedSongs: make(map[string]bool),
	}

	// Load existing failed songs into memory
	fsm.loadExistingFailedSongs()

	return fsm
}

// loadExistingFailedSongs loads existing failed songs from CSV into memory
func (fsm *FailedSongsManager) loadExistingFailedSongs() {
	file, err := os.Open(fsm.filename)
	if err != nil {
		// File doesn't exist yet, that's okay
		return
	}
	defer file.Close()

	reader := csv.NewReader(file)
	records, err := reader.ReadAll()
	if err != nil {
		return
	}

	fsm.mu.Lock()
	defer fsm.mu.Unlock()

	for _, record := range records {
		if len(record) >= 2 {
			// Create a key from artist and song name
			key := fmt.Sprintf("%s|%s", record[0], record[1])
			fsm.failedSongs[key] = true
		}
	}
}

// IsFailed checks if a song was previously marked as failed
func (fsm *FailedSongsManager) IsFailed(artistName, songName string) bool {
	key := fmt.Sprintf("%s|%s", artistName, songName)

	fsm.mu.RLock()
	defer fsm.mu.RUnlock()

	return fsm.failedSongs[key]
}

// AddFailed adds a song to the failed songs CSV (thread-safe)
func (fsm *FailedSongsManager) AddFailed(artistName, songName, reason string) error {
	key := fmt.Sprintf("%s|%s", artistName, songName)

	fsm.mu.Lock()
	defer fsm.mu.Unlock()

	// Check if already in memory (avoid duplicates)
	if fsm.failedSongs[key] {
		return nil
	}

	// Add to memory
	fsm.failedSongs[key] = true

	// Append to CSV file
	file, err := os.OpenFile(fsm.filename, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	record := []string{artistName, songName, reason, time.Now().Format("2006-01-02 15:04:05")}
	return writer.Write(record)
}

// LyricsScraper handles the scraping process
type LyricsScraper struct {
	config         ScraperConfig
	stats          ScraperStats
	client         *http.Client
	rateLimiter    chan struct{}
	failedSongsMgr *FailedSongsManager
}

// NewLyricsScraper creates a new lyrics scraper
func NewLyricsScraper(config ScraperConfig) *LyricsScraper {
	// Create rate limiter
	rateLimiter := make(chan struct{}, config.MaxWorkers)

	// Initialize rate limiter
	for i := 0; i < config.MaxWorkers; i++ {
		rateLimiter <- struct{}{}
	}

	// Initialize failed songs manager
	failedSongsMgr := NewFailedSongsManager("failed-songs.csv")

	return &LyricsScraper{
		config:         config,
		client:         &http.Client{Timeout: 30 * time.Second},
		rateLimiter:    rateLimiter,
		failedSongsMgr: failedSongsMgr,
	}
}

// searchSong searches for a song on Genius API
func (ls *LyricsScraper) searchSong(songName, artistName string) (*GeniusSearchResult, error) {
	// Rate limiting
	<-ls.rateLimiter
	defer func() {
		time.Sleep(time.Duration(ls.config.DelayMs) * time.Millisecond)
		ls.rateLimiter <- struct{}{}
	}()

	// Clean song and artist names but keep more characters
	cleanName := regexp.MustCompile(`[^\w\s'&-]`).ReplaceAllString(songName, "")
	cleanArtist := regexp.MustCompile(`[^\w\s'&-]`).ReplaceAllString(artistName, "")

	// Try multiple search strategies
	queries := []string{
		fmt.Sprintf("%s %s", cleanName, cleanArtist),
		fmt.Sprintf("%s %s", cleanArtist, cleanName),
		fmt.Sprintf("\"%s\" \"%s\"", cleanName, cleanArtist),
	}

	for _, query := range queries {
		// Properly encode the query
		encodedQuery := url.QueryEscape(query)
		searchURL := fmt.Sprintf("https://api.genius.com/search?q=%s", encodedQuery)

		req, err := http.NewRequest("GET", searchURL, nil)
		if err != nil {
			continue
		}

		req.Header.Set("Authorization", "Bearer "+ls.config.APIKey)
		req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")

		resp, err := ls.client.Do(req)
		if err != nil {
			// Check if it's a timeout error
			if strings.Contains(err.Error(), "timeout") || strings.Contains(err.Error(), "context deadline exceeded") {
				// Return timeout error without adding to failed CSV
				return nil, fmt.Errorf("timeout error: %v", err)
			}
			continue
		}
		defer resp.Body.Close()

		if resp.StatusCode != 200 {
			continue
		}

		var result GeniusSearchResult
		if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
			continue
		}

		if len(result.Response.Hits) > 0 {
			// Look for a good match first
			for _, hit := range result.Response.Hits {
				title := strings.ToLower(hit.Result.Title)
				artist := strings.ToLower(hit.Result.PrimaryArtist.Name)
				cleanNameLower := strings.ToLower(cleanName)
				cleanArtistLower := strings.ToLower(cleanArtist)

				if strings.Contains(title, cleanNameLower) && strings.Contains(artist, cleanArtistLower) {
					return &result, nil
				}
			}

			return &result, nil
		}
	}

	// Delay 4x the delay between failed searches
	time.Sleep(time.Duration(ls.config.DelayMs) * time.Millisecond * 3)

	// Add to failed songs CSV (this is a "not found" error, not a timeout)
	ls.failedSongsMgr.AddFailed(artistName, songName, "no results found")

	return nil, fmt.Errorf("no results found")
}

// extractLyrics extracts lyrics from a Genius page
func (ls *LyricsScraper) extractLyrics(url string) (string, error) {
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return "", err
	}

	req.Header.Set("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
	req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8")
	req.Header.Set("Accept-Language", "en-US,en;q=0.5")

	resp, err := ls.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		return "", fmt.Errorf("HTTP %d", resp.StatusCode)
	}

	doc, err := goquery.NewDocumentFromReader(resp.Body)
	if err != nil {
		return "", err
	}

	var allLyrics []string

	// Find all lyrics containers
	doc.Find("div[data-lyrics-container]").Each(func(i int, s *goquery.Selection) {
		// Remove unwanted elements
		s.Find("[class*='LyricsHeader'], [data-exclude-from-selection='true'], [class*='RightSidebar']").Remove()

		// Extract text with proper line breaks by processing HTML structure
		text := ls.extractTextWithLineBreaks(s)
		text = strings.TrimSpace(text)

		// Filter out unwanted content
		if len(text) > 10 && !ls.isUnwantedContent(text) {
			cleaned := ls.cleanLyricsText(text)
			if cleaned != "" {
				allLyrics = append(allLyrics, cleaned)
			}
		}
	})

	if len(allLyrics) == 0 {
		return "", fmt.Errorf("no lyrics found")
	}

	return strings.Join(allLyrics, "\n\n"), nil
}

// extractTextWithLineBreaks extracts text from HTML while preserving line breaks
func (ls *LyricsScraper) extractTextWithLineBreaks(s *goquery.Selection) string {
	var result strings.Builder

	// Process each node recursively
	s.Contents().Each(func(i int, content *goquery.Selection) {
		if goquery.NodeName(content) == "#text" {
			// Text node - add the text
			text := content.Text()
			result.WriteString(text)
		} else {
			// Element node
			nodeName := goquery.NodeName(content)

			// Add line break before block elements
			if nodeName == "br" {
				result.WriteString("\n")
			} else if nodeName == "div" || nodeName == "p" {
				// Recursively process the content
				innerText := ls.extractTextWithLineBreaks(content)
				if innerText != "" {
					result.WriteString(innerText)
					result.WriteString("\n")
				}
			} else {
				// For inline elements, just process the content
				innerText := ls.extractTextWithLineBreaks(content)
				result.WriteString(innerText)
			}
		}
	})

	return result.String()
}

// isUnwantedContent checks if text contains unwanted content
func (ls *LyricsScraper) isUnwantedContent(text string) bool {
	textLower := strings.ToLower(text)

	// Translation language links (usually standalone)
	translationPatterns := []string{
		"deutsch", "türkçe", "español", "português", "français",
		"polski", "русский", "česky", "thai", "العربية",
		"한국어", "srpski", "ελληνικά", "italiano",
	}

	for _, pattern := range translationPatterns {
		if strings.Contains(textLower, pattern) {
			// Only filter if it's a short text that's mostly language names
			if len(strings.TrimSpace(text)) < 50 && strings.Count(textLower, " ") < 5 {
				return true
			}
		}
	}

	// Very specific non-lyrics indicators
	specificUnwanted := []string{"contributors", "advertisement", "subscribe"}

	for _, indicator := range specificUnwanted {
		if strings.Contains(textLower, indicator) {
			// Only filter if it's a short text that's mostly this indicator
			if len(strings.TrimSpace(text)) < 100 && strings.Count(textLower, " ") < 10 {
				return true
			}
		}
	}

	return false
}

// cleanLyricsText cleans and formats lyrics text
func (ls *LyricsScraper) cleanLyricsText(text string) string {
	lines := strings.Split(text, "\n")
	var filteredLines []string

	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		// Filter out lines that are too short or look like metadata
		if len(line) > 2 &&
			!isNumeric(line) &&
			(!strings.HasPrefix(line, "[") || (strings.HasPrefix(line, "[") && strings.Contains(line, "]"))) {
			filteredLines = append(filteredLines, line)
		}
	}

	return strings.Join(filteredLines, "\n")
}

// isNumeric checks if a string is numeric
func isNumeric(s string) bool {
	_, err := strconv.Atoi(s)
	return err == nil
}

// saveLyrics saves lyrics to a file
func (ls *LyricsScraper) saveLyrics(song Song, lyrics, url, foundTitle, foundArtist string) error {
	safeSongName := regexp.MustCompile(`[^\w\s-]`).ReplaceAllString(song.TrackName, "")
	safeArtistName := regexp.MustCompile(`[^\w\s-]`).ReplaceAllString(song.ArtistName, "")

	filename := fmt.Sprintf("%s - %s.txt", safeArtistName, safeSongName)
	filepath := filepath.Join(ls.config.OutputDir, filename)

	content := fmt.Sprintf("Artist: %s\nSong: %s\nSong ID: %s\nURL: %s\nFound As: %s by %s\n%s\n\n%s",
		song.ArtistName, song.TrackName, song.TrackID, url, foundTitle, foundArtist,
		strings.Repeat("=", 50), lyrics)

	return os.WriteFile(filepath, []byte(content), 0644)
}

// processSong processes a single song
func (ls *LyricsScraper) processSong(song Song) error {
	// Check if this song was previously marked as failed (not found)
	if ls.failedSongsMgr.IsFailed(song.ArtistName, song.TrackName) {
		ls.updateStats("skipped")
		return nil // Skip songs that were previously not found
	}

	// Check if lyrics already exist and are non-empty
	safeSongName := regexp.MustCompile(`[^\w\s-]`).ReplaceAllString(song.TrackName, "")
	safeArtistName := regexp.MustCompile(`[^\w\s-]`).ReplaceAllString(song.ArtistName, "")
	filename := fmt.Sprintf("%s - %s.txt", safeArtistName, safeSongName)
	filepath := filepath.Join(ls.config.OutputDir, filename)

	// Check if file exists and has content
	if fileInfo, err := os.Stat(filepath); err == nil {
		// File exists, check if it's non-empty (has more than just metadata)
		if fileInfo.Size() > 200 { // More than just the header info means we have lyrics
			ls.updateStats("skipped")
			return nil // Already exists with content
		}
		// File exists but is too small (likely empty or failed), delete it and reprocess
		os.Remove(filepath)
	}

	// Search for the song
	searchResult, err := ls.searchSong(song.TrackName, song.ArtistName)
	if err != nil {
		// Check if it's a timeout error
		if strings.Contains(err.Error(), "timeout") {
			ls.updateStats("failed")
			return err // Don't add to failed CSV for timeout errors
		}
		// For other errors (like "no results found"), the searchSong method already added to failed CSV
		ls.updateStats("failed")
		return err
	}

	if len(searchResult.Response.Hits) == 0 {
		ls.updateStats("failed")
		return fmt.Errorf("no search results")
	}

	// Get the best result (first one that matches, or first one if no matches)
	var hit struct {
		Result struct {
			ID            int    `json:"id"`
			Title         string `json:"title"`
			URL           string `json:"url"`
			PrimaryArtist struct {
				Name string `json:"name"`
			} `json:"primary_artist"`
		} `json:"result"`
	}

	// Try to find a good match first
	cleanNameLower := strings.ToLower(regexp.MustCompile(`[^\w\s'&-]`).ReplaceAllString(song.TrackName, ""))
	cleanArtistLower := strings.ToLower(regexp.MustCompile(`[^\w\s'&-]`).ReplaceAllString(song.ArtistName, ""))

	for _, candidate := range searchResult.Response.Hits {
		title := strings.ToLower(candidate.Result.Title)
		artist := strings.ToLower(candidate.Result.PrimaryArtist.Name)

		if strings.Contains(title, cleanNameLower) && strings.Contains(artist, cleanArtistLower) {
			hit = candidate
			break
		}
	}

	// If no good match found, use the first result
	if hit.Result.URL == "" {
		hit = searchResult.Response.Hits[0]
	}

	songURL := hit.Result.URL
	title := hit.Result.Title
	artist := hit.Result.PrimaryArtist.Name

	// Extract lyrics
	lyrics, err := ls.extractLyrics(songURL)
	if err != nil {
		// Check if it's a timeout error or other error
		if strings.Contains(err.Error(), "timeout") || strings.Contains(err.Error(), "context deadline exceeded") {
			ls.updateStats("failed")
			return err // Don't add to failed CSV for timeout errors
		}
		// For other errors (like "no lyrics found"), add to failed CSV
		ls.failedSongsMgr.AddFailed(song.ArtistName, song.TrackName, fmt.Sprintf("lyrics extraction failed: %v", err))
		ls.updateStats("failed")
		return err
	}

	// Save lyrics with the found title/artist info
	if err := ls.saveLyrics(song, lyrics, songURL, title, artist); err != nil {
		ls.updateStats("failed")
		return err
	}

	ls.updateStats("success")
	return nil
}

// updateStats updates the statistics
func (ls *LyricsScraper) updateStats(status string) {
	ls.stats.mu.Lock()
	defer ls.stats.mu.Unlock()

	ls.stats.Processed++

	switch status {
	case "success":
		ls.stats.Successful++
	case "failed":
		ls.stats.Failed++
	case "skipped":
		ls.stats.Skipped++
	}

	// Print progress every 100 songs
	if ls.stats.Processed%100 == 0 {
		elapsed := time.Since(ls.stats.StartTime)
		rate := float64(ls.stats.Processed) / elapsed.Seconds()
		fmt.Printf("Progress: %d/%d (%.1f%%) | Success: %d | Failed: %d | Skipped: %d | Rate: %.1f songs/sec\n",
			ls.stats.Processed, ls.stats.TotalSongs,
			float64(ls.stats.Processed)/float64(ls.stats.TotalSongs)*100,
			ls.stats.Successful, ls.stats.Failed, ls.stats.Skipped, rate)
	}
}

// loadSongs loads songs from CSV file
func (ls *LyricsScraper) loadSongs() ([]Song, error) {
	file, err := os.Open(ls.config.CSVFile)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	reader := csv.NewReader(file)
	reader.FieldsPerRecord = -1 // Allow variable number of fields

	// Skip header
	_, err = reader.Read()
	if err != nil {
		return nil, err
	}

	var songs []Song
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			continue // Skip malformed rows
		}

		if len(record) < 18 {
			continue // Skip incomplete rows
		}

		popularity, _ := strconv.Atoi(record[4])
		durationMs, _ := strconv.Atoi(record[7])

		song := Song{
			Genre:            record[0],
			ArtistName:       record[1],
			TrackName:        record[2],
			TrackID:          record[3],
			Popularity:       popularity,
			Acousticness:     parseFloat(record[5]),
			Danceability:     parseFloat(record[6]),
			DurationMs:       durationMs,
			Energy:           parseFloat(record[8]),
			Instrumentalness: parseFloat(record[9]),
			Key:              record[10],
			Liveness:         parseFloat(record[11]),
			Loudness:         parseFloat(record[12]),
			Mode:             record[13],
			Speechiness:      parseFloat(record[14]),
			Tempo:            parseFloat(record[15]),
			TimeSignature:    record[16],
			Valence:          parseFloat(record[17]),
		}

		songs = append(songs, song)
	}

	return songs, nil
}

// parseFloat safely parses a float string
func parseFloat(s string) float64 {
	f, _ := strconv.ParseFloat(s, 64)
	return f
}

// Run starts the scraping process
func (ls *LyricsScraper) Run() error {
	fmt.Println("Loading songs from CSV...")
	songs, err := ls.loadSongs()
	if err != nil {
		return err
	}

	ls.stats.TotalSongs = len(songs)
	ls.stats.StartTime = time.Now()

	fmt.Printf("Loaded %d songs. Starting scraping with %d workers...\n",
		ls.stats.TotalSongs, ls.config.MaxWorkers)

	// Create output directory
	if err := os.MkdirAll(ls.config.OutputDir, 0755); err != nil {
		return err
	}

	// Process songs in batches
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	songChan := make(chan Song, ls.config.BatchSize)
	var wg sync.WaitGroup

	// Start workers
	for i := 0; i < ls.config.MaxWorkers; i++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for {
				select {
				case song, ok := <-songChan:
					if !ok {
						return
					}
					if err := ls.processSong(song); err != nil {
						// Log error but continue
						fmt.Printf("Worker %d: Error processing %s by %s: %v\n",
							workerID, song.TrackName, song.ArtistName, err)
					}
				case <-ctx.Done():
					return
				}
			}
		}(i)
	}

	// Send songs to workers
	go func() {
		defer close(songChan)
		for i, song := range songs {
			if i < ls.config.ResumeFrom {
				ls.updateStats("skipped")
				continue
			}

			select {
			case songChan <- song:
			case <-ctx.Done():
				return
			}
		}
	}()

	// Wait for all workers to complete
	wg.Wait()

	// Print final statistics
	elapsed := time.Since(ls.stats.StartTime)
	fmt.Printf("\nScraping completed in %v\n", elapsed)
	fmt.Printf("Total: %d | Success: %d | Failed: %d | Skipped: %d\n",
		ls.stats.Processed, ls.stats.Successful, ls.stats.Failed, ls.stats.Skipped)
	fmt.Printf("Average rate: %.1f songs/second\n",
		float64(ls.stats.Processed)/elapsed.Seconds())

	return nil
}

func main() {

	config := ScraperConfig{
		APIKey:     "KoaxdwEaDS_HGY9NhQisiAXc2Hqves5G6_DGZEQ0prj6MbgQhP5AHF0XTUOubb4a",
		MaxWorkers: 10,
		DelayMs:    500,
		CSVFile:    "../SpotifyFeatures.csv",
		OutputDir:  "lyrics",
		ResumeFrom: 0,   // Start from beginning, failed songs will be skipped automatically
		BatchSize:  100, // Reasonable batch size
	}

	scraper := NewLyricsScraper(config)

	if err := scraper.Run(); err != nil {
		log.Fatal(err)
	}
}
