package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Config holds the application configuration
type Config struct {
	DatasetFile   string
	OutputDir     string
	LogFile       string
	BatchSize     int
	DelaySec      int
	MaxConcurrent int
	AudioQuality  string
	MaxRetries    int
	SkipExisting  bool
	DryRun        bool
}

// Song represents a single song entry from the CSV
type Song struct {
	TrackID     string
	LyricsFile  string
	Artist      string
	Title       string
	Status      string
	ErrorMsg    string
	Attempts    int
	DownloadURL string
	FilePath    string
}

// DownloadStats tracks overall statistics
type DownloadStats struct {
	Total      int
	Success    int
	Failed     int
	Skipped    int
	InProgress int
	mu         sync.Mutex
}

// Logger provides thread-safe logging
type Logger struct {
	file *os.File
	mu   sync.Mutex
}

func NewLogger(filename string) (*Logger, error) {
	f, err := os.OpenFile(filename, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return nil, err
	}
	return &Logger{file: f}, nil
}

func (l *Logger) Log(level, msg string) {
	l.mu.Lock()
	defer l.mu.Unlock()

	timestamp := time.Now().Format("2006-01-02 15:04:05")
	logMsg := fmt.Sprintf("[%s] [%s] %s\n", timestamp, level, msg)
	fmt.Print(logMsg)
	l.file.WriteString(logMsg)
}

func (l *Logger) Close() {
	l.file.Close()
}

// Sanitize filename for Windows/Unix compatibility
func sanitizeFilename(name string) string {
	// Remove or replace invalid characters
	invalid := []string{"/", "\\", ":", "*", "?", "\"", "<", ">", "|"}
	result := name
	for _, char := range invalid {
		result = strings.ReplaceAll(result, char, "_")
	}
	// Trim spaces and dots from ends
	result = strings.TrimSpace(result)
	result = strings.Trim(result, ".")
	// Limit length
	if len(result) > 200 {
		result = result[:200]
	}
	return result
}

// Check if yt-dlp is installed
func checkYtDlp() error {
	cmd := exec.Command("yt-dlp", "--version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("yt-dlp not found. Please install it first: https://github.com/yt-dlp/yt-dlp#installation\nError: %v", err)
	}
	fmt.Printf("yt-dlp version: %s\n", strings.TrimSpace(string(output)))
	return nil
}

// Check if FFmpeg is installed
func checkFFmpeg() error {
	cmd := exec.Command("ffmpeg", "-version")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg not found. Please install it first: https://ffmpeg.org/download.html\nError: %v", err)
	}
	lines := strings.Split(string(output), "\n")
	if len(lines) > 0 {
		fmt.Printf("FFmpeg version: %s\n", lines[0])
	}
	return nil
}

// LoadSongs reads the CSV file and returns a slice of Song structs
func LoadSongs(filename string, logger *Logger) ([]Song, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to open CSV file: %v", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)
	records, err := reader.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("failed to parse CSV: %v", err)
	}

	if len(records) < 2 {
		return nil, fmt.Errorf("CSV file is empty or has no data rows")
	}

	// Validate header
	header := records[0]
	expectedHeaders := []string{"track_id", "lyrics_file", "artist", "song"}
	for i, expected := range expectedHeaders {
		if i >= len(header) || strings.TrimSpace(header[i]) != expected {
			return nil, fmt.Errorf("invalid CSV header. Expected: %v, Got: %v", expectedHeaders, header)
		}
	}

	songs := make([]Song, 0, len(records)-1)
	for i, record := range records[1:] {
		if len(record) < 4 {
			logger.Log("WARN", fmt.Sprintf("Skipping row %d: insufficient columns", i+2))
			continue
		}

		song := Song{
			TrackID:    strings.TrimSpace(record[0]),
			LyricsFile: strings.TrimSpace(record[1]),
			Artist:     strings.TrimSpace(record[2]),
			Title:      strings.TrimSpace(record[3]),
			Status:     "pending",
		}

		// Validate required fields
		if song.Artist == "" || song.Title == "" {
			logger.Log("WARN", fmt.Sprintf("Skipping row %d: missing artist or title", i+2))
			continue
		}

		songs = append(songs, song)
	}

	logger.Log("INFO", fmt.Sprintf("Loaded %d valid songs from CSV", len(songs)))
	return songs, nil
}

// SaveProgress saves the current state to a JSON file
func SaveProgress(songs []Song, filename string) error {
	data, err := json.MarshalIndent(songs, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filename, data, 0644)
}

// LoadProgress loads the previous state from a JSON file
func LoadProgress(filename string) ([]Song, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil // No previous progress
		}
		return nil, err
	}

	var songs []Song
	err = json.Unmarshal(data, &songs)
	return songs, err
}

// DownloadSong downloads a single song using yt-dlp
func DownloadSong(song *Song, config *Config, logger *Logger) error {
	// Create search query
	searchQuery := fmt.Sprintf("ytsearch1:%s %s official audio", song.Artist, song.Title)

	// Create output template
	outputTemplate := filepath.Join(config.OutputDir, sanitizeFilename(song.Artist)+" - "+sanitizeFilename(song.Title)+".%(ext)s")

	// Check if file already exists
	possibleFiles := []string{
		filepath.Join(config.OutputDir, sanitizeFilename(song.Artist)+" - "+sanitizeFilename(song.Title)+".mp3"),
		filepath.Join(config.OutputDir, sanitizeFilename(song.Artist)+" - "+sanitizeFilename(song.Title)+".m4a"),
		filepath.Join(config.OutputDir, sanitizeFilename(song.Artist)+" - "+sanitizeFilename(song.Title)+".opus"),
	}

	if config.SkipExisting {
		for _, path := range possibleFiles {
			if _, err := os.Stat(path); err == nil {
				song.Status = "skipped"
				song.FilePath = path
				logger.Log("INFO", fmt.Sprintf("Skipped (exists): %s - %s", song.Artist, song.Title))
				return nil
			}
		}
	}

	if config.DryRun {
		logger.Log("INFO", fmt.Sprintf("[DRY RUN] Would download: %s - %s", song.Artist, song.Title))
		song.Status = "dry_run"
		return nil
	}

	// Build yt-dlp command
	args := []string{
		"--extract-audio",
		"--audio-format", "mp3",
		"--audio-quality", config.AudioQuality,
		"--output", outputTemplate,
		"--no-playlist",
		"--quiet",
		"--no-warnings",
		"--progress",
		"--age-limit", "18", // Skip age-restricted videos (will be marked as restricted)
		searchQuery,
	}

	cmd := exec.Command("yt-dlp", args...)
	output, err := cmd.CombinedOutput()

	if err != nil {
		return fmt.Errorf("yt-dlp error: %v - %s", err, string(output))
	}

	// Find the downloaded file
	for _, path := range possibleFiles {
		if _, err := os.Stat(path); err == nil {
			song.FilePath = path
			break
		}
	}

	logger.Log("SUCCESS", fmt.Sprintf("Downloaded: %s - %s", song.Artist, song.Title))
	return nil
}

// Worker processes songs from the queue
func Worker(id int, songs <-chan *Song, wg *sync.WaitGroup, config *Config, logger *Logger, stats *DownloadStats, rateLimiter <-chan time.Time) {
	defer wg.Done()

	for song := range songs {
		// Wait for rate limiter
		<-rateLimiter

		stats.mu.Lock()
		stats.InProgress++
		stats.mu.Unlock()

		// Retry logic
		var lastErr error
		for attempt := 0; attempt < config.MaxRetries; attempt++ {
			song.Attempts = attempt + 1
			lastErr = DownloadSong(song, config, logger)

			if lastErr == nil {
				song.Status = "success"
				stats.mu.Lock()
				stats.Success++
				stats.InProgress--
				stats.mu.Unlock()
				break
			}

			// Check for special cases that shouldn't be retried
			errMsg := lastErr.Error()
			isAgeRestricted := strings.Contains(errMsg, "Sign in to confirm your age") ||
				strings.Contains(errMsg, "age-restricted") ||
				strings.Contains(errMsg, "confirm you") ||
				strings.Contains(errMsg, "inappropriate for some users")

			isBotCheck := strings.Contains(errMsg, "not a bot") ||
				strings.Contains(errMsg, "DPAPI") ||
				strings.Contains(errMsg, "cookie database")

			isUnavailable := strings.Contains(errMsg, "Video unavailable") ||
				strings.Contains(errMsg, "Private video") ||
				strings.Contains(errMsg, "This video is not available")

			// If it's a special case, mark it and don't retry
			if isAgeRestricted {
				song.Status = "age_restricted"
				song.ErrorMsg = "Age-restricted content (requires authentication)"
				logger.Log("INFO", fmt.Sprintf("Skipped (age-restricted): %s - %s", song.Artist, song.Title))
				stats.mu.Lock()
				stats.Skipped++
				stats.InProgress--
				stats.mu.Unlock()
				break
			} else if isBotCheck {
				song.Status = "bot_check"
				song.ErrorMsg = "Bot verification required"
				logger.Log("INFO", fmt.Sprintf("Skipped (bot check): %s - %s", song.Artist, song.Title))
				stats.mu.Lock()
				stats.Skipped++
				stats.InProgress--
				stats.mu.Unlock()
				break
			} else if isUnavailable {
				song.Status = "unavailable"
				song.ErrorMsg = "Video unavailable or private"
				logger.Log("INFO", fmt.Sprintf("Skipped (unavailable): %s - %s", song.Artist, song.Title))
				stats.mu.Lock()
				stats.Skipped++
				stats.InProgress--
				stats.mu.Unlock()
				break
			}

			// Wait before retry for other errors
			if attempt < config.MaxRetries-1 {
				logger.Log("WARN", fmt.Sprintf("Retry %d/%d for %s - %s: %v",
					attempt+1, config.MaxRetries, song.Artist, song.Title, lastErr))
				time.Sleep(time.Duration(config.DelaySec*2) * time.Second)
			}
		}

		if lastErr != nil && song.Status != "age_restricted" && song.Status != "bot_check" && song.Status != "unavailable" {
			song.Status = "failed"
			song.ErrorMsg = lastErr.Error()
			logger.Log("ERROR", fmt.Sprintf("Failed after %d attempts: %s - %s - %v",
				config.MaxRetries, song.Artist, song.Title, lastErr))
			stats.mu.Lock()
			stats.Failed++
			stats.InProgress--
			stats.mu.Unlock()
		}

		if song.Status == "skipped" {
			stats.mu.Lock()
			stats.Skipped++
			stats.InProgress--
			stats.mu.Unlock()
		}
	}
}

func main() {
	// Parse command-line flags
	config := &Config{}
	flag.StringVar(&config.DatasetFile, "input", "songs_to_download.csv", "Input CSV file")
	flag.StringVar(&config.OutputDir, "output", "downloads", "Output directory for downloaded songs")
	flag.StringVar(&config.LogFile, "log", "download.log", "Log file path")
	flag.IntVar(&config.BatchSize, "batch", 100, "Batch size for progress saving")
	flag.IntVar(&config.DelaySec, "delay", 5, "Delay in seconds between downloads")
	flag.IntVar(&config.MaxConcurrent, "concurrent", 3, "Maximum concurrent downloads")
	flag.StringVar(&config.AudioQuality, "quality", "192", "Audio quality (bitrate)")
	flag.IntVar(&config.MaxRetries, "retries", 3, "Maximum retry attempts per song")
	flag.BoolVar(&config.SkipExisting, "skip-existing", true, "Skip files that already exist")
	flag.BoolVar(&config.DryRun, "dry-run", false, "Dry run mode (no actual downloads)")
	flag.Parse()

	fmt.Println("=== YouTube Audio Downloader ===")
	fmt.Printf("Configuration:\n")
	fmt.Printf("  Input: %s\n", config.DatasetFile)
	fmt.Printf("  Output: %s\n", config.OutputDir)
	fmt.Printf("  Max Concurrent: %d\n", config.MaxConcurrent)
	fmt.Printf("  Delay: %ds\n", config.DelaySec)
	fmt.Printf("  Quality: %s kbps\n", config.AudioQuality)
	fmt.Printf("  Dry Run: %v\n", config.DryRun)
	fmt.Println()

	// Check dependencies
	fmt.Println("Checking dependencies...")
	if err := checkYtDlp(); err != nil {
		log.Fatal(err)
	}
	if err := checkFFmpeg(); err != nil {
		log.Fatal(err)
	}
	fmt.Println()

	// Create logger
	logger, err := NewLogger(config.LogFile)
	if err != nil {
		log.Fatalf("Failed to create logger: %v", err)
	}
	defer logger.Close()

	logger.Log("INFO", "=== Starting YouTube Audio Downloader ===")

	// Create output directory
	if err := os.MkdirAll(config.OutputDir, 0755); err != nil {
		log.Fatalf("Failed to create output directory: %v", err)
	}

	// Load or resume songs
	progressFile := "download_progress.json"
	songs, err := LoadProgress(progressFile)

	if songs == nil {
		// No previous progress, load from CSV
		logger.Log("INFO", "Loading songs from CSV...")
		songs, err = LoadSongs(config.DatasetFile, logger)
		if err != nil {
			log.Fatalf("Failed to load songs: %v", err)
		}
	} else {
		logger.Log("INFO", fmt.Sprintf("Resuming from previous progress (%d songs)", len(songs)))
	}

	// Filter songs that need processing
	pendingSongs := make([]*Song, 0)
	stats := &DownloadStats{Total: len(songs)}

	for i := range songs {
		switch songs[i].Status {
		case "pending", "failed":
			pendingSongs = append(pendingSongs, &songs[i])
		case "success":
			stats.Success++
		case "skipped":
			stats.Skipped++
		}
	}

	logger.Log("INFO", fmt.Sprintf("Total: %d, Pending: %d, Already completed: %d",
		len(songs), len(pendingSongs), stats.Success+stats.Skipped))

	if len(pendingSongs) == 0 {
		logger.Log("INFO", "No songs to process. All done!")
		return
	}

	// Create rate limiter (controls delay between downloads)
	rateLimiter := time.Tick(time.Duration(config.DelaySec) * time.Second)

	// Create worker pool
	songQueue := make(chan *Song, config.MaxConcurrent)
	var wg sync.WaitGroup

	logger.Log("INFO", fmt.Sprintf("Starting %d workers...", config.MaxConcurrent))
	for i := 0; i < config.MaxConcurrent; i++ {
		wg.Add(1)
		go Worker(i, songQueue, &wg, config, logger, stats, rateLimiter)
	}

	// Progress ticker
	progressTicker := time.NewTicker(30 * time.Second)
	go func() {
		for range progressTicker.C {
			stats.mu.Lock()
			progress := float64(stats.Success+stats.Failed+stats.Skipped) / float64(stats.Total) * 100
			logger.Log("PROGRESS", fmt.Sprintf("%.1f%% - Success: %d, Failed: %d, Skipped: %d, In Progress: %d",
				progress, stats.Success, stats.Failed, stats.Skipped, stats.InProgress))
			stats.mu.Unlock()
		}
	}()

	// Feed songs to workers in batches
	for i, song := range pendingSongs {
		songQueue <- song

		// Save progress periodically
		if (i+1)%config.BatchSize == 0 {
			if err := SaveProgress(songs, progressFile); err != nil {
				logger.Log("WARN", fmt.Sprintf("Failed to save progress: %v", err))
			} else {
				logger.Log("INFO", fmt.Sprintf("Progress saved (batch %d/%d)", (i+1)/config.BatchSize, len(pendingSongs)/config.BatchSize+1))
			}
		}
	}

	close(songQueue)
	wg.Wait()
	progressTicker.Stop()

	// Final save
	if err := SaveProgress(songs, progressFile); err != nil {
		logger.Log("ERROR", fmt.Sprintf("Failed to save final progress: %v", err))
	}

	// Count skip reasons
	ageRestricted := 0
	botCheck := 0
	unavailable := 0
	otherSkipped := 0
	for _, song := range songs {
		if song.Status == "age_restricted" {
			ageRestricted++
		} else if song.Status == "bot_check" {
			botCheck++
		} else if song.Status == "unavailable" {
			unavailable++
		} else if song.Status == "skipped" {
			otherSkipped++
		}
	}

	// Generate summary report
	logger.Log("INFO", "=== Download Complete ===")
	logger.Log("INFO", fmt.Sprintf("Total: %d", stats.Total))
	logger.Log("INFO", fmt.Sprintf("Success: %d (%.1f%%)", stats.Success, float64(stats.Success)/float64(stats.Total)*100))
	logger.Log("INFO", fmt.Sprintf("Failed: %d (%.1f%%)", stats.Failed, float64(stats.Failed)/float64(stats.Total)*100))
	logger.Log("INFO", fmt.Sprintf("Skipped: %d (%.1f%%)", stats.Skipped, float64(stats.Skipped)/float64(stats.Total)*100))
	if ageRestricted > 0 {
		logger.Log("INFO", fmt.Sprintf("  - Age-restricted: %d", ageRestricted))
	}
	if botCheck > 0 {
		logger.Log("INFO", fmt.Sprintf("  - Bot verification: %d", botCheck))
	}
	if unavailable > 0 {
		logger.Log("INFO", fmt.Sprintf("  - Unavailable/Private: %d", unavailable))
	}
	if otherSkipped > 0 {
		logger.Log("INFO", fmt.Sprintf("  - Already exists: %d", otherSkipped))
	}

	// Save final report
	reportFile := filepath.Join(config.OutputDir, "download_report.csv")
	SaveReport(songs, reportFile, logger)

	fmt.Printf("\n=== Complete! ===\n")
	fmt.Printf("Check %s for detailed logs\n", config.LogFile)
	fmt.Printf("Check %s for download report\n", reportFile)
}

// SaveReport generates a CSV report of all downloads
func SaveReport(songs []Song, filename string, logger *Logger) {
	file, err := os.Create(filename)
	if err != nil {
		logger.Log("ERROR", fmt.Sprintf("Failed to create report: %v", err))
		return
	}
	defer file.Close()

	writer := csv.NewWriter(file)
	defer writer.Flush()

	// Write header
	writer.Write([]string{"track_id", "artist", "song", "status", "attempts", "error", "file_path"})

	// Write data
	for _, song := range songs {
		writer.Write([]string{
			song.TrackID,
			song.Artist,
			song.Title,
			song.Status,
			fmt.Sprintf("%d", song.Attempts),
			song.ErrorMsg,
			song.FilePath,
		})
	}

	logger.Log("INFO", fmt.Sprintf("Report saved to %s", filename))
}
