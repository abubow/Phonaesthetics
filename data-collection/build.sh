#!/bin/bash
echo "Building Go lyrics scraper..."
go mod tidy
go build -o lyrics_scraper lyrics_scraper.go
echo "Build complete! Run with: ./lyrics_scraper"
