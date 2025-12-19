@echo off
echo Building Go lyrics scraper...
go mod tidy
go build -o lyrics_scraper.exe lyrics_scraper.go
echo Build complete! Run with: lyrics_scraper.exe
pause
