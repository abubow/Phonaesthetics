use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command as ProcessCommand,
    sync::atomic::{AtomicUsize, Ordering as AtomicOrdering},
};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::Axis;
use once_cell::sync::Lazy;
use polars::prelude::*;
use rayon::prelude::*;
use regex::Regex;
use serde::Serialize;
use walkdir::WalkDir;

// ============================================================================
// CONSTANTS & CONFIGURATION
// ============================================================================

const METADATA_COLUMNS: [&str; 4] = ["track_id", "artist_name", "track_name", "genre"];
const NUMERIC_COLUMNS: [&str; 11] = [
    "popularity", "acousticness", "danceability", "duration_ms", "energy",
    "instrumentalness", "liveness", "loudness", "speechiness", "tempo", "valence",
];

static MULTISPACE_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[ \t]{2,}").unwrap());
static SECTION_TOKEN_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[^a-z0-9]+").unwrap());
static NO_LYRICS_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\[No Lyrics\]").unwrap());

// Default paths
const DEFAULT_RAW_DIR: &str = "C:/Users/sabuz/OneDrive/Documents/uni/Projects/Dalas/0.dataset/raw";
const DEFAULT_PROCESSED_DIR: &str = "C:/Users/sabuz/OneDrive/Documents/uni/Projects/Dalas/0.dataset/processed";

// ============================================================================
// CLI DEFINITION
// ============================================================================

#[derive(Parser)]
#[command(author, version, about = "Multi-modal music dataset preprocessing pipeline")]
struct Cli {
    #[command(subcommand)]
    command: CliCommand,
}

#[derive(Subcommand)]
enum CliCommand {
    /// Complete preprocessing pipeline (recommended)
    All(AllArgs),
    /// Reduce CSV dimensions with PCA
    Reduce(ReduceArgs),
    /// Clean lyrics files
    Clean(CleanArgs),
}

#[derive(Args)]
struct AllArgs {
    /// Input directory containing raw/csv, raw/audio, raw/lyrics
    #[arg(long, default_value = DEFAULT_RAW_DIR)]
    input_dir: PathBuf,
    
    /// Output directory for processed data
    #[arg(long, default_value = DEFAULT_PROCESSED_DIR)]
    output_dir: PathBuf,
    
    /// CSV filename (relative to input_dir)
    #[arg(long, default_value = "csv/SpotifyFeatures.csv")]
    csv_file: String,
    
    /// Max PCA components
    #[arg(long, default_value_t = 8)]
    max_components: usize,
    
    /// Min variance to preserve
    #[arg(long, default_value_t = 0.9)]
    min_variance: f64,
    
    /// Max song duration in milliseconds (outlier threshold)
    #[arg(long, default_value_t = 600000)] // 10 minutes
    max_duration_ms: u64,
}

#[derive(Args)]
struct ReduceArgs {
    #[arg(long)]
    csv_path: PathBuf,
    #[arg(long, default_value = "output/csv")]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 8)]
    max_components: usize,
    #[arg(long, default_value_t = 0.9)]
    min_variance: f64,
}

#[derive(Args)]
struct CleanArgs {
    #[arg(long)]
    lyrics_dir: PathBuf,
    #[arg(long, default_value = "output/lyrics")]
    output_dir: PathBuf,
}

// ============================================================================
// REPORT STRUCTURES
// ============================================================================

#[derive(Serialize)]
struct ProcessingReport {
    stage_1_filtering: FilteringStats,
    stage_2_conversion: ConversionStats,
    final_statistics: FinalStats,
}

#[derive(Serialize)]
struct FilteringStats {
    csv_rows_original: usize,
    csv_rows_after_filter: usize,
    audio_files_found: usize,
    lyrics_files_found: usize,
    matched_entries: usize,
}

#[derive(Serialize)]
struct ConversionStats {
    audio_converted: usize,
    audio_failed: usize,
    lyrics_removed_no_content: usize,
    csv_rows_removed_outliers: usize,
    csv_rows_removed_missing_data: usize,
}

#[derive(Serialize)]
struct FinalStats {
    total_complete_entries: usize,
    pca_components: usize,
    variance_preserved: f64,
    output_directory: PathBuf,
}

// ============================================================================
// MAIN
// ============================================================================

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        CliCommand::All(args) => run_complete_pipeline(args),
        CliCommand::Reduce(args) => run_reduce_only(args),
        CliCommand::Clean(args) => run_clean_only(args),
    }
}

// ============================================================================
// COMPLETE PIPELINE
// ============================================================================

fn run_complete_pipeline(args: AllArgs) -> Result<()> {
    println!("\n{}", "=".repeat(70));
    println!("MULTI-MODAL PREPROCESSING PIPELINE");
    println!("{}", "=".repeat(70));
    
    ensure_dir(&args.output_dir)?;
    
    // Define paths
    let csv_path = args.input_dir.join(&args.csv_file);
    let audio_dir = args.input_dir.join("audio");
    let lyrics_dir = args.input_dir.join("lyrics");
    
    let csv_out_dir = args.output_dir.join("csv");
    let audio_out_dir = args.output_dir.join("audio");
    let lyrics_out_dir = args.output_dir.join("lyrics");
    
    ensure_dir(&csv_out_dir)?;
    ensure_dir(&audio_out_dir)?;
    ensure_dir(&lyrics_out_dir)?;
    
    // Stage 1: Filter and match multi-modal data
    println!("\n{}", "-".repeat(70));
    println!("STAGE 1: Multi-Modal Filtering");
    println!("{}", "-".repeat(70));
    
    let stage1 = stage1_filter_multimodal(
        &csv_path,
        &audio_dir,
        &lyrics_dir,
        &csv_out_dir,
        &audio_out_dir,
        &lyrics_out_dir,
        args.max_duration_ms,
    )?;
    
    // Stage 2: Convert audio and clean data
    println!("\n{}", "-".repeat(70));
    println!("STAGE 2: Audio Conversion & Data Cleaning");
    println!("{}", "-".repeat(70));
    
    let stage2 = stage2_convert_and_clean(
        &csv_out_dir.join("filtered.csv"),
        &audio_out_dir,
        &lyrics_out_dir,
    )?;
    
    // Stage 3: Apply PCA reduction
    println!("\n{}", "-".repeat(70));
    println!("STAGE 3: PCA Dimensionality Reduction");
    println!("{}", "-".repeat(70));
    
    let final_stats = stage3_reduce_dimensions(
        &csv_out_dir.join("final.csv"),
        &csv_out_dir,
        args.max_components,
        args.min_variance,
    )?;
    
    // Generate final report
    let report = ProcessingReport {
        stage_1_filtering: stage1,
        stage_2_conversion: stage2,
        final_statistics: final_stats,
    };
    
    let report_path = args.output_dir.join("processing_report.json");
    fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    
    // Print summary
    print_final_summary(&report);
    
    Ok(())
}

// ============================================================================
// STAGE 1: MULTI-MODAL FILTERING
// ============================================================================

fn stage1_filter_multimodal(
    csv_path: &Path,
    audio_dir: &Path,
    lyrics_dir: &Path,
    csv_out_dir: &Path,
    audio_out_dir: &Path,
    lyrics_out_dir: &Path,
    max_duration_ms: u64,
) -> Result<FilteringStats> {
    
    println!("Loading CSV: {}", csv_path.display());
    let df = LazyCsvReader::new(csv_path)
        .with_has_header(true)
        .finish()?
        .collect()?;
    
    let original_rows = df.height();
    println!("  Original rows: {}", original_rows);
    
    // Collect audio files (skip .part files)
    println!("\nScanning audio directory...");
    let audio_files: HashMap<String, PathBuf> = WalkDir::new(audio_dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            if let Some(ext) = e.path().extension() {
                let ext_str = ext.to_string_lossy().to_lowercase();
                // Accept audio formats, reject .part files
                (ext_str == "mp3" || ext_str == "m4a" || ext_str == "opus" || ext_str == "webm")
                    && !e.path().to_string_lossy().ends_with(".part")
            } else {
                false
            }
        })
        .filter_map(|e| {
            e.path().file_stem()
                .and_then(|s| s.to_str())
                .map(|s| (normalize_key(s), e.path().to_path_buf()))
        })
        .collect();
    
    println!("  Found {} valid audio files", audio_files.len());
    
    // Collect lyrics files
    println!("\nScanning lyrics directory...");
    let lyrics_files: HashMap<String, PathBuf> = WalkDir::new(lyrics_dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path().extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("txt"))
                .unwrap_or(false)
        })
        .filter_map(|e| {
            e.path().file_stem()
                .and_then(|s| s.to_str())
                .map(|s| (normalize_key(s), e.path().to_path_buf()))
        })
        .collect();
    
    println!("  Found {} lyrics files", lyrics_files.len());
    
    // Filter CSV based on available audio, lyrics, and duration
    println!("\nMatching entries...");
    let artist_col = df.column("artist_name")?;
    let track_col = df.column("track_name")?;
    let duration_col = df.column("duration_ms")?;
    
    let mut mask = Vec::with_capacity(original_rows);
    let mut matched = 0;
    let mut audio_to_copy = HashMap::new();
    let mut lyrics_to_copy = HashMap::new();
    
    // Debug: Show sample audio and lyrics keys
    println!("  Sample audio keys:");
    for (key, _) in audio_files.iter().take(5) {
        println!("    Audio: {}", key);
    }
    println!("  Sample lyrics keys:");
    for (key, _) in lyrics_files.iter().take(5) {
        println!("    Lyrics: {}", key);
    }
    
    // Debug: Show first few CSV keys
    println!("  Sample CSV keys:");
    for i in 0..5.min(original_rows) {
        let artist = extract_string_value(artist_col.get(i)?);
        let track = extract_string_value(track_col.get(i)?);
        let key = format!("{} - {}", artist.trim(), track.trim());
        let normalized_key = normalize_key(&key);
        println!("    CSV: {} -> {}", key, normalized_key);
    }
    
    for i in 0..original_rows {
        let artist = extract_string_value(artist_col.get(i)?);
        let track = extract_string_value(track_col.get(i)?);
        let duration: i64 = match duration_col.get(i)? {
            AnyValue::Int64(d) => d,
            AnyValue::Float64(d) => d as i64,
            _ => 0,
        };
        
        let key = format!("{} - {}", artist.trim(), track.trim());
        let normalized_key = normalize_key(&key);
        
        // Check if we have audio, lyrics, and duration is acceptable
        let has_audio = audio_files.contains_key(&normalized_key);
        let has_lyrics = lyrics_files.contains_key(&normalized_key);
        let duration_ok = duration > 0 && duration <= max_duration_ms as i64;
        
        if has_audio && has_lyrics && duration_ok {
            mask.push(true);
            matched += 1;
            if let Some(audio_path) = audio_files.get(&normalized_key) {
                audio_to_copy.insert(normalized_key.clone(), audio_path.clone());
            }
            if let Some(lyrics_path) = lyrics_files.get(&normalized_key) {
                lyrics_to_copy.insert(normalized_key, lyrics_path.clone());
            }
        } else {
            mask.push(false);
        }
    }
    
    println!("  Matched {} complete entries", matched);
    
    if matched == 0 {
        bail!("No entries matched all criteria (audio + lyrics + valid duration)");
    }
    
    // Filter dataframe
    let mask_chunked = BooleanChunked::from_slice("mask".into(), &mask);
    let filtered_df = df.filter(&mask_chunked)?;
    
    // Save filtered CSV
    let filtered_csv = csv_out_dir.join("filtered.csv");
    let mut writer = File::create(&filtered_csv)?;
    CsvWriter::new(&mut writer).finish(&mut filtered_df.clone())?;
    println!("\n✓ Saved filtered CSV: {} ({} rows)", filtered_csv.display(), matched);
    
    // Copy audio files
    println!("\nCopying audio files...");
    let pb = create_progress_bar(audio_to_copy.len(), "audio files");
    for (_, src_path) in audio_to_copy.iter() {
        if let Some(filename) = src_path.file_name() {
            let dest_path = audio_out_dir.join(filename);
            fs::copy(src_path, dest_path)?;
        }
        pb.inc(1);
    }
    pb.finish_with_message("audio files copied");
    
    // Copy lyrics files
    println!("\nCopying lyrics files...");
    let pb = create_progress_bar(lyrics_to_copy.len(), "lyrics files");
    for (_, src_path) in lyrics_to_copy.iter() {
        if let Some(filename) = src_path.file_name() {
            let dest_path = lyrics_out_dir.join(filename);
            fs::copy(src_path, dest_path)?;
        }
        pb.inc(1);
    }
    pb.finish_with_message("lyrics files copied");
    
    Ok(FilteringStats {
        csv_rows_original: original_rows,
        csv_rows_after_filter: matched,
        audio_files_found: audio_files.len(),
        lyrics_files_found: lyrics_files.len(),
        matched_entries: matched,
    })
}

// ============================================================================
// STAGE 2: CONVERT AUDIO & CLEAN DATA
// ============================================================================

fn stage2_convert_and_clean(
    csv_path: &Path,
    audio_dir: &Path,
    lyrics_dir: &Path,
) -> Result<ConversionStats> {
    
    // Load CSV
    let df = LazyCsvReader::new(csv_path)
        .with_has_header(true)
        .finish()?
        .collect()?;
    
    let artist_col = df.column("artist_name")?;
    let track_col = df.column("track_name")?;
    
    let mut audio_converted = 0;
    let mut audio_failed = 0;
    let mut lyrics_removed = 0;
    let mut entries_to_keep = HashSet::new();
    
    println!("\nConverting audio files to WAV...");
    let pb = create_progress_bar(df.height(), "audio conversions");
    
    for i in 0..df.height() {
        let artist = extract_string_value(artist_col.get(i)?);
        let track = extract_string_value(track_col.get(i)?);
        let key = format!("{} - {}", artist.trim(), track.trim());
        let normalized_key = normalize_key(&key);
        
        // Find audio file
        let audio_path = find_file_by_stem(audio_dir, &normalized_key)?;
        let lyrics_path = lyrics_dir.join(format!("{}.txt", normalized_key));
        
        // Check if lyrics have content
        if lyrics_path.exists() {
            let lyrics_content = fs::read_to_string(&lyrics_path)?;
            if NO_LYRICS_RE.is_match(&lyrics_content) || lyrics_content.trim().is_empty() {
                lyrics_removed += 1;
                pb.inc(1);
                continue; // Skip this entry
            }
        } else {
            pb.inc(1);
            continue; // No lyrics file
        }
        
        // Convert audio to WAV
        if let Some(audio_file) = audio_path {
            let wav_path = audio_dir.join(format!("{}.wav", normalized_key));
            
            if convert_to_wav(&audio_file, &wav_path).is_ok() {
                // Remove original file
                let _ = fs::remove_file(&audio_file);
                audio_converted += 1;
                entries_to_keep.insert(normalized_key);
            } else {
                audio_failed += 1;
            }
        }
        
        pb.inc(1);
    }
    pb.finish_with_message("audio conversion complete");
    
    // Filter CSV to only include successfully converted entries
    println!("\nFiltering CSV to final entries...");
    let mut final_mask = Vec::with_capacity(df.height());
    let mut kept_rows = 0;
    
    for i in 0..df.height() {
        let artist = extract_string_value(artist_col.get(i)?);
        let track = extract_string_value(track_col.get(i)?);
        let key = format!("{} - {}", artist.trim(), track.trim());
        let normalized_key = normalize_key(&key);
        
        if entries_to_keep.contains(&normalized_key) {
            final_mask.push(true);
            kept_rows += 1;
        } else {
            final_mask.push(false);
        }
    }
    
    let mask_chunked = BooleanChunked::from_slice("mask".into(), &final_mask);
    let mut final_df = df.filter(&mask_chunked)?;
    
    // Add file paths to CSV
    final_df = add_file_paths(final_df, audio_dir, lyrics_dir)?;
    
    let final_csv = csv_path.parent().unwrap().join("final.csv");
    let mut writer = File::create(&final_csv)?;
    CsvWriter::new(&mut writer).finish(&mut final_df)?;
    
    println!("✓ Final dataset: {} entries", kept_rows);
    
    Ok(ConversionStats {
        audio_converted,
        audio_failed,
        lyrics_removed_no_content: lyrics_removed,
        csv_rows_removed_outliers: 0,
        csv_rows_removed_missing_data: df.height() - kept_rows,
    })
}

// ============================================================================
// STAGE 3: PCA REDUCTION
// ============================================================================

fn stage3_reduce_dimensions(
    csv_path: &Path,
    output_dir: &Path,
    max_components: usize,
    min_variance: f64,
) -> Result<FinalStats> {
    
    let df = LazyCsvReader::new(csv_path)
        .with_has_header(true)
        .finish()?
        .collect()?;
    
    println!("Applying PCA reduction...");
    
    let metadata_df = df.select(METADATA_COLUMNS)?;
    let numeric_df = build_numeric_frame(&df)?;
    
    let (standardized, _) = to_standardized_matrix(&numeric_df)?;
    let pca = perform_pca(&standardized, max_components, min_variance)?;
    
    let mut final_columns = metadata_df.get_columns().iter().cloned().collect::<Vec<_>>();
    
    // Add file path columns
    if let Ok(audio_col) = df.column("audio_path") {
        final_columns.push(audio_col.clone());
    }
    if let Ok(lyrics_col) = df.column("lyrics_path") {
        final_columns.push(lyrics_col.clone());
    }
    
    final_columns.extend(pca.component_series);
    let mut reduced_df = DataFrame::new(final_columns)?;
    
    let output_csv = output_dir.join("spotify_features_reduced.csv");
    let mut writer = File::create(&output_csv)?;
    CsvWriter::new(&mut writer).finish(&mut reduced_df)?;
    
    println!("✓ PCA reduction complete: {} components ({:.2}% variance)",
             pca.kept_components, pca.cumulative_variance * 100.0);
    
    Ok(FinalStats {
        total_complete_entries: df.height(),
        pca_components: pca.kept_components,
        variance_preserved: pca.cumulative_variance,
        output_directory: output_dir.to_path_buf(),
    })
}

// ============================================================================
// STANDALONE COMMANDS
// ============================================================================

fn run_reduce_only(args: ReduceArgs) -> Result<()> {
    ensure_dir(&args.output_dir)?;
    
    let df = LazyCsvReader::new(&args.csv_path)
        .with_has_header(true)
        .finish()?
        .collect()?;
    
    let metadata_df = df.select(METADATA_COLUMNS)?;
    let numeric_df = build_numeric_frame(&df)?;
    let (standardized, _) = to_standardized_matrix(&numeric_df)?;
    let pca = perform_pca(&standardized, args.max_components, args.min_variance)?;
    
    let mut final_columns = metadata_df.get_columns().iter().cloned().collect::<Vec<_>>();
    final_columns.extend(pca.component_series);
    let mut reduced_df = DataFrame::new(final_columns)?;
    
    let output_csv = args.output_dir.join("spotify_features_reduced.csv");
    let mut writer = File::create(&output_csv)?;
    CsvWriter::new(&mut writer).finish(&mut reduced_df)?;
    
    println!("✓ Reduced: {} components ({:.2}% variance)",
             pca.kept_components, pca.cumulative_variance * 100.0);
    
    Ok(())
}

fn run_clean_only(args: CleanArgs) -> Result<()> {
    ensure_dir(&args.output_dir)?;
    
    let lyric_files: Vec<PathBuf> = WalkDir::new(&args.lyrics_dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path().extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("txt"))
                .unwrap_or(false)
        })
        .map(|e| e.path().to_path_buf())
        .collect();
    
    let pb = create_progress_bar(lyric_files.len(), "lyrics");
    let cleaned = AtomicUsize::new(0);
    
    lyric_files.par_iter().try_for_each(|path| -> Result<()> {
        let raw = fs::read_to_string(path)?;
        let clean = clean_lyrics(&raw);
        
        if !clean.trim().is_empty() && !NO_LYRICS_RE.is_match(&clean) {
            let relative = path.file_name().unwrap();
            let dest = args.output_dir.join(relative);
            fs::write(dest, clean)?;
            cleaned.fetch_add(1, AtomicOrdering::Relaxed);
        }
        pb.inc(1);
        Ok(())
    })?;
    
    pb.finish_with_message("lyrics cleaned");
    println!("✓ Cleaned {} lyrics files", cleaned.load(AtomicOrdering::Relaxed));
    
    Ok(())
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

fn extract_string_value(value: AnyValue) -> String {
    match value {
        AnyValue::String(s) => s.to_string(),
        AnyValue::StringOwned(s) => s.to_string(),
        _ => value.to_string(),
    }
}

fn normalize_key(s: &str) -> String {
    s.trim()
        .trim_matches('"')  // Remove surrounding quotes from CSV values
        .to_lowercase()
        .replace("  ", " ")
}

fn find_file_by_stem(dir: &Path, stem: &str) -> Result<Option<PathBuf>> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if let Some(file_stem) = path.file_stem() {
            if normalize_key(&file_stem.to_string_lossy()) == stem {
                return Ok(Some(path));
            }
        }
    }
    Ok(None)
}

fn convert_to_wav(input: &Path, output: &Path) -> Result<()> {
    let status = ProcessCommand::new("ffmpeg")
        .args(&[
            "-i", input.to_str().unwrap(),
            "-ar", "22050",           // 22.05 kHz sample rate
            "-ac", "1",               // Mono
            "-y",                     // Overwrite
            output.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()?;
    
    if status.success() {
        Ok(())
    } else {
        bail!("FFmpeg conversion failed")
    }
}

fn add_file_paths(mut df: DataFrame, audio_dir: &Path, lyrics_dir: &Path) -> Result<DataFrame> {
    let artist_col = df.column("artist_name")?;
    let track_col = df.column("track_name")?;
    
    let mut audio_paths: Vec<String> = Vec::with_capacity(df.height());
    let mut lyrics_paths: Vec<String> = Vec::with_capacity(df.height());
    
    for i in 0..df.height() {
        let artist = extract_string_value(artist_col.get(i)?);
        let track = extract_string_value(track_col.get(i)?);
        let key = format!("{} - {}", artist.trim(), track.trim());
        let normalized = normalize_key(&key);
        
        audio_paths.push(audio_dir.join(format!("{}.wav", normalized)).to_string_lossy().to_string());
        lyrics_paths.push(lyrics_dir.join(format!("{}.txt", normalized)).to_string_lossy().to_string());
    }
    
    df.with_column(Series::new("audio_path".into(), audio_paths))?;
    df.with_column(Series::new("lyrics_path".into(), lyrics_paths))?;
    
    Ok(df)
}

fn create_progress_bar(len: usize, unit: &str) -> ProgressBar {
    let pb = ProgressBar::new(len as u64);
    pb.set_style(
        ProgressStyle::with_template(&format!(
            "{{spinner:.green}} [{{elapsed_precise}}] [{{wide_bar:.cyan/blue}}] {{pos}}/{{len}} {}",
            unit
        ))
        .unwrap()
        .tick_strings(&["⠋", "⠙", "⠚", "⠞", "⠖", "⠦", "⠴", "⠲", "⠳", "⠓"]),
    );
    pb
}

fn print_final_summary(report: &ProcessingReport) {
    println!("\n{}", "=".repeat(70));
    println!("PROCESSING COMPLETE");
    println!("{}", "=".repeat(70));
    println!("\n📊 STAGE 1: Multi-Modal Filtering");
    println!("  CSV rows: {} → {}", report.stage_1_filtering.csv_rows_original, report.stage_1_filtering.matched_entries);
    println!("  Audio files: {}", report.stage_1_filtering.audio_files_found);
    println!("  Lyrics files: {}", report.stage_1_filtering.lyrics_files_found);
    println!("\n🎵 STAGE 2: Audio Conversion & Cleaning");
    println!("  Audio converted to WAV: {}", report.stage_2_conversion.audio_converted);
    println!("  Audio failed: {}", report.stage_2_conversion.audio_failed);
    println!("  Lyrics removed (no content): {}", report.stage_2_conversion.lyrics_removed_no_content);
    println!("  Entries removed (missing data): {}", report.stage_2_conversion.csv_rows_removed_missing_data);
    println!("\n✨ STAGE 3: PCA Reduction");
    println!("  Components: {}", report.final_statistics.pca_components);
    println!("  Variance preserved: {:.2}%", report.final_statistics.variance_preserved * 100.0);
    println!("\n🎯 FINAL DATASET");
    println!("  Complete entries: {}", report.final_statistics.total_complete_entries);
    println!("  Output: {}", report.final_statistics.output_directory.display());
    println!("{}", "=".repeat(70));
}

fn ensure_dir(path: &Path) -> Result<()> {
    if !path.exists() {
        fs::create_dir_all(path)?;
    }
    Ok(())
}

// ============================================================================
// DATA PROCESSING FUNCTIONS
// ============================================================================

fn build_numeric_frame(df: &DataFrame) -> Result<DataFrame> {
    let mut columns: Vec<Series> = Vec::new();
    for name in NUMERIC_COLUMNS {
        let series = df.column(name)?.cast(&DataType::Float64)?;
        columns.push(series);
    }
    columns.push(encode_mode_column(df)?);
    columns.push(parse_time_signature_column(df)?);
    DataFrame::new(columns).context("failed to assemble numeric frame")
}

fn encode_mode_column(df: &DataFrame) -> Result<Series> {
    let series = df.column("mode")?.cast(&DataType::String)?;
    let chunked: Float64Chunked = series
        .iter()
        .map(|value| match value {
            AnyValue::String(val) => Some(if val.eq_ignore_ascii_case("major") { 1.0 } else { 0.0 }),
            AnyValue::StringOwned(val) => {
                let s: &str = val.as_ref();
                Some(if s.eq_ignore_ascii_case("major") { 1.0 } else { 0.0 })
            },
            _ => None,
        })
        .collect();
    let mut series = chunked.into_series();
    series.rename("mode_is_major".into());
    Ok(series)
}

fn parse_time_signature_column(df: &DataFrame) -> Result<Series> {
    let series = df.column("time_signature")?.cast(&DataType::String)?;
    let chunked: Float64Chunked = series
        .iter()
        .map(|value| match value {
            AnyValue::String(val) => val.split_once('/').and_then(|(num, _)| num.trim().parse::<f64>().ok()),
            AnyValue::StringOwned(val) => {
                let s: &str = val.as_ref();
                s.split_once('/').and_then(|(num, _)| num.trim().parse::<f64>().ok())
            },
            _ => None,
        })
        .collect();
    let mut series = chunked.into_series();
    series.rename("time_signature_top".into());
    Ok(series)
}

fn to_standardized_matrix(df: &DataFrame) -> Result<(DMatrix<f64>, Vec<f64>)> {
    let mut array = df.to_ndarray::<Float64Type>(IndexOrder::C)?;
    let nrows = array.nrows();
    let mut means = Vec::new();
    
    for (_, mut column) in array.axis_iter_mut(Axis(1)).enumerate() {
        let mut sum = 0.0;
        let mut count = 0.0;
        for value in column.iter() {
            if value.is_finite() {
                sum += *value;
                count += 1.0;
            }
        }
        let mean = if count > 0.0 { sum / count } else { 0.0 };
        means.push(mean);
        
        for value in column.iter_mut() {
            if !value.is_finite() {
                *value = mean;
            }
        }
        
        let mut variance = 0.0;
        for value in column.iter() {
            variance += (*value - mean).powi(2);
        }
        let std = (variance / (nrows - 1) as f64).sqrt();
        let safe_std = if std.is_finite() && std != 0.0 { std } else { 1.0 };
        
        for value in column.iter_mut() {
            *value = (*value - mean) / safe_std;
        }
    }
    
    let flattened: Vec<f64> = array.iter().copied().collect();
    let matrix = DMatrix::from_row_slice(nrows, array.ncols(), &flattened);
    Ok((matrix, means))
}

struct PcaResult {
    component_series: Vec<Series>,
    variance_ratios: Vec<f64>,
    cumulative_variance: f64,
    kept_components: usize,
}

fn perform_pca(standardized: &DMatrix<f64>, max_components: usize, min_variance: f64) -> Result<PcaResult> {
    let samples = standardized.nrows();
    let features = standardized.ncols();
    let denominator = (samples.saturating_sub(1)) as f64;
    
    let covariance = (&standardized.transpose() * standardized) / denominator;
    let eigen = SymmetricEigen::new(covariance);
    let mut eigenpairs: Vec<(f64, DVector<f64>)> = eigen
        .eigenvalues
        .iter()
        .zip(eigen.eigenvectors.column_iter())
        .map(|(value, vector)| (*value, vector.into()))
        .collect();
    
    eigenpairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    
    let total_variance: f64 = eigenpairs.iter().map(|(value, _)| value.max(0.0)).sum::<f64>().max(f64::EPSILON);
    
    let mut variance_ratios = Vec::new();
    let mut cumulative = 0.0;
    let mut kept = 0usize;
    let component_cap = max_components.min(features).max(1);
    
    for (value, _) in eigenpairs.iter().take(component_cap) {
        let ratio = (value.max(0.0)) / total_variance;
        variance_ratios.push(ratio);
        cumulative += ratio;
        kept += 1;
        if cumulative >= min_variance {
            break;
        }
    }
    
    if kept == 0 {
        kept = component_cap;
        variance_ratios = eigenpairs.iter().take(kept).map(|(value, _)| (value.max(0.0)) / total_variance).collect();
        cumulative = variance_ratios.iter().sum::<f64>();
    } else {
        variance_ratios.truncate(kept);
    }
    
    let projection_vectors = eigenpairs.iter().take(kept).map(|(_, vector)| vector.clone_owned()).collect::<Vec<_>>();
    let projection = DMatrix::from_columns(&projection_vectors);
    let embedding = standardized * projection;
    
    let mut component_series = Vec::new();
    for comp_idx in 0..kept {
        let mut values = Vec::with_capacity(samples);
        for row in 0..samples {
            values.push(embedding[(row, comp_idx)]);
        }
        component_series.push(Series::new(format!("component_{:02}", comp_idx + 1).into(), values));
    }
    
    Ok(PcaResult {
        component_series,
        variance_ratios,
        cumulative_variance: cumulative.min(1.0),
        kept_components: kept,
    })
}

fn clean_lyrics(raw: &str) -> String {
    let normalized = raw.replace('\u{feff}', "").replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = strip_metadata_block(&normalized);
    let mut output: Vec<String> = Vec::new();
    let mut last_was_blank = true;
    
    for line in trimmed.lines() {
        let normalized_line = normalize_line(line);
        if normalized_line.is_empty() {
            if !last_was_blank {
                output.push(String::new());
                last_was_blank = true;
            }
            continue;
        }
        let uniform = normalize_section_heading(&normalized_line);
        output.push(uniform);
        last_was_blank = false;
    }
    
    output.join("\n").trim().to_string() + "\n"
}

fn strip_metadata_block(input: &str) -> &str {
    if let Some(sep_idx) = input.find("====") {
        if let Some(after_sep) = input[sep_idx..].find("\n\n") {
            let start = sep_idx + after_sep + 2;
            return input[start..].trim_start_matches('\n');
        }
    }
    input
}

fn normalize_line(line: &str) -> String {
    let normalized = line
        .replace('\u{2018}', "'")  // '
        .replace('\u{2019}', "'")  // '
        .replace('\u{201C}', "\"") // "
        .replace('\u{201D}', "\"") // "
        .replace('\u{2013}', "-")  // –
        .replace('\u{2014}', "-")  // —
        .replace('\u{2026}', "..."); // …
    
    MULTISPACE_RE.replace_all(&normalized.trim(), " ").into_owned()
}

fn normalize_section_heading(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() > 2 {
        let inner = trimmed[1..trimmed.len() - 1].trim().to_ascii_lowercase();
        let slug = SECTION_TOKEN_RE
            .replace_all(&inner, "_")
            .trim_matches('_')
            .to_string();
        if slug.is_empty() {
            trimmed.to_string()
        } else {
            format!("[{}]", slug)
        }
    } else {
        trimmed.to_string()
    }
}
