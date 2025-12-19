# Multi-Modal Music Dataset - EDA Notebook

## Overview

This Jupyter notebook (`music_eda.ipynb`) provides comprehensive exploratory data analysis for your multi-modal music dataset consisting of:
- **232,726 tracks** with Spotify audio features
- **~24,907 lyrics** text files
- **~312 audio** MP3 files (growing)

## What's Included

### 1. Data Loading & Inspection
- Load all three data sources
- Basic statistics and data types
- Missing value analysis
- Initial data quality checks

### 2. Genre & Artist Analysis
- Genre distribution visualizations
- Top genres and artists
- Diversity metrics

### 3. Audio Features Analysis
- Distribution plots for all Spotify audio features:
  - Acousticness, Danceability, Energy, Instrumentalness
  - Liveness, Speechiness, Valence
  - Tempo, Loudness, Duration, Popularity
- Statistical summaries with mean/median
- Feature range validation

### 4. Feature Correlations
- Correlation heatmap for all numeric features
- Strong correlation identification (|r| > 0.5)
- Scatter plots for key relationships:
  - Energy vs Loudness
  - Valence vs Energy
  - Danceability vs Valence
  - Acousticness vs Energy
  - And more...

### 5. Genre-Based Feature Analysis
- Average audio features by genre (Top 10 genres)
- Heatmap showing genre characteristics
- Identify which features distinguish genres

### 6. Lyrics Data Analysis
- Count and sample lyrics files
- Text statistics: character count, word count, line count
- Distribution visualizations
- Average lyrics length metrics

### 7. Audio Files Analysis
- Count audio MP3 files
- Extract metadata from filenames
- File size analysis
- Artist distribution in audio collection

### 8. Multi-Modal Data Overlap
- Visualize data availability across all modalities
- Calculate coverage percentages
- Identify complete multi-modal samples

### 9. Data Quality Assessment
- Duplicate detection
- Outlier detection using IQR method
- Extreme value identification
- Feature range validation

### 10. Potential ML Tasks
Detailed feasibility analysis for 8 ML tasks:
1. **Genre Classification** (HIGH feasibility ✓)
2. **Music Recommendation System** (HIGH feasibility ✓)
3. **Mood/Energy Classification** (HIGH feasibility ✓)
4. **Popularity Prediction** (MEDIUM feasibility ⚠)
5. **Lyrics Generation** (MEDIUM feasibility ⚠)
6. **Music Generation** (LOW feasibility ✗ - need more audio)
7. **Clustering/Subgenre Discovery** (HIGH feasibility ✓)
8. **Artist Classification** (MEDIUM feasibility ⚠)

### 11. Key Insights & Recommendations
Comprehensive analysis including:
- **Dataset Strengths**: Large size, clean data, rich features
- **Dataset Limitations**: Limited audio, genre imbalance
- **Recommended Priority Tasks**: What to build first
- **Data Collection Priorities**: What to collect next
- **Immediate Next Steps**: Preprocessing pipeline, feature engineering
- **Model Training Best Practices**: CV strategies, metrics to track

### 12. Summary Export
- Exports `eda_summary.json` with all key statistics
- Reusable for reports and documentation

## Requirements

Install required packages:

```bash
pip install pandas numpy matplotlib seaborn jupyter
```

Optional (for audio analysis if you want to extend):
```bash
pip install librosa
```

## How to Run

1. **Open Jupyter Notebook**:
   ```bash
   cd eda
   jupyter notebook music_eda.ipynb
   ```

2. **Run All Cells**: 
   - Click "Cell" → "Run All"
   - Or run cells individually to explore step by step

3. **Review Outputs**:
   - All visualizations will display inline
   - Summary JSON will be saved to `eda/eda_summary.json`

## Expected Runtime

- **Full notebook**: ~2-5 minutes (depending on system)
- **Lyrics analysis**: ~30 seconds (samples 500 files)
- **Audio analysis**: ~10 seconds (basic metadata only)

To speed up: Reduce sample sizes in the code if needed.

## Key Outputs

### Visualizations Generated:
1. Genre distribution (bar chart + pie chart)
2. Artist distribution (bar chart)
3. Audio feature distributions (7 histograms)
4. Continuous feature distributions (duration, tempo, loudness, popularity)
5. Correlation heatmap
6. Feature relationship scatter plots (6 plots)
7. Genre characteristics heatmap
8. Lyrics statistics (3 histograms)
9. Audio artist distribution
10. Multi-modal data availability bar chart
11. Outlier detection bar chart

### Files Generated:
- `eda_summary.json`: Comprehensive statistics export

## What to Do After Running

### Immediate Actions:
1. **Review the insights section** (Section 11) carefully
2. **Start with Genre Classification** - it's your best bet
3. **Build a preprocessing pipeline** based on recommendations
4. **Create train/val/test splits** (stratified by genre)

### Short-term (This Week):
1. Handle outliers (remove tracks > 1 hour)
2. Encode categorical features
3. Scale continuous features
4. Build baseline Random Forest model for genre classification
5. Establish performance benchmarks

### Medium-term (Next 2-4 Weeks):
1. Add lyrics-based features (TF-IDF)
2. Train BERT model on lyrics
3. Implement music recommendation system
4. Experiment with multi-modal fusion

### Long-term (When Audio Collection Grows):
1. Extract audio features with librosa
2. Train CNN on mel-spectrograms
3. Implement multi-modal architectures
4. Explore transfer learning (VGGish, OpenL3)

## Notes

- **Audio collection is ongoing**: Results will improve as more audio files are collected
- **Genre imbalance**: Consider strategies like SMOTE, class weights, or grouping rare genres
- **Popularity prediction**: Weak correlations observed - may need additional features or different approach
- **Scalability**: All visualizations use sampling for large datasets - full analysis is still efficient

## Questions or Issues?

If you encounter any issues:
1. Check that all file paths are correct
2. Ensure CSV and data directories exist
3. Verify pandas/numpy/matplotlib are installed
4. Check Python version compatibility (3.7+)

## Next Steps

After completing this EDA, refer to:
- Section 11 for detailed recommendations
- `eda_summary.json` for quick reference
- Section 10 for ML task ideas

**Happy modeling! 🎵🎶**

