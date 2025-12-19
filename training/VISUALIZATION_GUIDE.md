# Visualization Guide

This guide explains all the visualizations generated during training and how to interpret them.

## Table of Contents
1. [Overview](#overview)
2. [Training Visualizations](#training-visualizations)
3. [Model Architecture](#model-architecture)
4. [Dataset Statistics](#dataset-statistics)
5. [Sample Outputs](#sample-outputs)
6. [Training Reports](#training-reports)

---

## Overview

The training pipeline automatically generates comprehensive visualizations to help you:
- Monitor training progress in real-time
- Detect overfitting early
- Understand your model architecture
- Analyze dataset characteristics
- Evaluate model performance

All visualizations are saved in `outputs/<experiment_name>/visualizations/`

---

## Training Visualizations

### 1. Real-time Training Progress (`training_progress.png`)

**Updated after each epoch** - Shows live training metrics:

**Plots:**
- **Loss curves**: Training vs Validation loss over epochs
  - If validation loss >> training loss → **overfitting**
  - If both losses decrease together → **good training**
  
- **Mel Loss**: Reconstruction quality of mel-spectrograms
  - Lower is better
  - MAE (Mean Absolute Error) metric

- **Learning Rate**: Shows the learning rate schedule
  - Uses Cosine Annealing by default
  - Helps verify optimizer is working correctly

**How to interpret:**
```
Good Training:
  ✅ Validation loss decreasing
  ✅ Train and val loss close together
  ✅ Smooth curves (not erratic)

Warning Signs:
  ⚠️  Val loss increasing while train decreases → Overfitting
  ⚠️  Both losses plateaued → Need more epochs or lower LR
  ⚠️  Erratic curves → Batch size too small or LR too high
```

### 2. Final Training Results (`final_training_results.png`)

**Generated at end of training** - Publication-quality plots:

**4 Subplots:**

1. **Training and Validation Loss**
   - Overall training performance
   - Check convergence

2. **Mel-Spectrogram Reconstruction Loss**
   - Core metric for audio quality
   - Lower = better audio generation

3. **Learning Rate Schedule**
   - Visualize cosine annealing
   - Logarithmic scale

4. **Overfitting Detection (Val/Train Ratio)**
   - Ratio of validation to training loss
   - **Ideal: Close to 1.0**
   - **> 1.2**: Moderate overfitting
   - **> 1.5**: Severe overfitting - reduce model size or add regularization

### 3. Training Metrics JSON (`training_metrics.json`)

Raw data in JSON format for custom analysis:

```json
{
  "epochs": [1, 2, 3, ...],
  "train": {
    "loss": [...],
    "mel_loss": [...]
  },
  "val": {
    "loss": [...],
    "mel_loss": [...]
  },
  "learning_rates": [...]
}
```

---

## Model Architecture

### 1. Model Summary (`model_summary.txt`)

Detailed breakdown of model architecture:

```
================================================================
Layer (type:depth-idx)                   Input Shape    Output Shape   Param #
================================================================
├─LyricsEncoder: 1-1                     [2, 256]       [2, 512]       --
│    └─Embedding: 2-1                    [2, 256]       [2, 256, 256]  2,560,000
│    └─TransformerEncoder: 2-2           [2, 256, 256]  [2, 256, 256]  1,234,567
...
================================================================
Total params: 7,023,056
Trainable params: 7,023,056
Non-trainable params: 0
================================================================
```

**Key Information:**
- Total parameters (model size)
- Layer-by-layer breakdown
- Input/output shapes
- Memory requirements

### 2. Architecture Visualization (`model_architecture.png`)

**Note:** Requires `graphviz` system package

Visual graph showing:
- Data flow through model
- Layer connections
- Tensor shapes
- Gradient flow

**Installation:**
```bash
# Windows
choco install graphviz

# macOS
brew install graphviz

# Linux
sudo apt-get install graphviz
```

---

## Dataset Statistics

### 1. Feature Distributions (`dataset_feature_distributions.png`)

Histograms of all 13 input features:

**Features:**
- `popularity` - Spotify popularity score
- `acousticness` - Acoustic vs electronic
- `danceability` - Dance suitability
- `duration_ms` - Track length
- `energy` - Intensity and activity
- `instrumentalness` - Vocal vs instrumental
- `liveness` - Live performance detection
- `loudness` - Overall volume (dB)
- `speechiness` - Spoken words presence
- `tempo` - BPM (beats per minute)
- `valence` - Musical positivity
- `key_numeric` - Musical key (0-11)
- `mode_numeric` - Major (1) or Minor (0)

**How to interpret:**
- Check for outliers
- Verify no features are constant
- Look for data imbalance
- Identify features that need normalization

### 2. Feature Correlation Heatmap (`feature_correlation_heatmap.png`)

Shows correlations between features:

**Color coding:**
- **Red**: Positive correlation (+1)
- **Blue**: Negative correlation (-1)
- **White**: No correlation (0)

**Use cases:**
- Identify redundant features
- Understand feature relationships
- Feature selection for dimensionality reduction

---

## Sample Outputs

### Mel-Spectrogram Comparisons (`samples/mel_comparison_epoch_X.png`)

**Generated every N epochs** (default: 10)

Shows 3 side-by-side plots:

1. **Real Mel-Spectrogram**
   - Ground truth from dataset
   - Target the model tries to match

2. **Predicted Mel-Spectrogram**
   - Model's output
   - Should look similar to real

3. **Absolute Difference**
   - Error heatmap
   - **Dark = good** (low error)
   - **Bright = bad** (high error)

**How to interpret:**
```
Early training (epochs 1-10):
  - Large differences expected
  - Predicted may look random

Mid training (epochs 10-30):
  - Predicted should start resembling real
  - Difference should decrease

Late training (epochs 30+):
  - Predicted and real should be very similar
  - Difference map should be mostly dark
```

---

## Training Reports

### Training Report (`training_report.txt`)

Comprehensive text summary generated at end of training:

```
================================================================================
TRAINING REPORT
================================================================================

Generated: 2024-12-18 15:30:45

📋 CONFIGURATION
--------------------------------------------------------------------------------
  data_path.............................. final_verified_full_features.csv
  batch_size............................. 8
  epochs................................. 50
  learning_rate.......................... 0.0001
  hidden_dim............................. 256
  ...

📊 BEST RESULTS
--------------------------------------------------------------------------------
  best_val_loss.......................... 0.234567
  final_epoch............................ 50
  total_parameters....................... 7,023,056

⏱️  TRAINING TIME
--------------------------------------------------------------------------------
  Total time:............................ 3h 45m 23s
  Time per epoch:........................ 270.46s

================================================================================
END OF REPORT
================================================================================
```

---

## Directory Structure

After training, your output directory will look like:

```
outputs/experiment_name/
├── checkpoints/
│   ├── checkpoint_best.pt          # Best model (lowest val loss)
│   ├── checkpoint_latest.pt        # Most recent epoch
│   ├── checkpoint_epoch_5.pt       # Saved every N epochs
│   ├── checkpoint_epoch_10.pt
│   └── ...
├── visualizations/
│   ├── training_progress.png       # Real-time training plot
│   ├── final_training_results.png  # Final publication plot
│   ├── training_metrics.json       # Raw metrics data
│   ├── model_summary.txt           # Model architecture details
│   ├── model_architecture.png      # Visual architecture graph
│   ├── dataset_feature_distributions.png
│   ├── feature_correlation_heatmap.png
│   └── samples/
│       ├── mel_comparison_epoch_10.png
│       ├── mel_comparison_epoch_20.png
│       └── ...
├── config.json                     # Training configuration
├── tokenizer.pkl                   # Saved tokenizer
└── training_report.txt             # Final training summary
```

---

## Tips for Better Visualizations

### 1. Monitor Training in Real-time

During training, open `training_progress.png` in an image viewer that auto-refreshes:

**Windows:**
- Use Windows Photo Viewer
- Or: IrfanView with auto-reload

**macOS:**
- Preview.app auto-reloads
- Or: Use `watch` command in terminal

**Linux:**
```bash
watch -n 2 eog outputs/experiment_1/visualizations/training_progress.png
```

### 2. Use TensorBoard (Optional)

For interactive plots, enable Weights & Biases:

```bash
python train.py --use_wandb
```

Then view at: https://wandb.ai

### 3. Compare Multiple Runs

Save different experiments with different names:

```bash
python train.py --output_dir outputs/experiment_small --hidden_dim 128
python train.py --output_dir outputs/experiment_large --hidden_dim 512
```

Then compare visualizations side-by-side.

---

## Troubleshooting

### Visualizations Not Generated

**Check:**
1. matplotlib is installed: `pip install matplotlib seaborn`
2. Output directory has write permissions
3. Check console for error messages

### Model Architecture Visualization Failed

**Solution:**
Install graphviz system package (not just Python package)

### Poor Quality Samples

**If mel-spectrograms don't improve:**
- Train longer (more epochs)
- Increase model size (hidden_dim)
- Check dataset quality
- Adjust learning rate

---

## Advanced Usage

### Custom Metrics Plotting

Load metrics JSON and create custom plots:

```python
import json
import matplotlib.pyplot as plt

# Load metrics
with open('outputs/exp1/visualizations/training_metrics.json', 'r') as f:
    data = json.load(f)

# Custom plot
plt.plot(data['epochs'], data['val']['loss'])
plt.title('My Custom Plot')
plt.show()
```

### Batch Analysis

Compare multiple experiments:

```python
from visualizations import plot_final_results

experiments = ['exp1', 'exp2', 'exp3']
for exp in experiments:
    plot_final_results(
        f'outputs/{exp}/visualizations/training_metrics.json',
        f'outputs/comparison/{exp}'
    )
```

---

## Questions?

If you encounter issues or have questions about visualizations, check:

1. Console output for error messages
2. `training_report.txt` for configuration issues
3. GitHub Issues for known problems

Happy training! 🚀



