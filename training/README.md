# Multi-Modal Audio Generation Training

Train a model to generate audio from lyrics and musical features using a transformer-based architecture.

## Overview

This training pipeline implements a multi-modal audio generation model that:
- **Input**: Song lyrics (text) + Musical features (CSV data)
- **Output**: Mel-spectrogram → Audio

The model learns to generate appropriate audio given the textual and feature descriptions of a song.

## Architecture

```
Lyrics (text) ──> Lyrics Encoder (Transformer) ─┐
                                                  ├─> Fusion ─> Latent ─> Mel Decoder ─> Mel-Spectrogram
Features (CSV) ─> Feature Encoder (MLP) ────────┘
```

### Components:
1. **Lyrics Encoder**: Transformer-based text encoder
2. **Feature Encoder**: MLP that processes normalized CSV features
3. **Fusion Layer**: Combines lyrics and feature representations
4. **Mel Decoder**: Transformer decoder that generates mel-spectrograms
5. **Optional Discriminator**: For GAN-based training (better quality)

### Model Size (Small Configuration):
- Hidden dim: 256
- Parameters: ~15M
- Training time: ~2-4 hours on GPU for 50 epochs

## ✨ New Features

### 📊 Comprehensive Visualizations
- **Real-time training progress plots** updated after each epoch
- **Model architecture diagrams** showing the complete network structure  
- **Dataset statistics and correlations** for feature analysis
- **Mel-spectrogram comparisons** (predicted vs. real) during training
- **Publication-quality final results** with overfitting detection
- **Automated training reports** with all key metrics

### 💾 Enhanced Checkpointing
- **Best model saving** based on validation loss
- **Epoch checkpoints** saved at regular intervals
- **Comprehensive metadata** including training metrics and timestamps
- **Easy model resumption** with full training state

📖 **See `VISUALIZATION_GUIDE.md` for detailed documentation on all visualizations.**

## Setup

### 1. Install Dependencies

```bash
cd training
pip install -r requirements.txt
```

Required:
- PyTorch >= 2.0
- librosa (for audio processing)
- pandas, numpy
- tqdm, wandb (optional, for tracking)

### 2. Verify Dataset

First, ensure all audio files exist:

```bash
python verify_dataset.py
```

This will:
- Check which audio/lyrics files exist
- Filter the CSV to only valid entries
- Create `final_verified_full_features.csv`

Expected output:
```
Valid entries: ~5,000-12,000
Missing audio: 0
Missing lyrics: 0
```

## Training

### Quick Start (Small Model)

```bash
python train.py \
  --batch_size 8 \
  --epochs 50 \
  --hidden_dim 256 \
  --max_mel_frames 256
```

### Full Training Command

```bash
python train.py \
  --data_path ../0.dataset/processed/csv/final_verified_full_features.csv \
  --output_dir outputs/experiment_1 \
  --batch_size 8 \
  --epochs 50 \
  --learning_rate 1e-4 \
  --hidden_dim 256 \
  --max_lyrics_length 256 \
  --max_mel_frames 256 \
  --num_workers 2
```

### With GAN Training (Better Quality)

```bash
python train.py \
  --batch_size 8 \
  --epochs 100 \
  --hidden_dim 256 \
  --use_gan \
  --use_wandb
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | `final_verified_full_features.csv` | Path to verified dataset |
| `--output_dir` | `outputs/experiment_1` | Where to save checkpoints |
| `--batch_size` | 8 | Batch size (reduce if OOM) |
| `--epochs` | 50 | Number of training epochs |
| `--learning_rate` | 1e-4 | Learning rate |
| `--hidden_dim` | 256 | Model hidden dimension (256=small, 512=medium, 1024=large) |
| `--max_lyrics_length` | 256 | Maximum lyrics sequence length |
| `--max_mel_frames` | 256 | Maximum mel-spectrogram frames (~5.8s) |
| `--use_gan` | False | Use GAN training for better quality |
| `--use_wandb` | False | Log to Weights & Biases |
| `--num_workers` | 2 | DataLoader workers |

## Training Tips

### Memory Management

If you get OOM errors:
```bash
# Reduce batch size
python train.py --batch_size 4

# Or reduce sequence lengths
python train.py --max_lyrics_length 128 --max_mel_frames 128

# Or reduce model size
python train.py --hidden_dim 128
```

### Training Time Estimates

| Configuration | Parameters | Time/Epoch (GPU) | Time/Epoch (CPU) |
|---------------|-----------|------------------|------------------|
| Small (256) | ~15M | ~5 min | ~30 min |
| Medium (512) | ~50M | ~15 min | ~2 hours |
| Large (1024) | ~180M | ~45 min | ~8 hours |

### Expected Results

After 50 epochs:
- **Training loss**: 0.10-0.15
- **Validation loss**: 0.15-0.20
- **Quality**: Recognizable mel-spectrogram structure, audio has some coherence

After 100 epochs with GAN:
- **Better quality**: More detailed spectrograms
- **Smoother audio**: Less artifacts

## Monitoring Training

### Using TensorBoard (Built-in)

```bash
tensorboard --logdir outputs/experiment_1/logs
```

### Using Weights & Biases

```bash
python train.py --use_wandb --wandb_project my-audio-gen
```

Then visit: https://wandb.ai

### Checkpoints

Saved automatically:
- `checkpoint_latest.pt`: Latest epoch
- `checkpoint_best.pt`: Best validation loss
- `config.json`: Training configuration
- `tokenizer.pkl`: Tokenizer for inference

## Inference (Generate Audio)

### From Trained Model

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Your song lyrics here" \
  --features "50,0.5,0.8,200000,0.7,0.1,0.15,-5,0.05,120,0.6,5" \
  --output generated.wav \
  --duration 5.0
```

### From File

```bash
# Use lyrics from file
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics path/to/lyrics.txt \
  --features random \
  --output generated.wav
```

### Feature Values

The 12 feature values are (in order):
1. `popularity` (0-100)
2. `acousticness` (0-1)
3. `danceability` (0-1)
4. `duration_ms` (e.g., 200000)
5. `energy` (0-1)
6. `instrumentalness` (0-1)
7. `liveness` (0-1)
8. `loudness` (-60 to 0 dB)
9. `speechiness` (0-1)
10. `tempo` (BPM, e.g., 120)
11. `valence` (0-1, mood)
12. `key` (0-11)

Example for an energetic dance song:
```
50,0.2,0.9,210000,0.9,0.0,0.1,-4,0.05,128,0.8,5
```

Example for an acoustic ballad:
```
60,0.9,0.3,240000,0.3,0.0,0.15,-8,0.03,75,0.4,2
```

## Results & Evaluation

### Generated Audio Quality

The model generates audio based on:
- **Lyrics content**: Theme and mood
- **Musical features**: Style, energy, tempo
- **Learned patterns**: From training data

### Limitations

This is a **proof-of-concept** small model:
- ✅ Learns general structure of mel-spectrograms
- ✅ Conditions on lyrics and features
- ✅ Fast training (<4 hours)
- ❌ Audio quality limited (Griffin-Lim vocoder)
- ❌ Not production-quality yet

### Improvements for Better Results

1. **Larger model**: Increase `--hidden_dim` to 512 or 1024
2. **More epochs**: Train for 200+ epochs
3. **GAN training**: Use `--use_gan` flag
4. **Better vocoder**: Replace Griffin-Lim with HiFi-GAN or MelGAN
5. **More data**: Currently ~12k songs, ideally 100k+
6. **Attention visualization**: See what model focuses on

## Troubleshooting

### Error: "No such file or directory"

Run verification first:
```bash
python verify_dataset.py
```

### Error: "CUDA out of memory"

Reduce batch size or model size:
```bash
python train.py --batch_size 4 --hidden_dim 128
```

### Error: "RuntimeError: Expected all tensors to be on the same device"

Ensure GPU is available or force CPU:
```bash
python train.py --device cpu
```

### Poor Audio Quality

- Train longer (100+ epochs)
- Use GAN training
- Increase model size
- Check if dataset has good quality audio

## Next Steps

### 1. Train Baseline Model

```bash
python verify_dataset.py
python train.py --epochs 50 --batch_size 8
```

### 2. Evaluate Results

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Test lyrics" \
  --features random \
  --output test.wav
```

Listen to `test.wav` and check `test_mel.png`

### 3. Improve Model

If quality is not good enough:
- Increase epochs (100-200)
- Add GAN training
- Increase model size
- Collect more training data

### 4. Deploy

Once satisfied with quality:
- Export model to ONNX
- Build inference API
- Create web interface

## File Structure

```
training/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── verify_dataset.py         # Dataset verification
├── model.py                  # Model architecture
├── dataset.py                # Dataset & data loading
├── train.py                  # Training script
├── inference.py              # Generate audio
└── outputs/                  # Training outputs
    └── experiment_1/
        ├── checkpoint_best.pt
        ├── checkpoint_latest.pt
        ├── tokenizer.pkl
        └── config.json
```

## Citation

If you use this code, please cite:
```
Multi-Modal Audio Generation from Lyrics and Features
Dataset: Spotify Features + Lyrics + Audio
Architecture: Transformer-based encoder-decoder
```

## License

MIT License - Feel free to use and modify!

## Support

For issues or questions:
1. Check this README
2. Review the code comments
3. Check error messages carefully
4. Verify dataset is properly processed

Good luck with your audio generation! 🎵🎶

