# Getting Started with Audio Generation Training

## 🎯 What You're Building

A **multi-modal AI model** that generates audio from:
1. **Lyrics** (text describing the song)
2. **Musical Features** (energy, tempo, danceability, etc.)

Input: "Pop song with upbeat tempo..." + features  
Output: 🎵 Generated audio file

## 📊 Your Dataset

After processing, you have approximately:
- **12,715 complete songs** with all three modalities:
  - ✅ Audio files (WAV format, 22kHz)
  - ✅ Lyrics files (cleaned text)
  - ✅ CSV features (12 musical attributes)

This is a **perfect size** for training a proof-of-concept model!

## 🚀 Quick Start (3 Steps)

### Step 1: Verify Dataset

```bash
cd training
python verify_dataset.py
```

**What it does**: Ensures all audio/lyrics files exist  
**Output**: `final_verified_full_features.csv` (clean dataset)  
**Time**: ~1 minute

### Step 2: Train Model

```bash
python train.py --batch_size 8 --epochs 50 --hidden_dim 256
```

**What it does**: Trains the audio generation model  
**Time**: 2-4 hours (GPU) or 1-2 days (CPU)  
**Output**: Model checkpoint in `outputs/experiment_1/`

### Step 3: Generate Audio

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Your lyrics here" \
  --features random \
  --output my_song.wav
```

**What it does**: Generates audio from your input  
**Output**: `my_song.wav` + mel-spectrogram visualization

## 💻 System Requirements

### Minimum (CPU Training)
- **RAM**: 8GB+
- **Storage**: 20GB free
- **Time**: 1-2 days for 50 epochs

### Recommended (GPU Training)
- **GPU**: NVIDIA GPU with 6GB+ VRAM
- **RAM**: 16GB+
- **Storage**: 20GB free
- **Time**: 2-4 hours for 50 epochs

## 📦 Installation

```bash
cd training
pip install -r requirements.txt
```

Dependencies:
- PyTorch 2.0+
- librosa (audio processing)
- pandas, numpy
- tqdm (progress bars)

## 🎓 Understanding the Model

### Architecture

```
Lyrics Text ────┐
                ├──> [Fusion] ──> [Decoder] ──> Mel-Spectrogram ──> Audio
CSV Features ───┘
```

1. **Lyrics Encoder**: Transformer that understands text
2. **Feature Encoder**: Neural network for CSV data
3. **Fusion Layer**: Combines both modalities
4. **Mel Decoder**: Generates mel-spectrogram
5. **Vocoder**: Converts spectrogram to audio

### Model Sizes

| Size | Hidden Dim | Parameters | Training Time (GPU) |
|------|------------|-----------|---------------------|
| **Small** | 256 | ~15M | 2-4 hours |
| Medium | 512 | ~50M | 6-12 hours |
| Large | 1024 | ~180M | 1-2 days |

**Recommendation**: Start with small for proof-of-concept.

## 📈 Training Process

### What Happens During Training

1. **Epoch 1-10**: Model learns basic structure
   - Loss decreases rapidly
   - Generates noisy audio

2. **Epoch 10-30**: Model learns patterns
   - Audio becomes more coherent
   - Mel-spectrograms look realistic

3. **Epoch 30-50**: Model refines details
   - Better audio quality
   - Loss stabilizes

### Monitoring

Watch the console output:
```
Epoch 25/50
  Train Loss: 0.142 | Mel: 0.142
  Val Loss: 0.156 | Mel: 0.156
```

**Good progress**: Loss steadily decreasing  
**Problem**: Loss not decreasing → reduce learning rate

## 🎯 Expected Results

### After 50 Epochs (Small Model)

**Audio Quality**: 
- ⭐⭐⭐☆☆ Basic structure present
- Can hear general rhythm/timing
- Some artifacts and noise

**Conditioning**:
- ✅ Responds to feature changes
- ✅ Different lyrics → different output
- ⚠️ Not perfect alignment yet

### After 100 Epochs (with GAN)

**Audio Quality**:
- ⭐⭐⭐⭐☆ Much cleaner
- Better harmony
- Fewer artifacts

## 🔧 Common Issues & Solutions

### Issue 1: OOM Error

```
RuntimeError: CUDA out of memory
```

**Solution**: Reduce batch size
```bash
python train.py --batch_size 4  # or even 2
```

### Issue 2: Slow Training on CPU

**Solution**: Reduce model size
```bash
python train.py --hidden_dim 128 --max_mel_frames 128
```

### Issue 3: Poor Audio Quality

**Solutions**:
1. Train longer (100+ epochs)
2. Use GAN training: `--use_gan`
3. Increase model size: `--hidden_dim 512`
4. More data (collect more songs)

### Issue 4: Dataset Verification Fails

**Solution**: Re-run preprocessing
```bash
cd ../preprocessing
cargo run --release -- all
```

## 📊 Monitoring Training

### Option 1: Console (Built-in)

Just watch the terminal output. Simple and works everywhere.

### Option 2: Weights & Biases (Recommended)

```bash
pip install wandb
wandb login
python train.py --use_wandb
```

Then visit https://wandb.ai to see:
- Real-time loss curves
- Learning rate schedule
- System metrics (GPU/CPU usage)

## 🎨 Customizing Training

### Experiment 1: Faster Training

```bash
python train.py \
  --batch_size 16 \
  --hidden_dim 128 \
  --max_mel_frames 128 \
  --epochs 30
```

**Time**: ~1 hour (GPU)  
**Quality**: Lower but fast to test

### Experiment 2: Better Quality

```bash
python train.py \
  --batch_size 4 \
  --hidden_dim 512 \
  --epochs 100 \
  --use_gan
```

**Time**: ~12 hours (GPU)  
**Quality**: Much better

### Experiment 3: Long Audio

```bash
python train.py \
  --max_mel_frames 512 \
  --epochs 50
```

**Output**: ~11 seconds instead of ~5 seconds

## 🎵 Generating Audio

### Basic Generation

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Love song with gentle melody" \
  --features random
```

### Specific Style (Energetic Dance)

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Dance all night, feel the beat" \
  --features "70,0.2,0.95,210000,0.9,0.0,0.1,-4,0.05,128,0.85,5"
```

Features: high danceability (0.95), high energy (0.9), fast tempo (128 BPM)

### Specific Style (Acoustic Ballad)

```bash
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Quiet night, stars above, thinking of you" \
  --features "60,0.9,0.3,240000,0.3,0.0,0.15,-8,0.03,75,0.4,2"
```

Features: high acousticness (0.9), low energy (0.3), slow tempo (75 BPM)

## 📁 File Structure

```
training/
├── GETTING_STARTED.md      ← You are here
├── README.md               ← Detailed documentation
├── requirements.txt        ← Dependencies
├── verify_dataset.py       ← Step 1: Check data
├── train.py                ← Step 2: Train model
├── inference.py            ← Step 3: Generate audio
├── model.py                ← Model architecture
├── dataset.py              ← Data loading
├── quick_start.bat         ← One-click training (Windows)
└── outputs/                ← Training results
    └── experiment_1/
        ├── checkpoint_best.pt     ← Your trained model
        ├── tokenizer.pkl          ← For inference
        └── config.json            ← Settings used
```

## 🎓 Next Steps

### 1. Train Your First Model (Start Here!)

```bash
# Verify data
python verify_dataset.py

# Train for 50 epochs (2-4 hours GPU)
python train.py --epochs 50

# Generate test audio
python inference.py \
  --checkpoint outputs/experiment_1/checkpoint_best.pt \
  --tokenizer outputs/experiment_1/tokenizer.pkl \
  --lyrics "Test song" \
  --features random
```

### 2. Experiment with Styles

Try different feature combinations:
- Dance music (high danceability, energy)
- Ballads (high acousticness, low energy)
- Electronic (high instrumentalness, tempo)

### 3. Improve Quality

- Train longer (100-200 epochs)
- Use GAN: `--use_gan`
- Larger model: `--hidden_dim 512`

### 4. Build Something Cool

- Web interface for generation
- Mobile app
- Music creation tool
- Style transfer system

## 💡 Tips for Best Results

1. **Start small**: Use small model first to verify everything works
2. **Monitor closely**: Watch first few epochs to catch issues early
3. **Save checkpoints**: Training can take hours, save frequently
4. **Experiment**: Try different hyperparameters
5. **Be patient**: Good results need time (50-100 epochs minimum)

## 🆘 Need Help?

1. **Check README.md**: Detailed documentation
2. **Read error messages**: Usually very informative
3. **Check dataset**: Run `verify_dataset.py` again
4. **Start simple**: Use small model/short training first
5. **Check issues**: Common problems listed above

## 🎉 Success Checklist

- [ ] Dataset verified (~12k songs)
- [ ] Training started successfully
- [ ] Loss is decreasing
- [ ] Generated first audio file
- [ ] Audio has some structure (even if noisy)

If all checked ✅ → You're on the right track!

---

**Remember**: This is a **small proof-of-concept model**. Don't expect production-quality audio immediately. The goal is to show that multi-modal audio generation works!

Good luck! 🎵🚀



