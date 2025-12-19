#!/bin/bash
# Quick start script for training multi-modal audio generation model

echo "=========================================="
echo "Multi-Modal Audio Generation - Quick Start"
echo "=========================================="

# Step 1: Verify dataset
echo ""
echo "Step 1: Verifying dataset..."
python verify_dataset.py

if [ $? -ne 0 ]; then
    echo "❌ Dataset verification failed"
    exit 1
fi

echo "✅ Dataset verified"

# Step 2: Train model
echo ""
echo "Step 2: Training model (small configuration)..."
echo "This will take 2-4 hours on GPU, or 1-2 days on CPU"
echo ""

python train.py \
  --batch_size 8 \
  --epochs 50 \
  --hidden_dim 256 \
  --max_lyrics_length 256 \
  --max_mel_frames 256 \
  --num_workers 2 \
  --output_dir outputs/quick_start

if [ $? -ne 0 ]; then
    echo "❌ Training failed"
    exit 1
fi

echo "✅ Training complete"

# Step 3: Test inference
echo ""
echo "Step 3: Testing inference..."

python inference.py \
  --checkpoint outputs/quick_start/checkpoint_best.pt \
  --tokenizer outputs/quick_start/tokenizer.pkl \
  --lyrics "This is a test song with amazing melodies" \
  --features random \
  --output outputs/quick_start/test_generation.wav \
  --duration 5.0

if [ $? -ne 0 ]; then
    echo "❌ Inference failed"
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ SETUP COMPLETE"
echo "=========================================="
echo ""
echo "Your model is trained and ready!"
echo ""
echo "Generated test audio: outputs/quick_start/test_generation.wav"
echo "Model checkpoint: outputs/quick_start/checkpoint_best.pt"
echo ""
echo "To generate more audio, run:"
echo "  python inference.py --checkpoint outputs/quick_start/checkpoint_best.pt --tokenizer outputs/quick_start/tokenizer.pkl --lyrics \"Your lyrics\" --features random --output myaudio.wav"
echo ""



