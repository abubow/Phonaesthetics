"""
Inference script for generating audio from lyrics and features.
"""
import torch
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import argparse

from model import MultiModalAudioGenerator
from dataset import Tokenizer

def mel_to_audio(mel, sr=22050, n_fft=2048, hop_length=512):
    """Convert mel-spectrogram back to audio using Griffin-Lim"""
    # Denormalize mel
    mel = mel * 80 - 80  # Reverse the normalization from dataset
    
    # Convert from dB to power
    mel_power = librosa.db_to_power(mel)
    
    # Use Griffin-Lim to reconstruct audio
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=32
    )
    
    return audio

def generate_audio(
    model,
    tokenizer,
    lyrics_text,
    features,
    device='cpu',
    duration_sec=5.0,
    sr=22050,
    hop_length=512
):
    """
    Generate audio from lyrics and features.
    
    Args:
        model: trained MultiModalAudioGenerator
        tokenizer: Tokenizer for lyrics
        lyrics_text: string of lyrics
        features: dict or list of feature values
        duration_sec: target duration in seconds
    
    Returns:
        audio: numpy array of audio samples
    """
    model.eval()
    
    # Tokenize lyrics
    lyrics_tokens = tokenizer.encode(lyrics_text, max_length=256)
    lyrics_tensor = torch.tensor([lyrics_tokens], dtype=torch.long).to(device)
    
    # Create mask
    lyrics_mask = (lyrics_tensor == tokenizer.word2idx["<PAD>"])
    
    # Prepare features
    if isinstance(features, dict):
        feature_cols = [
            'popularity', 'acousticness', 'danceability', 'duration_ms',
            'energy', 'instrumentalness', 'liveness', 'loudness',
            'speechiness', 'tempo', 'valence', 'key'
        ]
        features = [features[col] for col in feature_cols]
    
    features_tensor = torch.tensor([features], dtype=torch.float32).to(device)
    
    # Generate mel-spectrogram
    with torch.no_grad():
        mel_pred = model.generate(
            lyrics_tensor,
            features_tensor,
            lyrics_mask,
            duration_sec=duration_sec,
            sr=sr,
            hop_length=hop_length
        )
    
    # Convert to audio
    mel_np = mel_pred[0].cpu().numpy()
    audio = mel_to_audio(mel_np, sr=sr, hop_length=hop_length)
    
    return audio, mel_np

def main():
    parser = argparse.ArgumentParser(description='Generate audio from lyrics and features')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, required=True, help='Path to tokenizer')
    parser.add_argument('--lyrics', type=str, help='Lyrics text or path to lyrics file')
    parser.add_argument('--features', type=str, help='Comma-separated feature values or "random"')
    parser.add_argument('--output', type=str, default='generated_audio.wav', help='Output audio path')
    parser.add_argument('--duration', type=float, default=5.0, help='Duration in seconds')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load tokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = Tokenizer.load(args.tokenizer)
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    config = checkpoint['config']
    vocab_size = len(tokenizer.word2idx)
    feature_dim = 12  # Number of features
    
    model = MultiModalAudioGenerator(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        mel_bins=config['mel_bins'],
        max_frames=config['max_mel_frames'],
        hidden_dim=config['hidden_dim']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!")
    
    # Get lyrics
    if Path(args.lyrics).exists():
        with open(args.lyrics, 'r', encoding='utf-8') as f:
            lyrics_text = f.read()
    else:
        lyrics_text = args.lyrics
    
    print(f"\nLyrics: {lyrics_text[:200]}...")
    
    # Get features
    if args.features == 'random':
        features = list(np.random.randn(12))
        print("Using random features")
    else:
        features = [float(x) for x in args.features.split(',')]
        print(f"Using provided features: {features}")
    
    # Generate audio
    print(f"\nGenerating {args.duration}s of audio...")
    audio, mel = generate_audio(
        model=model,
        tokenizer=tokenizer,
        lyrics_text=lyrics_text,
        features=features,
        device=device,
        duration_sec=args.duration
    )
    
    # Save audio
    sf.write(args.output, audio, samplerate=22050)
    print(f"✅ Saved audio to {args.output}")
    
    # Also save mel-spectrogram as image
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.imshow(mel, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Generated Mel-Spectrogram')
    plt.xlabel('Time')
    plt.ylabel('Mel Frequency')
    plt.tight_layout()
    mel_path = args.output.replace('.wav', '_mel.png')
    plt.savefig(mel_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved mel-spectrogram to {mel_path}")

if __name__ == "__main__":
    main()



