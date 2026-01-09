import torch
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import argparse

from model import MultiModalDiffusion, DiffusionSchedule
from dataset import Tokenizer

def mel_to_audio(mel, sr=22050, n_fft=2048, hop_length=512):
    mel = (mel + 1.0) * 40.0 - 80.0
    mel_power = librosa.db_to_power(mel)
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
    diffusion,
    tokenizer,
    lyrics_text,
    features,
    device='cpu',
    duration_sec=5.0,
    sr=22050,
    hop_length=512
):
    model.eval()
    
    lyrics_tokens = tokenizer.encode(lyrics_text, max_length=256)
    lyrics_tensor = torch.tensor([lyrics_tokens], dtype=torch.long).to(device)
    
    lyrics_mask = (lyrics_tensor == tokenizer.word2idx["<PAD>"])
    
    if isinstance(features, dict):
        feature_cols = [
            'popularity', 'acousticness', 'danceability', 'duration_ms',
            'energy', 'instrumentalness', 'liveness', 'loudness',
            'speechiness', 'tempo', 'valence', 'key_numeric', 'mode_numeric'
        ]
        features = [features[col] for col in feature_cols]
    
    features_tensor = torch.tensor([features], dtype=torch.float32).to(device)
    
    steps = int(duration_sec * sr / hop_length)
    steps = min(steps, model.max_frames)
    with torch.no_grad():
        mel_pred = model.sample(
            diffusion=diffusion,
            lyrics=lyrics_tensor,
            features=features_tensor,
            lyrics_mask=lyrics_mask,
            steps=steps
        )
    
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
    parser.add_argument('--duration', type=float, default=5.0, help='Duration in seconds (used for sampling steps)')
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
    feature_dim = 13
    
    model = MultiModalDiffusion(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        mel_bins=config['mel_bins'],
        max_frames=config['max_mel_frames'],
        hidden_dim=config['hidden_dim']
    ).to(device)
    state_dict = checkpoint.get('ema_state_dict', checkpoint['model_state_dict'])
    model.load_state_dict(state_dict)
    model.eval()

    diffusion = DiffusionSchedule(config.get('diffusion_steps', 1000)).to(device)
    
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
        features = list(np.random.randn(13))
        print("Using random features")
    else:
        features = [float(x) for x in args.features.split(',')]
        print(f"Using provided features: {features}")
    
    # Generate audio
    print(f"\nGenerating ~{args.duration}s of audio...")
    audio, mel = generate_audio(
        model=model,
        diffusion=diffusion,
        tokenizer=tokenizer,
        lyrics_text=lyrics_text,
        features=features,
        device=device,
        duration_sec=args.duration
    )
    
    # Save audio
    sf.write(args.output, audio, samplerate=22050)
    print(f"Saved audio to {args.output}")
    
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
    print(f"Saved mel-spectrogram to {mel_path}")

if __name__ == "__main__":
    main()



