"""
Interactive Music Generation Script
====================================
Generate music samples from trained diffusion models using lyrics and audio features.

Usage:
    python generate_music.py                    # Interactive mode
    python generate_music.py --lyrics song.txt  # With lyrics file
    python generate_music.py --help             # Show all options
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime

from model import MultiModalDiffusion, DiffusionSchedule
from dataset import Tokenizer


FEATURE_PRESETS = {
    'pop_energetic': {
        'name': 'Pop (Energetic)',
        'values': [70, 0.2, 0.75, 200000, 0.8, 0.0, 0.15, -5.0, 0.05, 120, 0.7, 0, 1],
        'description': 'Upbeat pop song with high energy'
    },
    'ballad_slow': {
        'name': 'Ballad (Slow)',
        'values': [60, 0.6, 0.35, 250000, 0.3, 0.0, 0.1, -10.0, 0.03, 70, 0.3, 5, 0],
        'description': 'Slow emotional ballad'
    },
    'rock_heavy': {
        'name': 'Rock (Heavy)',
        'values': [65, 0.1, 0.55, 220000, 0.9, 0.0, 0.2, -4.0, 0.06, 130, 0.5, 2, 1],
        'description': 'Heavy rock with high energy'
    },
    'acoustic_mellow': {
        'name': 'Acoustic (Mellow)',
        'values': [55, 0.8, 0.45, 180000, 0.4, 0.1, 0.12, -12.0, 0.04, 95, 0.5, 7, 1],
        'description': 'Mellow acoustic song'
    },
    'edm_dance': {
        'name': 'EDM (Dance)',
        'values': [75, 0.05, 0.85, 210000, 0.95, 0.3, 0.1, -3.0, 0.07, 128, 0.8, 1, 1],
        'description': 'High-energy electronic dance'
    },
    'hiphop_beat': {
        'name': 'Hip-Hop (Beat)',
        'values': [70, 0.15, 0.8, 200000, 0.7, 0.0, 0.15, -6.0, 0.2, 90, 0.6, 4, 0],
        'description': 'Hip-hop beat with speech elements'
    },
    'jazz_smooth': {
        'name': 'Jazz (Smooth)',
        'values': [50, 0.5, 0.5, 300000, 0.4, 0.2, 0.15, -9.0, 0.04, 110, 0.6, 9, 1],
        'description': 'Smooth jazz instrumental'
    },
    'random': {
        'name': 'Random',
        'values': None,
        'description': 'Randomly generated features'
    }
}

FEATURE_NAMES = [
    'popularity', 'acousticness', 'danceability', 'duration_ms',
    'energy', 'instrumentalness', 'liveness', 'loudness',
    'speechiness', 'tempo', 'valence', 'key_numeric', 'mode_numeric'
]


def mel_to_audio(mel, sr=22050, n_fft=2048, hop_length=512):
    """Convert mel-spectrogram back to audio waveform."""
    mel = (mel + 1.0) * 40.0 - 80.0
    mel_power = librosa.db_to_power(mel)
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=64
    )
    return audio


def list_experiments(base_dir='outputs'):
    """List all available experiment directories."""
    base = Path(base_dir)
    if not base.exists():
        return []
    
    experiments = []
    for exp_dir in sorted(base.iterdir()):
        if exp_dir.is_dir() and (exp_dir / 'checkpoints').exists():
            config_file = exp_dir / 'config.json'
            tokenizer_file = exp_dir / 'tokenizer.pkl'
            if config_file.exists() and tokenizer_file.exists():
                experiments.append(exp_dir)
    return experiments


def list_checkpoints(experiment_dir):
    """List all available checkpoints in an experiment."""
    checkpoint_dir = Path(experiment_dir) / 'checkpoints'
    if not checkpoint_dir.exists():
        return []
    
    checkpoints = []
    for ckpt in sorted(checkpoint_dir.glob('*.pt')):
        checkpoints.append(ckpt)
    return checkpoints


def load_model(checkpoint_path, tokenizer_path, device):
    """Load model from checkpoint."""
    print(f"\nLoading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.load(tokenizer_path)
    
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = checkpoint['config']
    vocab_size = len(tokenizer.word2idx)
    feature_dim = 13
    
    model = MultiModalDiffusion(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        mel_bins=config.get('mel_bins', 80),
        max_frames=config.get('max_mel_frames', 512),
        hidden_dim=config.get('hidden_dim', 512),
        base_channels=config.get('base_channels', 64)
    ).to(device)
    
    state_dict = checkpoint.get('ema_state_dict', checkpoint['model_state_dict'])
    model.load_state_dict(state_dict)
    model.eval()
    
    diffusion = DiffusionSchedule(config.get('diffusion_steps', 1000)).to(device)
    
    print(f"Model loaded! (Epoch {checkpoint.get('epoch', '?')}, Val Loss: {checkpoint.get('best_val_loss', '?'):.4f})")
    
    return model, diffusion, tokenizer, config


def generate_audio(model, diffusion, tokenizer, lyrics_text, features, device, config, sampling_steps=50):
    """Generate audio from lyrics and features."""
    model.eval()
    
    max_lyrics_length = config.get('max_lyrics_length', 512)
    lyrics_tokens = tokenizer.encode(lyrics_text, max_length=max_lyrics_length)
    lyrics_tensor = torch.tensor([lyrics_tokens], dtype=torch.long).to(device)
    
    lyrics_mask = (lyrics_tensor == tokenizer.word2idx.get("<PAD>", 0))
    
    features_tensor = torch.tensor([features], dtype=torch.float32).to(device)
    
    print(f"\nGenerating with {sampling_steps} diffusion steps...")
    with torch.no_grad():
        mel_pred = model.sample(
            diffusion=diffusion,
            lyrics=lyrics_tensor,
            features=features_tensor,
            lyrics_mask=lyrics_mask,
            steps=sampling_steps
        )
    
    mel_np = mel_pred[0].cpu().numpy()
    
    sr = config.get('sr', 22050)
    hop_length = config.get('hop_length', 512)
    
    print("Converting mel-spectrogram to audio...")
    audio = mel_to_audio(mel_np, sr=sr, hop_length=hop_length)
    
    duration = len(audio) / sr
    print(f"Generated {duration:.2f} seconds of audio")
    
    return audio, mel_np, sr


def save_output(audio, mel, sr, output_dir, name_prefix):
    """Save generated audio and visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{name_prefix}_{timestamp}"
    
    audio_path = output_dir / f"{base_name}.wav"
    sf.write(str(audio_path), audio, samplerate=sr)
    print(f"Saved audio: {audio_path}")
    
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(mel, aspect='auto', origin='lower', cmap='magma')
        plt.colorbar(format='%+.1f')
        plt.title('Generated Mel-Spectrogram')
        plt.xlabel('Time Frames')
        plt.ylabel('Mel Bins')
        
        plt.subplot(1, 2, 2)
        time_axis = np.arange(len(audio)) / sr
        plt.plot(time_axis, audio, linewidth=0.5, color='#2E86AB')
        plt.title('Audio Waveform')
        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.xlim(0, time_axis[-1])
        
        plt.tight_layout()
        
        viz_path = output_dir / f"{base_name}_visualization.png"
        plt.savefig(str(viz_path), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization: {viz_path}")
    except Exception as e:
        print(f"Could not save visualization: {e}")
    
    return audio_path


def interactive_mode():
    """Run in interactive mode with menus."""
    print("\n" + "=" * 60)
    print("  MUSIC GENERATION - Interactive Mode")
    print("=" * 60)
    
    experiments = list_experiments()
    if not experiments:
        print("\nNo trained experiments found in 'outputs/' directory.")
        print("Train a model first using: python train.py")
        return
    
    print("\nAvailable Experiments:")
    print("-" * 40)
    for i, exp in enumerate(experiments, 1):
        checkpoints = list_checkpoints(exp)
        print(f"  [{i}] {exp.name} ({len(checkpoints)} checkpoints)")
    
    while True:
        try:
            choice = input(f"\nSelect experiment [1-{len(experiments)}]: ").strip()
            exp_idx = int(choice) - 1
            if 0 <= exp_idx < len(experiments):
                selected_exp = experiments[exp_idx]
                break
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")
    
    checkpoints = list_checkpoints(selected_exp)
    print(f"\nAvailable Checkpoints in {selected_exp.name}:")
    print("-" * 40)
    for i, ckpt in enumerate(checkpoints, 1):
        print(f"  [{i}] {ckpt.name}")
    
    while True:
        try:
            choice = input(f"\nSelect checkpoint [1-{len(checkpoints)}] (default: best): ").strip()
            if choice == "":
                selected_ckpt = next((c for c in checkpoints if 'best' in c.name), checkpoints[-1])
                break
            ckpt_idx = int(choice) - 1
            if 0 <= ckpt_idx < len(checkpoints):
                selected_ckpt = checkpoints[ckpt_idx]
                break
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    tokenizer_path = selected_exp / 'tokenizer.pkl'
    model, diffusion, tokenizer, config = load_model(selected_ckpt, tokenizer_path, device)
    
    print("\n" + "-" * 40)
    print("Enter Lyrics:")
    print("-" * 40)
    print("Type/paste lyrics (empty line + Enter to finish, or 'file:path.txt'):")
    
    lyrics_input = input().strip()
    if lyrics_input.startswith('file:'):
        lyrics_path = Path(lyrics_input[5:].strip())
        if lyrics_path.exists():
            lyrics_text = lyrics_path.read_text(encoding='utf-8')
            print(f"Loaded lyrics from {lyrics_path} ({len(lyrics_text)} chars)")
        else:
            print(f"File not found: {lyrics_path}")
            return
    else:
        lines = [lyrics_input]
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        lyrics_text = "\n".join(lines)
    
    if not lyrics_text.strip():
        lyrics_text = "La la la, singing a song, music plays all day long"
        print(f"Using default lyrics: {lyrics_text}")
    
    print("\n" + "-" * 40)
    print("Select Audio Style/Features:")
    print("-" * 40)
    for i, (key, preset) in enumerate(FEATURE_PRESETS.items(), 1):
        print(f"  [{i}] {preset['name']}: {preset['description']}")
    
    while True:
        try:
            choice = input(f"\nSelect style [1-{len(FEATURE_PRESETS)}]: ").strip()
            preset_idx = int(choice) - 1
            preset_keys = list(FEATURE_PRESETS.keys())
            if 0 <= preset_idx < len(preset_keys):
                selected_preset = FEATURE_PRESETS[preset_keys[preset_idx]]
                break
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")
    
    if selected_preset['values'] is None:
        features = list(np.random.rand(13))
        features[3] = 200000
        features[7] = -8.0
        features[9] = np.random.uniform(60, 140)
        print(f"Generated random features")
    else:
        features = selected_preset['values'].copy()
        print(f"Using preset: {selected_preset['name']}")
    
    while True:
        try:
            steps_input = input("\nSampling steps [10-200, default 50]: ").strip()
            if steps_input == "":
                sampling_steps = 50
                break
            sampling_steps = int(steps_input)
            if 10 <= sampling_steps <= 200:
                break
            print("Please enter a value between 10 and 200.")
        except ValueError:
            print("Please enter a number.")
    
    print("\n" + "=" * 60)
    print("  GENERATING MUSIC...")
    print("=" * 60)
    
    audio, mel, sr = generate_audio(
        model, diffusion, tokenizer, lyrics_text, features, device, config, sampling_steps
    )
    
    output_dir = selected_exp / 'generated'
    audio_path = save_output(audio, mel, sr, output_dir, 'generated')
    
    print("\n" + "=" * 60)
    print("  GENERATION COMPLETE!")
    print("=" * 60)
    print(f"\nOutput saved to: {audio_path}")
    
    try:
        play = input("\nPlay audio? [y/N]: ").strip().lower()
        if play == 'y':
            import subprocess
            subprocess.Popen(['start', '', str(audio_path)], shell=True)
    except:
        pass


def main():
    parser = argparse.ArgumentParser(
        description='Generate music from trained diffusion models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Interactive mode:
    python generate_music.py
    
  With lyrics file:
    python generate_music.py --lyrics my_song.txt --preset pop_energetic
    
  Quick generation:
    python generate_music.py --experiment experiment_4 --lyrics "Hello world" --preset random
    
Available presets: pop_energetic, ballad_slow, rock_heavy, acoustic_mellow, edm_dance, hiphop_beat, jazz_smooth, random
        """
    )
    parser.add_argument('--experiment', type=str, help='Experiment name (e.g., experiment_4)')
    parser.add_argument('--checkpoint', type=str, default='best', help='Checkpoint name (default: best)')
    parser.add_argument('--lyrics', type=str, help='Lyrics text or path to .txt file')
    parser.add_argument('--preset', type=str, choices=list(FEATURE_PRESETS.keys()), help='Feature preset')
    parser.add_argument('--features', type=str, help='Custom features (13 comma-separated values)')
    parser.add_argument('--steps', type=int, default=50, help='Sampling steps (default: 50)')
    parser.add_argument('--output', type=str, help='Output audio path')
    parser.add_argument('--device', type=str, default='auto', help='Device: auto, cpu, cuda')
    
    args = parser.parse_args()
    
    if args.experiment is None and args.lyrics is None:
        interactive_mode()
        return
    
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    if args.experiment:
        exp_dir = Path('outputs') / args.experiment
    else:
        experiments = list_experiments()
        if not experiments:
            print("No experiments found!")
            return
        exp_dir = experiments[-1]
    
    if not exp_dir.exists():
        print(f"Experiment not found: {exp_dir}")
        return
    
    checkpoints = list_checkpoints(exp_dir)
    if args.checkpoint == 'best':
        ckpt_path = next((c for c in checkpoints if 'best' in c.name), checkpoints[-1])
    elif args.checkpoint == 'latest':
        ckpt_path = next((c for c in checkpoints if 'latest' in c.name), checkpoints[-1])
    else:
        ckpt_path = exp_dir / 'checkpoints' / args.checkpoint
    
    tokenizer_path = exp_dir / 'tokenizer.pkl'
    model, diffusion, tokenizer, config = load_model(ckpt_path, tokenizer_path, device)
    
    if args.lyrics:
        lyrics_path = Path(args.lyrics)
        if lyrics_path.exists():
            lyrics_text = lyrics_path.read_text(encoding='utf-8')
        else:
            lyrics_text = args.lyrics
    else:
        lyrics_text = "Music fills the air tonight, stars are shining bright"
    
    if args.features:
        features = [float(x) for x in args.features.split(',')]
    elif args.preset:
        preset = FEATURE_PRESETS[args.preset]
        if preset['values'] is None:
            features = list(np.random.rand(13))
            features[3] = 200000
            features[7] = -8.0
        else:
            features = preset['values']
    else:
        features = FEATURE_PRESETS['pop_energetic']['values']
    
    audio, mel, sr = generate_audio(
        model, diffusion, tokenizer, lyrics_text, features, device, config, args.steps
    )
    
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio, samplerate=sr)
        print(f"Saved: {output_path}")
    else:
        output_dir = exp_dir / 'generated'
        save_output(audio, mel, sr, output_dir, 'generated')


if __name__ == "__main__":
    main()

