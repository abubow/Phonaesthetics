"""
Inference module for enhanced popularity prediction.

Provides easy-to-use interface for predicting song popularity
from audio files, lyrics, genre, and optional metadata.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np

import torch
import torch.nn.functional as F

from model import PopularityPredictionModel, count_parameters
from dataset import Tokenizer, AudioProcessor, GenreEncoder


class PopularityPredictor:
    """
    High-level interface for popularity prediction.
    
    Loads a trained model and provides methods for predicting
    popularity of songs given audio, lyrics, and genre.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        tokenizer_path: Optional[str] = None,
        genre_encoder_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize predictor with trained model.
        
        Args:
            checkpoint_path: Path to model checkpoint (.pt file)
            tokenizer_path: Path to tokenizer (.pkl file), if None infers from checkpoint dir
            genre_encoder_path: Path to genre encoder (.pkl file), if None infers from checkpoint dir
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        checkpoint_path = Path(checkpoint_path)
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.config = checkpoint['config']
        
        # Load tokenizer
        if tokenizer_path is None:
            tokenizer_path = checkpoint_path.parent.parent / 'tokenizer.pkl'
        
        print(f"Loading tokenizer from {tokenizer_path}...")
        self.tokenizer = Tokenizer.load(str(tokenizer_path))
        
        # Load genre encoder
        if genre_encoder_path is None:
            genre_encoder_path = checkpoint_path.parent.parent / 'genre_encoder.pkl'
        
        print(f"Loading genre encoder from {genre_encoder_path}...")
        self.genre_encoder = GenreEncoder.load(str(genre_encoder_path))
        
        # Initialize audio processor
        self.audio_processor = AudioProcessor(
            sr=self.config.get('sr', 22050),
            n_mels=self.config.get('mel_bins', 128),
            max_duration=30.0
        )
        
        # Build model
        self.model = PopularityPredictionModel(
            vocab_size=len(self.tokenizer.word2idx),
            feature_dim=self.config.get('feature_dim', 13),
            num_genres=len(self.genre_encoder),
            mel_bins=self.config.get('mel_bins', 128),
            hidden_dim=self.config['hidden_dim'],
            num_layers=self.config.get('num_layers', 4),
            num_heads=self.config.get('num_heads', 8),
            dropout=0.0,  # No dropout during inference
            max_seq_len=self.config['max_lyrics_length'],
            use_augmentation=False  # No augmentation during inference
        ).to(self.device)
        
        # Load weights (prefer EMA if available)
        if 'ema_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['ema_state_dict'])
            print("Loaded EMA weights")
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("Loaded model weights")
        
        self.model.eval()
        print(f"Model loaded with {count_parameters(self.model):,} parameters")
        
        # Load normalization stats
        self._load_normalization_stats(checkpoint)
        
        # Max frames for mel spectrogram
        self.max_mel_frames = self.config.get('max_mel_frames', 512)
        self.max_lyrics_length = self.config.get('max_lyrics_length', 256)
    
    def _load_normalization_stats(self, checkpoint: Dict) -> None:
        """Load normalization statistics from checkpoint."""
        if 'normalization' in checkpoint:
            norm = checkpoint['normalization']
            self.popularity_mean = norm.get('popularity_mean', 50.0)
            self.popularity_std = norm.get('popularity_std', 25.0)
            self.feature_mean = np.array(norm.get('feature_mean', [0.0] * 13))
            self.feature_std = np.array(norm.get('feature_std', [1.0] * 13))
        else:
            self.popularity_mean = 50.0
            self.popularity_std = 25.0
            self.feature_mean = np.zeros(13)
            self.feature_std = np.ones(13)
    
    def _prepare_mel(self, audio_path: str) -> torch.Tensor:
        """Prepare mel spectrogram from audio file."""
        mel = self.audio_processor.process(audio_path)
        
        if mel is None:
            mel = np.full((self.audio_processor.n_mels, self.max_mel_frames), -1.0, dtype=np.float32)
        else:
            if mel.shape[1] < self.max_mel_frames:
                pad_width = self.max_mel_frames - mel.shape[1]
                mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=-1.0)
            else:
                mel = mel[:, :self.max_mel_frames]
        
        return torch.tensor(mel, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    def _prepare_lyrics(self, lyrics: str) -> tuple:
        """Prepare lyrics tokens and mask."""
        tokens = self.tokenizer.encode(lyrics, max_length=self.max_lyrics_length)
        tokens_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        mask = (tokens_tensor == self.tokenizer.word2idx["<PAD>"])
        return tokens_tensor, mask
    
    def _prepare_genre(self, genre: str) -> torch.Tensor:
        """Prepare genre index."""
        genre_idx = self.genre_encoder.encode(genre)
        return torch.tensor([genre_idx], dtype=torch.long).to(self.device)
    
    def _prepare_features(self, features: Optional[Dict[str, float]] = None) -> torch.Tensor:
        """Prepare structured features."""
        feature_names = [
            'acousticness', 'danceability', 'duration_ms', 'energy',
            'instrumentalness', 'liveness', 'loudness', 'speechiness',
            'tempo', 'valence', 'key_numeric', 'mode_numeric', 'time_signature_numeric'
        ]
        
        if features is None:
            feature_values = np.zeros(len(feature_names))
        else:
            feature_values = np.array([features.get(name, 0.0) for name in feature_names])
        
        feature_values = (feature_values - self.feature_mean) / self.feature_std
        
        return torch.tensor(feature_values, dtype=torch.float32).unsqueeze(0).to(self.device)
    
    @torch.no_grad()
    def predict(
        self,
        audio_path: str,
        lyrics: str = "",
        genre: str = "unknown",
        features: Optional[Dict[str, float]] = None,
        return_details: bool = False
    ) -> Union[float, Dict]:
        """
        Predict popularity of a song.
        
        Args:
            audio_path: Path to audio file (.wav, .mp3, etc.)
            lyrics: Song lyrics text
            genre: Genre of the song
            features: Optional dict of audio features (tempo, energy, etc.)
            return_details: If True, return detailed results including uncertainty
        
        Returns:
            If return_details is False: predicted popularity (0-100)
            If return_details is True: dict with popularity, uncertainty, and features
        """
        # Prepare inputs
        mel = self._prepare_mel(audio_path)
        lyrics_tokens, lyrics_mask = self._prepare_lyrics(lyrics)
        genre_idx = self._prepare_genre(genre)
        features_tensor = self._prepare_features(features)
        
        # Forward pass
        outputs = self.model(mel, lyrics_tokens, features_tensor, genre_idx, lyrics_mask)
        
        # Denormalize prediction
        popularity_normalized = outputs['popularity'].cpu().numpy()[0, 0]
        popularity = popularity_normalized * self.popularity_std + self.popularity_mean
        popularity = np.clip(popularity, 0, 100)
        
        # Get uncertainty
        uncertainty = outputs['uncertainty'].cpu().numpy()[0, 0]
        uncertainty_denorm = np.sqrt(uncertainty) * self.popularity_std
        
        if return_details:
            return {
                'popularity': float(popularity),
                'uncertainty': float(uncertainty_denorm),
                'confidence_interval': (
                    float(max(0, popularity - 2 * uncertainty_denorm)),
                    float(min(100, popularity + 2 * uncertainty_denorm))
                ),
                'genre': genre,
                'audio_embedding': outputs['audio_features'].cpu().numpy()[0],
                'text_embedding': outputs['text_features'].cpu().numpy()[0],
                'genre_embedding': outputs['genre_features'].cpu().numpy()[0],
                'fused_embedding': outputs['fused_features'].cpu().numpy()[0]
            }
        
        return float(popularity)
    
    @torch.no_grad()
    def predict_batch(
        self,
        samples: List[Dict],
        batch_size: int = 16
    ) -> List[Dict]:
        """
        Predict popularity for multiple songs.
        
        Args:
            samples: List of dicts with 'audio_path', 'lyrics', 'genre', and optional 'features'
            batch_size: Batch size for processing
        
        Returns:
            List of prediction dicts
        """
        results = []
        
        for i in range(0, len(samples), batch_size):
            batch_samples = samples[i:i + batch_size]
            
            # Prepare batch
            mels = []
            lyrics_tokens = []
            lyrics_masks = []
            features_tensors = []
            genre_indices = []
            
            for sample in batch_samples:
                mel = self._prepare_mel(sample['audio_path'])
                tokens, mask = self._prepare_lyrics(sample.get('lyrics', ''))
                features = self._prepare_features(sample.get('features'))
                genre = self._prepare_genre(sample.get('genre', 'unknown'))
                
                mels.append(mel)
                lyrics_tokens.append(tokens)
                lyrics_masks.append(mask)
                features_tensors.append(features)
                genre_indices.append(genre)
            
            # Stack into batches
            mel_batch = torch.cat(mels, dim=0)
            lyrics_batch = torch.cat(lyrics_tokens, dim=0)
            mask_batch = torch.cat(lyrics_masks, dim=0)
            features_batch = torch.cat(features_tensors, dim=0)
            genre_batch = torch.cat(genre_indices, dim=0)
            
            # Forward pass
            outputs = self.model(mel_batch, lyrics_batch, features_batch, genre_batch, mask_batch)
            
            # Process outputs
            for j in range(len(batch_samples)):
                popularity_norm = outputs['popularity'][j, 0].cpu().numpy()
                popularity = float(popularity_norm * self.popularity_std + self.popularity_mean)
                popularity = np.clip(popularity, 0, 100)
                
                uncertainty = outputs['uncertainty'][j, 0].cpu().numpy()
                uncertainty_denorm = float(np.sqrt(uncertainty) * self.popularity_std)
                
                results.append({
                    'popularity': popularity,
                    'uncertainty': uncertainty_denorm,
                    'confidence_interval': (
                        max(0, popularity - 2 * uncertainty_denorm),
                        min(100, popularity + 2 * uncertainty_denorm)
                    )
                })
        
        return results
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get learned feature importance scores."""
        feature_names = [
            'acousticness', 'danceability', 'duration_ms', 'energy',
            'instrumentalness', 'liveness', 'loudness', 'speechiness',
            'tempo', 'valence', 'key_numeric', 'mode_numeric', 'time_signature_numeric'
        ]
        
        importance = self.model.get_feature_importance().cpu().numpy()
        
        return {name: float(score) for name, score in zip(feature_names, importance)}
    
    def get_available_genres(self) -> List[str]:
        """Get list of known genres."""
        return list(self.genre_encoder.genre2idx.keys())
    
    def explain_prediction(
        self,
        audio_path: str,
        lyrics: str = "",
        genre: str = "unknown",
        features: Optional[Dict[str, float]] = None
    ) -> Dict:
        """
        Get detailed explanation of a prediction.
        
        Returns analysis of how different modalities contributed
        to the final prediction.
        """
        result = self.predict(audio_path, lyrics, genre, features, return_details=True)
        
        # Get feature importance
        feature_importance = self.get_feature_importance()
        
        # Analyze lyrics
        words = lyrics.lower().split()[:20]
        
        explanation = {
            'prediction': {
                'popularity': result['popularity'],
                'uncertainty': result['uncertainty'],
                'confidence_interval': result['confidence_interval']
            },
            'genre': genre,
            'feature_importance': feature_importance,
            'top_features': sorted(
                feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5],
            'lyrics_preview': ' '.join(words) + ('...' if len(words) == 20 else ''),
            'modality_contributions': {
                'audio': float(np.linalg.norm(result['audio_embedding'])),
                'lyrics': float(np.linalg.norm(result['text_embedding'])),
                'genre': float(np.linalg.norm(result['genre_embedding'])),
                'fused': float(np.linalg.norm(result['fused_embedding']))
            }
        }
        
        return explanation


def main():
    parser = argparse.ArgumentParser(description='Predict song popularity')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--audio', type=str, required=True,
                        help='Path to audio file')
    parser.add_argument('--lyrics', type=str, default='',
                        help='Path to lyrics file or lyrics text')
    parser.add_argument('--genre', type=str, default='unknown',
                        help='Genre of the song')
    parser.add_argument('--features', type=str, default=None,
                        help='JSON file with audio features')
    parser.add_argument('--tokenizer', type=str, default=None,
                        help='Path to tokenizer file')
    parser.add_argument('--genre_encoder', type=str, default=None,
                        help='Path to genre encoder file')
    parser.add_argument('--explain', action='store_true',
                        help='Show detailed explanation')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for results')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = PopularityPredictor(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        genre_encoder_path=args.genre_encoder
    )
    
    # Load lyrics
    lyrics = args.lyrics
    if args.lyrics and Path(args.lyrics).exists():
        with open(args.lyrics, 'r', encoding='utf-8') as f:
            lyrics = f.read()
    
    # Load features if provided
    features = None
    if args.features:
        with open(args.features, 'r') as f:
            features = json.load(f)
    
    # Make prediction
    if args.explain:
        result = predictor.explain_prediction(args.audio, lyrics, args.genre, features)
        
        print("\n" + "=" * 60)
        print("POPULARITY PREDICTION EXPLANATION")
        print("=" * 60)
        
        print(f"\nPrediction:")
        print(f"   Popularity Score: {result['prediction']['popularity']:.1f}/100")
        print(f"   Uncertainty: ±{result['prediction']['uncertainty']:.1f}")
        print(f"   95% Confidence: [{result['prediction']['confidence_interval'][0]:.1f}, "
              f"{result['prediction']['confidence_interval'][1]:.1f}]")
        
        print(f"\nGenre: {result['genre']}")
        
        print(f"\nTop Contributing Features:")
        for name, score in result['top_features']:
            print(f"   {name}: {score:.4f}")
        
        print(f"\n📝 Lyrics Preview:")
        print(f"   {result['lyrics_preview']}")
        
        print(f"\n🔊 Modality Contributions:")
        for modality, value in result['modality_contributions'].items():
            print(f"   {modality}: {value:.4f}")
        
        full_result = result
    else:
        result = predictor.predict(args.audio, lyrics, args.genre, features, return_details=True)
        
        print("\n" + "=" * 60)
        print("POPULARITY PREDICTION")
        print("=" * 60)
        print(f"\nPopularity Score: {result['popularity']:.1f}/100")
        print(f"Genre: {result['genre']}")
        print(f"📉 Uncertainty: ±{result['uncertainty']:.1f}")
        print(f"📈 95% Confidence: [{result['confidence_interval'][0]:.1f}, "
              f"{result['confidence_interval'][1]:.1f}]")
        
        full_result = result
    
    # Save to file if requested
    if args.output:
        output_data = {}
        for key, value in full_result.items():
            if isinstance(value, np.ndarray):
                output_data[key] = value.tolist()
            elif isinstance(value, dict):
                output_data[key] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in value.items()
                }
            else:
                output_data[key] = value
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()
