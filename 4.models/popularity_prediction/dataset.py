"""
Dataset module for popularity prediction (Enhanced).

Handles loading and preprocessing of:
- Audio files -> Mel-spectrograms with optional augmentation
- Lyrics -> Tokenized sequences
- Structured features -> Normalized vectors
- Genre -> Categorical encoding
- Popularity scores -> Targets
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
from collections import Counter
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
import random
warnings.filterwarnings('ignore')


class Tokenizer:
    """
    Simple word-level tokenizer for lyrics processing.
    Supports vocabulary building, encoding, and decoding.
    """
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<START>", 3: "<END>"}
        self.next_idx = 4
        self.word_counts = Counter()
    
    def build_vocab(self, texts: List[str]) -> None:
        """Build vocabulary from a list of texts."""
        self.word_counts = Counter()
        for text in texts:
            words = self._tokenize(text)
            self.word_counts.update(words)
        
        # Add most common words to vocabulary
        for word, _ in self.word_counts.most_common(self.vocab_size - 4):
            if word not in self.word2idx:
                self.word2idx[word] = self.next_idx
                self.idx2word[self.next_idx] = word
                self.next_idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx)}")
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        text = text.lower()
        text = ''.join(c if c.isalnum() or c in ' \n' else ' ' for c in text)
        words = text.split()
        return words
    
    def encode(self, text: str, max_length: Optional[int] = None) -> List[int]:
        """Encode text to token indices."""
        words = self._tokenize(text)
        tokens = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in words]
        
        if max_length is not None:
            if len(tokens) < max_length:
                tokens = tokens + [self.word2idx["<PAD>"]] * (max_length - len(tokens))
            else:
                tokens = tokens[:max_length]
        
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token indices back to text."""
        words = [self.idx2word.get(idx, "<UNK>") for idx in tokens 
                 if idx != self.word2idx["<PAD>"]]
        return " ".join(words)
    
    def save(self, path: str) -> None:
        """Save tokenizer to file."""
        with open(path, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'vocab_size': self.vocab_size,
                'word_counts': dict(self.word_counts)
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'Tokenizer':
        """Load tokenizer from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        tokenizer = cls(vocab_size=data['vocab_size'])
        tokenizer.word2idx = data['word2idx']
        tokenizer.idx2word = data['idx2word']
        tokenizer.next_idx = max(data['idx2word'].keys()) + 1
        tokenizer.word_counts = Counter(data.get('word_counts', {}))
        return tokenizer


class AudioProcessor:
    """
    Audio processing utilities for mel-spectrogram extraction.
    """
    
    def __init__(
        self,
        sr: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        fmax: int = 8000,
        max_duration: float = 30.0
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmax = fmax
        self.max_duration = max_duration
        self.max_samples = int(max_duration * sr)
    
    def load_audio(self, path: str) -> Optional[np.ndarray]:
        """Load audio file and trim/pad to max duration."""
        try:
            audio, _ = librosa.load(path, sr=self.sr, mono=True)
            
            # Trim or pad
            if len(audio) > self.max_samples:
                # Take middle section
                start = (len(audio) - self.max_samples) // 2
                audio = audio[start:start + self.max_samples]
            elif len(audio) < self.max_samples:
                # Pad with zeros
                audio = np.pad(audio, (0, self.max_samples - len(audio)))
            
            return audio
        except Exception as e:
            print(f"Error loading audio {path}: {e}")
            return None
    
    def extract_mel(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel-spectrogram from audio."""
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmax=self.fmax
        )
        
        # Convert to log scale
        mel = librosa.power_to_db(mel, ref=np.max)
        
        # Normalize to [-1, 1]
        mel = np.clip(mel, -80, 0)
        mel = (mel + 80) / 40.0 - 1.0
        
        return mel
    
    def process(self, path: str) -> Optional[np.ndarray]:
        """Load audio and extract mel-spectrogram."""
        audio = self.load_audio(path)
        if audio is None:
            return None
        return self.extract_mel(audio)


class GenreEncoder:
    """Encode genre strings to indices."""
    
    def __init__(self):
        self.genre2idx = {'<UNK>': 0}
        self.idx2genre = {0: '<UNK>'}
        self.next_idx = 1
    
    def fit(self, genres: List[str]) -> None:
        """Build genre vocabulary."""
        unique_genres = sorted(set(genres))
        for genre in unique_genres:
            if genre not in self.genre2idx:
                self.genre2idx[genre] = self.next_idx
                self.idx2genre[self.next_idx] = genre
                self.next_idx += 1
        print(f"Number of genres: {len(self.genre2idx)}")
    
    def encode(self, genre: str) -> int:
        """Encode genre string to index."""
        return self.genre2idx.get(genre, 0)
    
    def decode(self, idx: int) -> str:
        """Decode index to genre string."""
        return self.idx2genre.get(idx, '<UNK>')
    
    def __len__(self) -> int:
        return len(self.genre2idx)
    
    def save(self, path: str) -> None:
        """Save encoder to file."""
        with open(path, 'wb') as f:
            pickle.dump({
                'genre2idx': self.genre2idx,
                'idx2genre': self.idx2genre
            }, f)
    
    @classmethod
    def load(cls, path: str) -> 'GenreEncoder':
        """Load encoder from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        encoder = cls()
        encoder.genre2idx = data['genre2idx']
        encoder.idx2genre = data['idx2genre']
        encoder.next_idx = max(data['idx2genre'].keys()) + 1
        return encoder


class PopularityDataset(Dataset):
    """
    Enhanced dataset for popularity prediction.
    Now includes genre encoding and optional augmentation.
    """
    
    # Audio features to use (excludes popularity which is target)
    AUDIO_FEATURE_COLS = [
        'acousticness', 'danceability', 'duration_ms', 'energy',
        'instrumentalness', 'liveness', 'loudness', 'speechiness',
        'tempo', 'valence', 'key_numeric', 'mode_numeric', 'time_signature_numeric'
    ]
    
    def __init__(
        self,
        csv_path: str,
        tokenizer: Optional[Tokenizer] = None,
        genre_encoder: Optional[GenreEncoder] = None,
        audio_processor: Optional[AudioProcessor] = None,
        max_lyrics_length: int = 256,
        max_mel_frames: int = 512,
        normalize_features: bool = True,
        normalize_target: bool = True,
        cache_mel: bool = False,
        augment_audio: bool = False
    ):
        self.csv_path = csv_path
        self.max_lyrics_length = max_lyrics_length
        self.max_mel_frames = max_mel_frames
        self.normalize_target = normalize_target
        self.cache_mel = cache_mel
        self.augment_audio = augment_audio
        
        # Load dataframe
        print(f"Loading dataset from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        print(f"Loaded {len(self.df)} samples")
        
        # Preprocess features
        self._preprocess_features()
        
        # Get feature columns that exist
        self.feature_cols = [col for col in self.AUDIO_FEATURE_COLS if col in self.df.columns]
        print(f"Using {len(self.feature_cols)} features: {self.feature_cols}")
        
        # Normalize features
        if normalize_features:
            self.feature_mean = self.df[self.feature_cols].mean().values.astype(np.float32)
            self.feature_std = self.df[self.feature_cols].std().values.astype(np.float32)
            self.feature_std[self.feature_std == 0] = 1.0
        else:
            self.feature_mean = np.zeros(len(self.feature_cols), dtype=np.float32)
            self.feature_std = np.ones(len(self.feature_cols), dtype=np.float32)
        
        # Normalize target (popularity)
        if normalize_target:
            self.popularity_mean = self.df['popularity'].mean()
            self.popularity_std = self.df['popularity'].std()
            if self.popularity_std == 0:
                self.popularity_std = 1.0
        else:
            self.popularity_mean = 0.0
            self.popularity_std = 1.0
        
        # Initialize audio processor
        self.audio_processor = audio_processor or AudioProcessor()
        
        # Initialize or build tokenizer
        if tokenizer is None:
            print("Building tokenizer from lyrics...")
            self.tokenizer = Tokenizer(vocab_size=10000)
            lyrics_texts = self._load_all_lyrics()
            self.tokenizer.build_vocab(lyrics_texts)
        else:
            self.tokenizer = tokenizer
        
        # Initialize or build genre encoder
        if genre_encoder is None:
            print("Building genre encoder...")
            self.genre_encoder = GenreEncoder()
            if 'genre' in self.df.columns:
                self.genre_encoder.fit(self.df['genre'].tolist())
            else:
                self.genre_encoder.fit(['unknown'])
        else:
            self.genre_encoder = genre_encoder
        
        # Mel spectrogram cache
        self._mel_cache = {} if cache_mel else None
        
        print(f"Dataset ready with {len(self)} samples")
    
    def _preprocess_features(self) -> None:
        """Convert string features to numeric."""
        # Key mapping
        key_mapping = {
            'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
            'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
        }
        
        if 'key' in self.df.columns:
            self.df['key_numeric'] = self.df['key'].map(key_mapping).fillna(0).astype(np.float32)
        else:
            self.df['key_numeric'] = 0.0
        
        if 'mode' in self.df.columns:
            self.df['mode_numeric'] = (self.df['mode'] == 'Major').astype(np.float32)
        else:
            self.df['mode_numeric'] = 0.0
        
        if 'time_signature' in self.df.columns:
            self.df['time_signature_numeric'] = (
                self.df['time_signature']
                .str.split('/')
                .str[0]
                .astype(float)
                .fillna(4.0)
            )
        else:
            self.df['time_signature_numeric'] = 4.0
    
    def _load_all_lyrics(self) -> List[str]:
        """Load all lyrics for vocabulary building."""
        lyrics_texts = []
        for lyrics_path in self.df['lyrics_path']:
            try:
                with open(lyrics_path, 'r', encoding='utf-8') as f:
                    lyrics_texts.append(f.read())
            except:
                lyrics_texts.append("")
        return lyrics_texts
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        
        # Load and process mel-spectrogram
        if self._mel_cache is not None and idx in self._mel_cache:
            mel = self._mel_cache[idx]
        else:
            mel = self.audio_processor.process(row['audio_path'])
            if mel is None:
                mel = np.full((self.audio_processor.n_mels, self.max_mel_frames), -1.0, dtype=np.float32)
            else:
                # Ensure correct number of frames
                if mel.shape[1] < self.max_mel_frames:
                    pad_width = self.max_mel_frames - mel.shape[1]
                    mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=-1.0)
                else:
                    mel = mel[:, :self.max_mel_frames]
            
            if self._mel_cache is not None:
                self._mel_cache[idx] = mel
        
        mel_tensor = torch.tensor(mel, dtype=torch.float32)
        
        # Load and tokenize lyrics
        try:
            with open(row['lyrics_path'], 'r', encoding='utf-8') as f:
                lyrics_text = f.read()
        except:
            lyrics_text = ""
        
        lyrics_tokens = self.tokenizer.encode(lyrics_text, max_length=self.max_lyrics_length)
        lyrics_tensor = torch.tensor(lyrics_tokens, dtype=torch.long)
        lyrics_mask = (lyrics_tensor == self.tokenizer.word2idx["<PAD>"])
        
        # Extract and normalize features
        features = row[self.feature_cols].values.astype(np.float32)
        features = (features - self.feature_mean) / self.feature_std
        features_tensor = torch.tensor(features, dtype=torch.float32)
        
        # Encode genre
        genre = row.get('genre', 'unknown')
        genre_idx = self.genre_encoder.encode(genre)
        genre_tensor = torch.tensor(genre_idx, dtype=torch.long)
        
        # Get and normalize popularity target
        popularity = row['popularity']
        if self.normalize_target:
            popularity = (popularity - self.popularity_mean) / self.popularity_std
        popularity_tensor = torch.tensor([popularity], dtype=torch.float32)
        
        return {
            'mel': mel_tensor,
            'lyrics': lyrics_tensor,
            'lyrics_mask': lyrics_mask,
            'features': features_tensor,
            'genre_idx': genre_tensor,
            'popularity': popularity_tensor,
            'track_id': row['track_id'],
            'track_name': row.get('track_name', ''),
            'artist_name': row.get('artist_name', ''),
            'genre': genre
        }
    
    def denormalize_popularity(self, normalized: torch.Tensor) -> torch.Tensor:
        """Convert normalized popularity back to original scale."""
        return normalized * self.popularity_std + self.popularity_mean
    
    def get_feature_names(self) -> List[str]:
        """Return list of feature column names."""
        return self.feature_cols.copy()
    
    def get_num_genres(self) -> int:
        """Return number of genres."""
        return len(self.genre_encoder)
    
    def get_statistics(self) -> Dict:
        """Return dataset statistics."""
        return {
            'num_samples': len(self.df),
            'num_features': len(self.feature_cols),
            'num_genres': len(self.genre_encoder),
            'vocab_size': len(self.tokenizer.word2idx),
            'popularity_mean': float(self.df['popularity'].mean()),
            'popularity_std': float(self.df['popularity'].std()),
            'popularity_min': float(self.df['popularity'].min()),
            'popularity_max': float(self.df['popularity'].max()),
            'genres': self.df['genre'].value_counts().to_dict() if 'genre' in self.df.columns else {}
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for DataLoader."""
    return {
        'mel': torch.stack([item['mel'] for item in batch]),
        'lyrics': torch.stack([item['lyrics'] for item in batch]),
        'lyrics_mask': torch.stack([item['lyrics_mask'] for item in batch]),
        'features': torch.stack([item['features'] for item in batch]),
        'genre_idx': torch.stack([item['genre_idx'] for item in batch]),
        'popularity': torch.stack([item['popularity'] for item in batch]),
        'track_ids': [item['track_id'] for item in batch],
        'track_names': [item['track_name'] for item in batch],
        'artist_names': [item['artist_name'] for item in batch],
        'genres': [item['genre'] for item in batch]
    }


def create_data_loaders(
    csv_path: str,
    batch_size: int = 16,
    train_split: float = 0.8,
    val_split: float = 0.1,
    num_workers: int = 4,
    max_lyrics_length: int = 256,
    max_mel_frames: int = 512,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, PopularityDataset]:
    """
    Create train, validation, and test data loaders.
    
    Returns:
        train_loader, val_loader, test_loader, full_dataset
    """
    # Create full dataset
    full_dataset = PopularityDataset(
        csv_path=csv_path,
        max_lyrics_length=max_lyrics_length,
        max_mel_frames=max_mel_frames
    )
    
    # Split dataset
    n_total = len(full_dataset)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    n_test = n_total - n_train - n_val
    
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )
    
    print(f"Dataset splits: train={n_train}, val={n_val}, test={n_test}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, full_dataset


if __name__ == "__main__":
    # Test dataset
    csv_path = "../../0.dataset/processed/csv/final_verified_full_features.csv"
    
    print("Creating dataset...")
    dataset = PopularityDataset(
        csv_path=csv_path,
        max_lyrics_length=128,
        max_mel_frames=256
    )
    
    print(f"\nDataset statistics:")
    stats = dataset.get_statistics()
    for key, value in stats.items():
        if key != 'genres':
            print(f"  {key}: {value}")
    
    print(f"\nGenre distribution:")
    for genre, count in list(stats['genres'].items())[:10]:
        print(f"  {genre}: {count}")
    
    # Test loading one sample
    print("\nTesting data loading...")
    sample = dataset[0]
    
    print(f"\nSample shapes:")
    print(f"  Mel: {sample['mel'].shape}")
    print(f"  Lyrics: {sample['lyrics'].shape}")
    print(f"  Lyrics mask: {sample['lyrics_mask'].shape}")
    print(f"  Features: {sample['features'].shape}")
    print(f"  Genre idx: {sample['genre_idx']}")
    print(f"  Popularity: {sample['popularity'].shape}")
    
    print(f"\nSample info:")
    print(f"  Track: {sample['track_name']} by {sample['artist_name']}")
    print(f"  Genre: {sample['genre']}")
    print(f"  Popularity (normalized): {sample['popularity'].item():.4f}")
    print(f"  Popularity (original): {dataset.denormalize_popularity(sample['popularity']).item():.2f}")
    
    # Test data loader
    print("\nTesting DataLoader...")
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))
    
    print(f"\nBatch shapes:")
    print(f"  Mel: {batch['mel'].shape}")
    print(f"  Lyrics: {batch['lyrics'].shape}")
    print(f"  Features: {batch['features'].shape}")
    print(f"  Genre idx: {batch['genre_idx'].shape}")
    print(f"  Popularity: {batch['popularity'].shape}")
    
    print("\nDataset test passed!")
