"""
Dataset for multi-modal audio generation.
"""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from collections import Counter
import pickle

class Tokenizer:
    """Simple word-level tokenizer for lyrics"""
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}
        self.idx2word = {0: "<PAD>", 1: "<UNK>", 2: "<START>", 3: "<END>"}
        self.next_idx = 4
    
    def build_vocab(self, texts):
        """Build vocabulary from list of texts"""
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Add most common words
        for word, _ in word_counts.most_common(self.vocab_size - 4):
            if word not in self.word2idx:
                self.word2idx[word] = self.next_idx
                self.idx2word[self.next_idx] = word
                self.next_idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx)}")
    
    def encode(self, text, max_length=None):
        """Convert text to token IDs"""
        words = text.lower().split()
        tokens = [self.word2idx.get(word, self.word2idx["<UNK>"]) for word in words]
        
        if max_length is not None:
            if len(tokens) < max_length:
                tokens = tokens + [self.word2idx["<PAD>"]] * (max_length - len(tokens))
            else:
                tokens = tokens[:max_length]
        
        return tokens
    
    def decode(self, tokens):
        """Convert token IDs back to text"""
        words = [self.idx2word.get(idx, "<UNK>") for idx in tokens if idx != self.word2idx["<PAD>"]]
        return " ".join(words)
    
    def save(self, path):
        """Save tokenizer"""
        with open(path, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'vocab_size': self.vocab_size
            }, f)
    
    @classmethod
    def load(cls, path):
        """Load tokenizer"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        tokenizer = cls(vocab_size=data['vocab_size'])
        tokenizer.word2idx = data['word2idx']
        tokenizer.idx2word = data['idx2word']
        tokenizer.next_idx = max(data['idx2word'].keys()) + 1
        return tokenizer

class MusicDataset(Dataset):
    """
    Multi-modal music dataset.
    Returns: lyrics (tokenized), features (normalized), mel-spectrogram (target)
    """
    def __init__(
        self,
        csv_path,
        tokenizer=None,
        max_lyrics_length=256,
        mel_bins=80,
        max_mel_frames=512,
        sr=22050,
        n_fft=2048,
        hop_length=512,
        normalize_features=True
    ):
        self.df = pd.read_csv(csv_path)
        self.max_lyrics_length = max_lyrics_length
        self.mel_bins = mel_bins
        self.max_mel_frames = max_mel_frames
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        # Convert string columns to numeric
        self._convert_string_features()
        
        # Feature columns (all except metadata and paths)
        self.feature_cols = [
            'popularity', 'acousticness', 'danceability', 'duration_ms',
            'energy', 'instrumentalness', 'liveness', 'loudness',
            'speechiness', 'tempo', 'valence', 'key_numeric', 'mode_numeric'
        ]
        
        # Normalize features
        if normalize_features:
            self.feature_mean = self.df[self.feature_cols].mean().values
            self.feature_std = self.df[self.feature_cols].std().values
            self.feature_std[self.feature_std == 0] = 1  # Avoid division by zero
        else:
            self.feature_mean = np.zeros(len(self.feature_cols))
            self.feature_std = np.ones(len(self.feature_cols))
        
        # Build or load tokenizer
        if tokenizer is None:
            print("Building tokenizer...")
            self.tokenizer = Tokenizer(vocab_size=10000)
            all_lyrics = []
            for lyrics_path in self.df['lyrics_path']:
                try:
                    with open(lyrics_path, 'r', encoding='utf-8') as f:
                        all_lyrics.append(f.read())
                except:
                    all_lyrics.append("")
            self.tokenizer.build_vocab(all_lyrics)
        else:
            self.tokenizer = tokenizer
        
        print(f"Dataset size: {len(self.df)}")
    
    def _convert_string_features(self):
        """Convert string features to numeric values"""
        # Convert key to numeric (C=0, C#=1, D=2, D#=3, E=4, F=5, F#=6, G=7, G#=8, A=9, A#=10, B=11)
        key_mapping = {
            'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5,
            'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11
        }
        if 'key' in self.df.columns:
            self.df['key_numeric'] = self.df['key'].map(key_mapping).fillna(0).astype(np.float32)
        else:
            self.df['key_numeric'] = 0
        
        # Convert mode to numeric (Major=1, Minor=0)
        if 'mode' in self.df.columns:
            self.df['mode_numeric'] = (self.df['mode'] == 'Major').astype(np.float32)
        else:
            self.df['mode_numeric'] = 0
        
        # Convert time_signature to numeric (extract first number, e.g., '4/4' -> 4)
        if 'time_signature' in self.df.columns:
            self.df['time_signature_numeric'] = self.df['time_signature'].str.split('/').str[0].astype(float)
        else:
            self.df['time_signature_numeric'] = 4
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load lyrics
        try:
            with open(row['lyrics_path'], 'r', encoding='utf-8') as f:
                lyrics_text = f.read()
        except:
            lyrics_text = ""
        
        # Tokenize lyrics
        lyrics_tokens = self.tokenizer.encode(lyrics_text, max_length=self.max_lyrics_length)
        lyrics_tensor = torch.tensor(lyrics_tokens, dtype=torch.long)
        
        # Create attention mask (1 for real tokens, 0 for padding)
        lyrics_mask = (lyrics_tensor == self.tokenizer.word2idx["<PAD>"])
        
        # Get features
        features = row[self.feature_cols].values.astype(np.float32)
        features = (features - self.feature_mean) / self.feature_std
        features_tensor = torch.tensor(features, dtype=torch.float32)
        
        # Load audio and convert to mel-spectrogram
        try:
            audio, _ = librosa.load(row['audio_path'], sr=self.sr, mono=True)
            
            # Compute mel-spectrogram
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sr,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.mel_bins,
                fmax=8000
            )
            
            # Convert to log scale
            mel = librosa.power_to_db(mel, ref=np.max)
            
            # Normalize to [-1, 1]
            mel = (mel + 80) / 80  # Assuming dynamic range of 80dB
            
            # Pad or truncate to max_mel_frames
            if mel.shape[1] < self.max_mel_frames:
                pad_width = self.max_mel_frames - mel.shape[1]
                mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=0)
            else:
                mel = mel[:, :self.max_mel_frames]
            
            mel_tensor = torch.tensor(mel, dtype=torch.float32)
            
        except Exception as e:
            print(f"Error loading audio {row['audio_path']}: {e}")
            # Return zeros if audio loading fails
            mel_tensor = torch.zeros(self.mel_bins, self.max_mel_frames, dtype=torch.float32)
        
        return {
            'lyrics': lyrics_tensor,
            'lyrics_mask': lyrics_mask,
            'features': features_tensor,
            'mel': mel_tensor,
            'track_id': row['track_id']
        }

def collate_fn(batch):
    """Custom collate function to handle variable-length sequences"""
    lyrics = torch.stack([item['lyrics'] for item in batch])
    lyrics_mask = torch.stack([item['lyrics_mask'] for item in batch])
    features = torch.stack([item['features'] for item in batch])
    mel = torch.stack([item['mel'] for item in batch])
    track_ids = [item['track_id'] for item in batch]
    
    return {
        'lyrics': lyrics,
        'lyrics_mask': lyrics_mask,
        'features': features,
        'mel': mel,
        'track_ids': track_ids
    }

if __name__ == "__main__":
    # Test dataset
    csv_path = "../0.dataset/processed/csv/final_verified_full_features.csv"
    
    print("Creating dataset...")
    dataset = MusicDataset(csv_path, max_mel_frames=256)
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test loading one sample
    print("\nTesting data loading...")
    sample = dataset[0]
    
    print(f"Lyrics shape: {sample['lyrics'].shape}")
    print(f"Lyrics mask shape: {sample['lyrics_mask'].shape}")
    print(f"Features shape: {sample['features'].shape}")
    print(f"Mel shape: {sample['mel'].shape}")
    print(f"Track ID: {sample['track_id']}")
    
    # Decode lyrics
    print(f"\nLyrics sample: {dataset.tokenizer.decode(sample['lyrics'].tolist()[:50])}...")
    
    print("\n✅ Dataset test passed!")

