"""
Multi-Modal Audio Generation Model
Simple transformer-based model that generates audio from lyrics and features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class LyricsEncoder(nn.Module):
    """Encodes lyrics text into a latent representation"""
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=hidden_dim,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(embed_dim, hidden_dim)
    
    def forward(self, x, mask=None):
        # x: (batch, seq_len)
        x = self.embedding(x)  # (batch, seq_len, embed_dim)
        x = self.pos_encoder(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        # Global average pooling
        x = x.mean(dim=1)  # (batch, embed_dim)
        x = self.output_proj(x)  # (batch, hidden_dim)
        return x

class FeatureEncoder(nn.Module):
    """Encodes CSV features into a latent representation"""
    def __init__(self, feature_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class MelDecoder(nn.Module):
    """Decodes latent representation into mel-spectrogram"""
    def __init__(self, latent_dim, mel_bins=80, max_frames=512):
        super().__init__()
        self.mel_bins = mel_bins
        self.max_frames = max_frames
        
        # Initial projection
        self.input_proj = nn.Linear(latent_dim, latent_dim)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=latent_dim,
            nhead=8,
            dim_feedforward=latent_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=4)
        
        # Frame queries (learnable)
        self.frame_queries = nn.Parameter(torch.randn(1, max_frames, latent_dim))
        self.pos_encoder = PositionalEncoding(latent_dim, max_len=max_frames)
        
        # Output projection to mel-spectrogram
        self.output_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, mel_bins)
        )
    
    def forward(self, latent, num_frames=None):
        # latent: (batch, latent_dim)
        batch_size = latent.size(0)
        
        if num_frames is None:
            num_frames = self.max_frames
        
        # Expand latent to sequence
        memory = self.input_proj(latent).unsqueeze(1)  # (batch, 1, latent_dim)
        
        # Get frame queries
        queries = self.frame_queries[:, :num_frames].expand(batch_size, -1, -1)
        queries = self.pos_encoder(queries)
        
        # Decode
        output = self.transformer(queries, memory)  # (batch, num_frames, latent_dim)
        
        # Project to mel
        mel = self.output_proj(output)  # (batch, num_frames, mel_bins)
        
        return mel.transpose(1, 2)  # (batch, mel_bins, num_frames)

class MultiModalAudioGenerator(nn.Module):
    """
    Complete multi-modal audio generation model.
    Combines lyrics and features to generate mel-spectrograms.
    """
    def __init__(self, vocab_size, feature_dim, mel_bins=80, max_frames=512, hidden_dim=512):
        super().__init__()
        
        self.lyrics_encoder = LyricsEncoder(vocab_size, hidden_dim=hidden_dim)
        self.feature_encoder = FeatureEncoder(feature_dim, hidden_dim=hidden_dim)
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.decoder = MelDecoder(hidden_dim, mel_bins=mel_bins, max_frames=max_frames)
    
    def forward(self, lyrics, features, lyrics_mask=None, num_frames=None):
        """
        Args:
            lyrics: (batch, seq_len) tokenized lyrics
            features: (batch, feature_dim) CSV features
            lyrics_mask: (batch, seq_len) padding mask
            num_frames: target number of frames to generate
        
        Returns:
            mel: (batch, mel_bins, num_frames) mel-spectrogram
        """
        # Encode inputs
        lyrics_embed = self.lyrics_encoder(lyrics, lyrics_mask)  # (batch, hidden_dim)
        feature_embed = self.feature_encoder(features)  # (batch, hidden_dim)
        
        # Fuse modalities
        combined = torch.cat([lyrics_embed, feature_embed], dim=1)  # (batch, hidden_dim*2)
        latent = self.fusion(combined)  # (batch, hidden_dim)
        
        # Generate mel-spectrogram
        mel = self.decoder(latent, num_frames)  # (batch, mel_bins, num_frames)
        
        return mel
    
    def generate(self, lyrics, features, lyrics_mask=None, duration_sec=5.0, sr=22050, hop_length=512):
        """
        Generate audio from lyrics and features.
        
        Args:
            lyrics: tokenized lyrics
            features: CSV features
            duration_sec: target duration in seconds
        
        Returns:
            mel-spectrogram
        """
        # Calculate number of frames
        num_frames = int((duration_sec * sr) / hop_length)
        num_frames = min(num_frames, self.decoder.max_frames)
        
        with torch.no_grad():
            mel = self.forward(lyrics, features, lyrics_mask, num_frames)
        
        return mel

class Discriminator(nn.Module):
    """
    Discriminator for GAN training (optional, for better quality).
    Determines if mel-spectrogram is real or generated.
    """
    def __init__(self, mel_bins=80):
        super().__init__()
        
        self.conv_layers = nn.Sequential(
            # (batch, 1, mel_bins, time)
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
        )
        
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1)
        )
    
    def forward(self, mel):
        # mel: (batch, mel_bins, time)
        x = mel.unsqueeze(1)  # (batch, 1, mel_bins, time)
        x = self.conv_layers(x)
        x = self.fc(x)
        return x

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test model
    vocab_size = 10000
    feature_dim = 13  # Full features
    batch_size = 4
    seq_len = 128
    
    model = MultiModalAudioGenerator(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        mel_bins=80,
        max_frames=512,
        hidden_dim=256  # Small model
    )
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Test forward pass
    lyrics = torch.randint(0, vocab_size, (batch_size, seq_len))
    features = torch.randn(batch_size, feature_dim)
    
    mel = model(lyrics, features, num_frames=256)
    print(f"Output shape: {mel.shape}")  # Should be (batch, 80, 256)
    
    print("\n✅ Model test passed!")



