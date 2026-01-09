"""
Multi-Modal Popularity Prediction Model (Enhanced)

Combines modern audio processing (Mel-spectrogram CNN + Transformer + SE Attention),
NLP techniques (Transformer text encoder), genre embeddings, and structured feature 
processing with cross-modal attention fusion.

Improvements:
- Squeeze-and-Excitation attention blocks in audio encoder
- Self-attention pooling for better global representations
- Genre embedding for categorical features
- Mixup-compatible architecture
- Stronger regularization
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


def positional_encoding(seq_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Generate sinusoidal positional encodings."""
    position = torch.arange(seq_len, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, device=device) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ConvBlock(nn.Module):
    """Convolutional block with batch norm, SE attention, and residual connection."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, 
                 stride: int = 1, use_se: bool = True):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        
        self.se = SqueezeExcitation(out_channels) if use_se else nn.Identity()
        
        self.shortcut = nn.Identity() if in_channels == out_channels and stride == 1 else \
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride), nn.BatchNorm2d(out_channels))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class SelfAttentionPooling(nn.Module):
    """Self-attention based pooling for sequence representations."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len) True for positions to mask
        Returns:
            pooled: (batch, hidden_dim)
        """
        attn_weights = self.attention(x).squeeze(-1)  # (batch, seq_len)
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)  # (batch, seq_len)
        pooled = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  # (batch, hidden_dim)
        
        return pooled


class SpecAugment(nn.Module):
    """SpecAugment-style augmentation for mel spectrograms."""
    
    def __init__(self, freq_mask_param: int = 20, time_mask_param: int = 50, 
                 num_freq_masks: int = 2, num_time_masks: int = 2):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
    
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: (batch, mel_bins, frames)
        Returns:
            augmented mel spectrogram
        """
        if not self.training:
            return mel
        
        mel = mel.clone()
        batch, n_mels, n_frames = mel.shape
        
        for i in range(batch):
            # Frequency masking
            for _ in range(self.num_freq_masks):
                f = torch.randint(0, self.freq_mask_param + 1, (1,)).item()
                f0 = torch.randint(0, max(1, n_mels - f), (1,)).item()
                mel[i, f0:f0 + f, :] = 0
            
            # Time masking
            for _ in range(self.num_time_masks):
                t = torch.randint(0, self.time_mask_param + 1, (1,)).item()
                t0 = torch.randint(0, max(1, n_frames - t), (1,)).item()
                mel[i, :, t0:t0 + t] = 0
        
        return mel


class AudioEncoder(nn.Module):
    """
    Enhanced audio encoder with CNN + SE attention + Transformer.
    Uses self-attention pooling for global representation.
    """
    
    def __init__(
        self,
        mel_bins: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_augmentation: bool = True
    ):
        super().__init__()
        self.mel_bins = mel_bins
        self.hidden_dim = hidden_dim
        
        # Spectrogram augmentation
        self.augment = SpecAugment() if use_augmentation else nn.Identity()
        
        # CNN feature extractor with SE attention
        self.conv_layers = nn.Sequential(
            ConvBlock(1, 64, 3, 1, use_se=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            ConvBlock(64, 128, 3, 1, use_se=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            ConvBlock(128, 256, 3, 1, use_se=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            ConvBlock(256, 512, 3, 1, use_se=True),
            nn.AdaptiveAvgPool2d((8, None))
        )
        
        # Project to hidden dim
        self.proj = nn.Sequential(
            nn.Linear(512 * 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Self-attention pooling (instead of just CLS token)
        self.pooling = SelfAttentionPooling(hidden_dim)
        
        # Output layer norm
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel: (batch, mel_bins, frames) mel-spectrogram
        Returns:
            pooled: (batch, hidden_dim) global audio representation
            seq_output: (batch, seq_len, hidden_dim) sequence representation
        """
        batch_size = mel.size(0)
        
        # Apply augmentation
        mel = self.augment(mel)
        
        # Add channel dimension
        x = mel.unsqueeze(1)  # (batch, 1, mel_bins, frames)
        
        # CNN feature extraction
        x = self.conv_layers(x)  # (batch, 512, 8, frames/8)
        
        # Reshape for transformer
        x = x.permute(0, 3, 1, 2)  # (batch, frames/8, 512, 8)
        x = x.reshape(batch_size, x.size(1), -1)  # (batch, frames/8, 512*8)
        x = self.proj(x)  # (batch, frames/8, hidden_dim)
        
        # Add positional encoding
        seq_len = x.size(1)
        x = x + positional_encoding(seq_len, self.hidden_dim, x.device)
        
        # Transformer
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm(x)
        
        # Self-attention pooling
        pooled = self.pooling(x)
        
        return pooled, x


class TextEncoder(nn.Module):
    """
    Enhanced Transformer-based text encoder for lyrics processing.
    Uses self-attention pooling and stronger regularization.
    """
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        # Token embedding with dropout
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout * 2)  # Higher dropout on embeddings
        
        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        
        # Project to hidden dim
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Self-attention pooling
        self.pooling = SelfAttentionPooling(hidden_dim)
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens: (batch, seq_len) token indices
            mask: (batch, seq_len) padding mask (True for padding)
        Returns:
            pooled: (batch, hidden_dim) global text representation
            seq_output: (batch, seq_len, hidden_dim) sequence representation
        """
        batch_size, seq_len = tokens.shape
        
        # Embed tokens
        x = self.embedding(tokens)  # (batch, seq_len, embed_dim)
        x = self.embed_dropout(x)
        
        # Add positional embeddings
        x = x + self.pos_embedding[:, :seq_len, :]
        
        # Project
        x = self.proj(x)  # (batch, seq_len, hidden_dim)
        
        # Transformer
        x = self.dropout(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = self.norm(x)
        
        # Self-attention pooling
        pooled = self.pooling(x, mask)
        
        return pooled, x


class GenreEncoder(nn.Module):
    """Encoder for genre categorical feature."""
    
    def __init__(self, num_genres: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(num_genres, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, genre_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            genre_idx: (batch,) genre indices
        Returns:
            output: (batch, hidden_dim) genre embeddings
        """
        x = self.embedding(genre_idx)
        x = self.norm(x)
        return self.dropout(x)


class FeatureEncoder(nn.Module):
    """
    Enhanced encoder for structured audio features.
    Uses deeper MLP with residual connections.
    """
    
    def __init__(self, feature_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)
            ) for _ in range(2)
        ])
        
        self.act = nn.GELU()
        
        # Feature importance weights (learnable)
        self.importance = nn.Parameter(torch.ones(feature_dim))
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, feature_dim) structured features
        Returns:
            output: (batch, hidden_dim) encoded features
        """
        # Apply learned importance weighting
        weighted = features * F.softmax(self.importance, dim=0)
        
        x = self.input_proj(weighted)
        
        for block in self.res_blocks:
            x = self.act(x + block(x))
        
        return x
    
    def get_importance_scores(self) -> torch.Tensor:
        """Return normalized importance scores."""
        return F.softmax(self.importance, dim=0).detach()


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention with multi-head attention.
    Query from one modality, key/value from another.
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            query: (batch, query_len, hidden_dim) or (batch, hidden_dim)
            key_value: (batch, kv_len, hidden_dim)
            key_padding_mask: (batch, kv_len) optional mask
        Returns:
            output: same shape as query
        """
        is_single = query.dim() == 2
        if is_single:
            query = query.unsqueeze(1)
        
        # Cross attention
        attended, _ = self.attention(
            query, key_value, key_value,
            key_padding_mask=key_padding_mask
        )
        x = self.norm1(query + self.dropout(attended))
        
        # FFN
        x = self.norm2(x + self.ffn(x))
        
        if is_single:
            x = x.squeeze(1)
        
        return x


class MultiModalFusion(nn.Module):
    """
    Enhanced multi-modal fusion with bidirectional cross-attention
    and hierarchical gating.
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        # Cross-modal attention layers
        self.audio_text_attn = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.text_audio_attn = CrossModalAttention(hidden_dim, num_heads, dropout)
        
        # Modality-specific gating
        self.audio_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.text_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.feature_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.genre_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        audio_pooled: torch.Tensor,
        audio_seq: torch.Tensor,
        text_pooled: torch.Tensor,
        text_seq: torch.Tensor,
        features: torch.Tensor,
        genre: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            audio_pooled: (batch, hidden_dim) pooled audio features
            audio_seq: (batch, audio_len, hidden_dim) audio sequence
            text_pooled: (batch, hidden_dim) pooled text features
            text_seq: (batch, text_len, hidden_dim) text sequence
            features: (batch, hidden_dim) encoded structured features
            genre: (batch, hidden_dim) genre embedding
            text_mask: (batch, text_len) text padding mask
        Returns:
            fused: (batch, hidden_dim) fused multi-modal representation
        """
        # Cross-modal attention
        audio_attended = self.audio_text_attn(audio_pooled, text_seq, text_mask)
        text_attended = self.text_audio_attn(text_pooled, audio_seq)
        
        # Apply modality-specific gating
        audio_gated = audio_attended * self.audio_gate(audio_pooled)
        text_gated = text_attended * self.text_gate(text_pooled)
        feature_gated = features * self.feature_gate(features)
        genre_gated = genre * self.genre_gate(genre)
        
        # Combine all representations
        combined = torch.cat([audio_gated, text_gated, feature_gated, genre_gated], dim=-1)
        
        # Final fusion
        fused = self.fusion(combined)
        
        return fused


class PopularityPredictor(nn.Module):
    """
    Enhanced prediction head with deeper network and uncertainty estimation.
    """
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Mean prediction
        self.mean_head = nn.Linear(hidden_dim // 4, 1)
        
        # Variance prediction (for uncertainty)
        self.var_head = nn.Sequential(
            nn.Linear(hidden_dim // 4, 1),
            nn.Softplus()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, hidden_dim) fused representation
        Returns:
            mean: (batch, 1) predicted popularity
            var: (batch, 1) predicted variance (uncertainty)
        """
        features = self.head(x)
        mean = self.mean_head(features)
        var = self.var_head(features) + 1e-6
        return mean, var


class PopularityPredictionModel(nn.Module):
    """
    Enhanced multi-modal popularity prediction model.
    
    Architecture:
    - AudioEncoder: CNN + SE Attention + Transformer with self-attention pooling
    - TextEncoder: Transformer with self-attention pooling
    - GenreEncoder: Embedding for categorical genre
    - FeatureEncoder: Deep MLP with residual connections
    - MultiModalFusion: Bidirectional cross-attention with hierarchical gating
    - PopularityPredictor: Deep regression head with uncertainty
    """
    
    def __init__(
        self,
        vocab_size: int,
        feature_dim: int,
        num_genres: int = 20,
        mel_bins: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        use_augmentation: bool = True
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_genres = num_genres
        
        # Encoders
        self.audio_encoder = AudioEncoder(
            mel_bins=mel_bins,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            use_augmentation=use_augmentation
        )
        
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_seq_len=max_seq_len
        )
        
        self.genre_encoder = GenreEncoder(
            num_genres=num_genres,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        self.feature_encoder = FeatureEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Fusion
        self.fusion = MultiModalFusion(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Prediction head
        self.predictor = PopularityPredictor(hidden_dim, dropout)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def forward(
        self,
        mel: torch.Tensor,
        lyrics: torch.Tensor,
        features: torch.Tensor,
        genre_idx: torch.Tensor,
        lyrics_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mel: (batch, mel_bins, frames) mel-spectrogram
            lyrics: (batch, seq_len) token indices
            features: (batch, feature_dim) structured features
            genre_idx: (batch,) genre indices
            lyrics_mask: (batch, seq_len) padding mask
        Returns:
            dict with prediction outputs and intermediate representations
        """
        # Encode each modality
        audio_pooled, audio_seq = self.audio_encoder(mel)
        text_pooled, text_seq = self.text_encoder(lyrics, lyrics_mask)
        genre_enc = self.genre_encoder(genre_idx)
        feature_enc = self.feature_encoder(features)
        
        # Fuse modalities
        fused = self.fusion(
            audio_pooled, audio_seq,
            text_pooled, text_seq,
            feature_enc,
            genre_enc,
            lyrics_mask
        )
        
        # Predict popularity
        popularity, uncertainty = self.predictor(fused)
        
        return {
            'popularity': popularity,
            'uncertainty': uncertainty,
            'audio_features': audio_pooled,
            'text_features': text_pooled,
            'genre_features': genre_enc,
            'fused_features': fused
        }
    
    def get_feature_importance(self) -> torch.Tensor:
        """Get learned feature importance scores."""
        return self.feature_encoder.get_importance_scores()


class GaussianNLLLoss(nn.Module):
    """Gaussian Negative Log-Likelihood loss for uncertainty-aware regression."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, mean: torch.Tensor, var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mean: (batch, 1) predicted mean
            var: (batch, 1) predicted variance
            target: (batch, 1) ground truth
        Returns:
            loss: scalar loss
        """
        return 0.5 * (torch.log(var) + (target - mean) ** 2 / var).mean()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    batch_size = 4
    mel_bins = 128
    mel_frames = 512
    seq_len = 256
    vocab_size = 10000
    feature_dim = 13
    num_genres = 20
    hidden_dim = 256
    
    model = PopularityPredictionModel(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
        num_genres=num_genres,
        mel_bins=mel_bins,
        hidden_dim=hidden_dim,
        num_layers=2,
        num_heads=4,
        dropout=0.1
    )
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Create dummy inputs
    mel = torch.randn(batch_size, mel_bins, mel_frames)
    lyrics = torch.randint(0, vocab_size, (batch_size, seq_len))
    features = torch.randn(batch_size, feature_dim)
    genre_idx = torch.randint(0, num_genres, (batch_size,))
    lyrics_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    lyrics_mask[:, seq_len//2:] = True
    
    # Forward pass
    model.eval()  # Disable augmentation for testing
    output = model(mel, lyrics, features, genre_idx, lyrics_mask)
    
    print(f"\nOutput shapes:")
    print(f"  Popularity: {output['popularity'].shape}")
    print(f"  Uncertainty: {output['uncertainty'].shape}")
    print(f"  Audio features: {output['audio_features'].shape}")
    print(f"  Text features: {output['text_features'].shape}")
    print(f"  Genre features: {output['genre_features'].shape}")
    print(f"  Fused features: {output['fused_features'].shape}")
    
    print(f"\nFeature importance: {model.get_feature_importance()[:5]}...")
    
    print("\nModel test passed!")
