"""
Multi-Modal Popularity Prediction Model

Combines modern audio processing (Mel-spectrogram CNN + Transformer),
NLP techniques (Transformer text encoder), and structured feature processing
with cross-modal attention fusion.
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


class ConvBlock(nn.Module):
    """Convolutional block with batch norm and residual connection."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        
        self.shortcut = nn.Identity() if in_channels == out_channels and stride == 1 else \
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride), nn.BatchNorm2d(out_channels))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class AudioEncoder(nn.Module):
    """
    Audio encoder combining CNN feature extraction with Transformer attention.
    Processes mel-spectrograms to extract temporal and spectral features.
    """
    
    def __init__(
        self,
        mel_bins: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.mel_bins = mel_bins
        self.hidden_dim = hidden_dim
        
        # CNN feature extractor
        self.conv_layers = nn.Sequential(
            ConvBlock(1, 64, 3, 1),
            nn.MaxPool2d(2, 2),  # (mel_bins/2, frames/2)
            ConvBlock(64, 128, 3, 1),
            nn.MaxPool2d(2, 2),  # (mel_bins/4, frames/4)
            ConvBlock(128, 256, 3, 1),
            nn.MaxPool2d(2, 2),  # (mel_bins/8, frames/8)
            ConvBlock(256, 512, 3, 1),
            nn.AdaptiveAvgPool2d((8, None))  # (8, frames/8)
        )
        
        # Project to hidden dim
        self.proj = nn.Linear(512 * 8, hidden_dim)
        
        # Transformer encoder for temporal modeling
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
        
        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        
        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel: (batch, mel_bins, frames) mel-spectrogram
        Returns:
            cls_output: (batch, hidden_dim) global audio representation
            seq_output: (batch, seq_len, hidden_dim) sequence representation
        """
        batch_size = mel.size(0)
        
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
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Transformer
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm(x)
        
        cls_output = x[:, 0]  # CLS token output
        seq_output = x[:, 1:]  # Sequence output
        
        return cls_output, seq_output


class TextEncoder(nn.Module):
    """
    Transformer-based text encoder for lyrics processing.
    Uses learned embeddings with positional encoding.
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
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        
        # Project to hidden dim
        self.proj = nn.Linear(embed_dim, hidden_dim)
        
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
        
        # CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens: (batch, seq_len) token indices
            mask: (batch, seq_len) padding mask (True for padding)
        Returns:
            cls_output: (batch, hidden_dim) global text representation
            seq_output: (batch, seq_len, hidden_dim) sequence representation
        """
        batch_size, seq_len = tokens.shape
        
        # Embed tokens
        x = self.embedding(tokens)  # (batch, seq_len, embed_dim)
        
        # Add positional embeddings
        x = x + self.pos_embedding[:, :seq_len, :]
        
        # Project
        x = self.proj(x)  # (batch, seq_len, hidden_dim)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, seq_len+1, hidden_dim)
        
        # Update mask for CLS token
        if mask is not None:
            cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=mask.device)
            attn_mask = torch.cat([cls_mask, mask], dim=1)
        else:
            attn_mask = None
        
        # Transformer
        x = self.dropout(x)
        x = self.transformer(x, src_key_padding_mask=attn_mask)
        x = self.norm(x)
        
        cls_output = x[:, 0]
        seq_output = x[:, 1:]
        
        return cls_output, seq_output


class FeatureEncoder(nn.Module):
    """
    Encoder for structured audio features (tempo, energy, danceability, etc.).
    Uses MLP with residual connections.
    """
    
    def __init__(self, feature_dim: int, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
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
        return self.net(weighted)
    
    def get_importance_scores(self) -> torch.Tensor:
        """Return normalized importance scores."""
        return F.softmax(self.importance, dim=0)


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention for fusing different modalities.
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
        self.norm = nn.LayerNorm(hidden_dim)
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
        
        attended, _ = self.attention(
            query, key_value, key_value,
            key_padding_mask=key_padding_mask
        )
        output = self.norm(query + self.dropout(attended))
        
        if is_single:
            output = output.squeeze(1)
        
        return output


class MultiModalFusion(nn.Module):
    """
    Multi-modal fusion module combining audio, text, and features
    using cross-modal attention and gating.
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        # Cross-modal attention layers
        self.audio_text_attn = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.text_audio_attn = CrossModalAttention(hidden_dim, num_heads, dropout)
        
        # Gating mechanism for fusion
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 3),
            nn.Sigmoid()
        )
        
        # Final fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
    
    def forward(
        self,
        audio_cls: torch.Tensor,
        audio_seq: torch.Tensor,
        text_cls: torch.Tensor,
        text_seq: torch.Tensor,
        features: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            audio_cls: (batch, hidden_dim) global audio features
            audio_seq: (batch, audio_len, hidden_dim) audio sequence
            text_cls: (batch, hidden_dim) global text features
            text_seq: (batch, text_len, hidden_dim) text sequence
            features: (batch, hidden_dim) encoded structured features
            text_mask: (batch, text_len) text padding mask
        Returns:
            fused: (batch, hidden_dim) fused multi-modal representation
        """
        # Cross-modal attention
        audio_attended = self.audio_text_attn(audio_cls, text_seq, text_mask)
        text_attended = self.text_audio_attn(text_cls, audio_seq)
        
        # Combine all representations
        combined = torch.cat([audio_attended, text_attended, features], dim=-1)
        
        # Gating
        gates = self.gate(combined)
        gated = combined * gates
        
        # Final fusion
        fused = self.fusion(gated)
        
        return fused


class PopularityPredictor(nn.Module):
    """
    Prediction head for popularity regression.
    Outputs popularity score (0-100) with uncertainty estimation.
    """
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.head = nn.Sequential(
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
            nn.Softplus()  # Ensure positive variance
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
        var = self.var_head(features) + 1e-6  # Add small epsilon for stability
        return mean, var


class PopularityPredictionModel(nn.Module):
    """
    Complete multi-modal popularity prediction model.
    
    Architecture:
    - AudioEncoder: CNN + Transformer for mel-spectrogram processing
    - TextEncoder: Transformer for lyrics processing
    - FeatureEncoder: MLP for structured features
    - MultiModalFusion: Cross-attention based fusion
    - PopularityPredictor: Regression head with uncertainty
    """
    
    def __init__(
        self,
        vocab_size: int,
        feature_dim: int,
        mel_bins: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # Encoders
        self.audio_encoder = AudioEncoder(
            mel_bins=mel_bins,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.text_encoder = TextEncoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_seq_len=max_seq_len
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
        lyrics_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mel: (batch, mel_bins, frames) mel-spectrogram
            lyrics: (batch, seq_len) token indices
            features: (batch, feature_dim) structured features
            lyrics_mask: (batch, seq_len) padding mask
        Returns:
            dict with:
                - popularity: (batch, 1) predicted popularity
                - uncertainty: (batch, 1) predicted uncertainty
                - audio_features: (batch, hidden_dim) audio representation
                - text_features: (batch, hidden_dim) text representation
                - fused_features: (batch, hidden_dim) fused representation
        """
        # Encode each modality
        audio_cls, audio_seq = self.audio_encoder(mel)
        text_cls, text_seq = self.text_encoder(lyrics, lyrics_mask)
        feature_enc = self.feature_encoder(features)
        
        # Fuse modalities
        fused = self.fusion(
            audio_cls, audio_seq,
            text_cls, text_seq,
            feature_enc,
            lyrics_mask
        )
        
        # Predict popularity
        popularity, uncertainty = self.predictor(fused)
        
        return {
            'popularity': popularity,
            'uncertainty': uncertainty,
            'audio_features': audio_cls,
            'text_features': text_cls,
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
    hidden_dim = 256
    
    model = PopularityPredictionModel(
        vocab_size=vocab_size,
        feature_dim=feature_dim,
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
    lyrics_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    lyrics_mask[:, seq_len//2:] = True  # Mask second half
    
    # Forward pass
    output = model(mel, lyrics, features, lyrics_mask)
    
    print(f"\nOutput shapes:")
    print(f"  Popularity: {output['popularity'].shape}")
    print(f"  Uncertainty: {output['uncertainty'].shape}")
    print(f"  Audio features: {output['audio_features'].shape}")
    print(f"  Text features: {output['text_features'].shape}")
    print(f"  Fused features: {output['fused_features'].shape}")
    
    print(f"\nFeature importance: {model.get_feature_importance()[:5]}...")
    
    print("\n✅ Model test passed!")

