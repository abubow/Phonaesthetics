"""
High-Quality Model Architecture Visualization for Presentations

Creates publication-ready diagrams of the multi-modal popularity prediction model.
Outputs include:
- Full architecture overview
- Individual encoder diagrams
- Data flow visualization
- Attention mechanism illustration
- Layer-by-layer breakdown
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.collections import PatchCollection
import numpy as np
from pathlib import Path
import json
import os

# Get script directory for resolving relative paths
SCRIPT_DIR = Path(__file__).parent.resolve()

# Set high-quality rendering
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0.5

# Color palette - Modern, professional colors
COLORS = {
    'audio': '#E74C3C',          # Red - Audio
    'audio_light': '#FADBD8',
    'text': '#3498DB',           # Blue - Text/Lyrics
    'text_light': '#D4E6F1',
    'features': '#27AE60',       # Green - Features
    'features_light': '#D5F5E3',
    'genre': '#9B59B6',          # Purple - Genre
    'genre_light': '#E8DAEF',
    'fusion': '#F39C12',         # Orange - Fusion
    'fusion_light': '#FCF3CF',
    'output': '#1ABC9C',         # Teal - Output
    'output_light': '#D1F2EB',
    'attention': '#E91E63',      # Pink - Attention
    'transformer': '#607D8B',    # Gray - Transformer
    'conv': '#795548',           # Brown - Conv
    'background': '#FAFAFA',
    'border': '#34495E',
    'text_dark': '#2C3E50',
    'arrow': '#7F8C8D'
}


def create_rounded_box(ax, x, y, width, height, color, label, fontsize=9, 
                       alpha=1.0, border_color=None, text_color='white'):
    """Create a rounded rectangle with centered label."""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=color, edgecolor=border_color or COLORS['border'],
        linewidth=1.5, alpha=alpha, zorder=2
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=text_color, zorder=3)
    return box


def create_arrow(ax, start, end, color=None, style='->'):
    """Create an arrow between two points."""
    color = color or COLORS['arrow']
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style,
        mutation_scale=15,
        color=color,
        linewidth=2,
        zorder=1
    )
    ax.add_patch(arrow)
    return arrow


def draw_encoder_block(ax, x, y, name, color, light_color, components, width=2.5, height_per=0.6):
    """Draw an encoder block with internal components."""
    total_height = len(components) * height_per + 0.8
    
    # Outer container
    outer = FancyBboxPatch(
        (x - width/2 - 0.15, y - total_height/2 - 0.15),
        width + 0.3, total_height + 0.3,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        facecolor=light_color, edgecolor=color,
        linewidth=2.5, alpha=0.9, zorder=1
    )
    ax.add_patch(outer)
    
    # Title
    ax.text(x, y + total_height/2 - 0.25, name, ha='center', va='center',
            fontsize=11, fontweight='bold', color=color, zorder=3)
    
    # Components
    comp_y = y + total_height/2 - 0.7
    for comp in components:
        create_rounded_box(ax, x, comp_y, width - 0.3, height_per - 0.1,
                          color, comp, fontsize=8, alpha=0.95)
        comp_y -= height_per
    
    return (x, y - total_height/2), (x, y + total_height/2)


def create_full_architecture_diagram(output_dir: Path):
    """Create the main architecture overview diagram."""
    fig, ax = plt.subplots(figsize=(20, 14))
    ax.set_xlim(-1, 21)
    ax.set_ylim(-1, 15)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor(COLORS['background'])
    
    # Title
    ax.text(10, 14.2, 'Multi-Modal Popularity Prediction Model', 
            ha='center', va='center', fontsize=18, fontweight='bold', 
            color=COLORS['text_dark'])
    ax.text(10, 13.6, 'Architecture Overview', 
            ha='center', va='center', fontsize=12, color=COLORS['arrow'])
    
    # ==================== INPUT LAYER ====================
    # Audio Input
    create_rounded_box(ax, 2, 11, 2.5, 0.8, COLORS['audio'], 
                       'Audio\n(Mel-Spectrogram)', fontsize=9)
    
    # Lyrics Input
    create_rounded_box(ax, 6, 11, 2.5, 0.8, COLORS['text'], 
                       'Lyrics\n(Token Sequence)', fontsize=9)
    
    # Features Input
    create_rounded_box(ax, 10, 11, 2.5, 0.8, COLORS['features'], 
                       'Audio Features\n(13 metrics)', fontsize=9)
    
    # Genre Input
    create_rounded_box(ax, 14, 11, 2.5, 0.8, COLORS['genre'], 
                       'Genre\n(Category)', fontsize=9)
    
    # ==================== ENCODER LAYER ====================
    # Audio Encoder
    audio_comps = ['SpecAugment', 'Conv + SE Blocks', 'Transformer', 'Self-Attn Pool']
    draw_encoder_block(ax, 2, 7, 'Audio Encoder', COLORS['audio'], 
                       COLORS['audio_light'], audio_comps)
    
    # Text Encoder
    text_comps = ['Token Embedding', 'Position Embed', 'Transformer', 'Self-Attn Pool']
    draw_encoder_block(ax, 6, 7, 'Text Encoder', COLORS['text'], 
                       COLORS['text_light'], text_comps)
    
    # Feature Encoder
    feat_comps = ['Importance Weight', 'MLP Block', 'Residual Block']
    draw_encoder_block(ax, 10, 7.3, 'Feature Encoder', COLORS['features'], 
                       COLORS['features_light'], feat_comps)
    
    # Genre Encoder
    genre_comps = ['Embedding', 'LayerNorm']
    draw_encoder_block(ax, 14, 7.7, 'Genre Encoder', COLORS['genre'], 
                       COLORS['genre_light'], genre_comps)
    
    # ==================== FUSION LAYER ====================
    fusion_y = 3.5
    
    # Cross-modal attention boxes
    create_rounded_box(ax, 4, fusion_y + 0.8, 3, 0.7, COLORS['attention'], 
                       'Audio ← Text Attention', fontsize=8)
    create_rounded_box(ax, 8, fusion_y + 0.8, 3, 0.7, COLORS['attention'], 
                       'Text ← Audio Attention', fontsize=8)
    
    # Gating
    create_rounded_box(ax, 6, fusion_y, 8, 0.7, COLORS['fusion'], 
                       'Modality-Specific Gating', fontsize=9)
    
    # Fusion
    create_rounded_box(ax, 10, fusion_y - 0.8, 6, 0.7, COLORS['fusion'], 
                       'Multi-Modal Fusion (Concat + MLP)', fontsize=9)
    
    # Fusion container
    fusion_box = FancyBboxPatch(
        (1.5, fusion_y - 1.4), 13, 3,
        boxstyle="round,pad=0.02,rounding_size=0.2",
        facecolor='none', edgecolor=COLORS['fusion'],
        linewidth=2, linestyle='--', alpha=0.8, zorder=0
    )
    ax.add_patch(fusion_box)
    ax.text(8, fusion_y + 1.8, 'Cross-Modal Fusion Layer', ha='center', 
            fontsize=10, fontweight='bold', color=COLORS['fusion'])
    
    # ==================== OUTPUT LAYER ====================
    create_rounded_box(ax, 10, 1.5, 4, 0.7, COLORS['transformer'], 
                       'Prediction Head (MLP)', fontsize=9)
    
    # Output boxes
    create_rounded_box(ax, 8, 0.5, 2.5, 0.6, COLORS['output'], 
                       'Popularity (0-100)', fontsize=8)
    create_rounded_box(ax, 12, 0.5, 2.5, 0.6, '#95A5A6', 
                       'Uncertainty (σ²)', fontsize=8, text_color=COLORS['text_dark'])
    
    # ==================== ARROWS ====================
    # Input to encoders
    create_arrow(ax, (2, 10.5), (2, 9.3))
    create_arrow(ax, (6, 10.5), (6, 9.3))
    create_arrow(ax, (10, 10.5), (10, 9.0))
    create_arrow(ax, (14, 10.5), (14, 8.7))
    
    # Encoders to fusion
    create_arrow(ax, (2, 4.7), (3.5, 4.3), color=COLORS['audio'])
    create_arrow(ax, (6, 4.7), (6, 4.3), color=COLORS['text'])
    create_arrow(ax, (10, 5.3), (10, 4.3), color=COLORS['features'])
    create_arrow(ax, (14, 6.2), (12, 4.3), color=COLORS['genre'])
    
    # Within fusion
    create_arrow(ax, (6, 4.3), (6, 3.9))
    create_arrow(ax, (10, 3.2), (10, 2.9))
    
    # Fusion to output
    create_arrow(ax, (10, 2.5), (10, 1.95))
    create_arrow(ax, (10, 1.1), (8.5, 0.85))
    create_arrow(ax, (10, 1.1), (11.5, 0.85))
    
    # ==================== LEGEND ====================
    legend_elements = [
        mpatches.Patch(color=COLORS['audio'], label='Audio Processing'),
        mpatches.Patch(color=COLORS['text'], label='Text Processing'),
        mpatches.Patch(color=COLORS['features'], label='Feature Processing'),
        mpatches.Patch(color=COLORS['genre'], label='Genre Embedding'),
        mpatches.Patch(color=COLORS['fusion'], label='Fusion Layer'),
        mpatches.Patch(color=COLORS['attention'], label='Cross-Modal Attention'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9, 
              framealpha=0.95, edgecolor=COLORS['border'])
    
    # Parameter count annotation
    ax.text(18, 1, '~17M Parameters', ha='center', va='center',
            fontsize=10, style='italic', color=COLORS['arrow'])
    
    plt.tight_layout()
    save_path = output_dir / 'architecture_overview.png'
    plt.savefig(save_path, bbox_inches='tight', facecolor=COLORS['background'])
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_audio_encoder_detail(output_dir: Path):
    """Create detailed audio encoder diagram."""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(-1, 15)
    ax.set_ylim(-1, 11)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor(COLORS['background'])
    
    # Title
    ax.text(7, 10.2, 'Audio Encoder - Detailed Architecture', 
            ha='center', fontsize=16, fontweight='bold', color=COLORS['audio'])
    
    # Input
    create_rounded_box(ax, 2, 8.5, 2.5, 0.8, '#ECF0F1', 
                       'Mel-Spectrogram\n(128 × 512)', fontsize=9, text_color=COLORS['text_dark'])
    
    # SpecAugment
    create_rounded_box(ax, 2, 7, 2.5, 0.6, COLORS['audio'], 
                       'SpecAugment', fontsize=9)
    
    # CNN Blocks
    y = 5.5
    for i, (ch_in, ch_out) in enumerate([(1, 64), (64, 128), (128, 256), (256, 512)]):
        create_rounded_box(ax, 2, y, 2.8, 0.8, COLORS['conv'], 
                           f'Conv Block\n{ch_in}→{ch_out}', fontsize=8)
        # SE attention indicator
        ax.text(3.6, y, 'SE', fontsize=7, fontweight='bold', 
                color=COLORS['attention'], va='center')
        y -= 1.1
    
    # Pooling
    create_rounded_box(ax, 2, 1.3, 2.5, 0.5, '#7F8C8D', 
                       'Adaptive Pool', fontsize=8)
    
    # Projection
    create_rounded_box(ax, 6, 3, 2.5, 0.6, COLORS['transformer'], 
                       'Linear Projection', fontsize=8)
    
    # Positional Encoding
    create_rounded_box(ax, 6, 2, 2.5, 0.6, '#9B59B6', 
                       '+ Sinusoidal PE', fontsize=8)
    
    # Transformer
    transformer_y = 5.5
    for i in range(4):
        create_rounded_box(ax, 10, transformer_y, 3, 0.7, COLORS['transformer'], 
                           f'Transformer Layer {i+1}', fontsize=8)
        transformer_y -= 1
    
    # Self-attention pooling
    create_rounded_box(ax, 10, 1.3, 3, 0.7, COLORS['attention'], 
                       'Self-Attention Pool', fontsize=9)
    
    # Output
    create_rounded_box(ax, 12, 0.2, 2.5, 0.6, COLORS['audio'], 
                       'Audio Vector\n(256-dim)', fontsize=8)
    
    # Arrows
    create_arrow(ax, (2, 8), (2, 7.4))
    create_arrow(ax, (2, 6.6), (2, 6))
    for y in [5.0, 3.9, 2.8]:
        create_arrow(ax, (2, y), (2, y - 0.5))
    create_arrow(ax, (3.5, 1.3), (4.5, 2.8))
    create_arrow(ax, (6, 2.5), (6, 2.4))
    create_arrow(ax, (7.5, 2.5), (8.3, 5))
    for y in [5.0, 4.0, 3.0]:
        create_arrow(ax, (10, y), (10, y - 0.5))
    create_arrow(ax, (10, 1.8), (10, 1.7))
    create_arrow(ax, (11.3, 0.8), (11.5, 0.5))
    
    # Annotations
    ax.text(4.5, 8.5, 'Input Shape:\n(B, 128, 512)', fontsize=8, 
            style='italic', color=COLORS['arrow'])
    ax.text(13, 3.5, '4 Transformer\nLayers with\n8 Attention Heads', 
            fontsize=8, style='italic', color=COLORS['arrow'])
    
    plt.tight_layout()
    save_path = output_dir / 'audio_encoder_detail.png'
    plt.savefig(save_path, bbox_inches='tight', facecolor=COLORS['background'])
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_cross_attention_diagram(output_dir: Path):
    """Create cross-modal attention visualization."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(-1, 15)
    ax.set_ylim(-1, 9)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor(COLORS['background'])
    
    # Title
    ax.text(7, 8.2, 'Cross-Modal Attention Mechanism', 
            ha='center', fontsize=16, fontweight='bold', color=COLORS['attention'])
    
    # Audio representation
    create_rounded_box(ax, 2, 6, 2.5, 1, COLORS['audio'], 
                       'Audio\nRepresentation', fontsize=9)
    
    # Text representation
    create_rounded_box(ax, 12, 6, 2.5, 1, COLORS['text'], 
                       'Text\nRepresentation', fontsize=9)
    
    # Query, Key, Value boxes - Audio attends to Text
    ax.text(5, 7, 'Audio → Text Attention', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['attention'])
    
    create_rounded_box(ax, 4, 4.5, 1.2, 0.5, COLORS['audio'], 'Q', fontsize=10)
    create_rounded_box(ax, 5.5, 4.5, 1.2, 0.5, COLORS['text'], 'K', fontsize=10)
    create_rounded_box(ax, 7, 4.5, 1.2, 0.5, COLORS['text'], 'V', fontsize=10)
    
    # Attention computation
    create_rounded_box(ax, 5.5, 3.3, 3, 0.6, COLORS['attention'], 
                       'Softmax(QK^T/√d)', fontsize=8)
    create_rounded_box(ax, 5.5, 2.3, 2.5, 0.5, COLORS['fusion'], 
                       '× V', fontsize=9)
    
    # Query, Key, Value boxes - Text attends to Audio
    ax.text(10, 7, 'Text → Audio Attention', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['attention'])
    
    create_rounded_box(ax, 9, 4.5, 1.2, 0.5, COLORS['text'], 'Q', fontsize=10)
    create_rounded_box(ax, 10.5, 4.5, 1.2, 0.5, COLORS['audio'], 'K', fontsize=10)
    create_rounded_box(ax, 12, 4.5, 1.2, 0.5, COLORS['audio'], 'V', fontsize=10)
    
    # Attention computation
    create_rounded_box(ax, 10.5, 3.3, 3, 0.6, COLORS['attention'], 
                       'Softmax(QK^T/√d)', fontsize=8)
    create_rounded_box(ax, 10.5, 2.3, 2.5, 0.5, COLORS['fusion'], 
                       '× V', fontsize=9)
    
    # Gating
    create_rounded_box(ax, 5.5, 1.2, 2, 0.5, '#27AE60', 'Gate', fontsize=9)
    create_rounded_box(ax, 10.5, 1.2, 2, 0.5, '#27AE60', 'Gate', fontsize=9)
    
    # Output
    create_rounded_box(ax, 8, 0.2, 4, 0.6, COLORS['fusion'], 
                       'Fused Multi-Modal Features', fontsize=9)
    
    # Arrows
    create_arrow(ax, (2.8, 5.5), (3.7, 4.8))
    create_arrow(ax, (11.2, 5.5), (5.8, 4.8))
    create_arrow(ax, (11.2, 5.5), (6.7, 4.8))
    
    create_arrow(ax, (12, 5.5), (12, 4.8))
    create_arrow(ax, (2.8, 5.5), (10.2, 4.8))
    create_arrow(ax, (2.8, 5.5), (11.7, 4.8))
    
    create_arrow(ax, (5.5, 4.1), (5.5, 3.7))
    create_arrow(ax, (5.5, 2.9), (5.5, 2.6))
    create_arrow(ax, (5.5, 1.9), (5.5, 1.5))
    
    create_arrow(ax, (10.5, 4.1), (10.5, 3.7))
    create_arrow(ax, (10.5, 2.9), (10.5, 2.6))
    create_arrow(ax, (10.5, 1.9), (10.5, 1.5))
    
    create_arrow(ax, (5.5, 0.85), (7, 0.5))
    create_arrow(ax, (10.5, 0.85), (9, 0.5))
    
    plt.tight_layout()
    save_path = output_dir / 'cross_attention_detail.png'
    plt.savefig(save_path, bbox_inches='tight', facecolor=COLORS['background'])
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_data_flow_diagram(output_dir: Path):
    """Create a simplified data flow diagram."""
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(-1, 17)
    ax.set_ylim(-0.5, 6)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor(COLORS['background'])
    
    # Title
    ax.text(8, 5.5, 'Data Flow: From Song to Popularity Score', 
            ha='center', fontsize=14, fontweight='bold', color=COLORS['text_dark'])
    
    # Stage 1: Inputs
    inputs = [
        (1, 3, 'Audio\nWaveform', COLORS['audio']),
        (3, 3, 'Lyrics\nText', COLORS['text']),
        (5, 3, 'Audio\nFeatures', COLORS['features']),
        (7, 3, 'Genre\nLabel', COLORS['genre']),
    ]
    
    for x, y, label, color in inputs:
        create_rounded_box(ax, x, y, 1.5, 1.2, color, label, fontsize=9)
    
    # Stage 2: Encoding
    create_rounded_box(ax, 4, 1.5, 7, 0.8, COLORS['transformer'], 
                       'Encode → (256-dim vectors)', fontsize=10)
    
    # Stage 3: Fusion
    create_rounded_box(ax, 10, 3, 2.5, 1.2, COLORS['fusion'], 
                       'Multi-Modal\nFusion', fontsize=10)
    
    # Stage 4: Prediction
    create_rounded_box(ax, 13, 3, 2, 1, COLORS['output'], 
                       'Predict', fontsize=10)
    
    # Stage 5: Output
    create_rounded_box(ax, 15.5, 3.5, 1.5, 0.6, '#2ECC71', '67', fontsize=14)
    create_rounded_box(ax, 15.5, 2.5, 1.5, 0.6, '#95A5A6', '±8', fontsize=10, 
                       text_color=COLORS['text_dark'])
    
    ax.text(15.5, 4.3, 'Popularity', ha='center', fontsize=8, color=COLORS['arrow'])
    ax.text(15.5, 1.9, 'Uncertainty', ha='center', fontsize=8, color=COLORS['arrow'])
    
    # Arrows
    for x in [1, 3, 5, 7]:
        create_arrow(ax, (x, 2.3), (x, 2.0))
    
    create_arrow(ax, (7.7, 1.5), (8.5, 2.5))
    create_arrow(ax, (11.4, 3), (11.8, 3))
    create_arrow(ax, (14.2, 3), (14.6, 3))
    
    plt.tight_layout()
    save_path = output_dir / 'data_flow_simple.png'
    plt.savefig(save_path, bbox_inches='tight', facecolor=COLORS['background'])
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_transformer_attention_viz(output_dir: Path):
    """Create a visualization of the self-attention mechanism."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(-1, 13)
    ax.set_ylim(-1, 9)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor(COLORS['background'])
    
    # Title
    ax.text(6, 8.2, 'Self-Attention Pooling', 
            ha='center', fontsize=16, fontweight='bold', color=COLORS['attention'])
    
    # Input sequence
    seq_y = 6
    ax.text(6, 7, 'Input Sequence (from Transformer)', ha='center', 
            fontsize=10, color=COLORS['arrow'])
    
    for i in range(8):
        x = 1.5 + i * 1.3
        create_rounded_box(ax, x, seq_y, 1, 0.6, COLORS['transformer'], 
                           f'h{i+1}', fontsize=8)
    
    # Attention weights
    ax.text(6, 4.5, 'Learned Attention Weights', ha='center', 
            fontsize=10, color=COLORS['arrow'])
    
    weights = [0.05, 0.08, 0.15, 0.25, 0.20, 0.12, 0.10, 0.05]
    for i, w in enumerate(weights):
        x = 1.5 + i * 1.3
        height = w * 3
        rect = FancyBboxPatch(
            (x - 0.4, 3.5), 0.8, height,
            boxstyle="round,pad=0.01,rounding_size=0.05",
            facecolor=COLORS['attention'], edgecolor='none',
            alpha=0.7 + w, zorder=2
        )
        ax.add_patch(rect)
        ax.text(x, 3.3, f'{w:.2f}', ha='center', fontsize=7, color=COLORS['arrow'])
    
    # Weighted sum
    create_rounded_box(ax, 6, 1.8, 8, 0.6, COLORS['fusion'], 
                       'Σ (weights × hidden states)', fontsize=9)
    
    # Output
    create_rounded_box(ax, 6, 0.5, 3, 0.7, COLORS['output'], 
                       'Pooled Vector', fontsize=10)
    
    # Arrows
    for i in range(8):
        x = 1.5 + i * 1.3
        create_arrow(ax, (x, 5.6), (x, 4.8), style='->')
        create_arrow(ax, (x, 3.5), (x, 2.2), style='->')
    
    create_arrow(ax, (6, 1.4), (6, 0.95))
    
    plt.tight_layout()
    save_path = output_dir / 'self_attention_pooling.png'
    plt.savefig(save_path, bbox_inches='tight', facecolor=COLORS['background'])
    plt.close()
    print(f"[OK] Saved: {save_path}")


def create_all_visualizations(output_dir: str = 'outputs/visualizations'):
    """Generate all visualization diagrams."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    else:
        output_dir = Path(output_dir)
    
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("Generating High-Quality Model Visualizations")
    print("=" * 60 + "\n")
    
    create_full_architecture_diagram(output_dir)
    create_audio_encoder_detail(output_dir)
    create_cross_attention_diagram(output_dir)
    create_data_flow_diagram(output_dir)
    create_transformer_attention_viz(output_dir)
    
    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {output_dir}")
    print("=" * 60 + "\n")
    
    # Create index file
    index = {
        'generated': str(Path('.').resolve()),
        'files': [
            {'name': 'architecture_overview.png', 'description': 'Full model architecture diagram'},
            {'name': 'audio_encoder_detail.png', 'description': 'Detailed audio encoder breakdown'},
            {'name': 'cross_attention_detail.png', 'description': 'Cross-modal attention mechanism'},
            {'name': 'data_flow_simple.png', 'description': 'Simplified data flow diagram'},
            {'name': 'self_attention_pooling.png', 'description': 'Self-attention pooling visualization'},
        ]
    }
    
    with open(output_dir / 'index.json', 'w') as f:
        json.dump(index, f, indent=2)


if __name__ == "__main__":
    create_all_visualizations('outputs/visualizations')

