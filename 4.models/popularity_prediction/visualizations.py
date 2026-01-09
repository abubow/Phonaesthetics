"""
Visualization utilities for popularity prediction model.

Includes:
- Training progress visualization
- Model architecture visualization
- Feature importance plots
- Prediction analysis
- Dataset statistics
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import torch
import os

# Get script directory for resolving relative paths
SCRIPT_DIR = Path(__file__).parent.resolve()

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'

# Custom color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'success': '#C73E1D',
    'background': '#F5F5F5'
}


class TrainingVisualizer:
    """Real-time training visualization with live updates."""
    
    def __init__(self, output_dir: Path, metrics: List[str] = None):
        # Resolve relative to script directory if not absolute
        if not Path(output_dir).is_absolute():
            output_dir = SCRIPT_DIR / output_dir
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = metrics or ['loss', 'mse', 'mae', 'r2']
        
        # Storage for metrics
        self.train_metrics = {metric: [] for metric in self.metrics}
        self.val_metrics = {metric: [] for metric in self.metrics}
        self.epochs = []
        self.learning_rates = []
        
        # Setup figure
        self.setup_figure()
    
    def setup_figure(self) -> None:
        """Setup matplotlib figure for real-time plotting."""
        n_plots = len(self.metrics) + 1  # metrics + learning rate
        n_cols = 2
        n_rows = (n_plots + 1) // 2
        
        self.fig, self.axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        self.axes = self.axes.flatten()
        
        self.fig.suptitle('Training Progress - Popularity Prediction', 
                          fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
    
    def update(self, epoch: int, train_metrics: Dict, val_metrics: Dict, lr: float) -> None:
        """Update plots with new metrics."""
        self.epochs.append(epoch)
        self.learning_rates.append(lr)
        
        for metric in self.metrics:
            if metric in train_metrics:
                self.train_metrics[metric].append(train_metrics[metric])
            if metric in val_metrics:
                self.val_metrics[metric].append(val_metrics[metric])
        
        self.plot()
    
    def plot(self) -> None:
        """Update the plots."""
        for ax in self.axes:
            ax.clear()
        
        # Plot each metric
        for idx, metric in enumerate(self.metrics):
            ax = self.axes[idx]
            
            if self.train_metrics[metric]:
                ax.plot(self.epochs, self.train_metrics[metric],
                       label=f'Train', marker='o', linewidth=2, markersize=4,
                       color=COLORS['primary'])
            
            if self.val_metrics[metric]:
                ax.plot(self.epochs, self.val_metrics[metric],
                       label=f'Val', marker='s', linewidth=2, markersize=4,
                       color=COLORS['secondary'])
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.upper())
            ax.set_title(f'{metric.upper()} over Epochs')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
            
            # Highlight best value
            if metric == 'r2' and self.val_metrics[metric]:
                best_idx = np.argmax(self.val_metrics[metric])
                best_val = self.val_metrics[metric][best_idx]
                ax.axhline(y=best_val, color=COLORS['success'], linestyle='--', alpha=0.5)
                ax.annotate(f'Best: {best_val:.4f}', 
                           xy=(self.epochs[best_idx], best_val),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, color=COLORS['success'])
            elif metric in ['loss', 'mse', 'mae'] and self.val_metrics[metric]:
                best_idx = np.argmin(self.val_metrics[metric])
                best_val = self.val_metrics[metric][best_idx]
                ax.axhline(y=best_val, color=COLORS['success'], linestyle='--', alpha=0.5)
        
        # Plot learning rate
        ax = self.axes[len(self.metrics)]
        ax.plot(self.epochs, self.learning_rates,
               marker='o', linewidth=2, markersize=4, color=COLORS['tertiary'])
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        
        # Hide unused axes
        for idx in range(len(self.metrics) + 1, len(self.axes)):
            self.axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save figure
        save_path = self.output_dir / 'training_progress.png'
        self.fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved training plot: {save_path}")
    
    def save_metrics(self) -> None:
        """Save metrics to JSON."""
        metrics_data = {
            'epochs': self.epochs,
            'train': self.train_metrics,
            'val': self.val_metrics,
            'learning_rates': self.learning_rates
        }
        
        save_path = self.output_dir / 'training_metrics.json'
        with open(save_path, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        print(f"💾 Saved metrics: {save_path}")
    
    def close(self) -> None:
        """Close the figure."""
        plt.close(self.fig)


def plot_final_results(metrics_file: Path, output_dir: Path) -> None:
    """Create publication-quality plots of final results."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    epochs = data['epochs']
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Loss curves
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(epochs, data['train']['loss'], label='Train Loss', 
             linewidth=2, marker='o', markersize=3, color=COLORS['primary'])
    ax1.plot(epochs, data['val']['loss'], label='Val Loss', 
             linewidth=2, marker='s', markersize=3, color=COLORS['secondary'])
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. MSE
    ax2 = plt.subplot(2, 3, 2)
    if 'mse' in data['train']:
        ax2.plot(epochs, data['train']['mse'], label='Train MSE', 
                 linewidth=2, marker='o', markersize=3, color=COLORS['primary'])
        ax2.plot(epochs, data['val']['mse'], label='Val MSE', 
                 linewidth=2, marker='s', markersize=3, color=COLORS['secondary'])
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MSE')
    ax2.set_title('Mean Squared Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. MAE
    ax3 = plt.subplot(2, 3, 3)
    if 'mae' in data['train']:
        ax3.plot(epochs, data['train']['mae'], label='Train MAE', 
                 linewidth=2, marker='o', markersize=3, color=COLORS['primary'])
        ax3.plot(epochs, data['val']['mae'], label='Val MAE', 
                 linewidth=2, marker='s', markersize=3, color=COLORS['secondary'])
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('MAE')
    ax3.set_title('Mean Absolute Error')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. R²
    ax4 = plt.subplot(2, 3, 4)
    if 'r2' in data['train']:
        ax4.plot(epochs, data['train']['r2'], label='Train R²', 
                 linewidth=2, marker='o', markersize=3, color=COLORS['primary'])
        ax4.plot(epochs, data['val']['r2'], label='Val R²', 
                 linewidth=2, marker='s', markersize=3, color=COLORS['secondary'])
        ax4.axhline(y=1.0, color='green', linestyle='--', alpha=0.3, label='Perfect fit')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('R²')
    ax4.set_title('R² Score (higher is better)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Learning rate
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(epochs, data['learning_rates'], linewidth=2, marker='o', 
             markersize=3, color=COLORS['tertiary'])
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Learning Rate')
    ax5.set_title('Learning Rate Schedule')
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3)
    
    # 6. Overfitting detection
    ax6 = plt.subplot(2, 3, 6)
    if len(epochs) > 0 and data['train']['loss'] and data['val']['loss']:
        train_val_ratio = np.array(data['val']['loss']) / np.array(data['train']['loss'])
        ax6.plot(epochs, train_val_ratio, linewidth=2, marker='o', 
                 markersize=3, color=COLORS['success'])
        ax6.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='No overfitting')
        ax6.fill_between(epochs, 0.9, 1.1, alpha=0.2, color='green', label='Healthy zone')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Val/Train Loss Ratio')
    ax6.set_title('Overfitting Detection')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = output_dir / 'final_training_results.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved final results plot: {save_path}")
    plt.close()


def plot_predictions_vs_actual(
    predictions: np.ndarray,
    targets: np.ndarray,
    uncertainties: Optional[np.ndarray],
    output_dir: Path
) -> None:
    """Plot predicted vs actual popularity with uncertainty."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    fig = plt.figure(figsize=(16, 5))
    
    # 1. Scatter plot with perfect fit line
    ax1 = plt.subplot(1, 3, 1)
    scatter = ax1.scatter(targets, predictions, alpha=0.5, c=COLORS['primary'], s=20)
    
    # Perfect fit line
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect fit')
    
    # Regression line
    z = np.polyfit(targets, predictions, 1)
    p = np.poly1d(z)
    ax1.plot([min_val, max_val], p([min_val, max_val]), 
             color=COLORS['tertiary'], linewidth=2, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
    
    ax1.set_xlabel('Actual Popularity')
    ax1.set_ylabel('Predicted Popularity')
    ax1.set_title('Predicted vs Actual Popularity')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Calculate R²
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    ax1.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax1.transAxes,
             fontsize=12, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Residuals plot
    ax2 = plt.subplot(1, 3, 2)
    residuals = predictions - targets
    ax2.scatter(targets, residuals, alpha=0.5, c=COLORS['secondary'], s=20)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax2.fill_between([min_val, max_val], -np.std(residuals)*2, np.std(residuals)*2, 
                     alpha=0.2, color='green', label='±2σ')
    ax2.set_xlabel('Actual Popularity')
    ax2.set_ylabel('Residual (Predicted - Actual)')
    ax2.set_title('Residuals Analysis')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution
    ax3 = plt.subplot(1, 3, 3)
    ax3.hist(residuals, bins=50, density=True, alpha=0.7, color=COLORS['primary'], 
             edgecolor='black', label='Residuals')
    
    # Fit normal distribution
    mu, std = np.mean(residuals), np.std(residuals)
    x = np.linspace(residuals.min(), residuals.max(), 100)
    from scipy import stats
    ax3.plot(x, stats.norm.pdf(x, mu, std), 'r-', linewidth=2, 
             label=f'Normal (μ={mu:.2f}, σ={std:.2f})')
    
    ax3.set_xlabel('Residual')
    ax3.set_ylabel('Density')
    ax3.set_title('Residual Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = output_dir / 'predictions_analysis.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved predictions analysis: {save_path}")
    plt.close()
    
    # Additional: Uncertainty calibration plot if uncertainties provided
    if uncertainties is not None:
        plot_uncertainty_calibration(predictions, targets, uncertainties, output_dir)


def plot_uncertainty_calibration(
    predictions: np.ndarray,
    targets: np.ndarray,
    uncertainties: np.ndarray,
    output_dir: Path
) -> None:
    """Plot uncertainty calibration analysis."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 1. Uncertainty vs Error
    ax1 = axes[0]
    errors = np.abs(predictions - targets)
    ax1.scatter(uncertainties, errors, alpha=0.5, c=COLORS['primary'], s=20)
    
    # Trend line
    z = np.polyfit(uncertainties, errors, 1)
    p = np.poly1d(z)
    x_line = np.linspace(uncertainties.min(), uncertainties.max(), 100)
    ax1.plot(x_line, p(x_line), color=COLORS['secondary'], linewidth=2, label='Trend')
    
    ax1.set_xlabel('Predicted Uncertainty')
    ax1.set_ylabel('Absolute Error')
    ax1.set_title('Uncertainty vs Actual Error')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Calculate correlation
    corr = np.corrcoef(uncertainties, errors)[0, 1]
    ax1.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax1.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Calibration plot (expected vs observed coverage)
    ax2 = axes[1]
    
    # Calculate coverage at different confidence levels
    confidence_levels = np.linspace(0.1, 0.99, 20)
    observed_coverages = []
    
    for conf in confidence_levels:
        from scipy import stats
        z_score = stats.norm.ppf((1 + conf) / 2)
        lower = predictions - z_score * np.sqrt(uncertainties)
        upper = predictions + z_score * np.sqrt(uncertainties)
        coverage = np.mean((targets >= lower) & (targets <= upper))
        observed_coverages.append(coverage)
    
    ax2.plot(confidence_levels, observed_coverages, 'o-', linewidth=2, 
             markersize=6, color=COLORS['primary'], label='Observed')
    ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect calibration')
    ax2.fill_between(confidence_levels, 
                     confidence_levels - 0.1, confidence_levels + 0.1,
                     alpha=0.2, color='green', label='±10% tolerance')
    
    ax2.set_xlabel('Expected Coverage')
    ax2.set_ylabel('Observed Coverage')
    ax2.set_title('Uncertainty Calibration')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    
    save_path = output_dir / 'uncertainty_calibration.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved uncertainty calibration: {save_path}")
    plt.close()


def plot_feature_importance(
    feature_names: List[str],
    importance_scores: np.ndarray,
    output_dir: Path
) -> None:
    """Plot learned feature importance scores."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    # Sort by importance
    sorted_idx = np.argsort(importance_scores)[::-1]
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_scores = importance_scores[sorted_idx]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(sorted_names))
    colors = plt.cm.RdYlGn(sorted_scores / sorted_scores.max())
    
    bars = ax.barh(y_pos, sorted_scores, color=colors, edgecolor='black', alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()  # Top to bottom
    ax.set_xlabel('Importance Score')
    ax.set_title('Learned Feature Importance')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for bar, score in zip(bars, sorted_scores):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    save_path = output_dir / 'feature_importance.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved feature importance: {save_path}")
    plt.close()


def plot_dataset_statistics(dataset, output_dir: Path) -> None:
    """Plot comprehensive dataset statistics."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    df = dataset.df
    
    # Figure 1: Feature distributions
    feature_cols = dataset.feature_cols
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig1 = plt.figure(figsize=(16, 4 * n_rows))
    
    for idx, col in enumerate(feature_cols, 1):
        ax = plt.subplot(n_rows, n_cols, idx)
        if col in df.columns:
            df[col].hist(bins=50, ax=ax, color=COLORS['primary'], 
                        edgecolor='black', alpha=0.7)
            ax.set_title(col.replace('_', ' ').title())
            ax.set_xlabel('Value')
            ax.set_ylabel('Count')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = output_dir / 'feature_distributions.png'
    fig1.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved feature distributions: {save_path}")
    plt.close(fig1)
    
    # Figure 2: Popularity distribution
    fig2, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Popularity histogram
    axes[0].hist(df['popularity'], bins=50, color=COLORS['primary'], 
                 edgecolor='black', alpha=0.7)
    axes[0].axvline(df['popularity'].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f"Mean: {df['popularity'].mean():.1f}")
    axes[0].axvline(df['popularity'].median(), color='green', linestyle='--', 
                    linewidth=2, label=f"Median: {df['popularity'].median():.1f}")
    axes[0].set_xlabel('Popularity')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Popularity Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Popularity by genre (if available)
    if 'genre' in df.columns:
        genre_popularity = df.groupby('genre')['popularity'].mean().sort_values(ascending=True)
        axes[1].barh(range(len(genre_popularity)), genre_popularity.values, 
                     color=COLORS['secondary'], edgecolor='black', alpha=0.7)
        axes[1].set_yticks(range(len(genre_popularity)))
        axes[1].set_yticklabels(genre_popularity.index)
        axes[1].set_xlabel('Average Popularity')
        axes[1].set_title('Average Popularity by Genre')
        axes[1].grid(True, alpha=0.3, axis='x')
    
    # Box plot of popularity bins
    df['popularity_bin'] = pd.cut(df['popularity'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    popularity_by_bin = df.groupby('popularity_bin')['popularity'].count()
    axes[2].pie(popularity_by_bin.values, labels=popularity_by_bin.index, autopct='%1.1f%%',
                colors=plt.cm.RdYlGn(np.linspace(0.2, 0.8, 5)), startangle=90)
    axes[2].set_title('Popularity Distribution by Bins')
    
    plt.tight_layout()
    save_path = output_dir / 'popularity_analysis.png'
    fig2.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved popularity analysis: {save_path}")
    plt.close(fig2)
    
    # Figure 3: Feature correlations with popularity
    fig3, ax = plt.subplots(figsize=(12, 10))
    
    numeric_cols = [col for col in feature_cols if col in df.columns]
    corr_cols = numeric_cols + ['popularity']
    corr_data = df[corr_cols].corr()
    
    mask = np.triu(np.ones_like(corr_data, dtype=bool))
    sns.heatmap(corr_data, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, ax=ax, cbar_kws={'shrink': 0.8},
                linewidths=0.5)
    ax.set_title('Feature Correlation Matrix (with Popularity)')
    
    plt.tight_layout()
    save_path = output_dir / 'feature_correlations.png'
    fig3.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved feature correlations: {save_path}")
    plt.close(fig3)


def visualize_model_architecture(model, sample_input: Tuple, output_dir: Path) -> None:
    """Visualize model architecture using torchviz."""
    try:
        from torchviz import make_dot
        
        # Resolve relative to script directory if not absolute
        if not Path(output_dir).is_absolute():
            output_dir = SCRIPT_DIR / output_dir
        output_dir = Path(output_dir).resolve()
        
        # Handle both old (4 inputs) and new (5 inputs with genre) model formats
        if len(sample_input) == 5:
            mel, lyrics, features, genre_idx, lyrics_mask = sample_input
            outputs = model(mel, lyrics, features, genre_idx, lyrics_mask)
        else:
            mel, lyrics, features, lyrics_mask = sample_input
            outputs = model(mel, lyrics, features, lyrics_mask)
        
        dot = make_dot(outputs['popularity'], params=dict(model.named_parameters()))
        
        save_path = output_dir / 'model_architecture'
        dot.render(save_path, format='png', cleanup=True)
        print(f"🏗️ Saved model architecture: {save_path}.png")
        
    except ImportError:
        print("⚠️ torchviz not installed. Install with: pip install torchviz graphviz")
    except Exception as e:
        print(f"⚠️ Model architecture visualization failed: {e}")


def create_model_summary(model, sample_input: Tuple, output_dir: Path) -> None:
    """Create detailed model summary."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    try:
        from torchinfo import summary
        
        # Handle both old (4 inputs) and new (5 inputs with genre) model formats
        if len(sample_input) == 5:
            mel, lyrics, features, genre_idx, lyrics_mask = sample_input
            input_data = (mel, lyrics, features, genre_idx, lyrics_mask)
        else:
            mel, lyrics, features, lyrics_mask = sample_input
            input_data = (mel, lyrics, features, lyrics_mask)
        
        model_stats = summary(
            model,
            input_data=input_data,
            verbose=0,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            row_settings=["var_names"]
        )
        
        save_path = output_dir / 'model_summary.txt'
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(str(model_stats))
        
        print(f"📝 Saved model summary: {save_path}")
        return model_stats
        
    except Exception as e:
        print(f"⚠️ torchinfo summary failed: {e}")
        
        # Fallback: manual summary
        from model import count_parameters
        
        summary_text = []
        summary_text.append("=" * 70)
        summary_text.append("MODEL SUMMARY - POPULARITY PREDICTION (ENHANCED)")
        summary_text.append("=" * 70)
        summary_text.append(f"\nTotal Parameters: {count_parameters(model):,}")
        summary_text.append(f"\nModel Architecture:\n{model}")
        summary_text.append("\n" + "=" * 70)
        
        save_path = output_dir / 'model_summary.txt'
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(summary_text))
        
        print(f"📝 Saved basic model summary: {save_path}")
        return None


def create_training_report(
    output_dir: Path,
    config: Dict,
    best_metrics: Dict,
    total_time: float
) -> None:
    """Create comprehensive training report."""
    # Resolve relative to script directory if not absolute
    if not Path(output_dir).is_absolute():
        output_dir = SCRIPT_DIR / output_dir
    output_dir = Path(output_dir).resolve()
    
    report = []
    report.append("=" * 80)
    report.append("TRAINING REPORT - POPULARITY PREDICTION MODEL")
    report.append("=" * 80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    report.append("📋 CONFIGURATION")
    report.append("-" * 80)
    for key, value in sorted(config.items()):
        report.append(f"  {key:.<45} {value}")
    
    report.append("\nBEST RESULTS")
    report.append("-" * 80)
    for key, value in sorted(best_metrics.items()):
        if isinstance(value, float):
            report.append(f"  {key:.<45} {value:.6f}")
        else:
            report.append(f"  {key:.<45} {value}")
    
    report.append("\n⏱️ TRAINING TIME")
    report.append("-" * 80)
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    report.append(f"  Total time:................................ {hours}h {minutes}m {seconds}s")
    if config.get('epochs'):
        report.append(f"  Time per epoch:............................ {total_time / config['epochs']:.2f}s")
    
    report.append("\n📁 OUTPUT FILES")
    report.append("-" * 80)
    for sub in ['checkpoints', 'visualizations', 'predictions']:
        sub_path = output_dir / sub
        if sub_path.exists():
            files = list(sub_path.glob('*'))
            report.append(f"  {sub}/")
            for f in sorted(files)[:5]:
                report.append(f"    - {f.name}")
            if len(files) > 5:
                report.append(f"    ... and {len(files) - 5} more files")
    
    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    # Save report
    save_path = output_dir / 'training_report.txt'
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\nSaved training report: {save_path}")
    print('\n'.join(report))


# Need to import pandas for dataset statistics
import pandas as pd


if __name__ == "__main__":
    # Test visualizations
    print("Testing visualization utilities...")
    
    output_dir = Path("outputs/test_viz")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Test TrainingVisualizer
    viz = TrainingVisualizer(output_dir)
    
    for epoch in range(1, 11):
        train_metrics = {
            'loss': 1.0 - 0.08 * epoch + np.random.rand() * 0.1,
            'mse': 0.5 - 0.04 * epoch + np.random.rand() * 0.05,
            'mae': 0.3 - 0.025 * epoch + np.random.rand() * 0.03,
            'r2': 0.5 + 0.04 * epoch + np.random.rand() * 0.05
        }
        val_metrics = {
            'loss': 1.1 - 0.07 * epoch + np.random.rand() * 0.12,
            'mse': 0.55 - 0.035 * epoch + np.random.rand() * 0.06,
            'mae': 0.35 - 0.02 * epoch + np.random.rand() * 0.04,
            'r2': 0.45 + 0.035 * epoch + np.random.rand() * 0.06
        }
        lr = 1e-4 * (0.5 ** (epoch / 3))
        
        viz.update(epoch, train_metrics, val_metrics, lr)
    
    viz.save_metrics()
    viz.close()
    
    # Test final results plot
    plot_final_results(output_dir / 'training_metrics.json', output_dir)
    
    # Test predictions plot
    np.random.seed(42)
    predictions = np.random.randn(100) * 20 + 50
    targets = predictions + np.random.randn(100) * 10
    uncertainties = np.abs(np.random.randn(100)) * 5 + 1
    plot_predictions_vs_actual(predictions, targets, uncertainties, output_dir)
    
    # Test feature importance
    feature_names = ['tempo', 'energy', 'danceability', 'valence', 'acousticness']
    importance_scores = np.array([0.25, 0.2, 0.3, 0.15, 0.1])
    plot_feature_importance(feature_names, importance_scores, output_dir)
    
    print("\nVisualization tests passed!")

