"""
Visualization utilities for training and model analysis.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
import torch
from datetime import datetime

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class TrainingVisualizer:
    """Real-time training visualization"""
    
    def __init__(self, output_dir, metrics=['loss', 'mel_loss']):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = metrics
        
        # Storage for metrics
        self.train_metrics = {metric: [] for metric in metrics}
        self.val_metrics = {metric: [] for metric in metrics}
        self.epochs = []
        self.learning_rates = []
        
        # Create figure
        self.setup_figure()
    
    def setup_figure(self):
        """Setup matplotlib figure for real-time plotting"""
        n_plots = len(self.metrics) + 1  # metrics + learning rate
        self.fig, self.axes = plt.subplots(n_plots, 1, figsize=(12, 4*n_plots))
        if n_plots == 1:
            self.axes = [self.axes]
        
        self.fig.suptitle('Training Progress', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    def update(self, epoch, train_metrics, val_metrics, lr):
        """Update plots with new metrics"""
        self.epochs.append(epoch)
        self.learning_rates.append(lr)
        
        for metric in self.metrics:
            if metric in train_metrics:
                self.train_metrics[metric].append(train_metrics[metric])
            if metric in val_metrics:
                self.val_metrics[metric].append(val_metrics[metric])
        
        self.plot()
    
    def plot(self):
        """Update the plots"""
        for ax in self.axes:
            ax.clear()
        
        # Plot each metric
        for idx, metric in enumerate(self.metrics):
            ax = self.axes[idx]
            
            if self.train_metrics[metric]:
                ax.plot(self.epochs, self.train_metrics[metric], 
                       label=f'Train {metric}', marker='o', linewidth=2, markersize=4)
            
            if self.val_metrics[metric]:
                ax.plot(self.epochs, self.val_metrics[metric], 
                       label=f'Val {metric}', marker='s', linewidth=2, markersize=4)
            
            ax.set_xlabel('Epoch', fontweight='bold')
            ax.set_ylabel(metric.replace('_', ' ').title(), fontweight='bold')
            ax.set_title(f'{metric.replace("_", " ").title()} over Epochs', fontweight='bold')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
        
        # Plot learning rate
        ax = self.axes[-1]
        ax.plot(self.epochs, self.learning_rates, 
               label='Learning Rate', marker='o', linewidth=2, markersize=4, color='red')
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Learning Rate', fontweight='bold')
        ax.set_title('Learning Rate Schedule', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        # Save figure
        save_path = self.output_dir / 'training_progress.png'
        self.fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training plot: {save_path}")
    
    def save_metrics(self):
        """Save metrics to JSON"""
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
    
    def close(self):
        """Close the figure"""
        plt.close(self.fig)


def plot_final_results(metrics_file, output_dir):
    """Create publication-quality plots of final results"""
    output_dir = Path(output_dir)
    
    # Load metrics
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    epochs = data['epochs']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Loss curves
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(epochs, data['train']['loss'], label='Train Loss', linewidth=2, marker='o', markersize=3)
    ax1.plot(epochs, data['val']['loss'], label='Val Loss', linewidth=2, marker='s', markersize=3)
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Loss', fontweight='bold')
    ax1.set_title('Training and Validation Loss', fontweight='bold', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Mel loss
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(epochs, data['train']['mel_loss'], label='Train Mel Loss', linewidth=2, marker='o', markersize=3)
    ax2.plot(epochs, data['val']['mel_loss'], label='Val Mel Loss', linewidth=2, marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('Mel Loss (MAE)', fontweight='bold')
    ax2.set_title('Mel-Spectrogram Reconstruction Loss', fontweight='bold', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Learning rate
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(epochs, data['learning_rates'], linewidth=2, marker='o', markersize=3, color='red')
    ax3.set_xlabel('Epoch', fontweight='bold')
    ax3.set_ylabel('Learning Rate', fontweight='bold')
    ax3.set_title('Learning Rate Schedule (Cosine Annealing)', fontweight='bold', fontsize=12)
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    # 4. Train vs Val comparison
    ax4 = plt.subplot(2, 2, 4)
    if len(epochs) > 0:
        train_val_ratio = np.array(data['val']['loss']) / np.array(data['train']['loss'])
        ax4.plot(epochs, train_val_ratio, linewidth=2, marker='o', markersize=3, color='purple')
        ax4.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='Perfect fit')
        ax4.set_xlabel('Epoch', fontweight='bold')
        ax4.set_ylabel('Val Loss / Train Loss', fontweight='bold')
        ax4.set_title('Overfitting Detection (closer to 1 is better)', fontweight='bold', fontsize=12)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    save_path = output_dir / 'final_training_results.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved final results plot: {save_path}")
    plt.close()


def visualize_model_architecture(model, sample_input, output_dir):
    """Visualize model architecture for diffusion model"""
    try:
        from torchviz import make_dot
        
        output_dir = Path(output_dir)
        
        noisy_mel, timesteps, lyrics, features, lyrics_mask = sample_input
        output, _ = model(noisy_mel, timesteps, lyrics, features, lyrics_mask)
        
        dot = make_dot(output, params=dict(model.named_parameters()))
        
        save_path = output_dir / 'model_architecture'
        dot.render(save_path, format='png', cleanup=True)
        print(f"🏗️  Saved model architecture: {save_path}.png")
        
    except ImportError:
        print("⚠️  torchviz not installed. Install with: pip install torchviz graphviz")
    except Exception as e:
        print(f"⚠️  Model architecture visualization failed: {e}")


def create_model_summary(model, sample_input, output_dir):
    """Create detailed model summary for diffusion model"""
    from torchinfo import summary
    
    output_dir = Path(output_dir)
    
    try:
        noisy_mel, timesteps, lyrics, features, lyrics_mask = sample_input
        model_stats = summary(
            model,
            input_data=(noisy_mel, timesteps, lyrics, features, lyrics_mask),
            verbose=0,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            row_settings=["var_names"]
        )
        
        # Save to file
        save_path = output_dir / 'model_summary.txt'
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(str(model_stats))
        
        print(f"📝 Saved model summary: {save_path}")
        
        return model_stats
    except RuntimeError as e:
        # Fallback: Create a basic summary manually
        print(f"⚠️  torchinfo failed (known issue with nested tensors), creating basic summary...")
        
        from model import count_parameters
        
        summary_text = []
        summary_text.append("=" * 70)
        summary_text.append("MODEL SUMMARY")
        summary_text.append("=" * 70)
        summary_text.append(f"\nTotal Parameters: {count_parameters(model):,}")
        summary_text.append(f"\nModel Architecture:\n{model}")
        summary_text.append("\n" + "=" * 70)
        
        save_path = output_dir / 'model_summary.txt'
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(summary_text))
        
        print(f"📝 Saved basic model summary: {save_path}")
        return None


def plot_mel_spectrogram_comparison(real_mel, pred_mel, output_dir, epoch):
    """Plot comparison of real vs predicted mel-spectrograms"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Real mel
    im1 = axes[0].imshow(real_mel, aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title('Real Mel-Spectrogram', fontweight='bold')
    axes[0].set_xlabel('Time Frame')
    axes[0].set_ylabel('Mel Bin')
    plt.colorbar(im1, ax=axes[0])
    
    # Predicted mel
    im2 = axes[1].imshow(pred_mel, aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title('Predicted Mel-Spectrogram', fontweight='bold')
    axes[1].set_xlabel('Time Frame')
    axes[1].set_ylabel('Mel Bin')
    plt.colorbar(im2, ax=axes[1])
    
    # Difference
    diff = np.abs(real_mel - pred_mel)
    im3 = axes[2].imshow(diff, aspect='auto', origin='lower', cmap='hot')
    axes[2].set_title('Absolute Difference', fontweight='bold')
    axes[2].set_xlabel('Time Frame')
    axes[2].set_ylabel('Mel Bin')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    
    save_path = output_dir / f'mel_comparison_epoch_{epoch}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved mel-spectrogram comparison: {save_path}")
    plt.close()


def create_training_report(output_dir, config, best_metrics, total_time):
    """Create a comprehensive training report"""
    output_dir = Path(output_dir)
    
    report = []
    report.append("=" * 80)
    report.append("TRAINING REPORT")
    report.append("=" * 80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    report.append("📋 CONFIGURATION")
    report.append("-" * 80)
    for key, value in config.items():
        report.append(f"  {key:.<40} {value}")
    
    report.append("\nBEST RESULTS")
    report.append("-" * 80)
    for key, value in best_metrics.items():
        if isinstance(value, float):
            report.append(f"  {key:.<40} {value:.6f}")
        else:
            report.append(f"  {key:.<40} {value}")
    
    report.append("\n⏱️  TRAINING TIME")
    report.append("-" * 80)
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    report.append(f"  Total time:............................ {hours}h {minutes}m {seconds}s")
    report.append(f"  Time per epoch:........................ {total_time / config['epochs']:.2f}s")
    
    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    # Save report
    save_path = output_dir / 'training_report.txt'
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\nSaved training report: {save_path}")
    
    # Also print to console
    print('\n'.join(report))


def plot_dataset_statistics(dataset, output_dir):
    """Plot dataset statistics"""
    import pandas as pd
    
    output_dir = Path(output_dir)
    df = dataset.df
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Feature distributions
    feature_cols = dataset.feature_cols
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    
    for idx, col in enumerate(feature_cols, 1):
        ax = plt.subplot(n_rows, n_cols, idx)
        if col in df.columns:
            df[col].hist(bins=50, ax=ax, edgecolor='black', alpha=0.7)
            ax.set_title(col, fontweight='bold')
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = output_dir / 'dataset_feature_distributions.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved dataset statistics: {save_path}")
    plt.close()
    
    # 2. Correlation heatmap
    if len(feature_cols) > 0:
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Select only numeric columns that exist
        numeric_cols = [col for col in feature_cols if col in df.columns]
        corr_data = df[numeric_cols].corr()
        
        sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        
        save_path = output_dir / 'feature_correlation_heatmap.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved correlation heatmap: {save_path}")
        plt.close()


if __name__ == "__main__":
    # Test visualizations
    print("Testing visualization utilities...")
    
    # Test TrainingVisualizer
    output_dir = Path("outputs/test_viz")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    viz = TrainingVisualizer(output_dir)
    
    # Simulate training
    for epoch in range(1, 11):
        train_metrics = {
            'loss': 1.0 - 0.08 * epoch + np.random.rand() * 0.1,
            'mel_loss': 0.9 - 0.07 * epoch + np.random.rand() * 0.1
        }
        val_metrics = {
            'loss': 1.1 - 0.07 * epoch + np.random.rand() * 0.1,
            'mel_loss': 1.0 - 0.06 * epoch + np.random.rand() * 0.1
        }
        lr = 1e-4 * (0.5 ** (epoch / 3))
        
        viz.update(epoch, train_metrics, val_metrics, lr)
    
    viz.save_metrics()
    viz.close()
    
    # Test final results plot
    plot_final_results(output_dir / 'training_metrics.json', output_dir)
    
    print("\nVisualization tests passed!")

