"""
Comprehensive Model Evaluation for Popularity Prediction

This script performs in-depth analysis of the trained model including:
- Detailed metrics (R², MSE, MAE, RMSE, MAPE, etc.)
- Beautiful visualizations
- Error analysis by genre, popularity ranges
- Uncertainty calibration
- Feature importance
- Prediction distributions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import pickle
from typing import Dict, List, Tuple
from tqdm.auto import tqdm
from scipy import stats
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Set style for beautiful plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('dark_background')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10


class ModelEvaluator:
    """Comprehensive model evaluation with beautiful visualizations."""
    
    def __init__(self, model, test_loader, dataset, device, output_dir):
        self.model = model
        self.test_loader = test_loader
        self.dataset = dataset
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.predictions = None
        self.targets = None
        self.uncertainties = None
        self.genres = None
        self.metrics = {}
    
    @torch.no_grad()
    def get_predictions(self):
        """Get all predictions, targets, and uncertainties from test set."""
        print("Getting predictions from test set...")
        self.model.eval()
        
        all_preds = []
        all_targets = []
        all_uncertainties = []
        all_genres = []
        
        for batch in tqdm(self.test_loader, desc="Evaluating"):
            mel = batch['mel'].to(self.device)
            lyrics = batch['lyrics'].to(self.device)
            features = batch['features'].to(self.device)
            genre_idx = batch['genre_idx'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            targets = batch['popularity'].to(self.device)
            
            outputs = self.model(mel, lyrics, features, genre_idx, lyrics_mask)
            
            all_preds.append(outputs['popularity'].cpu())
            all_targets.append(targets.cpu())
            all_uncertainties.append(outputs['uncertainty'].cpu())
            all_genres.append(genre_idx.cpu())
        
        # Concatenate and denormalize
        self.predictions = torch.cat(all_preds).numpy().flatten()
        self.targets = torch.cat(all_targets).numpy().flatten()
        self.uncertainties = torch.cat(all_uncertainties).numpy().flatten()
        self.genres = torch.cat(all_genres).numpy().flatten()
        
        # Denormalize
        self.predictions = self.predictions * self.dataset.popularity_std + self.dataset.popularity_mean
        self.targets = self.targets * self.dataset.popularity_std + self.dataset.popularity_mean
        self.uncertainties = self.uncertainties * (self.dataset.popularity_std ** 2)
        
        print(f"Collected {len(self.predictions)} predictions")
    
    def calculate_metrics(self):
        """Calculate comprehensive metrics."""
        print("\nCalculating metrics...")
        
        # Basic metrics
        mse = mean_squared_error(self.targets, self.predictions)
        mae = mean_absolute_error(self.targets, self.predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.targets, self.predictions)
        
        # Additional metrics
        mape = np.mean(np.abs((self.targets - self.predictions) / (self.targets + 1e-8))) * 100
        
        # Median absolute error
        medae = np.median(np.abs(self.targets - self.predictions))
        
        # Pearson correlation
        pearson_r, pearson_p = stats.pearsonr(self.targets, self.predictions)
        
        # Spearman correlation
        spearman_r, spearman_p = stats.spearmanr(self.targets, self.predictions)
        
        # Residuals
        residuals = self.predictions - self.targets
        
        # Max errors
        max_error = np.max(np.abs(residuals))
        max_over = np.max(residuals)
        max_under = np.min(residuals)
        
        # Percentage within thresholds
        within_5 = np.mean(np.abs(residuals) <= 5) * 100
        within_10 = np.mean(np.abs(residuals) <= 10) * 100
        within_15 = np.mean(np.abs(residuals) <= 15) * 100
        
        self.metrics = {
            'R² Score': r2,
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'MAPE (%)': mape,
            'Median AE': medae,
            'Pearson r': pearson_r,
            'Pearson p-value': pearson_p,
            'Spearman r': spearman_r,
            'Spearman p-value': spearman_p,
            'Max Error': max_error,
            'Max Overestimate': max_over,
            'Max Underestimate': max_under,
            'Within ±5': within_5,
            'Within ±10': within_10,
            'Within ±15': within_15,
        }
        
        return self.metrics
    
    def plot_predictions_vs_actuals(self):
        """Beautiful scatter plot of predictions vs actuals."""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Scatter with density coloring
        from matplotlib.colors import LinearSegmentedColormap
        
        # Calculate density for coloring
        from scipy.stats import gaussian_kde
        xy = np.vstack([self.targets, self.predictions])
        z = gaussian_kde(xy)(xy)
        
        # Sort by density so densest points are on top
        idx = z.argsort()
        x, y, z = self.targets[idx], self.predictions[idx], z[idx]
        
        scatter = ax.scatter(x, y, c=z, s=30, alpha=0.6, cmap='viridis', edgecolors='none')
        
        # Perfect prediction line
        min_val, max_val = self.targets.min(), self.targets.max()
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=3, label='Perfect Prediction', alpha=0.8)
        
        # Confidence bands
        ax.fill_between([min_val, max_val], [min_val-10, max_val-10], [min_val+10, max_val+10],
                        alpha=0.1, color='red', label='±10 Error Band')
        
        # Labels and title
        ax.set_xlabel('Actual Popularity', fontsize=14, fontweight='bold')
        ax.set_ylabel('Predicted Popularity', fontsize=14, fontweight='bold')
        ax.set_title(f'Predictions vs Actuals (R² = {self.metrics["R² Score"]:.4f}, MAE = {self.metrics["MAE"]:.2f})',
                    fontsize=16, fontweight='bold', pad=20)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Density', fontsize=12)
        
        # Legend
        ax.legend(loc='upper left', fontsize=12, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Equal aspect ratio
        ax.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'predictions_vs_actuals.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: predictions_vs_actuals.png")
    
    def plot_residual_analysis(self):
        """Comprehensive residual analysis with 4 subplots."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        residuals = self.predictions - self.targets
        
        # 1. Residuals vs Predicted
        ax = axes[0, 0]
        ax.scatter(self.predictions, residuals, alpha=0.5, s=20, edgecolors='none')
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax.axhline(y=np.mean(residuals), color='blue', linestyle='--', linewidth=1.5, 
                  label=f'Mean = {np.mean(residuals):.2f}')
        ax.fill_between([self.predictions.min(), self.predictions.max()], -10, 10,
                        alpha=0.1, color='red')
        ax.set_xlabel('Predicted Popularity', fontsize=12, fontweight='bold')
        ax.set_ylabel('Residual (Predicted - Actual)', fontsize=12, fontweight='bold')
        ax.set_title('Residual Plot', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Residual Distribution
        ax = axes[0, 1]
        ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7, density=True)
        
        # Overlay normal distribution
        mu, sigma = residuals.mean(), residuals.std()
        x = np.linspace(residuals.min(), residuals.max(), 100)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal Fit')
        
        ax.axvline(x=0, color='green', linestyle='--', linewidth=2, label='Zero Error')
        ax.axvline(x=mu, color='blue', linestyle='--', linewidth=2, label=f'Mean = {mu:.2f}')
        ax.set_xlabel('Residual', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax.set_title(f'Residual Distribution (σ = {sigma:.2f})', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Q-Q Plot
        ax = axes[1, 0]
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 4. Absolute Error vs Actual
        ax = axes[1, 1]
        abs_errors = np.abs(residuals)
        ax.scatter(self.targets, abs_errors, alpha=0.5, s=20, edgecolors='none')
        
        # Bin by popularity and show mean error
        bins = np.linspace(self.targets.min(), self.targets.max(), 10)
        bin_centers = []
        bin_means = []
        for i in range(len(bins)-1):
            mask = (self.targets >= bins[i]) & (self.targets < bins[i+1])
            if mask.sum() > 0:
                bin_centers.append((bins[i] + bins[i+1]) / 2)
                bin_means.append(abs_errors[mask].mean())
        
        ax.plot(bin_centers, bin_means, 'r-', linewidth=3, marker='o', markersize=8,
               label='Mean Error by Bin')
        
        ax.set_xlabel('Actual Popularity', fontsize=12, fontweight='bold')
        ax.set_ylabel('Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('Absolute Error vs Actual Popularity', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: residual_analysis.png")
    
    def plot_error_distribution(self):
        """Detailed error distribution analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        residuals = self.predictions - self.targets
        abs_errors = np.abs(residuals)
        
        # 1. Error histogram with percentiles
        ax = axes[0, 0]
        n, bins, patches = ax.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7)
        
        # Color code by error magnitude
        percentile_75 = np.percentile(abs_errors, 75)
        percentile_90 = np.percentile(abs_errors, 90)
        for i, patch in enumerate(patches):
            if bins[i] < percentile_75:
                patch.set_facecolor('green')
                patch.set_alpha(0.7)
            elif bins[i] < percentile_90:
                patch.set_facecolor('orange')
                patch.set_alpha(0.7)
            else:
                patch.set_facecolor('red')
                patch.set_alpha(0.7)
        
        ax.axvline(x=np.median(abs_errors), color='blue', linestyle='--', linewidth=2,
                  label=f'Median = {np.median(abs_errors):.2f}')
        ax.axvline(x=np.mean(abs_errors), color='purple', linestyle='--', linewidth=2,
                  label=f'Mean = {np.mean(abs_errors):.2f}')
        
        ax.set_xlabel('Absolute Error', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Absolute Error Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 2. Cumulative Error Distribution
        ax = axes[0, 1]
        sorted_errors = np.sort(abs_errors)
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
        
        ax.plot(sorted_errors, cumulative, linewidth=2.5, color='blue')
        ax.axhline(y=50, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='50th percentile')
        ax.axhline(y=75, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='75th percentile')
        ax.axhline(y=90, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='90th percentile')
        ax.axvline(x=5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
        ax.axvline(x=10, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
        ax.axvline(x=15, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
        
        ax.set_xlabel('Absolute Error', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Cumulative Error Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Error by Popularity Range
        ax = axes[1, 0]
        popularity_ranges = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
        range_labels = [f'{low}-{high}' for low, high in popularity_ranges]
        range_errors = []
        
        for low, high in popularity_ranges:
            mask = (self.targets >= low) & (self.targets < high)
            if mask.sum() > 0:
                range_errors.append(abs_errors[mask].mean())
            else:
                range_errors.append(0)
        
        bars = ax.bar(range_labels, range_errors, edgecolor='black', alpha=0.7)
        
        # Color code bars
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_xlabel('Actual Popularity Range', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('Error by Popularity Range', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontweight='bold')
        
        # 4. Over/Under Prediction Analysis
        ax = axes[1, 1]
        over_pred = residuals > 5
        under_pred = residuals < -5
        accurate = np.abs(residuals) <= 5
        
        categories = ['Accurate\n(±5)', 'Overpredict\n(>+5)', 'Underpredict\n(<-5)']
        counts = [accurate.sum(), over_pred.sum(), under_pred.sum()]
        percentages = [c/len(residuals)*100 for c in counts]
        
        colors_pie = ['#2ecc71', '#e74c3c', '#3498db']
        wedges, texts, autotexts = ax.pie(percentages, labels=categories, autopct='%1.1f%%',
                                           colors=colors_pie, startangle=90, textprops={'fontsize': 12})
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(13)
        
        ax.set_title('Prediction Accuracy Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: error_distribution.png")
    
    def plot_genre_performance(self):
        """Performance breakdown by genre."""
        # Get genre names
        genre_names = {idx: name for name, idx in self.dataset.genre_encoder.genre2idx.items()}
        
        # Calculate metrics per genre
        genre_metrics = {}
        for genre_idx in np.unique(self.genres):
            mask = self.genres == genre_idx
            if mask.sum() < 5:  # Skip genres with too few samples
                continue
            
            genre_name = genre_names.get(genre_idx, f"Genre {genre_idx}")
            genre_preds = self.predictions[mask]
            genre_targets = self.targets[mask]
            
            genre_metrics[genre_name] = {
                'count': mask.sum(),
                'mae': mean_absolute_error(genre_targets, genre_preds),
                'rmse': np.sqrt(mean_squared_error(genre_targets, genre_preds)),
                'r2': r2_score(genre_targets, genre_preds)
            }
        
        # Sort by count
        sorted_genres = sorted(genre_metrics.items(), key=lambda x: x[1]['count'], reverse=True)
        top_genres = sorted_genres[:15]  # Top 15 genres
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        genres_list = [g[0] for g in top_genres]
        
        # 1. Sample counts
        ax = axes[0, 0]
        counts = [g[1]['count'] for g in top_genres]
        bars = ax.barh(genres_list, counts, edgecolor='black', alpha=0.7)
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.viridis(i / len(bars)))
        ax.set_xlabel('Number of Samples', fontsize=12, fontweight='bold')
        ax.set_title('Sample Count by Genre', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 2. MAE by genre
        ax = axes[0, 1]
        maes = [g[1]['mae'] for g in top_genres]
        bars = ax.barh(genres_list, maes, edgecolor='black', alpha=0.7)
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.RdYlGn_r(bar.get_width() / max(maes)))
        ax.set_xlabel('Mean Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('MAE by Genre', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 3. RMSE by genre
        ax = axes[1, 0]
        rmses = [g[1]['rmse'] for g in top_genres]
        bars = ax.barh(genres_list, rmses, edgecolor='black', alpha=0.7)
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.RdYlGn_r(bar.get_width() / max(rmses)))
        ax.set_xlabel('Root Mean Squared Error', fontsize=12, fontweight='bold')
        ax.set_title('RMSE by Genre', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 4. R² by genre
        ax = axes[1, 1]
        r2s = [g[1]['r2'] for g in top_genres]
        bars = ax.barh(genres_list, r2s, edgecolor='black', alpha=0.7)
        for i, bar in enumerate(bars):
            bar.set_color(plt.cm.RdYlGn(bar.get_width()))
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.5)
        ax.set_xlabel('R² Score', fontsize=12, fontweight='bold')
        ax.set_title('R² by Genre', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'genre_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: genre_performance.png")
        
        return genre_metrics
    
    def plot_uncertainty_analysis(self):
        """Analyze model uncertainty estimates."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        abs_errors = np.abs(self.predictions - self.targets)
        std_devs = np.sqrt(self.uncertainties)
        
        # 1. Uncertainty vs Error
        ax = axes[0, 0]
        scatter = ax.scatter(std_devs, abs_errors, alpha=0.5, s=20, c=self.targets,
                            cmap='viridis', edgecolors='none')
        
        # Fit line
        z = np.polyfit(std_devs, abs_errors, 1)
        p = np.poly1d(z)
        x_line = np.linspace(std_devs.min(), std_devs.max(), 100)
        ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # Ideal line
        ax.plot(x_line, x_line, 'g--', linewidth=2, alpha=0.7, label='Ideal (σ = error)')
        
        ax.set_xlabel('Predicted Std Dev (Uncertainty)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('Uncertainty vs Actual Error', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Actual Popularity', fontsize=10)
        
        # 2. Calibration plot
        ax = axes[0, 1]
        
        # Bin predictions by uncertainty
        n_bins = 10
        uncertainty_bins = np.percentile(std_devs, np.linspace(0, 100, n_bins+1))
        bin_means_unc = []
        bin_means_err = []
        
        for i in range(n_bins):
            mask = (std_devs >= uncertainty_bins[i]) & (std_devs < uncertainty_bins[i+1])
            if mask.sum() > 0:
                bin_means_unc.append(std_devs[mask].mean())
                bin_means_err.append(abs_errors[mask].mean())
        
        ax.plot(bin_means_unc, bin_means_err, 'o-', linewidth=2.5, markersize=10,
               color='blue', label='Observed')
        ax.plot([min(bin_means_unc), max(bin_means_unc)],
               [min(bin_means_unc), max(bin_means_unc)],
               'r--', linewidth=2, label='Perfect Calibration')
        
        ax.set_xlabel('Mean Predicted Uncertainty', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('Uncertainty Calibration', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Uncertainty distribution
        ax = axes[1, 0]
        ax.hist(std_devs, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        ax.axvline(x=np.mean(std_devs), color='red', linestyle='--', linewidth=2,
                  label=f'Mean = {np.mean(std_devs):.2f}')
        ax.axvline(x=np.median(std_devs), color='green', linestyle='--', linewidth=2,
                  label=f'Median = {np.median(std_devs):.2f}')
        ax.set_xlabel('Predicted Std Dev', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Uncertainty Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # 4. High/Low uncertainty comparison
        ax = axes[1, 1]
        
        # Split by median uncertainty
        median_unc = np.median(std_devs)
        low_unc_mask = std_devs < median_unc
        high_unc_mask = std_devs >= median_unc
        
        low_unc_errors = abs_errors[low_unc_mask]
        high_unc_errors = abs_errors[high_unc_mask]
        
        box_data = [low_unc_errors, high_unc_errors]
        bp = ax.boxplot(box_data, labels=['Low Uncertainty', 'High Uncertainty'],
                       patch_artist=True, showmeans=True)
        
        colors = ['lightgreen', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Absolute Error', fontsize=12, fontweight='bold')
        ax.set_title('Error Distribution by Uncertainty Level', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add statistics
        stats_text = f"Low Unc: μ={low_unc_errors.mean():.2f}, σ={low_unc_errors.std():.2f}\n"
        stats_text += f"High Unc: μ={high_unc_errors.mean():.2f}, σ={high_unc_errors.std():.2f}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'uncertainty_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: uncertainty_analysis.png")
    
    def plot_metrics_summary(self):
        """Beautiful summary of all metrics."""
        fig = plt.figure(figsize=(14, 30))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Main metrics table
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('tight')
        ax1.axis('off')
        
        # Format metrics for table
        table_data = []
        for key, value in self.metrics.items():
            if isinstance(value, float):
                if abs(value) < 0.01 and value != 0:
                    formatted = f"{value:.2e}"
                else:
                    formatted = f"{value:.4f}"
            else:
                formatted = str(value)
            table_data.append([key, formatted])
        
        table = ax1.table(cellText=table_data, colLabels=['Metric', 'Value'],
                         cellLoc='left', loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 5)
        
        # Style the table
        for i in range(len(table_data) + 1):
            if i == 0:
                table[(i, 0)].set_facecolor('#4CAF50')
                table[(i, 1)].set_facecolor('#4CAF50')
                table[(i, 0)].set_text_props(weight='bold', color='white')
                table[(i, 1)].set_text_props(weight='bold', color='white')
            else:
                if i % 2 == 0:
                    table[(i, 0)].set_facecolor('#f0f0f0')
                    table[(i, 1)].set_facecolor('#f0f0f0')
        
        
        # Key metrics visualization
        ax2 = fig.add_subplot(gs[1, 0])
        metrics_to_plot = ['R² Score', 'MAE', 'RMSE']
        values = [self.metrics[m] for m in metrics_to_plot]
        colors_bar = ['#2ecc71', '#3498db', '#e74c3c']
        bars = ax2.bar(metrics_to_plot, values, color=colors_bar, edgecolor='black', alpha=0.7)
        ax2.set_ylabel('Value', fontsize=12, fontweight='bold')
        ax2.set_title('Key Metrics', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # Accuracy thresholds
        ax3 = fig.add_subplot(gs[1, 1])
        thresholds = ['Within ±5', 'Within ±10', 'Within ±15']
        percentages = [self.metrics[t] for t in thresholds]
        colors_thresh = ['#2ecc71', '#f39c12', '#e74c3c']
        bars = ax3.bar(thresholds, percentages, color=colors_thresh, edgecolor='black', alpha=0.7)
        ax3.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax3.set_title('Prediction Accuracy', fontsize=14, fontweight='bold')
        ax3.set_ylim(0, 100)
        ax3.grid(True, alpha=0.3, axis='y')
        
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontweight='bold')
        
        # Statistical summary
        ax4 = fig.add_subplot(gs[2, :])
        summary_text = f"""
        STATISTICAL SUMMARY
        {'='*60}
        
        Dataset Size: {len(self.predictions)} samples
        
        Predictions:  Mean={self.predictions.mean():.2f}, Std={self.predictions.std():.2f}, Range=[{self.predictions.min():.1f}, {self.predictions.max():.1f}]
        Actuals:      Mean={self.targets.mean():.2f}, Std={self.targets.std():.2f}, Range=[{self.targets.min():.1f}, {self.targets.max():.1f}]
        Residuals:    Mean={(self.predictions-self.targets).mean():.2f}, Std={(self.predictions-self.targets).std():.2f}
        
        Correlation:  Pearson r={self.metrics['Pearson r']:.4f} (p={self.metrics['Pearson p-value']:.2e})
                     Spearman r={self.metrics['Spearman r']:.4f} (p={self.metrics['Spearman p-value']:.2e})
        
        Error Range:  Max Overestimate={self.metrics['Max Overestimate']:.2f}, Max Underestimate={self.metrics['Max Underestimate']:.2f}
        """
        
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax4.axis('off')
        
        plt.savefig(self.output_dir / 'metrics_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: metrics_summary.png")
    
    def save_detailed_results(self):
        """Save detailed results to CSV and JSON."""
        # Save predictions
        results_df = pd.DataFrame({
            'actual': self.targets,
            'predicted': self.predictions,
            'error': self.predictions - self.targets,
            'abs_error': np.abs(self.predictions - self.targets),
            'uncertainty': self.uncertainties,
            'genre_idx': self.genres
        })
        results_df.to_csv(self.output_dir / 'detailed_predictions.csv', index=False)
        print("Saved: detailed_predictions.csv")
        
        # Save metrics
        with open(self.output_dir / 'evaluation_metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print("Saved: evaluation_metrics.json")
    
    def generate_report(self):
        """Generate complete evaluation report."""
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        # Get predictions
        if self.predictions is None:
            self.get_predictions()
        
        # Calculate metrics
        self.calculate_metrics()
        
        # Print metrics
        print("\nPERFORMANCE METRICS:")
        print("-" * 60)
        for key, value in self.metrics.items():
            if isinstance(value, float):
                if abs(value) < 0.01 and value != 0:
                    print(f"  {key:25s}: {value:.2e}")
                else:
                    print(f"  {key:25s}: {value:.4f}")
            else:
                print(f"  {key:25s}: {value}")
        print("-" * 60)
        
        # Generate all plots
        print("\nGenerating visualizations...")
        self.plot_predictions_vs_actuals()
        self.plot_residual_analysis()
        self.plot_error_distribution()
        self.plot_genre_performance()
        self.plot_uncertainty_analysis()
        self.plot_metrics_summary()
        
        # Save detailed results
        self.save_detailed_results()
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETE!")
        print(f"All results saved to: {self.output_dir}")
        print("="*60 + "\n")


def evaluate_model(model_path, test_loader, dataset, output_dir, device=None):
    """
    Main function to evaluate a trained model.
    
    Args:
        model_path: Path to saved model checkpoint
        test_loader: DataLoader for test set
        dataset: Dataset object (for denormalization)
        output_dir: Directory to save results
        device: Device to run evaluation on
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print(f"Loading model from {model_path}...")
    # Use weights_only=False for PyTorch 2.6+ compatibility with older checkpoints
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Assuming model is already created elsewhere, just load state dict
    # For standalone use, you'd need to recreate the model here
    model = checkpoint.get('model')  # Or recreate based on config
    if model is None:
        raise ValueError("Model not found in checkpoint. Please provide model instance.")
    
    model = model.to(device)
    model.eval()
    
    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader, dataset, device, output_dir)
    
    # Run evaluation
    evaluator.generate_report()
    
    return evaluator.metrics


if __name__ == "__main__":
    print("This is a module for model evaluation.")
    print("Import and use evaluate_model() or ModelEvaluator class.")

