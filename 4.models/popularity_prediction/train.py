import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import copy
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

# Get script directory for resolving relative paths
SCRIPT_DIR = Path(__file__).parent.resolve()

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np

from model import PopularityPredictionModel, GaussianNLLLoss, count_parameters
from dataset import PopularityDataset, collate_fn
from visualizations import (
    TrainingVisualizer,
    plot_final_results,
    create_model_summary,
    visualize_model_architecture,
    plot_dataset_statistics,
    create_training_report,
    plot_predictions_vs_actual,
    plot_feature_importance
)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad = False
    
    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params = dict(self.ema_model.named_parameters())
        for name, param in model.named_parameters():
            if param.requires_grad:
                ema_params[name].data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)
    
    def state_dict(self):
        return self.ema_model.state_dict()
    
    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)


class WarmupCosineScheduler:
    """Learning rate scheduler with linear warmup and cosine annealing."""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.01):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr_ratio = min_lr_ratio
        self.base_lr = optimizer.param_groups[0]['lr']
    
    def step(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * progress)))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr


def mixup_data(x_dict: Dict[str, torch.Tensor], y: torch.Tensor, alpha: float = 0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = y.size(0)
    index = torch.randperm(batch_size, device=y.device)
    
    # Mix continuous inputs
    mixed_dict = {}
    for key, value in x_dict.items():
        if value.dtype == torch.float32:
            mixed_dict[key] = lam * value + (1 - lam) * value[index]
        else:
            mixed_dict[key] = value  # Keep discrete inputs unchanged
    
    # Mix targets
    mixed_y = lam * y + (1 - lam) * y[index]
    
    return mixed_dict, mixed_y, lam


class LabelSmoothingMSE(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Add noise to targets for smoothing
        if self.training and self.smoothing > 0:
            noise = torch.randn_like(target) * self.smoothing
            target = target + noise
        return nn.functional.mse_loss(pred, target)


class Trainer:
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create output directories - resolve relative to script directory
        output_dir = config['output_dir']
        if not Path(output_dir).is_absolute():
            # If relative path, make it relative to script directory
            self.output_dir = SCRIPT_DIR / output_dir
        else:
            self.output_dir = Path(output_dir)
        
        # Make absolute and create directories
        self.output_dir = self.output_dir.resolve()
        for sub in ['checkpoints', 'visualizations', 'predictions']:
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)
        
        print(f"Output directory: {self.output_dir}")
        
        # Save config
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # Initialize wandb if enabled
        if config.get('use_wandb', False):
            import wandb
            wandb.init(
                project=config.get('wandb_project', 'popularity-prediction'),
                config=config,
                name=config.get('experiment_name', None)
            )
        
        # Load dataset
        self._setup_data()
        
        # Build model
        self._setup_model()
        
        # Setup training components
        self._setup_training()
        
        # Setup visualization
        if config.get('visualize_training', True):
            self.visualizer = TrainingVisualizer(
                self.output_dir / 'visualizations',
                metrics=['loss', 'mse', 'mae', 'r2']
            )
        else:
            self.visualizer = None
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_val_r2 = -float('inf')
        self.patience_counter = 0
        self.start_time = None
    
    def _setup_data(self) -> None:
        """Setup datasets and data loaders."""
        print("\nLoading dataset...")
        
        self.full_dataset = PopularityDataset(
            csv_path=self.config['data_path'],
            max_lyrics_length=self.config['max_lyrics_length'],
            max_mel_frames=self.config['max_mel_frames'],
            normalize_features=True,
            normalize_target=True
        )
        
        # Save tokenizer and genre encoder
        tokenizer_path = self.output_dir / 'tokenizer.pkl'
        self.full_dataset.tokenizer.save(str(tokenizer_path))
        print(f"Saved tokenizer to {tokenizer_path}")
        
        genre_encoder_path = self.output_dir / 'genre_encoder.pkl'
        self.full_dataset.genre_encoder.save(str(genre_encoder_path))
        print(f"Saved genre encoder to {genre_encoder_path}")
        
        # Plot dataset statistics
        if self.config.get('plot_dataset', True):
            print("\nGenerating dataset statistics...")
            plot_dataset_statistics(self.full_dataset, self.output_dir / 'visualizations')
        
        # Split dataset
        n_total = len(self.full_dataset)
        n_train = int(n_total * self.config.get('train_split', 0.8))
        n_val = int(n_total * self.config.get('val_split', 0.1))
        n_test = n_total - n_train - n_val
        
        generator = torch.Generator().manual_seed(self.config.get('seed', 42))
        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            self.full_dataset, [n_train, n_val, n_test], generator=generator
        )
        
        print(f"Dataset splits: train={n_train}, val={n_val}, test={n_test}")
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config.get('num_workers', 4),
            collate_fn=collate_fn,
            pin_memory=self.device.type == 'cuda',
            drop_last=True  # Drop last incomplete batch for consistent training
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config.get('num_workers', 4),
            collate_fn=collate_fn,
            pin_memory=self.device.type == 'cuda'
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config.get('num_workers', 4),
            collate_fn=collate_fn,
            pin_memory=self.device.type == 'cuda'
        )
    
    def _setup_model(self) -> None:
        """Initialize model and optionally load checkpoint."""
        vocab_size = len(self.full_dataset.tokenizer.word2idx)
        feature_dim = len(self.full_dataset.feature_cols)
        num_genres = self.full_dataset.get_num_genres()
        
        self.model = PopularityPredictionModel(
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            num_genres=num_genres,
            mel_bins=self.config.get('mel_bins', 128),
            hidden_dim=self.config['hidden_dim'],
            num_layers=self.config.get('num_layers', 4),
            num_heads=self.config.get('num_heads', 8),
            dropout=self.config.get('dropout', 0.2),  # Increased dropout
            max_seq_len=self.config['max_lyrics_length'],
            use_augmentation=self.config.get('use_augmentation', True)
        ).to(self.device)
        
        print(f"Model parameters: {count_parameters(self.model):,}")
        
        # Visualize model
        if self.config.get('visualize_model', True):
            try:
                sample_mel = torch.randn(2, self.config.get('mel_bins', 128), self.config['max_mel_frames']).to(self.device)
                sample_lyrics = torch.randint(0, vocab_size, (2, self.config['max_lyrics_length'])).to(self.device)
                sample_features = torch.randn(2, feature_dim).to(self.device)
                sample_genre = torch.randint(0, num_genres, (2,)).to(self.device)
                sample_mask = torch.zeros(2, self.config['max_lyrics_length'], dtype=torch.bool).to(self.device)
                
                create_model_summary(
                    self.model,
                    (sample_mel, sample_lyrics, sample_features, sample_genre, sample_mask),
                    self.output_dir / 'visualizations'
                )
            except Exception as e:
                print(f"Model visualization skipped: {e}")
    
    def _setup_training(self) -> None:
        """Setup optimizer, scheduler, loss functions, and EMA."""
        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            betas=(0.9, 0.999),
            weight_decay=self.config.get('weight_decay', 0.01)  # Increased weight decay
        )
        
        # Scheduler with warmup
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=self.config.get('warmup_epochs', 5),
            total_epochs=self.config['epochs'],
            min_lr_ratio=0.01
        )
        
        # Loss functions with label smoothing
        self.mse_loss = LabelSmoothingMSE(smoothing=self.config.get('label_smoothing', 0.1))
        self.mae_loss = nn.L1Loss()
        self.nll_loss = GaussianNLLLoss()
        
        # Mixed precision
        self.use_amp = self.config.get('use_amp', True) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp) if self.device.type == 'cuda' else None
        
        # EMA
        if self.config.get('ema_decay'):
            self.ema = EMA(self.model, self.config['ema_decay'])
        else:
            self.ema = None
    
    def _compute_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        with torch.no_grad():
            mse = nn.functional.mse_loss(predictions, targets).item()
            mae = nn.functional.l1_loss(predictions, targets).item()
            
            # R-squared
            ss_res = ((targets - predictions) ** 2).sum().item()
            ss_tot = ((targets - targets.mean()) ** 2).sum().item()
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            
            metrics = {
                'mse': mse,
                'mae': mae,
                'r2': r2,
                'rmse': np.sqrt(mse)
            }
            
            if uncertainty is not None:
                nll = self.nll_loss(predictions, uncertainty, targets).item()
                metrics['nll'] = nll
                metrics['avg_uncertainty'] = uncertainty.mean().item()
        
        return metrics
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_uncertainties = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}/{self.config['epochs']}")
        
        for batch in pbar:
            # Move data to device
            mel = batch['mel'].to(self.device)
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            genre_idx = batch['genre_idx'].to(self.device)
            targets = batch['popularity'].to(self.device)
            
            # Apply mixup if enabled
            if self.config.get('use_mixup', True) and self.training:
                x_dict = {'mel': mel, 'features': features}
                x_dict, targets, _ = mixup_data(x_dict, targets, alpha=self.config.get('mixup_alpha', 0.2))
                mel = x_dict['mel']
                features = x_dict['features']
            
            # Forward pass
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs = self.model(mel, lyrics, features, genre_idx, lyrics_mask)
                predictions = outputs['popularity']
                uncertainty = outputs['uncertainty']
                
                # Compute losses
                self.mse_loss.training = True
                mse_loss = self.mse_loss(predictions, targets)
                mae_loss = self.mae_loss(predictions, targets)
                nll_loss = self.nll_loss(predictions, uncertainty, targets)
                
                # Combined loss
                loss = (
                    self.config.get('lambda_mse', 1.0) * mse_loss +
                    self.config.get('lambda_mae', 0.5) * mae_loss +
                    self.config.get('lambda_nll', 0.1) * nll_loss
                )
            
            # Backward pass
            self.optimizer.zero_grad(set_to_none=True)
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('grad_clip', 1.0))
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('grad_clip', 1.0))
                self.optimizer.step()
            
            # Update EMA
            if self.ema:
                self.ema.update(self.model)
            
            # Track metrics
            total_loss += loss.item()
            all_preds.append(predictions.detach())
            all_targets.append(targets.detach())
            all_uncertainties.append(uncertainty.detach())
            
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'mse': f"{mse_loss.item():.4f}",
                'mae': f"{mae_loss.item():.4f}"
            })
            
            # Wandb logging
            if self.config.get('use_wandb', False) and self.global_step % 10 == 0:
                import wandb
                wandb.log({
                    'train/loss': loss.item(),
                    'train/mse': mse_loss.item(),
                    'train/mae': mae_loss.item(),
                    'train/nll': nll_loss.item(),
                    'train/lr': self.optimizer.param_groups[0]['lr']
                }, step=self.global_step)
        
        # Compute epoch metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        all_uncertainties = torch.cat(all_uncertainties)
        
        metrics = self._compute_metrics(all_preds, all_targets, all_uncertainties)
        metrics['loss'] = total_loss / len(self.train_loader)
        
        return metrics
    
    @torch.no_grad()
    def validate(self, loader: Optional[DataLoader] = None) -> Dict[str, float]:
        """Run validation."""
        if loader is None:
            loader = self.val_loader
        
        model = self.ema.ema_model if self.ema else self.model
        model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_targets = []
        all_uncertainties = []
        
        for batch in tqdm(loader, desc="Validating"):
            mel = batch['mel'].to(self.device)
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            genre_idx = batch['genre_idx'].to(self.device)
            targets = batch['popularity'].to(self.device)
            
            outputs = model(mel, lyrics, features, genre_idx, lyrics_mask)
            predictions = outputs['popularity']
            uncertainty = outputs['uncertainty']
            
            self.mse_loss.training = False
            mse_loss = self.mse_loss(predictions, targets)
            mae_loss = self.mae_loss(predictions, targets)
            nll_loss = self.nll_loss(predictions, uncertainty, targets)
            
            loss = (
                self.config.get('lambda_mse', 1.0) * mse_loss +
                self.config.get('lambda_mae', 0.5) * mae_loss +
                self.config.get('lambda_nll', 0.1) * nll_loss
            )
            
            total_loss += loss.item()
            all_preds.append(predictions)
            all_targets.append(targets)
            all_uncertainties.append(uncertainty)
        
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        all_uncertainties = torch.cat(all_uncertainties)
        
        metrics = self._compute_metrics(all_preds, all_targets, all_uncertainties)
        metrics['loss'] = total_loss / len(loader)
        
        return metrics
    
    @torch.no_grad()
    def evaluate_test(self) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate on test set and return predictions."""
        model = self.ema.ema_model if self.ema else self.model
        model.eval()
        
        all_preds = []
        all_targets = []
        all_uncertainties = []
        
        for batch in tqdm(self.test_loader, desc="Testing"):
            mel = batch['mel'].to(self.device)
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            genre_idx = batch['genre_idx'].to(self.device)
            targets = batch['popularity'].to(self.device)
            
            outputs = model(mel, lyrics, features, genre_idx, lyrics_mask)
            
            all_preds.append(outputs['popularity'].cpu())
            all_targets.append(targets.cpu())
            all_uncertainties.append(outputs['uncertainty'].cpu())
        
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        all_uncertainties = torch.cat(all_uncertainties).numpy()
        
        # Denormalize
        all_preds_denorm = self.full_dataset.denormalize_popularity(
            torch.tensor(all_preds)
        ).numpy()
        all_targets_denorm = self.full_dataset.denormalize_popularity(
            torch.tensor(all_targets)
        ).numpy()
        
        # Compute metrics on denormalized values
        metrics = {
            'mse': float(np.mean((all_preds_denorm - all_targets_denorm) ** 2)),
            'mae': float(np.mean(np.abs(all_preds_denorm - all_targets_denorm))),
            'rmse': float(np.sqrt(np.mean((all_preds_denorm - all_targets_denorm) ** 2))),
        }
        
        # R-squared
        ss_res = np.sum((all_targets_denorm - all_preds_denorm) ** 2)
        ss_tot = np.sum((all_targets_denorm - np.mean(all_targets_denorm)) ** 2)
        metrics['r2'] = float(1 - (ss_res / (ss_tot + 1e-8)))
        
        return metrics, all_preds_denorm.flatten(), all_targets_denorm.flatten(), all_uncertainties.flatten()
    
    def save_checkpoint(self, is_best: bool = False, metrics: Optional[Dict] = None) -> None:
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_r2': self.best_val_r2,
            'config': self.config,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {},
            'normalization': {
                'popularity_mean': float(self.full_dataset.popularity_mean),
                'popularity_std': float(self.full_dataset.popularity_std),
                'feature_mean': self.full_dataset.feature_mean.tolist(),
                'feature_std': self.full_dataset.feature_std.tolist()
            }
        }
        
        if self.ema:
            checkpoint['ema_state_dict'] = self.ema.state_dict()
        
        # Save latest
        latest_path = self.output_dir / 'checkpoints' / 'checkpoint_latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save periodic
        if (self.epoch + 1) % self.config.get('save_every', 5) == 0:
            epoch_path = self.output_dir / 'checkpoints' / f'checkpoint_epoch_{self.epoch + 1}.pt'
            torch.save(checkpoint, epoch_path)
            print(f"Saved checkpoint: {epoch_path}")
        
        # Save best
        if is_best:
            best_path = self.output_dir / 'checkpoints' / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            print(f"Saved BEST model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load training checkpoint."""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_r2 = checkpoint.get('best_val_r2', -float('inf'))
        
        if self.ema and 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
        
        print(f"Resumed from epoch {self.epoch + 1}")
    
    @property
    def training(self) -> bool:
        return self.model.training
    
    def train(self) -> None:
        """Main training loop."""
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        
        self.start_time = time.time()
        
        for epoch in range(self.epoch, self.config['epochs']):
            self.epoch = epoch
            
            # Update learning rate
            current_lr = self.scheduler.step(epoch)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Print progress
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']}")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, MSE: {train_metrics['mse']:.4f}, "
                  f"MAE: {train_metrics['mae']:.4f}, R²: {train_metrics['r2']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, MSE: {val_metrics['mse']:.4f}, "
                  f"MAE: {val_metrics['mae']:.4f}, R²: {val_metrics['r2']:.4f}")
            print(f"  LR: {current_lr:.6f}")
            
            # Update visualizer
            if self.visualizer:
                self.visualizer.update(epoch + 1, train_metrics, val_metrics, current_lr)
            
            # Wandb logging
            if self.config.get('use_wandb', False):
                import wandb
                wandb.log({
                    'epoch': epoch + 1,
                    'val/loss': val_metrics['loss'],
                    'val/mse': val_metrics['mse'],
                    'val/mae': val_metrics['mae'],
                    'val/r2': val_metrics['r2']
                }, step=self.global_step)
            
            # Check for best model
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
                self.best_val_r2 = val_metrics['r2']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            metrics = {
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics['loss'],
                'val_r2': val_metrics['r2'],
                'learning_rate': current_lr
            }
            self.save_checkpoint(is_best=is_best, metrics=metrics)
            
            # Early stopping
            if self.config.get('early_stopping_patience'):
                if self.patience_counter >= self.config['early_stopping_patience']:
                    print(f"\nEarly stopping triggered after {self.patience_counter} epochs without improvement")
                    break
        
        # Training complete
        total_time = time.time() - self.start_time
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Best validation R²: {self.best_val_r2:.4f}")
        print(f"Total training time: {total_time / 3600:.2f} hours")
        
        # Final evaluation on test set
        print("\nEvaluating on test set...")
        test_metrics, predictions, targets, uncertainties = self.evaluate_test()
        
        print(f"\nTest Results:")
        print(f"  MSE: {test_metrics['mse']:.4f}")
        print(f"  MAE: {test_metrics['mae']:.4f}")
        print(f"  RMSE: {test_metrics['rmse']:.4f}")
        print(f"  R²: {test_metrics['r2']:.4f}")
        
        # Plot predictions vs actual
        plot_predictions_vs_actual(
            predictions, targets, uncertainties,
            self.output_dir / 'visualizations'
        )
        
        # Plot feature importance (FIXED: added .detach())
        feature_names = self.full_dataset.get_feature_names()
        feature_importance = self.model.get_feature_importance().cpu().numpy()
        plot_feature_importance(feature_names, feature_importance, self.output_dir / 'visualizations')
        
        # Save final visualizations
        if self.visualizer:
            self.visualizer.save_metrics()
            self.visualizer.close()
            
            try:
                plot_final_results(
                    self.output_dir / 'visualizations' / 'training_metrics.json',
                    self.output_dir / 'visualizations'
                )
            except Exception as e:
                print(f"Final plot generation failed: {e}")
        
        # Create training report
        best_metrics = {
            'best_val_loss': self.best_val_loss,
            'best_val_r2': self.best_val_r2,
            'test_mse': test_metrics['mse'],
            'test_mae': test_metrics['mae'],
            'test_rmse': test_metrics['rmse'],
            'test_r2': test_metrics['r2'],
            'final_epoch': self.epoch + 1,
            'total_parameters': count_parameters(self.model)
        }
        create_training_report(
            self.output_dir,
            self.config,
            best_metrics,
            total_time
        )


def main():
    parser = argparse.ArgumentParser(description='Train enhanced popularity prediction model')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, 
                        default='../../0.dataset/processed/csv/final_verified_full_features.csv',
                        help='Path to dataset CSV')
    parser.add_argument('--output_dir', type=str, default='outputs/experiment_1',
                        help='Output directory for checkpoints and visualizations')
    
    # Model arguments
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension for model')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout rate (increased for regularization)')
    parser.add_argument('--mel_bins', type=int, default=128,
                        help='Number of mel bins')
    parser.add_argument('--max_mel_frames', type=int, default=512,
                        help='Maximum mel spectrogram frames')
    parser.add_argument('--max_lyrics_length', type=int, default=256,
                        help='Maximum lyrics token length')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay rate')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value')
    parser.add_argument('--early_stopping_patience', type=int, default=15,
                        help='Early stopping patience (epochs)')
    
    # Augmentation arguments
    parser.add_argument('--use_augmentation', action='store_true', default=True,
                        help='Use spectrogram augmentation')
    parser.add_argument('--use_mixup', action='store_true', default=True,
                        help='Use mixup augmentation')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                        help='Mixup alpha parameter')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing factor')
    
    # Loss weights
    parser.add_argument('--lambda_mse', type=float, default=1.0,
                        help='MSE loss weight')
    parser.add_argument('--lambda_mae', type=float, default=0.5,
                        help='MAE loss weight')
    parser.add_argument('--lambda_nll', type=float, default=0.1,
                        help='NLL loss weight for uncertainty')
    
    # Other arguments
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--use_amp', action='store_true',
                        help='Use automatic mixed precision')
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use wandb logging')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Create config
    config = {
        'data_path': args.data_path,
        'output_dir': args.output_dir,
        'hidden_dim': args.hidden_dim,
        'num_layers': args.num_layers,
        'num_heads': args.num_heads,
        'dropout': args.dropout,
        'mel_bins': args.mel_bins,
        'max_mel_frames': args.max_mel_frames,
        'max_lyrics_length': args.max_lyrics_length,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'ema_decay': args.ema_decay,
        'grad_clip': args.grad_clip,
        'early_stopping_patience': args.early_stopping_patience,
        'use_augmentation': args.use_augmentation,
        'use_mixup': args.use_mixup,
        'mixup_alpha': args.mixup_alpha,
        'label_smoothing': args.label_smoothing,
        'lambda_mse': args.lambda_mse,
        'lambda_mae': args.lambda_mae,
        'lambda_nll': args.lambda_nll,
        'num_workers': args.num_workers,
        'use_amp': args.use_amp,
        'use_wandb': args.use_wandb,
        'seed': args.seed,
        'train_split': 0.8,
        'val_split': 0.1,
        'save_every': 5,
        'visualize_training': True,
        'visualize_model': True,
        'plot_dataset': True
    }
    
    # Create trainer
    trainer = Trainer(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
