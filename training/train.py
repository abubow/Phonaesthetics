"""
Training script for multi-modal audio generation.
"""
import os
# Fix OpenMP conflict before importing torch
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import argparse
from tqdm import tqdm
import wandb
import json
from datetime import datetime

from model import MultiModalAudioGenerator, Discriminator, count_parameters
from dataset import MusicDataset, collate_fn
from visualizations import (
    TrainingVisualizer, 
    plot_final_results, 
    visualize_model_architecture,
    create_model_summary,
    plot_mel_spectrogram_comparison,
    create_training_report,
    plot_dataset_statistics
)

class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for organization
        (self.output_dir / 'checkpoints').mkdir(exist_ok=True)
        (self.output_dir / 'visualizations').mkdir(exist_ok=True)
        (self.output_dir / 'samples').mkdir(exist_ok=True)
        
        # Initialize wandb if enabled
        if config.get('use_wandb', False):
            wandb.init(project=config.get('wandb_project', 'audio-generation'), config=config)
        
        # Load dataset
        print("\nLoading dataset...")
        self.full_dataset = MusicDataset(
            csv_path=config['data_path'],
            max_lyrics_length=config['max_lyrics_length'],
            mel_bins=config['mel_bins'],
            max_mel_frames=config['max_mel_frames'],
            sr=config['sr'],
            hop_length=config['hop_length']
        )
        
        # Save tokenizer
        tokenizer_path = self.output_dir / 'tokenizer.pkl'
        self.full_dataset.tokenizer.save(tokenizer_path)
        print(f"Saved tokenizer to {tokenizer_path}")
        
        # Plot dataset statistics
        if config.get('plot_dataset', True):
            print("\n📊 Generating dataset statistics...")
            plot_dataset_statistics(self.full_dataset, self.output_dir / 'visualizations')
        
        # Split dataset
        train_size = int(0.9 * len(self.full_dataset))
        val_size = len(self.full_dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(
            self.full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        print(f"Train size: {len(self.train_dataset)}")
        print(f"Val size: {len(self.val_dataset)}")
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
            collate_fn=collate_fn,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            collate_fn=collate_fn,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        # Initialize model
        print("\nInitializing model...")
        vocab_size = len(self.full_dataset.tokenizer.word2idx)
        feature_dim = len(self.full_dataset.feature_cols)
        
        self.model = MultiModalAudioGenerator(
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            mel_bins=config['mel_bins'],
            max_frames=config['max_mel_frames'],
            hidden_dim=config['hidden_dim']
        ).to(self.device)
        
        print(f"Model parameters: {count_parameters(self.model):,}")
        
        # Create model summary and visualizations
        if config.get('visualize_model', True):
            print("\n🏗️  Creating model visualizations...")
            sample_lyrics = torch.randint(0, vocab_size, (2, config['max_lyrics_length'])).to(self.device)
            sample_features = torch.randn(2, feature_dim).to(self.device)
            sample_mask = torch.zeros(2, config['max_lyrics_length'], dtype=torch.bool).to(self.device)
            
            try:
                create_model_summary(
                    self.model,
                    (sample_lyrics, sample_features, sample_mask),
                    self.output_dir / 'visualizations'
                )
            except Exception as e:
                print(f"⚠️  Could not create model summary: {e}")
            
            try:
                visualize_model_architecture(
                    self.model,
                    (sample_lyrics, sample_features, sample_mask),
                    self.output_dir / 'visualizations'
                )
            except Exception as e:
                print(f"⚠️  Could not visualize architecture: {e}")
        
        # Optional discriminator for GAN training
        if config.get('use_gan', False):
            self.discriminator = Discriminator(mel_bins=config['mel_bins']).to(self.device)
            print(f"Discriminator parameters: {count_parameters(self.discriminator):,}")
        else:
            self.discriminator = None
        
        # Optimizers
        self.optimizer_g = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.999),
            weight_decay=config['weight_decay']
        )
        
        if self.discriminator is not None:
            self.optimizer_d = optim.AdamW(
                self.discriminator.parameters(),
                lr=config['learning_rate'] * 0.5,
                betas=(0.9, 0.999),
                weight_decay=config['weight_decay']
            )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_g,
            T_max=config['epochs'],
            eta_min=config['learning_rate'] * 0.01
        )
        
        # Loss functions
        self.criterion_mel = nn.L1Loss()  # MAE for mel-spectrogram
        self.criterion_gan = nn.BCEWithLogitsLoss() if self.discriminator else None
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.start_time = None
        
        # Initialize visualizer
        if config.get('visualize_training', True):
            self.visualizer = TrainingVisualizer(
                self.output_dir / 'visualizations',
                metrics=['loss', 'mel_loss']
            )
        else:
            self.visualizer = None
    
    def train_epoch(self):
        self.model.train()
        if self.discriminator is not None:
            self.discriminator.train()
        
        total_loss = 0
        total_mel_loss = 0
        total_gan_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch+1}/{self.config['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            mel_target = batch['mel'].to(self.device)
            
            # Generator forward pass
            mel_pred = self.model(lyrics, features, lyrics_mask)
            
            # Mel reconstruction loss
            mel_loss = self.criterion_mel(mel_pred, mel_target)
            
            loss = mel_loss
            
            # GAN training (optional)
            if self.discriminator is not None and self.epoch >= self.config.get('gan_start_epoch', 5):
                # Train discriminator
                self.optimizer_d.zero_grad()
                
                # Real samples
                real_logits = self.discriminator(mel_target)
                real_loss = self.criterion_gan(real_logits, torch.ones_like(real_logits))
                
                # Fake samples
                fake_logits = self.discriminator(mel_pred.detach())
                fake_loss = self.criterion_gan(fake_logits, torch.zeros_like(fake_logits))
                
                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                self.optimizer_d.step()
                
                # Generator adversarial loss
                gen_logits = self.discriminator(mel_pred)
                gan_loss = self.criterion_gan(gen_logits, torch.ones_like(gen_logits))
                
                loss = mel_loss + self.config.get('gan_weight', 0.1) * gan_loss
                total_gan_loss += gan_loss.item()
            
            # Backward pass
            self.optimizer_g.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer_g.step()
            
            # Update metrics
            total_loss += loss.item()
            total_mel_loss += mel_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mel': f'{mel_loss.item():.4f}'
            })
            
            self.global_step += 1
            
            # Log to wandb
            if self.config.get('use_wandb', False) and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/mel_loss': mel_loss.item(),
                    'train/lr': self.optimizer_g.param_groups[0]['lr'],
                    'global_step': self.global_step
                })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_mel_loss = total_mel_loss / len(self.train_loader)
        
        return {
            'loss': avg_loss,
            'mel_loss': avg_mel_loss
        }
    
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        
        total_loss = 0
        total_mel_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            mel_target = batch['mel'].to(self.device)
            
            mel_pred = self.model(lyrics, features, lyrics_mask)
            mel_loss = self.criterion_mel(mel_pred, mel_target)
            
            total_loss += mel_loss.item()
            total_mel_loss += mel_loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        avg_mel_loss = total_mel_loss / len(self.val_loader)
        
        return {
            'loss': avg_loss,
            'mel_loss': avg_mel_loss
        }
    
    def save_checkpoint(self, is_best=False, metrics=None):
        """Save model checkpoint with comprehensive metadata"""
        from datetime import datetime
        
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer_g.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {}
        }
        
        if self.discriminator is not None:
            checkpoint['discriminator_state_dict'] = self.discriminator.state_dict()
            checkpoint['optimizer_d_state_dict'] = self.optimizer_d.state_dict()
        
        # Save latest checkpoint
        latest_path = self.output_dir / 'checkpoints' / 'checkpoint_latest.pt'
        torch.save(checkpoint, latest_path)
        
        # Save epoch checkpoint (every N epochs)
        if (self.epoch + 1) % self.config.get('save_every', 5) == 0:
            epoch_path = self.output_dir / 'checkpoints' / f'checkpoint_epoch_{self.epoch+1}.pt'
            torch.save(checkpoint, epoch_path)
            print(f"💾 Saved checkpoint: {epoch_path}")
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'checkpoints' / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            print(f"✅ Saved BEST model to {best_path}")
            print(f"   Best val loss: {self.best_val_loss:.6f}")
    
    @torch.no_grad()
    def generate_sample(self):
        """Generate a sample mel-spectrogram for visualization"""
        self.model.eval()
        
        # Get a sample from validation set
        sample = next(iter(self.val_loader))
        lyrics = sample['lyrics'][:1].to(self.device)
        lyrics_mask = sample['lyrics_mask'][:1].to(self.device)
        features = sample['features'][:1].to(self.device)
        mel_target = sample['mel'][:1].to(self.device)
        
        # Generate prediction
        mel_pred = self.model(lyrics, features, lyrics_mask)
        
        return mel_target[0].cpu().numpy(), mel_pred[0].cpu().numpy()
    
    def train(self):
        import time
        
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)
        
        self.start_time = time.time()
        
        for epoch in range(self.config['epochs']):
            self.epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            current_lr = self.optimizer_g.param_groups[0]['lr']
            self.scheduler.step()
            
            # Print metrics
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | Mel: {train_metrics['mel_loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Mel: {val_metrics['mel_loss']:.4f}")
            print(f"  LR: {current_lr:.6f}")
            
            # Update visualizations
            if self.visualizer is not None:
                self.visualizer.update(epoch + 1, train_metrics, val_metrics, current_lr)
            
            # Generate sample mel-spectrogram visualization
            if (epoch + 1) % self.config.get('sample_every', 10) == 0:
                try:
                    real_mel, pred_mel = self.generate_sample()
                    plot_mel_spectrogram_comparison(
                        real_mel, pred_mel,
                        self.output_dir / 'visualizations' / 'samples',
                        epoch + 1
                    )
                except Exception as e:
                    print(f"⚠️  Could not generate sample: {e}")
            
            # Log to wandb
            if self.config.get('use_wandb', False):
                wandb.log({
                    'epoch': epoch,
                    'val/loss': val_metrics['loss'],
                    'val/mel_loss': val_metrics['mel_loss']
                })
            
            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']
            
            # Combine metrics for checkpoint
            all_metrics = {
                'train_loss': train_metrics['loss'],
                'train_mel_loss': train_metrics['mel_loss'],
                'val_loss': val_metrics['loss'],
                'val_mel_loss': val_metrics['mel_loss'],
                'learning_rate': current_lr
            }
            
            self.save_checkpoint(is_best=is_best, metrics=all_metrics)
        
        # Training complete
        total_time = time.time() - self.start_time
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Total training time: {total_time/3600:.2f} hours")
        
        # Finalize visualizations
        if self.visualizer is not None:
            self.visualizer.save_metrics()
            self.visualizer.close()
            
            # Create final plots
            try:
                plot_final_results(
                    self.output_dir / 'visualizations' / 'training_metrics.json',
                    self.output_dir / 'visualizations'
                )
            except Exception as e:
                print(f"⚠️  Could not create final plots: {e}")
        
        # Create training report
        best_metrics = {
            'best_val_loss': self.best_val_loss,
            'final_epoch': self.config['epochs'],
            'total_parameters': count_parameters(self.model)
        }
        
        create_training_report(
            self.output_dir,
            self.config,
            best_metrics,
            total_time
        )

def main():
    parser = argparse.ArgumentParser(description='Train multi-modal audio generation model')
    parser.add_argument('--data_path', type=str, default='../0.dataset/processed/csv/final_verified_full_features.csv')
    parser.add_argument('--output_dir', type=str, default='outputs/experiment_1')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--max_lyrics_length', type=int, default=256)
    parser.add_argument('--max_mel_frames', type=int, default=256)
    parser.add_argument('--use_gan', action='store_true')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--num_workers', type=int, default=2)
    
    args = parser.parse_args()
    
    config = {
        'data_path': args.data_path,
        'output_dir': args.output_dir,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': 1e-5,
        'hidden_dim': args.hidden_dim,
        'max_lyrics_length': args.max_lyrics_length,
        'mel_bins': 80,
        'max_mel_frames': args.max_mel_frames,
        'sr': 22050,
        'hop_length': 512,
        'use_gan': args.use_gan,
        'gan_start_epoch': 10,
        'gan_weight': 0.1,
        'use_wandb': args.use_wandb,
        'wandb_project': 'multimodal-audio-generation',
        'save_every': 5,
        'num_workers': args.num_workers,
        # Visualization settings
        'visualize_training': True,
        'visualize_model': True,
        'plot_dataset': True,
        'sample_every': 10  # Generate sample every N epochs
    }
    
    # Save config
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    # Train
    trainer = Trainer(config)
    trainer.train()

if __name__ == "__main__":
    main()

