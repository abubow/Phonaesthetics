import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda import amp
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import wandb

from model import MultiModalDiffusion, DiffusionSchedule, count_parameters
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


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        ema_params = dict(self.ema_model.named_parameters())
        for name, param in model.named_parameters():
            ema_params[name].data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        self.output_dir = Path(config['output_dir'])
        for sub in ['checkpoints', 'visualizations', 'samples']:
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)

        if config.get('use_wandb', False):
            wandb.init(project=config.get('wandb_project', 'audio-generation'), config=config)

        print("\nLoading dataset...")
        self.full_dataset = MusicDataset(
            csv_path=config['data_path'],
            max_lyrics_length=config['max_lyrics_length'],
            mel_bins=config['mel_bins'],
            max_mel_frames=config['max_mel_frames'],
            sr=config['sr'],
            hop_length=config['hop_length']
        )

        tokenizer_path = self.output_dir / 'tokenizer.pkl'
        self.full_dataset.tokenizer.save(tokenizer_path)
        print(f"Saved tokenizer to {tokenizer_path}")

        if config.get('plot_dataset', True):
            print("\nGenerating dataset statistics...")
            plot_dataset_statistics(self.full_dataset, self.output_dir / 'visualizations')

        train_size = int(0.9 * len(self.full_dataset))
        val_size = len(self.full_dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(
            self.full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
            collate_fn=collate_fn,
            pin_memory=self.device.type == 'cuda'
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            collate_fn=collate_fn,
            pin_memory=self.device.type == 'cuda'
        )

        vocab_size = len(self.full_dataset.tokenizer.word2idx)
        feature_dim = len(self.full_dataset.feature_cols)

        self.model = MultiModalDiffusion(
            vocab_size=vocab_size,
            feature_dim=feature_dim,
            mel_bins=config['mel_bins'],
            max_frames=config['max_mel_frames'],
            hidden_dim=config['hidden_dim'],
            base_channels=config['base_channels']
        ).to(self.device)
        print(f"Model parameters: {count_parameters(self.model):,}")

        if config.get('visualize_model', True):
            sample_mel = torch.randn(2, config['mel_bins'], config['max_mel_frames']).to(self.device)
            sample_timesteps = torch.randint(0, 1000, (2,)).to(self.device)
            sample_lyrics = torch.randint(0, vocab_size, (2, config['max_lyrics_length'])).to(self.device)
            sample_features = torch.randn(2, feature_dim).to(self.device)
            sample_mask = torch.zeros(2, config['max_lyrics_length'], dtype=torch.bool).to(self.device)
            try:
                create_model_summary(
                    self.model,
                    (sample_mel, sample_timesteps, sample_lyrics, sample_features, sample_mask),
                    self.output_dir / 'visualizations'
                )
                visualize_model_architecture(
                    self.model,
                    (sample_mel, sample_timesteps, sample_lyrics, sample_features, sample_mask),
                    self.output_dir / 'visualizations'
                )
            except Exception as exc:
                print(f"Model visualization skipped: {exc}")

        self.diffusion = DiffusionSchedule(config['diffusion_steps']).to(self.device)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=(0.9, 0.99),
            weight_decay=config['weight_decay']
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['epochs'],
            eta_min=config['learning_rate'] * 0.05
        )
        self.use_amp = config.get('use_amp', True) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp) if self.device.type == 'cuda' else None
        self.ema = EMA(self.model, config['ema_decay']) if config.get('ema_decay') else None

        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.start_time = None

        if config.get('visualize_training', True):
            self.visualizer = TrainingVisualizer(
                self.output_dir / 'visualizations',
                metrics=['loss', 'noise_loss', 'recon_loss']
            )
        else:
            self.visualizer = None

    def _temporal_loss(self, pred, target):
        return F.l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])

    def _contrastive_loss(self, cond, mel_embed):
        cond = F.normalize(cond, dim=-1)
        mel_embed = F.normalize(mel_embed, dim=-1)
        return 1.0 - (cond * mel_embed).sum(dim=-1).mean()

    def train_epoch(self):
        self.model.train()
        total = {'loss': 0.0, 'noise': 0.0, 'recon': 0.0}
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1}/{self.config['epochs']}")

        for batch in pbar:
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            mel_target = batch['mel'].to(self.device)

            t = torch.randint(0, self.diffusion.num_steps, (mel_target.size(0),), device=self.device).long()
            noise = torch.randn_like(mel_target)
            noisy = self.diffusion.q_sample(mel_target, t, noise)

            with torch.amp.autocast('cuda', enabled=self.use_amp):
                noise_pred, cond = self.model(noisy, t, lyrics, features, lyrics_mask)
                noise_loss = F.mse_loss(noise_pred, noise)
                recon = self.diffusion.predict_start_from_noise(noisy, t, noise_pred).clamp(-1.0, 1.0)
                recon_loss = F.l1_loss(recon, mel_target)
                smooth_loss = self._temporal_loss(recon, mel_target)
                align_loss = self._contrastive_loss(cond, self.model.project_mel(mel_target))
                loss = (
                    noise_loss
                    + self.config['lambda_recon'] * recon_loss
                    + self.config['lambda_smooth'] * smooth_loss
                    + self.config['lambda_align'] * align_loss
                )

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler:
                self.scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            if self.ema:
                self.ema.update(self.model)

            total['loss'] += loss.item()
            total['noise'] += noise_loss.item()
            total['recon'] += recon_loss.item()
            self.global_step += 1

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'noise': f"{noise_loss.item():.4f}",
                'recon': f"{recon_loss.item():.4f}"
            })

            if self.config.get('use_wandb', False) and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/noise_loss': noise_loss.item(),
                    'train/recon_loss': recon_loss.item(),
                    'train/lr': self.optimizer.param_groups[0]['lr']
                })

        num_batches = len(self.train_loader)
        return {
            'loss': total['loss'] / num_batches,
            'noise_loss': total['noise'] / num_batches,
            'recon_loss': total['recon'] / num_batches
        }

    @torch.no_grad()
    def validate(self):
        model = self.ema.ema_model if self.ema else self.model
        model.eval()
        total = 0.0
        for batch in tqdm(self.val_loader, desc="Validating"):
            lyrics = batch['lyrics'].to(self.device)
            lyrics_mask = batch['lyrics_mask'].to(self.device)
            features = batch['features'].to(self.device)
            mel_target = batch['mel'].to(self.device)

            t = torch.randint(0, self.diffusion.num_steps, (mel_target.size(0),), device=self.device).long()
            noise = torch.randn_like(mel_target)
            noisy = self.diffusion.q_sample(mel_target, t, noise)
            noise_pred, _ = model(noisy, t, lyrics, features, lyrics_mask)
            loss = F.mse_loss(noise_pred, noise)
            total += loss.item()

        return {'loss': total / len(self.val_loader)}

    def save_checkpoint(self, is_best=False, metrics=None):
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics or {}
        }
        if self.ema:
            checkpoint['ema_state_dict'] = self.ema.ema_model.state_dict()

        latest_path = self.output_dir / 'checkpoints' / 'checkpoint_latest.pt'
        torch.save(checkpoint, latest_path)

        if (self.epoch + 1) % self.config.get('save_every', 5) == 0:
            epoch_path = self.output_dir / 'checkpoints' / f'checkpoint_epoch_{self.epoch + 1}.pt'
            torch.save(checkpoint, epoch_path)
            print(f"Saved checkpoint: {epoch_path}")

        if is_best:
            best_path = self.output_dir / 'checkpoints' / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
            print(f"Saved BEST model to {best_path}")

    @torch.no_grad()
    def generate_sample(self):
        model = self.ema.ema_model if self.ema else self.model
        model.eval()
        sample = next(iter(self.val_loader))
        lyrics = sample['lyrics'][:1].to(self.device)
        lyrics_mask = sample['lyrics_mask'][:1].to(self.device)
        features = sample['features'][:1].to(self.device)
        mel_target = sample['mel'][:1].to(self.device)
        mel_pred = model.sample(
            diffusion=self.diffusion,
            lyrics=lyrics,
            features=features,
            lyrics_mask=lyrics_mask,
            steps=self.config['sampling_steps']
        )
        return mel_target[0].cpu().numpy(), mel_pred[0].cpu().numpy()

    def train(self):
        import time
        print("\n" + "=" * 70)
        print("STARTING TRAINING")
        print("=" * 70)

        self.start_time = time.time()
        for epoch in range(self.config['epochs']):
            self.epoch = epoch
            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            current_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()

            print(f"\nEpoch {epoch + 1}/{self.config['epochs']}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  LR: {current_lr:.6f}")

            if self.visualizer is not None:
                self.visualizer.update(epoch + 1, train_metrics, {'loss': val_metrics['loss']}, current_lr)

            if (epoch + 1) % self.config.get('sample_every', 5) == 0:
                try:
                    real_mel, pred_mel = self.generate_sample()
                    plot_mel_spectrogram_comparison(
                        (real_mel + 1) / 2,
                        (pred_mel + 1) / 2,
                        self.output_dir / 'visualizations' / 'samples',
                        epoch + 1
                    )
                except Exception as exc:
                    print(f"Sample generation failed: {exc}")

            if self.config.get('use_wandb', False):
                wandb.log({
                    'epoch': epoch + 1,
                    'val/loss': val_metrics['loss']
                })

            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']

            metrics = {
                'train_loss': train_metrics['loss'],
                'val_loss': val_metrics['loss'],
                'learning_rate': current_lr
            }
            self.save_checkpoint(is_best=is_best, metrics=metrics)

        total_time = time.time() - self.start_time
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Total training time: {total_time / 3600:.2f} hours")

        if self.visualizer is not None:
            self.visualizer.save_metrics()
            self.visualizer.close()
            try:
                plot_final_results(
                    self.output_dir / 'visualizations' / 'training_metrics.json',
                    self.output_dir / 'visualizations'
                )
            except Exception as exc:
                print(f"Final plot generation failed: {exc}")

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
    parser = argparse.ArgumentParser(description='Train multi-modal diffusion model')
    parser.add_argument('--data_path', type=str, default='../0.dataset/processed/csv/final_verified_full_features.csv')
    parser.add_argument('--output_dir', type=str, default='outputs/experiment_1')
    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--base_channels', type=int, default=128)
    parser.add_argument('--max_lyrics_length', type=int, default=256)
    parser.add_argument('--max_mel_frames', type=int, default=512)
    parser.add_argument('--diffusion_steps', type=int, default=1000)
    parser.add_argument('--sampling_steps', type=int, default=100)
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_amp', action='store_true')

    args = parser.parse_args()

    config = {
        'data_path': args.data_path,
        'output_dir': args.output_dir,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': 1e-4,
        'hidden_dim': args.hidden_dim,
        'base_channels': args.base_channels,
        'max_lyrics_length': args.max_lyrics_length,
        'mel_bins': 80,
        'max_mel_frames': args.max_mel_frames,
        'sr': 22050,
        'hop_length': 512,
        'diffusion_steps': args.diffusion_steps,
        'sampling_steps': args.sampling_steps,
        'lambda_recon': 2.0,
        'lambda_smooth': 0.5,
        'lambda_align': 0.2,
        'ema_decay': 0.999,
        'use_wandb': args.use_wandb,
        'wandb_project': 'multimodal-audio-diffusion',
        'save_every': 5,
        'num_workers': args.num_workers,
        'visualize_training': True,
        'visualize_model': True,
        'plot_dataset': True,
        'sample_every': 5,
        'use_amp': args.use_amp
    }

    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()

