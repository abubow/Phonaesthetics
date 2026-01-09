"""
Song Popularity Prediction - Complete Kaggle Training Script

This script contains everything needed to train the model on Kaggle.
Copy each section (marked with ### CELL X ###) into separate Jupyter notebook cells.

Dataset Required: final_verified_full_features.csv
GPU Required: Kaggle GPU T4 x2 recommended

Author: Your Model
"""

### CELL 1: Install Packages ###
"""
%%capture
!pip install librosa==0.10.1
!pip install torchinfo
!pip install matplotlib seaborn
"""

### CELL 2: Imports ###
import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
import librosa
import json
import pickle
import copy
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Check GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

### CELL 3: Configuration ###
# ⚠️ UPDATE THIS PATH TO YOUR KAGGLE DATASET!
DATA_PATH = '/kaggle/input/your-dataset/final_verified_full_features.csv'
OUTPUT_DIR = '/kaggle/working/popularity_model'
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIG = {
    'data_path': DATA_PATH,
    'output_dir': OUTPUT_DIR,
    
    # Model Architecture
    'hidden_dim': 512,          # 256=small, 512=medium, 768=large
    'num_layers': 6,            # 4=small, 6=medium, 16=large  
    'num_heads': 16,            # 8=small, 16=medium, 32=large
    'dropout': 0.2,
    
    # Audio/Text
    'mel_bins': 128,
    'max_mel_frames': 512,
    'max_lyrics_length': 256,
    
    # Training
    'batch_size': 16,           # Reduce if OOM
    'epochs': 50,
    'learning_rate': 3e-4,
    'weight_decay': 0.01,
    'warmup_epochs': 5,
    'grad_clip': 1.0,
    'early_stopping_patience': 15,
    
    # Augmentation
    'use_augmentation': True,
    'use_mixup': True,
    'mixup_alpha': 0.2,
    'label_smoothing': 0.1,
    
    # Loss weights
    'lambda_mse': 1.0,
    'lambda_mae': 0.5,
    'lambda_nll': 0.1,
    
    # Other
    'num_workers': 2,
    'use_amp': True,
    'ema_decay': 0.999,
    'seed': 42,
    'train_split': 0.8,
    'val_split': 0.1,
}

# Set seeds
torch.manual_seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG['seed'])

print(f"Configuration loaded")
print(f"Model size: {CONFIG['hidden_dim']}/{CONFIG['num_layers']}/{CONFIG['num_heads']}")

### CELL 4: Utility Functions ###
# Paste the complete utility functions here from the full code
# Including: SimpleTokenizer, GenreEncoder, EMA, WarmupCosineScheduler, 
# mixup_data, LabelSmoothingMSE

### CELL 5: Dataset Class ###
# Paste the complete PopularityDataset class here

### CELL 6: Model Architecture (Part 1) ###
# Paste positional_encoding, SqueezeExcitation, ConvBlock, etc.

### CELL 7: Model Architecture (Part 2) ###
# Paste AudioEncoder, TextEncoder, FeatureEncoder, GenreEncoder

### CELL 8: Model Architecture (Part 3) ###  
# Paste MultiModalFusion, PopularityPredictor, PopularityPredictionModel

### CELL 9: Loss Functions ###
class GaussianNLLLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, mean, var, target):
        return 0.5 * (torch.log(var) + (target - mean) ** 2 / var).mean()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

### CELL 10: Trainer Class ###
# Paste the complete Trainer class here

### CELL 11: Load Dataset ###
print("Loading dataset...")
full_dataset = PopularityDataset(
    csv_path=CONFIG['data_path'],
    max_lyrics_length=CONFIG['max_lyrics_length'],
    mel_bins=CONFIG['mel_bins'],
    max_mel_frames=CONFIG['max_mel_frames']
)

# Split
n_total = len(full_dataset)
n_train = int(n_total * CONFIG['train_split'])
n_val = int(n_total * CONFIG['val_split'])
n_test = n_total - n_train - n_val

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset, [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(CONFIG['seed'])
)

print(f"Train: {n_train}, Val: {n_val}, Test: {n_test}")

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], 
                          shuffle=True, num_workers=CONFIG['num_workers'],
                          collate_fn=collate_fn, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                        shuffle=False, num_workers=CONFIG['num_workers'],
                        collate_fn=collate_fn, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'],
                         shuffle=False, num_workers=CONFIG['num_workers'],
                         collate_fn=collate_fn, pin_memory=True)

### CELL 12: Initialize Model ###
model = PopularityPredictionModel(
    vocab_size=full_dataset.tokenizer.vocab_size,
    feature_dim=len(full_dataset.feature_cols),
    num_genres=full_dataset.genre_encoder.num_genres,
    mel_bins=CONFIG['mel_bins'],
    hidden_dim=CONFIG['hidden_dim'],
    num_layers=CONFIG['num_layers'],
    num_heads=CONFIG['num_heads'],
    dropout=CONFIG['dropout'],
    max_seq_len=CONFIG['max_lyrics_length'],
    use_augmentation=CONFIG['use_augmentation']
)

print(f"Model created with {count_parameters(model):,} parameters")

### CELL 13: Train! ###
trainer = Trainer(CONFIG, model, train_loader, val_loader, test_loader, full_dataset)
history = trainer.train()

### CELL 14: Visualize Results ###
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

epochs = range(1, len(history['train_loss']) + 1)
axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', lw=2)
axes[0].plot(epochs, history['val_loss'], 'r-', label='Val', lw=2)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].set_title('Training Curves'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, history['val_r2'], 'g-', lw=2)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('R² Score')
axes[1].set_title('Validation R²'); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/training_curves.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"Best Val Loss: {min(history['val_loss']):.4f}")
print(f"Best Val R²: {max(history['val_r2']):.4f}")

### CELL 15: Test Set Evaluation ###
# Load best model and evaluate on test set
# Paste evaluation code here

### CELL 16: Save Results ###
results = {
    'config': CONFIG,
    'best_val_loss': float(min(history['val_loss'])),
    'best_val_r2': float(max(history['val_r2'])),
    'training_history': history
}

with open(f"{OUTPUT_DIR}/results.json", 'w') as f:
    json.dump(results, f, indent=2)

print(f"Training complete! Results saved to {OUTPUT_DIR}")




