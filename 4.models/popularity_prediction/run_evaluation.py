"""
Simple script to evaluate a trained popularity prediction model.

Usage:
    python run_evaluation.py --model_path outputs/experiment_2/checkpoints/checkpoint_best.pt
    python run_evaluation.py --model_path outputs/experiment_2/checkpoints/checkpoint_best.pt --data_path ../../0.dataset/processed/csv/final_verified_full_features.csv
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import torch
from pathlib import Path
from torch.utils.data import DataLoader, random_split

# Get script directory for resolving relative paths
SCRIPT_DIR = Path(__file__).parent.resolve()

from model import PopularityPredictionModel
from dataset import PopularityDataset, collate_fn, AudioProcessor
from evaluate_model import ModelEvaluator


def load_model(checkpoint_path, device):
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    config = checkpoint.get('config', {})
    
    state_dict = checkpoint['model_state_dict']
    
    def get_param_shape(key):
        if key in state_dict:
            return state_dict[key].shape
        return None
    
    vocab_size = config.get('vocab_size', 10000)
    if 'text_encoder.embedding.weight' in state_dict:
        vocab_size = state_dict['text_encoder.embedding.weight'].shape[0]
    
    num_genres = config.get('num_genres', 20)
    if 'genre_encoder.embedding.weight' in state_dict:
        num_genres = state_dict['genre_encoder.embedding.weight'].shape[0]
    
    hidden_dim = config.get('hidden_dim', 512)
    if 'fusion.audio_gate.0.weight' in state_dict:
        # fusion.audio_gate is Linear(hidden_dim, hidden_dim)
        hidden_dim = state_dict['fusion.audio_gate.0.weight'].shape[0]
    elif 'predictor.head.0.weight' in state_dict:
        # predictor.head[0] is Linear(hidden_dim, hidden_dim)
        hidden_dim = state_dict['predictor.head.0.weight'].shape[0]
    elif 'genre_encoder.embedding.weight' in state_dict:
        # genre_encoder outputs hidden_dim
        hidden_dim = state_dict['genre_encoder.embedding.weight'].shape[1]
    
    # Infer feature_dim from feature_encoder
    feature_dim = config.get('feature_dim', 13)
    if 'feature_encoder.input_proj.weight' in state_dict:
        feature_dim = state_dict['feature_encoder.input_proj.weight'].shape[1]
    
    # Infer mel_bins from audio_encoder
    mel_bins = config.get('mel_bins', 128)
    if 'audio_encoder.conv1.0.weight' in state_dict:
        mel_bins = state_dict['audio_encoder.conv1.0.weight'].shape[2]
    
    # Infer num_layers from transformer layers
    num_layers = config.get('num_layers', 6)
    max_layer = 0
    for key in state_dict.keys():
        if 'audio_encoder.transformer.layers.' in key:
            layer_num = int(key.split('.')[3])
            max_layer = max(max_layer, layer_num)
    if max_layer > 0:
        num_layers = max_layer + 1
    
    # Infer num_heads from attention layers
    num_heads = config.get('num_heads', 16)
    if 'audio_encoder.transformer.layers.0.self_attn.in_proj_weight' in state_dict:
        # in_proj_weight shape is [3*hidden_dim, hidden_dim]
        # num_heads = hidden_dim // head_dim, but we can infer from model structure
        # For now, try to get from config or use default
        num_heads = config.get('num_heads', 16)
    
    # Build model config
    model_config = {
        'vocab_size': vocab_size,
        'feature_dim': feature_dim,
        'num_genres': num_genres,
        'mel_bins': mel_bins,
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'dropout': config.get('dropout', 0.2),
        'max_seq_len': config.get('max_lyrics_length', 256),
        'use_augmentation': False  # Disable augmentation for evaluation
    }
    
    print(f"Model architecture inferred from checkpoint:")
    print(f"  vocab_size: {vocab_size}")
    print(f"  num_genres: {num_genres}")
    print(f"  hidden_dim: {hidden_dim}")
    print(f"  num_layers: {num_layers}")
    print(f"  num_heads: {num_heads}")
    print(f"  feature_dim: {feature_dim}")
    print(f"  mel_bins: {mel_bins}")
    
    # Create model
    model = PopularityPredictionModel(**model_config)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded (from epoch {checkpoint.get('epoch', 'unknown')})")
    if 'val_loss' in checkpoint:
        print(f"  Validation Loss: {checkpoint.get('val_loss'):.4f}")
    if 'val_r2' in checkpoint:
        print(f"  Validation R²: {checkpoint.get('val_r2'):.4f}")
    
    # Update config with inferred values
    config.update({
        'vocab_size': vocab_size,
        'num_genres': num_genres,
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'feature_dim': feature_dim,
        'mel_bins': mel_bins,
        'max_lyrics_length': model_config['max_seq_len']
    })
    
    return model, config


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained popularity prediction model')
    
    parser.add_argument(
        '--model_path',
        type=str,
        default='outputs/experiment_2/checkpoints/checkpoint_best.pt',
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        default='../../0.dataset/processed/csv/final_verified_full_features.csv',
        help='Path to dataset CSV file'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory for evaluation results (default: same as model directory)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for evaluation'
    )
    
    parser.add_argument(
        '--test_split',
        type=float,
        default=0.1,
        help='Test set split ratio (default: 0.1)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to script directory
    model_path = (SCRIPT_DIR / args.model_path).resolve()
    data_path = (SCRIPT_DIR / args.data_path).resolve()
    
    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}")
        return
    
    if not data_path.exists():
        print(f"Error: Dataset file not found at {data_path}")
        return
    
    # Set output directory
    if args.output_dir is None:
        output_dir = model_path.parent / 'evaluation'
    else:
        output_dir = (SCRIPT_DIR / args.output_dir).resolve()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Load model
    model, config = load_model(model_path, device)
    model = model.to(device)
    
    # Load dataset
    print(f"\nLoading dataset from {data_path}...")
    
    # Try to load tokenizer and genre encoder from model directory
    model_dir = model_path.parent
    tokenizer_path = model_dir / 'tokenizer.pkl'
    genre_encoder_path = model_dir / 'genre_encoder.pkl'
    
    tokenizer = None
    genre_encoder = None
    
    if tokenizer_path.exists():
        import pickle
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        print("Loaded tokenizer from checkpoint directory")
    
    if genre_encoder_path.exists():
        import pickle
        with open(genre_encoder_path, 'rb') as f:
            genre_encoder = pickle.load(f)
        print("Loaded genre encoder from checkpoint directory")
    
    # Create audio processor with correct mel_bins
    audio_processor = AudioProcessor(
        sr=22050,
        n_fft=2048,
        hop_length=512,
        n_mels=config.get('mel_bins', 128),
        max_duration=30.0
    )
    
    # Create dataset
    dataset = PopularityDataset(
        csv_path=str(data_path),
        tokenizer=tokenizer,
        genre_encoder=genre_encoder,
        audio_processor=audio_processor,
        max_lyrics_length=config.get('max_lyrics_length', 256),
        max_mel_frames=config.get('max_mel_frames', 512),
        normalize_features=True,
        normalize_target=True,
        cache_mel=False,
        augment_audio=False
    )
    
    # Split dataset - we only need test set for evaluation
    # Use a simple split: take the last portion as test set
    n_total = len(dataset)
    n_test = int(n_total * args.test_split)
    n_train_val = n_total - n_test
    
    # Split: we only need test set for evaluation
    _, test_dataset = random_split(
        dataset,
        [n_train_val, n_test],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Dataset loaded: {len(dataset)} total samples")
    print(f"  Test set: {len(test_dataset)} samples")
    
    # Create test loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Create evaluator and run evaluation
    print(f"\n{'='*60}")
    print("Starting Model Evaluation")
    print(f"{'='*60}\n")
    
    evaluator = ModelEvaluator(
        model=model,
        test_loader=test_loader,
        dataset=dataset,
        device=device,
        output_dir=str(output_dir)
    )
    
    # Run comprehensive evaluation
    evaluator.generate_report()
    
    print(f"\n{'='*60}")
    print("Evaluation Complete!")
    print(f"{'='*60}")
    print(f"\nResults saved to: {output_dir}")
    print("\nGenerated files:")
    print("eval_predictions_vs_actuals.png")
    print("eval_residual_analysis.png")
    print("eval_error_distribution.png")
    print("eval_genre_performance.png")
    print("eval_uncertainty_analysis.png")
    print("detailed_predictions.csv")
    print("evaluation_metrics.json")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

