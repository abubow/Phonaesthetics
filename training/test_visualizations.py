"""
Test script to verify visualization functionality.
Run this before starting a full training run.
"""
import torch
import numpy as np
from pathlib import Path
import sys
import os

# Fix Windows console encoding
if sys.platform == 'win32':
    try:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')
    except:
        pass  # Fallback to default encoding

# Test imports
print("Testing imports...")
try:
    from visualizations import (
        TrainingVisualizer,
        plot_final_results,
        create_training_report,
        plot_dataset_statistics
    )
    print("✅ Visualization module imported successfully")
except ImportError as e:
    print(f"❌ Failed to import visualizations: {e}")
    sys.exit(1)

try:
    import matplotlib
    import seaborn
    print("✅ matplotlib and seaborn available")
except ImportError as e:
    print(f"❌ Missing visualization libraries: {e}")
    print("   Install with: pip install matplotlib seaborn")
    sys.exit(1)

try:
    from torchinfo import summary
    print("✅ torchinfo available")
except ImportError:
    print("⚠️  torchinfo not installed (optional)")
    print("   Install with: pip install torchinfo")

try:
    from torchviz import make_dot
    print("✅ torchviz available")
except ImportError:
    print("⚠️  torchviz not installed (optional)")
    print("   Install with: pip install torchviz")

# Test visualization creation
print("\n" + "="*70)
print("Testing visualization generation...")
print("="*70)

output_dir = Path("outputs/visualization_test")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Test TrainingVisualizer
print("\n1. Testing TrainingVisualizer...")
try:
    viz = TrainingVisualizer(output_dir, metrics=['loss', 'mel_loss'])
    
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
    
    print("   ✅ TrainingVisualizer works!")
    print(f"   📁 Output: {output_dir / 'training_progress.png'}")
except Exception as e:
    print(f"   ❌ TrainingVisualizer failed: {e}")
    import traceback
    traceback.print_exc()

# 2. Test final results plot
print("\n2. Testing final results plot...")
try:
    plot_final_results(output_dir / 'training_metrics.json', output_dir)
    print("   ✅ Final results plot works!")
    print(f"   📁 Output: {output_dir / 'final_training_results.png'}")
except Exception as e:
    print(f"   ❌ Final results plot failed: {e}")
    import traceback
    traceback.print_exc()

# 3. Test training report
print("\n3. Testing training report...")
try:
    config = {
        'data_path': 'test.csv',
        'batch_size': 8,
        'epochs': 10,
        'learning_rate': 1e-4,
        'hidden_dim': 256
    }
    best_metrics = {
        'best_val_loss': 0.234,
        'final_epoch': 10,
        'total_parameters': 7_023_056
    }
    total_time = 3600  # 1 hour
    
    create_training_report(output_dir, config, best_metrics, total_time)
    print("   ✅ Training report works!")
    print(f"   📁 Output: {output_dir / 'training_report.txt'}")
except Exception as e:
    print(f"   ❌ Training report failed: {e}")
    import traceback
    traceback.print_exc()

# 4. Test dataset statistics (requires actual dataset)
print("\n4. Testing dataset statistics...")
try:
    from dataset import MusicDataset
    
    # Check if dataset exists
    csv_path = "../0.dataset/processed/csv/final_verified_full_features.csv"
    if Path(csv_path).exists():
        print(f"   Loading dataset from {csv_path}...")
        dataset = MusicDataset(csv_path, max_mel_frames=256)
        
        plot_dataset_statistics(dataset, output_dir)
        print("   ✅ Dataset statistics work!")
        print(f"   📁 Output: {output_dir / 'dataset_feature_distributions.png'}")
        print(f"   📁 Output: {output_dir / 'feature_correlation_heatmap.png'}")
    else:
        print(f"   ⚠️  Dataset not found at {csv_path}")
        print("   Skipping dataset statistics test")
except Exception as e:
    print(f"   ❌ Dataset statistics failed: {e}")
    import traceback
    traceback.print_exc()

# 5. Test model summary (requires model)
print("\n5. Testing model summary...")
try:
    from model import MultiModalAudioGenerator
    from torchinfo import summary
    
    model = MultiModalAudioGenerator(
        vocab_size=1000,
        feature_dim=13,
        mel_bins=80,
        max_frames=256,
        hidden_dim=128
    )
    
    # Create sample input
    batch_size = 2
    seq_len = 128
    sample_lyrics = torch.randint(0, 1000, (batch_size, seq_len))
    sample_features = torch.randn(batch_size, 13)
    sample_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    
    # Get summary
    model_stats = summary(
        model,
        input_data=(sample_lyrics, sample_features, sample_mask),
        verbose=0
    )
    
    # Save summary
    with open(output_dir / 'model_summary.txt', 'w') as f:
        f.write(str(model_stats))
    
    print("   ✅ Model summary works!")
    print(f"   📁 Output: {output_dir / 'model_summary.txt'}")
except ImportError:
    print("   ⚠️  torchinfo not installed, skipping model summary test")
except Exception as e:
    print(f"   ❌ Model summary failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("VISUALIZATION TEST COMPLETE")
print("="*70)
print(f"\n📁 All test outputs saved to: {output_dir.absolute()}")
print("\nIf all tests passed (✅), you're ready to start training!")
print("If any tests failed (❌), check the error messages above.")

