"""
Quick script to check if GPU is available and properly configured.
"""
import torch
import sys

print("=" * 70)
print("GPU AVAILABILITY CHECK")
print("=" * 70)

# Check PyTorch version
print(f"\n📦 PyTorch Version: {torch.__version__}")

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print(f"\n🎮 CUDA Available: {cuda_available}")

if cuda_available:
    print(f"✅ GPU is available and will be used for training!")
    print(f"\n📊 GPU Information:")
    print(f"   Device Name: {torch.cuda.get_device_name(0)}")
    print(f"   Device Count: {torch.cuda.device_count()}")
    print(f"   Current Device: {torch.cuda.current_device()}")
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   cuDNN Version: {torch.backends.cudnn.version()}")
    
    # Check memory
    memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    memory_allocated = torch.cuda.memory_allocated(0) / 1024**3
    memory_reserved = torch.cuda.memory_reserved(0) / 1024**3
    
    print(f"\n💾 GPU Memory:")
    print(f"   Total: {memory_total:.2f} GB")
    print(f"   Allocated: {memory_allocated:.2f} GB")
    print(f"   Reserved: {memory_reserved:.2f} GB")
    print(f"   Free: {memory_total - memory_reserved:.2f} GB")
    
    # Test tensor creation
    print(f"\n🧪 Testing GPU tensor operations...")
    try:
        test_tensor = torch.randn(1000, 1000).cuda()
        result = torch.matmul(test_tensor, test_tensor)
        print(f"   ✅ GPU tensor operations work correctly!")
        del test_tensor, result
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"   ❌ GPU tensor test failed: {e}")
        sys.exit(1)
    
    print(f"\n✅ Your training will use GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Expected training time: 2-4 hours for 50 epochs")
    
else:
    print(f"\n⚠️  GPU is NOT available. Training will use CPU.")
    print(f"   This will be much slower (1-2 days for 50 epochs)")
    print(f"\n💡 To use GPU, ensure:")
    print(f"   1. NVIDIA GPU is installed")
    print(f"   2. CUDA drivers are installed")
    print(f"   3. PyTorch with CUDA support is installed")
    print(f"   4. GPU is not being used by another process")
    
    # Check if CUDA drivers are installed but PyTorch doesn't see them
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\n⚠️  WARNING: nvidia-smi works but PyTorch can't see GPU!")
            print(f"   This usually means PyTorch was installed without CUDA support.")
            print(f"   Reinstall PyTorch with CUDA:")
            print(f"   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    except:
        pass

print("\n" + "=" * 70)
print("CHECK COMPLETE")
print("=" * 70)

if cuda_available:
    print("\n✅ Ready to train on GPU!")
    sys.exit(0)
else:
    print("\n⚠️  Will train on CPU (much slower)")
    sys.exit(0)



