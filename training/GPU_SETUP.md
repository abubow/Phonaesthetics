# 🎮 GPU Setup Guide

## ✅ Your System

- **GPU**: NVIDIA GeForce RTX 3050 (6GB VRAM)
- **CUDA Driver**: 12.9
- **Current PyTorch**: CPU-only version (needs CUDA version)

## 🚀 Quick Fix

### Option 1: Automated Script (Recommended)

```bash
install_pytorch_cuda.bat
```

This will:
1. Uninstall CPU-only PyTorch
2. Install PyTorch with CUDA 12.1 support
3. Verify GPU is detected

### Option 2: Manual Installation

```bash
# Activate your conda environment
conda activate dalas-project-env

# Uninstall CPU-only version
pip uninstall torch torchvision torchaudio -y

# Install CUDA version (CUDA 12.1 works with your CUDA 12.9 driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Option 3: Alternative CUDA Version

If CUDA 12.1 doesn't work, try CUDA 11.8:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## ✅ Verify GPU is Working

After installation, run:

```bash
python check_gpu.py
```

You should see:
```
✅ GPU is available and will be used for training!
📊 GPU Information:
   Device Name: NVIDIA GeForce RTX 3050 Laptop GPU
   ...
✅ Ready to train on GPU!
```

## 🎯 Training with GPU

Once GPU is detected, your training will **automatically use it**:

```bash
quick_start.bat
```

The code already has GPU detection built in:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

You'll see in the output:
```
Using device: cuda
```

## 📊 Expected Performance

### With GPU (RTX 3050):
- **Training time**: 2-4 hours for 50 epochs
- **Batch size**: Can use 8-16
- **Speed**: ~10-20x faster than CPU

### Without GPU (CPU only):
- **Training time**: 1-2 days for 50 epochs
- **Batch size**: Limited to 2-4
- **Speed**: Much slower

## 🐛 Troubleshooting

### Issue: "CUDA out of memory"

**Solution**: Reduce batch size
```bash
python train.py --batch_size 4
```

### Issue: "CUDA not available" after installation

**Check**:
1. Restart terminal/IDE after installation
2. Verify: `python check_gpu.py`
3. Check: `nvidia-smi` shows GPU
4. Try: `torch.cuda.is_available()` in Python

### Issue: Wrong CUDA version

**Check your CUDA version**:
```bash
nvcc --version
```

**Match PyTorch to your CUDA**:
- CUDA 11.x → Use `cu118` or `cu117`
- CUDA 12.x → Use `cu121` or `cu124`

## 💡 Tips

1. **Always verify** with `python check_gpu.py` before training
2. **Monitor GPU usage** during training: `nvidia-smi -l 1`
3. **Close other GPU apps** (games, other ML training) for best performance
4. **Use appropriate batch size** - RTX 3050 (6GB) can handle batch_size=8-16

## 📚 More Information

- PyTorch CUDA installation: https://pytorch.org/get-started/locally/
- Check CUDA compatibility: https://pytorch.org/get-started/previous-versions/

---

**After installing CUDA PyTorch, you're ready to train on GPU!** 🚀



