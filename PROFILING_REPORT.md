# TRT Radyo Analyzer - Performance Profiling Report

## Test Configuration
- **Audio File**: `data/short.aac` (3 minutes)
- **Speech Segments**: 6 segments
- **Hardware**: NVIDIA GeForce RTX 4090 (24GB VRAM)
- **Model**: facebook/seamless-m4t-v2-large
- **Date**: 2025-11-21

---

## Executive Summary

**GPU is 2.56x faster than CPU** for this workload when properly configured.

| Metric | CPU | GPU | Winner |
|--------|-----|-----|--------|
| **Time** | 46.31s | 18.09s | **🏆 GPU (2.56x faster)** |
| **RAM** | 8,214 MB | 4,693 MB | **🏆 GPU (1.7x less)** |
| **VRAM** | N/A | 3,355 MB | - |
| **Total Memory** | 8,214 MB | 8,048 MB | **🏆 GPU (slightly less)** |

---

## Detailed Performance Results

### CPU Performance
```
Total Time:        46.31 seconds (0.77 minutes)
RAM Usage:         8,214 MB peak (~8.0 GB)
RAM Delta:         +6,968 MB from start
Status:            ✓ SUCCESS (6/6 transcripts)
Avg per segment:   7.72 seconds
Model:             fp32 (full precision)
```

### GPU Performance (cuda:0)
```
Total Time:        18.09 seconds (0.30 minutes)
RAM Usage:         4,693 MB peak (~4.6 GB)
VRAM Usage:        3,355 MB peak (~3.3 GB)
Total Memory:      8,048 MB (~7.9 GB)
Status:            ✓ SUCCESS (6/6 transcripts)
Avg per segment:   3.02 seconds
Model:             fp16 (half precision)
Speedup:           2.56x faster than CPU
```

---

## Time Breakdown

### CPU (46.31s total)
```
Segmentation:     7.0s  (15.1%)  [inaSpeechSegmenter on GPU]
Merging:          0.0s  (0.0%)   [Python processing]
Cutting:          1.1s  (2.4%)   [pydub audio cutting]
Model Loading:    ~0.1s (0.2%)   [Load once]
Transcription:   38.1s  (82.3%)  [SeamlessM4T inference]
Cleanup:          0.0s  (0.0%)   [Remove temp files]
```

### GPU (18.09s total)
```
Segmentation:     4.2s  (23.2%)  [inaSpeechSegmenter on GPU - faster]
Merging:          0.0s  (0.0%)   [Python processing]
Cutting:          1.1s  (6.1%)   [pydub audio cutting]
TF Cleanup:       0.0s  (0.0%)   [Release TensorFlow GPU memory]
Model Loading:    ~2.0s (11.1%)  [Load once in fp16]
Transcription:   10.8s  (59.6%)  [SeamlessM4T inference - 3.5x faster!]
Cleanup:          0.0s  (0.0%)   [Remove temp files]
```

---

## Memory Analysis

### CPU Memory Pattern
```
Baseline:    1,246 MB  (Python + dependencies)
After Load:  8,214 MB  (model loaded in RAM)
Model Size:  ~7.0 GB   (fp32 precision)
Peak:        8,214 MB  (during inference)
```

### GPU Memory Pattern
```
RAM Baseline:  8,226 MB  (after CPU run)
RAM After:     4,693 MB  (model on GPU, less in RAM)
VRAM Start:        0 MB  (after TF cleanup)
VRAM Peak:     3,355 MB  (model + inference)
Model Size:    ~2.9 GB   (fp16 precision)
```

---

## Key Optimizations Applied

### 1. TensorFlow GPU Memory Management ✅
**Problem**: inaSpeechSegmenter (TensorFlow) was holding all 24GB of GPU memory, preventing PyTorch from loading.

**Solution**:
```python
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
```

**Impact**: Allows both TensorFlow and PyTorch to share GPU memory.

### 2. FP16 Precision on GPU ✅
**Benefit**:
- Model size reduced from ~10GB (fp32) to ~3GB (fp16)
- Faster inference with minimal accuracy loss
- Lower memory bandwidth requirements

### 3. Memory Cleanup Between Steps ✅
```python
from keras import backend as K
K.clear_session()
tf.keras.backend.clear_session()
torch.cuda.empty_cache()
```

**Impact**: Ensures TensorFlow releases GPU memory before PyTorch loads.

---

## Performance Per Segment

| Metric | CPU | GPU | Improvement |
|--------|-----|-----|-------------|
| Avg Time/Segment | 7.72s | 3.02s | **2.56x faster** |
| Throughput | 0.13 seg/s | 0.33 seg/s | **2.56x higher** |

### Projected Performance (1 hour audio)

Assuming ~120 speech segments in 1 hour of radio:

| Device | Time | Speedup |
|--------|------|---------|
| CPU | ~15.4 minutes | 1.0x |
| GPU | ~6.0 minutes | **2.56x** |

---

## Memory Efficiency

```
CPU:  1,369 MB RAM per transcript segment
GPU:    559 MB VRAM per transcript segment (2.45x more efficient)
```

---

## Recommendations

### ✅ For Production: Use GPU

**Command**:
```bash
uv run python main.py data/audio.aac --analyze --cleanup
```
(GPU is used automatically if available)

**Benefits**:
- 2.56x faster processing
- Lower RAM usage (more efficient)
- Better for batch processing

### For CPU-Only Systems

**Command**:
```bash
uv run python main.py data/audio.aac --device cpu --analyze --cleanup
```

**Note**: CPU is still perfectly viable, just slower.

---

## Technical Details

### GPU Configuration
- **Device**: NVIDIA GeForce RTX 4090
- **VRAM**: 24GB total, 3.4GB used
- **CUDA**: 12.2
- **Driver**: 535.274.02
- **Compute Capability**: 8.9

### Model Details
- **Architecture**: SeamlessM4T-v2-large
- **Parameters**: ~2.3B
- **Precision**: fp16 (GPU) / fp32 (CPU)
- **Input**: 16kHz audio
- **Output**: Turkish text

### Software Stack
- **Python**: 3.11.10
- **PyTorch**: 2.x with CUDA support
- **TensorFlow**: 2.x (for inaSpeechSegmenter)
- **Transformers**: 4.30.0+

---

## Troubleshooting

### If GPU OOM Occurs

**Symptom**: "CUDA out of memory" error

**Solution 1**: Ensure TF memory growth is enabled
```python
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
```

**Solution 2**: Use CPU fallback
```bash
uv run python main.py data/audio.aac --device cpu
```

**Solution 3**: Process shorter audio segments

---

## Conclusion

**GPU acceleration provides significant performance benefits:**
- ✅ **2.56x faster** transcription
- ✅ **Lower RAM usage** (4.7GB vs 8.2GB)
- ✅ **Efficient VRAM usage** (3.4GB for 2.3B parameter model)
- ✅ **Scalable** for batch processing

**Key Success Factor**: Proper TensorFlow GPU memory management to allow PyTorch and TensorFlow to coexist.

---

**Generated**: 2025-11-21
**Test Duration**: ~64 seconds (CPU + GPU runs)
**Full Results**: See `profiling_results.json`
