#!/usr/bin/env python3
"""Clean GPU performance test."""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
import warnings
warnings.filterwarnings('ignore')

import torch
import time
import psutil
import gc

# Clear GPU memory first
torch.cuda.empty_cache()
gc.collect()

from src.trt_radyo import transcribe_from_file

process = psutil.Process()

print('='*80)
print('CLEAN GPU PROFILING RUN')
print('='*80)

# Measure
torch.cuda.reset_peak_memory_stats()
ram_start = process.memory_info().rss / 1024 / 1024
gpu_start = torch.cuda.memory_allocated() / 1024 / 1024
t_start = time.time()

transcripts = transcribe_from_file(
    'data/short.aac',
    output_dir='output',
    cleanup=True,
    device='cuda:0'
)

t_end = time.time()
ram_end = process.memory_info().rss / 1024 / 1024
gpu_end = torch.cuda.memory_allocated() / 1024 / 1024
gpu_peak = torch.cuda.max_memory_allocated() / 1024 / 1024

sep = '='*80
print(f'\n{sep}')
print('GPU PERFORMANCE RESULTS')
print(sep)
print(f'Time: {t_end - t_start:.2f}s')
print(f'Transcripts: {len(transcripts)}/6')
print(f'RAM: {ram_start:.1f} MB -> {ram_end:.1f} MB (delta: {ram_end-ram_start:.1f} MB)')
print(f'VRAM: {gpu_start:.1f} MB -> {gpu_end:.1f} MB (peak: {gpu_peak:.1f} MB)')
print(sep)
