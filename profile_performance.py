#!/usr/bin/env python3
"""Performance profiling script for TRT Radyo Analyzer."""

# CRITICAL: Set environment variables BEFORE any imports
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

import warnings
warnings.filterwarnings('ignore')

import time
import gc
import json
import psutil
import torch
from pathlib import Path
from typing import Dict, Any

from src.trt_radyo import transcribe_from_file
from src.trt_radyo.config import OUTPUT_DIR


class PerformanceProfiler:
    """Profile memory and time performance."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.process = psutil.Process()
        self.metrics = {
            "device": device,
            "timings": {},
            "memory": {
                "ram_peak_mb": 0,
                "ram_start_mb": 0,
                "ram_end_mb": 0,
            }
        }

        if "cuda" in device and torch.cuda.is_available():
            self.metrics["memory"]["gpu_peak_mb"] = 0
            self.metrics["memory"]["gpu_start_mb"] = 0
            self.metrics["memory"]["gpu_end_mb"] = 0

    def get_ram_usage_mb(self) -> float:
        """Get current RAM usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024

    def get_gpu_usage_mb(self) -> float:
        """Get current GPU memory usage in MB."""
        if "cuda" in self.device and torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
        return 0.0

    def start_profiling(self):
        """Start profiling session."""
        gc.collect()
        if "cuda" in self.device and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        self.metrics["memory"]["ram_start_mb"] = self.get_ram_usage_mb()
        if "cuda" in self.device and torch.cuda.is_available():
            self.metrics["memory"]["gpu_start_mb"] = self.get_gpu_usage_mb()

        self.start_time = time.time()

    def end_profiling(self):
        """End profiling session."""
        self.metrics["timings"]["total_seconds"] = time.time() - self.start_time
        self.metrics["memory"]["ram_end_mb"] = self.get_ram_usage_mb()
        self.metrics["memory"]["ram_peak_mb"] = self.get_ram_usage_mb()

        if "cuda" in self.device and torch.cuda.is_available():
            self.metrics["memory"]["gpu_end_mb"] = self.get_gpu_usage_mb()
            self.metrics["memory"]["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 1024 / 1024

    def run_profiling(self, audio_file: str) -> Dict[str, Any]:
        """Run profiling on audio file."""
        print(f"\n{'='*80}")
        print(f"PROFILING: {self.device.upper()}")
        print(f"{'='*80}\n")

        self.start_profiling()

        try:
            # Run transcription
            transcripts = transcribe_from_file(
                audio_file,
                output_dir=OUTPUT_DIR,
                cleanup=True,
                device=self.device if self.device != "auto" else None
            )

            self.metrics["success"] = True
            self.metrics["num_transcripts"] = len(transcripts)

        except Exception as e:
            self.metrics["success"] = False
            self.metrics["error"] = str(e)
            print(f"ERROR: {e}")

        self.end_profiling()

        return self.metrics


def format_metrics(metrics: Dict[str, Any]) -> str:
    """Format metrics for display."""
    lines = []
    lines.append(f"\nDevice: {metrics['device'].upper()}")
    lines.append("-" * 60)

    # Timing
    if "total_seconds" in metrics["timings"]:
        total = metrics["timings"]["total_seconds"]
        lines.append(f"Total Time: {total:.2f}s ({total/60:.2f} min)")

    # Success
    if "success" in metrics:
        status = "✓ SUCCESS" if metrics["success"] else "✗ FAILED"
        lines.append(f"Status: {status}")
        if "num_transcripts" in metrics:
            lines.append(f"Transcripts: {metrics['num_transcripts']}")

    # Memory
    lines.append("\nMemory Usage:")
    ram_start = metrics["memory"]["ram_start_mb"]
    ram_end = metrics["memory"]["ram_end_mb"]
    ram_peak = metrics["memory"]["ram_peak_mb"]
    ram_delta = ram_end - ram_start

    lines.append(f"  RAM Start:  {ram_start:>8.1f} MB")
    lines.append(f"  RAM End:    {ram_end:>8.1f} MB")
    lines.append(f"  RAM Peak:   {ram_peak:>8.1f} MB")
    lines.append(f"  RAM Delta:  {ram_delta:>8.1f} MB")

    if "gpu_start_mb" in metrics["memory"]:
        gpu_start = metrics["memory"]["gpu_start_mb"]
        gpu_end = metrics["memory"]["gpu_end_mb"]
        gpu_peak = metrics["memory"]["gpu_peak_mb"]
        gpu_delta = gpu_end - gpu_start

        lines.append(f"\n  GPU Start:  {gpu_start:>8.1f} MB")
        lines.append(f"  GPU End:    {gpu_end:>8.1f} MB")
        lines.append(f"  GPU Peak:   {gpu_peak:>8.1f} MB")
        lines.append(f"  GPU Delta:  {gpu_delta:>8.1f} MB")

    return "\n".join(lines)


def compare_metrics(cpu_metrics: Dict[str, Any], gpu_metrics: Dict[str, Any]) -> str:
    """Generate comparison report."""
    lines = []
    lines.append("\n" + "="*80)
    lines.append("PERFORMANCE COMPARISON")
    lines.append("="*80)

    # Time comparison
    cpu_time = cpu_metrics.get("timings", {}).get("total_seconds", 0)
    gpu_time = gpu_metrics.get("timings", {}).get("total_seconds", 0)

    if cpu_time and gpu_time:
        speedup = cpu_time / gpu_time
        lines.append(f"\nTime Performance:")
        lines.append(f"  CPU Time: {cpu_time:.2f}s")
        lines.append(f"  GPU Time: {gpu_time:.2f}s")
        lines.append(f"  Speedup:  {speedup:.2f}x {'(GPU faster)' if speedup > 1 else '(CPU faster)'}")

    # Memory comparison
    cpu_ram = cpu_metrics["memory"]["ram_peak_mb"]
    gpu_ram = gpu_metrics["memory"]["ram_peak_mb"]
    gpu_vram = gpu_metrics["memory"].get("gpu_peak_mb", 0)

    lines.append(f"\nMemory Usage:")
    lines.append(f"  CPU RAM Peak:  {cpu_ram:>8.1f} MB")
    lines.append(f"  GPU RAM Peak:  {gpu_ram:>8.1f} MB")
    if gpu_vram:
        lines.append(f"  GPU VRAM Peak: {gpu_vram:>8.1f} MB")
        lines.append(f"  Total GPU:     {gpu_ram + gpu_vram:>8.1f} MB (RAM + VRAM)")

    return "\n".join(lines)


def main():
    """Main profiling entry point."""
    audio_file = "data/short.aac"

    if not Path(audio_file).exists():
        print(f"Error: Audio file not found: {audio_file}")
        return

    results = {}

    # Profile CPU
    print("\n" + "="*80)
    print("Starting CPU Profiling...")
    print("="*80)
    cpu_profiler = PerformanceProfiler(device="cpu")
    cpu_metrics = cpu_profiler.run_profiling(audio_file)
    results["cpu"] = cpu_metrics
    print(format_metrics(cpu_metrics))

    # Clean up before GPU run
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Wait a bit
    time.sleep(3)

    # Profile GPU
    if torch.cuda.is_available():
        print("\n" + "="*80)
        print("Starting GPU Profiling...")
        print("="*80)
        gpu_profiler = PerformanceProfiler(device="cuda:0")
        gpu_metrics = gpu_profiler.run_profiling(audio_file)
        results["gpu"] = gpu_metrics
        print(format_metrics(gpu_metrics))

        # Comparison
        print(compare_metrics(cpu_metrics, gpu_metrics))
    else:
        print("\nGPU not available, skipping GPU profiling")

    # Save results
    output_file = "profiling_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {output_file}")
    print("="*80)


if __name__ == "__main__":
    main()
