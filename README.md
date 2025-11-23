# TRT Radyo Analyzer

A Turkish radio analysis tool that segments audio files, transcribes speech using SeamlessM4T, and analyzes content using LLM.

## Features

- **Audio Segmentation**: Automatically separates speech, music, noise, and silence
- **Speech Transcription**: Transcribes Turkish speech using Facebook's SeamlessM4T-v2-large model
- **GPU Acceleration**: 2.56x faster transcription with GPU support
- **Content Analysis**: Optional LLM-based analysis of transcribed content
- **Automatic Cleanup**: Removes temporary segment files after processing

## Installation

### Using uv (recommended)

```bash
# Clone the repository
git clone <repository-url>
cd trt_radyo

# Install dependencies
uv sync

# Set up your API key (if using analysis)
echo "OPEN_ROUTER_KEY=your-key-here" > .env
```

### Using pip

```bash
# Clone the repository
git clone <repository-url>
cd trt_radyo

# Install dependencies
pip install -r requirements.txt

# Set up your API key (if using analysis)
echo "OPEN_ROUTER_KEY=your-key-here" > .env
```

## Quick Start

### Basic transcription (CPU)

```bash
uv run python main.py path/to/audio.aac
```

### GPU-accelerated transcription

```bash
uv run python main.py path/to/audio.aac --device cuda
```

### With content analysis and cleanup

```bash
uv run python main.py path/to/audio.aac --device cuda --analyze --cleanup
```

## Usage

```
usage: main.py [-h] [--device {cpu,cuda}] [--analyze] [--cleanup] audio_file

positional arguments:
  audio_file           Path to the audio file to process

optional arguments:
  -h, --help           show this help message and exit
  --device {cpu,cuda}  Device to use for transcription (default: cpu)
  --analyze            Analyze transcribed content with LLM
  --cleanup            Remove temporary segment files after processing
```

## Performance

- **CPU**: ~46s for short audio clips
- **GPU**: ~18s for short audio clips (2.56x faster)
- **Memory**: 8GB RAM (CPU) / 4.7GB RAM + 3.4GB VRAM (GPU)

## Output

Results are saved to `output/{audio_name}_transcription.json`:

```json
{
  "transcription": {
    "speech_segments": [
      {
        "file": "segment_000.wav",
        "text": "Transcribed text...",
        "start": 0.0,
        "end": 5.2
      }
    ]
  },
  "analysis": "Optional LLM analysis..."
}
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (optional, for acceleration)
- ~10GB disk space for models
- ~4GB VRAM (GPU mode) or ~8GB RAM (CPU mode)

## License

[Your license here]
