"""Configuration settings for TRT Radyo analyzer."""

import os
import warnings

# Suppress TensorFlow warnings BEFORE any TF imports
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logging (0=all, 1=info, 2=warning, 3=error)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom ops messages

# Limit TensorFlow GPU memory to allow PyTorch to use GPU too
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Don't allocate all GPU memory at once

# Suppress other warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from pathlib import Path
from dotenv import load_dotenv
import torch

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = os.getenv('DATA_DIR', str(PROJECT_ROOT / "data"))
OUTPUT_DIR = os.getenv('OUTPUT_DIR', str(PROJECT_ROOT / "output"))
TEMP_DIR = os.getenv('TEMP_DIR', str(PROJECT_ROOT / "data" / "tmp"))  # Temporary segment files

# Create temp directory if it doesn't exist
Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_ID = "facebook/seamless-m4t-v2-large"
TARGET_LANGUAGE = "tur"  # Turkish
SAMPLE_RATE = 16000

# Audio segmentation
MERGE_THRESHOLD = 2.0  # seconds - merge short segments shorter than this
OUTPUT_FORMAT = "wav"

# LLM configuration
LLM_MODEL = "gpt-5-nano"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv('OPEN_ROUTER_KEY')

# Device configuration
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
ENABLE_FP16 = True  # Use FP16 for faster inference on GPU

# Cleanup configuration
CLEANUP_SEGMENTS = False  # Delete intermediate segment files after transcription
