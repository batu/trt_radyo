"""Speech transcription using SeamlessM4T."""

import os
import gc
import logging
import torch
from transformers import SeamlessM4Tv2ForSpeechToText, AutoProcessor
import torchaudio

from .config import MODEL_ID, TARGET_LANGUAGE, SAMPLE_RATE, DEVICE, TORCH_DTYPE, ENABLE_FP16

# Suppress transformers and tokenizer warnings
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

# Suppress tokenizers library warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Global model and processor (loaded once)
_model = None
_processor = None
_current_device = None


def load_model(device=None, verbose=True):
    """
    Load the SeamlessM4T model and processor.

    Args:
        device: Device to load model on (defaults to DEVICE from config)
        verbose: Whether to print loading messages (default: True)

    Returns:
        tuple: (model, processor, device)
    """
    global _model, _processor, _current_device

    if device is None:
        device = DEVICE

    if _model is None or _processor is None or _current_device != device:
        if verbose:
            print(f"Loading model: {MODEL_ID}...")

        # Determine dtype based on device - CPU must use fp32
        if "cuda" in device and ENABLE_FP16:
            dtype = torch.float16
        else:
            dtype = torch.float32

        try:
            _model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
                MODEL_ID,
                torch_dtype=dtype
            )
            _model.to(device)
            _model.eval()  # Set to evaluation mode
            # Use slow tokenizer to avoid SentencePiece conversion issues
            _processor = AutoProcessor.from_pretrained(MODEL_ID, use_fast=False)
            _current_device = device
            if verbose:
                dtype_str = "fp16" if dtype == torch.float16 else "fp32"
                print(f"✓ Model loaded on {device} ({dtype_str})")
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device != "cpu":
                # Clean up failed GPU model
                _model = None
                _processor = None
                _current_device = None
                torch.cuda.empty_cache()
                gc.collect()
                if verbose:
                    print(f"⚠ GPU OOM during load, falling back to CPU")
                return load_model(device="cpu", verbose=verbose)
            raise
        except Exception as e:
            # If any other error occurs during loading, show it and try CPU
            if device != "cpu":
                # Clean up failed model
                _model = None
                _processor = None
                _current_device = None
                if "cuda" in str(device):
                    torch.cuda.empty_cache()
                gc.collect()
                if verbose:
                    print(f"⚠ Failed to load on {device}: {type(e).__name__}")
                    print(f"  Falling back to CPU...")
                return load_model(device="cpu", verbose=verbose)
            raise

    return _model, _processor, _current_device


def transcribe(file_path: str, device=None, retry_on_oom=True):
    """
    Transcribe Turkish speech from audio file using SeamlessM4T.

    Args:
        file_path: Path to audio file (WAV, MP3, etc.)
        device: Device to use (defaults to DEVICE from config)
        retry_on_oom: If True, retry on CPU if GPU OOM occurs

    Returns:
        str: Transcribed Turkish text

    Raises:
        FileNotFoundError: If file_path doesn't exist
        Exception: If transcription fails
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    model, processor, current_device = load_model(device)

    try:
        # Load and resample audio
        audio, orig_freq = torchaudio.load(file_path)
        audio = torchaudio.functional.resample(audio, orig_freq=orig_freq, new_freq=SAMPLE_RATE)

        # Transcribe with no gradient computation
        with torch.no_grad():
            audio_inputs = processor(
                audio=audio,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt"
            ).to(current_device)

            output_tokens = model.generate(**audio_inputs, tgt_lang=TARGET_LANGUAGE)
            translated_text = processor.decode(output_tokens[0].tolist(), skip_special_tokens=True)

        # Explicit cleanup
        del audio, audio_inputs, output_tokens

        # Clear GPU cache if using CUDA
        if "cuda" in current_device:
            torch.cuda.empty_cache()

        gc.collect()

        return translated_text

    except RuntimeError as e:
        # Handle CUDA OOM error
        if "out of memory" in str(e).lower() and retry_on_oom and current_device != "cpu":
            print(f"GPU OOM error, retrying on CPU for {file_path}")

            # Clear GPU memory
            if "cuda" in current_device:
                torch.cuda.empty_cache()
            gc.collect()

            # Retry on CPU
            return transcribe(file_path, device="cpu", retry_on_oom=False)

        # Re-raise the original error
        raise
    except Exception as e:
        # Re-raise the original error with context
        raise type(e)(f"Transcription failed for {file_path}: {e}") from e
