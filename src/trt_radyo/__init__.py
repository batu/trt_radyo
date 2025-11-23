"""TRT Radyo Analyzer - Automated analysis of Turkish radio programs."""

from .pipeline import transcribe_from_file
from .analysis import ask_openai
from .models import Category, Segment, second_to_minute
from .audio_processing import merge_segments, cut_by_segments, plot
from .transcription import transcribe

__version__ = "0.1.0"

__all__ = [
    "transcribe_from_file",
    "ask_openai",
    "Category",
    "Segment",
    "second_to_minute",
    "merge_segments",
    "cut_by_segments",
    "plot",
    "transcribe",
]
