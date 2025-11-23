"""Audio processing functions for segmentation and cutting."""

import os
from pathlib import Path
from typing import List
import matplotlib.pyplot as plt
from pydub import AudioSegment

from .models import Segment, Category
from .config import SAMPLE_RATE, OUTPUT_FORMAT, TEMP_DIR


def merge_segments(segments: List[Segment], threshold: float = 0.2) -> List[Segment]:
    """
    Merge short audio segments that appear between longer segments of the same type.

    This function performs two passes:
    1. Merges short segments sandwiched between same-category segments
    2. Merges overlapping segments of the same type

    Args:
        segments: List of Segment objects to merge
        threshold: Maximum duration (seconds) for a segment to be merged

    Returns:
        List of merged Segment objects
    """
    if len(segments) <= 2:
        return segments.copy()

    # First pass: merge short segments between same categories
    result = [segments[0]]

    for prev, curr, next_seg in zip(segments, segments[1:], segments[2:]):
        if (prev.category == next_seg.category and
                curr.category != prev.category and
                curr.duration <= threshold):
            # Replace previous segment with merged segment
            result[-1] = Segment(
                category=prev.category,
                start_time=prev.start_time,
                end_time=next_seg.end_time
            )
        else:
            result.append(curr)

    result.append(segments[-1])

    # Second pass: merge overlapping segments of same type
    merged = [result[0]]
    for curr in result[1:]:
        prev = merged[-1]

        # Check for overlap
        if curr.start_time < prev.end_time:
            if curr.category == prev.category:
                # Merge overlapping segments of same type
                merged[-1] = Segment(
                    category=prev.category,
                    start_time=prev.start_time,
                    end_time=max(prev.end_time, curr.end_time)
                )
            else:
                # For different categories, keep the longer segment
                if curr.duration > prev.duration:
                    merged[-1] = curr
        else:
            merged.append(curr)

    return merged


def cut_by_segments(media_path: str,
                    segments: List[Segment],
                    sample_rate=None,
                    output_type=None):
    """
    Cut audio file into separate files based on segment boundaries.

    Creates temporary segment files in data/tmp directory.

    Args:
        media_path: Path to input audio file
        segments: List of Segment objects defining where to cut
        sample_rate: Target sample rate (defaults to SAMPLE_RATE from config)
        output_type: Output format like 'wav' or 'mp3' (defaults to OUTPUT_FORMAT from config)

    Returns:
        tuple: (list of music file paths, list of speech file paths)

    Raises:
        FileNotFoundError: If media_path doesn't exist
        Exception: If audio processing fails
    """
    if sample_rate is None:
        sample_rate = SAMPLE_RATE
    if output_type is None:
        output_type = OUTPUT_FORMAT

    if not os.path.exists(media_path):
        raise FileNotFoundError(f"Audio file not found: {media_path}")

    try:
        audio = AudioSegment.from_file(media_path)
    except Exception as e:
        raise Exception(f"Failed to load audio file {media_path}: {e}")

    # Set sample rate
    audio = audio.set_frame_rate(sample_rate)

    base_name = Path(media_path).stem

    # Always create temporary segments in data/tmp
    run_dir = Path(TEMP_DIR) / base_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories for each category
    category_dirs = {}
    for category in Category:
        category_dir = run_dir / category.value
        category_dir.mkdir(exist_ok=True)
        category_dirs[category] = category_dir

    music_filepaths = []
    speech_filepaths = []

    for segment in segments:
        start_ms = int(segment.start_time * 1000)
        end_ms = int(segment.end_time * 1000)

        cut_audio = audio[start_ms:end_ms]

        # Create filename and path
        out_file = f"{base_name}_{int(segment.start_time)}_{int(segment.end_time)}.{output_type}"
        out_path = category_dirs[segment.category] / out_file

        if segment.category == Category.MUSIC:
            music_filepaths.append(str(out_path))
        elif segment.category == Category.SPEECH:
            speech_filepaths.append(str(out_path))

        try:
            cut_audio.export(
                str(out_path),
                format=output_type,
                parameters=["-ar", str(sample_rate)]
            )
        except Exception as e:
            print(f"Warning: Failed to export {out_path}: {e}")

    return music_filepaths, speech_filepaths


def plot(ground_truth: List[Segment],
         predicted: List[Segment] = [],
         title: str = "Audio Segmentation Comparison"):
    """
    Visualize audio segmentation results.

    Args:
        ground_truth: List of segments to plot as ground truth (blue solid line)
        predicted: List of segments to plot as predictions (red dashed line)
        title: Plot title
    """
    # Define all possible categories in order
    categories = [Category.SILENCE, Category.MUSIC, Category.SPEECH, Category.NOISE]
    category_to_num = {cat: i for i, cat in enumerate(categories)}

    fig, ax = plt.subplots(figsize=(15, 6))

    # Plot ground truth
    for segment in ground_truth:
        y_val = category_to_num[segment.category]
        ax.plot([segment.start_time, segment.end_time],
                [y_val, y_val],
                'b-',
                linewidth=2,
                alpha=0.7,
                label='Ground Truth')

    # Plot predicted with offset
    offset = 0.1
    for segment in predicted:
        y_val = category_to_num[segment.category] + offset
        ax.plot([segment.start_time, segment.end_time],
                [y_val, y_val],
                'r--',
                linewidth=2,
                alpha=0.7,
                label='Predicted')

    # Remove duplicate labels
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    plt.yticks(
        list(category_to_num.values()),
        [cat.value for cat in categories]
    )
    plt.xlabel('Time (seconds)')
    plt.ylabel('Segment Type')
    plt.title(title)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
