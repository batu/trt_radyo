"""Main pipeline for transcribing and analyzing Turkish radio programs."""

import time
import os
import shutil
from pathlib import Path
from inaSpeechSegmenter import Segmenter

from .models import Segment
from .audio_processing import merge_segments, cut_by_segments
from .transcription import transcribe
from .config import MERGE_THRESHOLD, OUTPUT_DIR, CLEANUP_SEGMENTS, TEMP_DIR


def transcribe_from_file(filepath: str,
                          output_dir=None,
                          cleanup=None,
                          device=None):
    """
    Complete pipeline to transcribe and analyze a Turkish radio program.

    Args:
        filepath: Path to the audio file (AAC, MP3, etc.)
        output_dir: Directory for output files (defaults to OUTPUT_DIR from config)
        cleanup: Whether to delete segment files after transcription (defaults to CLEANUP_SEGMENTS)
        device: Device to use for transcription (cuda/cpu, defaults to config)

    Returns:
        List of timestamped transcripts for speech segments
    """
    t0 = time.time()

    if output_dir is None:
        output_dir = OUTPUT_DIR

    if cleanup is None:
        cleanup = CLEANUP_SEGMENTS

    print("Starting audio analysis pipeline...")
    print(f"Input file: {filepath}")
    print(f"Output directory: {output_dir}")

    # Initialize segmenter
    seg = Segmenter()

    # Step 1: Segment audio into speech/music/silence/noise
    print("\n[1/4] Segmenting audio...")
    raw_segmentation = seg(filepath)
    t1 = time.time()
    print(f"  ✓ Segmentation complete ({t1-t0:.1f}s)")

    # Step 2: Merge short segments
    print("\n[2/4] Merging segments...")
    segmentation = merge_segments(
        [Segment.from_tuple(t) for t in raw_segmentation],
        MERGE_THRESHOLD
    )
    t2 = time.time()
    print(f"  ✓ Merged {len(raw_segmentation)} -> {len(segmentation)} segments ({t2-t1:.1f}s)")

    # Step 3: Cut audio by segments (saved to data/tmp)
    print("\n[3/4] Cutting audio by segments...")
    music_filepaths, speech_filepaths = cut_by_segments(
        filepath,
        segmentation
    )
    t3 = time.time()
    print(f"  ✓ Created {len(speech_filepaths)} speech segments ({t3-t2:.1f}s)")

    # Step 3.5: Force TensorFlow to release GPU memory
    # inaSpeechSegmenter uses TensorFlow which doesn't release GPU memory automatically
    import gc
    try:
        import tensorflow as tf
        from keras import backend as K
        K.clear_session()
        tf.keras.backend.clear_session()
        del seg  # Delete segmenter object
        gc.collect()
        if "cuda" in str(device) or device is None:
            import torch
            torch.cuda.empty_cache()
            print(f"  ✓ Released TensorFlow GPU memory")
    except Exception:
        pass  # If TF cleanup fails, continue anyway

    # Step 4: Transcribe speech segments
    print("\n[4/4] Transcribing speech segments...")

    # Pre-load model (so loading message appears once)
    from .transcription import load_model
    load_model(device=device, verbose=True)

    texts = []
    successful_count = 0
    failed_count = 0

    for i, speech_filepath in enumerate(speech_filepaths, 1):
        # Extract start and end times from filename
        start = int(Path(speech_filepath).stem.split("_")[-2])
        end = int(Path(speech_filepath).stem.split("_")[-1])

        try:
            text = transcribe(speech_filepath, device=device)
            timestamp = f"{start}-{end}: {text}"
            texts.append(timestamp)
            successful_count += 1
            print(f"  [{i}/{len(speech_filepaths)}] {start}-{end}s: {text[:50]}...")
        except Exception as e:
            import traceback
            # Show full error for debugging
            print(f"  [ERROR] Failed to transcribe {Path(speech_filepath).name}:")
            print(f"  {str(e)}")
            # Optionally show traceback for first error
            if failed_count == 0:
                traceback.print_exc()
            texts.append(f"{start}-{end}: [TRANSCRIPTION FAILED]")
            failed_count += 1

    t4 = time.time()
    total_time = t4 - t0

    # Step 5: Cleanup segment files if requested
    if cleanup and (music_filepaths or speech_filepaths):
        print("\n[5/5] Cleaning up segment files...")
        base_name = Path(filepath).stem

        # Segments are always created in TEMP_DIR
        segments_dir = Path(TEMP_DIR) / base_name

        if segments_dir.exists():
            try:
                shutil.rmtree(segments_dir)
                print(f"  ✓ Removed {segments_dir}")
            except Exception as e:
                print(f"  Warning: Failed to remove {segments_dir}: {e}")

    print(f"\n✓ Pipeline complete! Total time: {total_time:.1f}s")
    print(f"  Transcribed: {successful_count} successful, {failed_count} failed")

    return texts
