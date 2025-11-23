"""Basic tests for TRT Radyo Analyzer."""

import pytest
from src.trt_radyo.models import Category, Segment, second_to_minute
from src.trt_radyo.audio_processing import merge_segments


def test_category_enum():
    """Test Category enum values."""
    assert Category.SILENCE.value == "silence"
    assert Category.MUSIC.value == "music"
    assert Category.SPEECH.value == "speech"
    assert Category.NOISE.value == "noise"


def test_segment_from_tuple():
    """Test Segment creation from tuple."""
    # Test male speech segment (inaSpeechSegmenter uses "male" and "female")
    speech_tuple = ("male", 0.0, 10.5)
    segment = Segment.from_tuple(speech_tuple)
    assert segment.category == Category.SPEECH
    assert segment.start_time == 0.0
    assert segment.end_time == 10.5

    # Test female speech segment
    female_tuple = ("female", 5.0, 15.0)
    segment = Segment.from_tuple(female_tuple)
    assert segment.category == Category.SPEECH
    assert segment.start_time == 5.0
    assert segment.end_time == 15.0

    # Test music segment
    music_tuple = ("music", 10.5, 25.0)
    segment = Segment.from_tuple(music_tuple)
    assert segment.category == Category.MUSIC
    assert segment.start_time == 10.5
    assert segment.end_time == 25.0

    # Test silence segment (inaSpeechSegmenter uses "noEnergy")
    silence_tuple = ("noEnergy", 25.0, 30.0)
    segment = Segment.from_tuple(silence_tuple)
    assert segment.category == Category.SILENCE
    assert segment.start_time == 25.0
    assert segment.end_time == 30.0


def test_segment_duration():
    """Test Segment duration calculation."""
    segment = Segment(Category.SPEECH, 10.0, 25.5)
    assert segment.duration == 15.5


def test_second_to_minute():
    """Test time conversion from seconds to minutes."""
    assert second_to_minute(65) == (1, 5)
    assert second_to_minute(183) == (3, 3)
    assert second_to_minute(0) == (0, 0)
    assert second_to_minute(3600) == (60, 0)
    assert second_to_minute(125) == (2, 5)


def test_merge_segments_basic():
    """Test basic segment merging - merges short segments sandwiched between same category."""
    # Create segments where a short MUSIC segment is between two SPEECH segments
    segments = [
        Segment(Category.SPEECH, 0.0, 2.0),
        Segment(Category.MUSIC, 2.0, 2.5),  # Short segment (0.5s) between SPEECH
        Segment(Category.SPEECH, 2.5, 5.0),
    ]

    merged = merge_segments(segments, threshold=1.0)

    # The short MUSIC segment should be merged into SPEECH
    assert len(merged) == 1
    assert merged[0].category == Category.SPEECH
    assert merged[0].start_time == 0.0
    assert merged[0].end_time == 5.0


def test_merge_segments_threshold():
    """Test segment merging respects threshold."""
    # Create segments where a sandwiched segment's duration determines merging
    segments = [
        Segment(Category.SPEECH, 0.0, 2.0),
        Segment(Category.MUSIC, 2.0, 3.5),  # 1.5s duration
        Segment(Category.SPEECH, 3.5, 6.0),
    ]

    # With threshold of 1.0, should NOT merge (music duration is 1.5s > 1.0s)
    merged = merge_segments(segments, threshold=1.0)
    assert len(merged) == 3

    # With threshold of 2.0, should merge (music duration is 1.5s < 2.0s)
    merged = merge_segments(segments, threshold=2.0)
    assert len(merged) == 1
    assert merged[0].category == Category.SPEECH
    assert merged[0].start_time == 0.0
    assert merged[0].end_time == 6.0


def test_merge_segments_different_categories():
    """Test segments with different categories don't merge."""
    segments = [
        Segment(Category.SPEECH, 0.0, 2.0),
        Segment(Category.MUSIC, 2.0, 4.0),  # Different category, adjacent
    ]

    merged = merge_segments(segments, threshold=1.0)

    # Should not merge different categories
    assert len(merged) == 2
    assert merged[0].category == Category.SPEECH
    assert merged[1].category == Category.MUSIC


def test_imports():
    """Test that all main functions can be imported."""
    from src.trt_radyo import (
        transcribe_from_file,
        ask_openai,
        Category,
        Segment,
        second_to_minute,
        merge_segments,
        cut_by_segments,
        plot,
        transcribe,
    )

    # Just check they're callable
    assert callable(transcribe_from_file)
    assert callable(ask_openai)
    assert callable(merge_segments)
    assert callable(cut_by_segments)
    assert callable(plot)
    assert callable(transcribe)


def test_config_loading():
    """Test that config loads without errors."""
    from src.trt_radyo import config

    # Check some key config values exist
    assert hasattr(config, "MODEL_ID")
    assert hasattr(config, "SAMPLE_RATE")
    assert hasattr(config, "DEVICE")
    assert hasattr(config, "LLM_MODEL")
    assert hasattr(config, "MERGE_THRESHOLD")
    assert hasattr(config, "OUTPUT_DIR")
    assert hasattr(config, "ENABLE_FP16")
    assert hasattr(config, "CLEANUP_SEGMENTS")

    # Check device is valid (can be "cuda", "cuda:0", "cpu", etc.)
    assert config.DEVICE.startswith("cuda") or config.DEVICE == "cpu"

    # Check boolean config values
    assert isinstance(config.ENABLE_FP16, bool)
    assert isinstance(config.CLEANUP_SEGMENTS, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
