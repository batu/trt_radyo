"""Data models for audio segmentation."""

from enum import Enum
import dataclasses


class Category(Enum):
    """Audio segment categories from inaSpeechSegmenter."""
    SILENCE = 'silence'
    MUSIC = 'music'
    SPEECH = 'speech'
    NOISE = 'noise'


@dataclasses.dataclass
class Segment:
    """
    Represents a time segment of audio with a category label.

    Attributes:
        category: Type of audio (SPEECH, MUSIC, SILENCE, or NOISE)
        start_time: Start time in seconds
        end_time: End time in seconds
    """
    category: Category
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        """Duration of segment in seconds."""
        return self.end_time - self.start_time

    @classmethod
    def from_tuple(cls, t):
        """
        Convert inaSpeechSegmenter output tuple to Segment object.

        Args:
            t: Tuple of (category_str, start, end) from inaSpeechSegmenter

        Returns:
            Segment object with normalized category
        """
        category, start, end = t
        old_to_new = {
            "male": Category.SPEECH,
            "female": Category.SPEECH,
            "noEnergy": Category.SILENCE,
            "music": Category.MUSIC,
            "noise": Category.NOISE
        }
        new_category = old_to_new[category]
        return cls(new_category, start, end)


def second_to_minute(sec: int):
    """
    Convert seconds to (minutes, seconds) tuple.

    Args:
        sec: Total seconds

    Returns:
        tuple: (minutes, remaining_seconds)
    """
    return sec // 60, sec % 60
