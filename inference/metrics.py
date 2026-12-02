"""Pure functions of SPEC 9: sentence split, token padding, timing metrics, cost.

No I/O and no ONNX Runtime here, so the formulas are tested on any machine (TESTING T8.5).
Not implemented yet (docs/PLAN.md M5).
"""

from __future__ import annotations

SAMPLE_RATE = 24_000
MAX_TOKENS = 510
# g6.xlarge on-demand, us-east-1, recorded 2026-12-01 (SPEC 9). Prices change.
USD_PER_INSTANCE_HOUR = 0.8048


def split_sentences(text: str) -> list[str]:
    """Split at '.', '!' or '?' followed by a space or the end of the text (SPEC 9)."""
    raise NotImplementedError


def tokenize(phonemes: str, vocab: dict[str, int]) -> tuple[list[int], int]:
    """Map phoneme characters to ids, drop unknown ones, pad with 0 at both ends.

    Returns (ids, number_of_dropped_characters). At most MAX_TOKENS ids without padding.
    """
    raise NotImplementedError


def real_time_factor(wall_s: float, audio_s: float) -> float:
    """Wall seconds per audio second."""
    raise NotImplementedError


def audio_seconds_per_second(wall_s: float, audio_s: float) -> float:
    """1 / real-time factor."""
    raise NotImplementedError


def usd_per_audio_hour(audio_s_per_s: float, usd_per_hour: float = USD_PER_INSTANCE_HOUR) -> float:
    """Instance price per hour divided by audio seconds produced per wall-clock second."""
    raise NotImplementedError
