"""Pure functions of SPEC 9: sentence split, token padding, timing metrics, cost.

No I/O and no ONNX Runtime here, so the formulas are tested on any machine (TESTING T8.5).
"""

from __future__ import annotations

import re
import statistics

SAMPLE_RATE = 24_000
MAX_TOKENS = 510
# g6.xlarge on-demand, us-east-1, recorded 2026-12-01 (SPEC 9). Prices change.
USD_PER_INSTANCE_HOUR = 0.8048


def split_sentences(text: str) -> list[str]:
    """Split at '.', '!' or '?' followed by a space or the end of the text (SPEC 9).

    The terminating mark stays with its sentence. A '.' inside a word ("3.5") is not a
    boundary because no space follows it.
    """
    sentences: list[str] = []
    start = 0
    for i, ch in enumerate(text):
        at_end = i + 1 == len(text)
        if ch in ".!?" and (at_end or text[i + 1] == " "):
            piece = text[start : i + 1].strip()
            if piece:
                sentences.append(piece)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def tokenize(phonemes: str, vocab: dict[str, int]) -> tuple[list[int], int]:
    """Map phoneme characters to ids, drop unknown ones, pad with 0 at both ends.

    Returns (ids, number_of_dropped_characters). At most MAX_TOKENS ids without padding.
    """
    kept = [vocab[ch] for ch in phonemes if ch in vocab]
    dropped = len(phonemes) - len(kept)
    if len(kept) > MAX_TOKENS:
        raise ValueError(f"{len(kept)} tokens; the model takes at most {MAX_TOKENS}")
    return [0, *kept, 0], dropped


def real_time_factor(wall_s: float, audio_s: float) -> float:
    """Wall seconds per audio second."""
    return wall_s / audio_s


def audio_seconds_per_second(wall_s: float, audio_s: float) -> float:
    """1 / real-time factor."""
    return audio_s / wall_s


def usd_per_audio_hour(audio_s_per_s: float, usd_per_hour: float = USD_PER_INSTANCE_HOUR) -> float:
    """Instance price per hour divided by audio seconds produced per wall-clock second."""
    return usd_per_hour / audio_s_per_s


def summarize(values: list[float]) -> dict[str, float]:
    """Median, min and max of repeated measurements."""
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def parse_node_placement(log: str) -> dict[str, int]:
    """Nodes per execution provider from the ONNX Runtime verbose session log.

    The log has lines such as "Node(s) placed on [CPUExecutionProvider]. Number of nodes: 12"
    and "All nodes placed on [CUDAExecutionProvider]. Number of nodes: 900".
    """
    counts: dict[str, int] = {}
    for provider, number in re.findall(
        r"(?:All nodes|Node\(s\)) placed on \[(\w+)\]\. Number of nodes: (\d+)", log
    ):
        counts[provider] = counts.get(provider, 0) + int(number)
    return counts
