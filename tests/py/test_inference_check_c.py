"""Pure parts of inference/check_c.py (rule C): text normalisation, WER, durations, thresholds."""

import pytest

pytest.importorskip("numpy")  # in the dev group, so CI runs these; skips only without numpy
check_c = pytest.importorskip("inference.check_c")


def test_normalize_drops_case_and_punctuation_keeps_apostrophes():
    assert check_c.normalize("Hello, World! It's 3 o'clock.") == [
        "hello",
        "world",
        "it's",
        "3",
        "o'clock",
    ]


def test_wer_known_values():
    ref = ["the", "cat", "sat", "on", "the", "mat"]
    assert check_c.word_error_rate(ref, ref) == 0.0
    assert check_c.word_error_rate(ref, ["the", "cat", "sat", "on", "a", "mat"]) == pytest.approx(
        1 / 6
    )
    assert check_c.word_error_rate(ref, ["the", "cat", "sat"]) == pytest.approx(3 / 6)
    assert check_c.word_error_rate(ref, []) == 1.0
    assert check_c.word_error_rate([], []) == 0.0


def test_duration_difference():
    assert check_c.duration_difference(100, 101) == pytest.approx(0.01)
    assert check_c.duration_difference(100, 99) == pytest.approx(0.01)


def test_thresholds_use_cpu_rows_only():
    rows = [{"logmel_distance_db": 0.1, "wer": 0.0}, {"logmel_distance_db": 0.2, "wer": 0.05}]
    th = check_c.thresholds(rows)
    assert th["logmel_max_db"] == pytest.approx(0.4)
    assert th["wer_max"] == pytest.approx(0.07)
    assert th["duration_max_rel"] == 0.01
