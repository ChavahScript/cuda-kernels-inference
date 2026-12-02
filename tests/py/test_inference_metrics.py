"""TESTING T8.5: metric formulas of inference/metrics.py, on hand-made inputs."""

import pytest

from inference import metrics


def test_split_three_sentences():
    text = "One. Two! Three?"
    assert metrics.split_sentences(text) == ["One.", "Two!", "Three?"]


def test_split_keeps_decimal_point_and_unterminated_tail():
    assert metrics.split_sentences("Pi is 3.14 today. And more") == [
        "Pi is 3.14 today.",
        "And more",
    ]


def test_split_single_sentence_and_empty():
    assert metrics.split_sentences("Just one.") == ["Just one."]
    assert metrics.split_sentences("") == []


def test_tokenize_pads_and_drops_unknown():
    vocab = {"a": 5, "b": 6}
    ids, dropped = metrics.tokenize("abxa", vocab)
    assert ids == [0, 5, 6, 5, 0]  # x is unknown: dropped, then padded at both ends
    assert dropped == 1


def test_tokenize_limit():
    vocab = {"a": 1}
    ids, _ = metrics.tokenize("a" * 510, vocab)
    assert len(ids) == 512
    with pytest.raises(ValueError):
        metrics.tokenize("a" * 511, vocab)


def test_rtf_and_throughput():
    # 2 s of wall time for 8 s of audio: RTF 0.25, 4 audio seconds per second.
    assert metrics.real_time_factor(2.0, 8.0) == 0.25
    assert metrics.audio_seconds_per_second(2.0, 8.0) == 4.0


def test_cost_per_audio_hour():
    # 0.8048 / 4 = 0.2012 dollars per audio hour.
    assert metrics.usd_per_audio_hour(4.0) == pytest.approx(0.2012)
    assert metrics.usd_per_audio_hour(2.0, usd_per_hour=1.0) == 0.5


def test_summarize():
    s = metrics.summarize([3.0, 1.0, 2.0])
    assert s == {"median": 2.0, "min": 1.0, "max": 3.0}


def test_parse_node_placement():
    log = (
        "[V:onnxruntime] Node placements\n"
        "[V:onnxruntime]  Node(s) placed on [CUDAExecutionProvider]. Number of nodes: 900\n"
        "[V:onnxruntime]  Node(s) placed on [CPUExecutionProvider]. Number of nodes: 12\n"
    )
    assert metrics.parse_node_placement(log) == {
        "CUDAExecutionProvider": 900,
        "CPUExecutionProvider": 12,
    }
    assert metrics.parse_node_placement("nothing here") == {}
