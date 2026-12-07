"""TESTING T7.5 (py): bench/attention_torch.py reports the order statistics of SPEC 6.

The rule is the one of bench/bench_util.h (tests/cuda/test_bench_util.cu): element
floor(q * (N - 1) + 0.5) of the sorted call times. Runs without a GPU (torch is imported
only inside the benchmark's main).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _attention_torch():
    path = ROOT / "bench" / "attention_torch.py"
    spec = importlib.util.spec_from_file_location("attention_torch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_percentile_index_rule():
    """N = 50: indices 5, 12, 37, 44; N = 10: indices 1, 2, 7, 8 (as T7.5 in C++)."""
    bench = _attention_torch()
    fifty = [float(i) for i in range(1, 51)]
    assert [bench.percentile(fifty, q) for q in (0.1, 0.25, 0.75, 0.9)] == [6.0, 13.0, 38.0, 45.0]
    ten = [float(i) for i in range(1, 11)]
    assert [bench.percentile(ten, q) for q in (0.1, 0.25, 0.75, 0.9)] == [2.0, 3.0, 8.0, 9.0]


def test_timing_fields_carry_quartiles():
    """Every row gets median, p10, p25, p75, p90 and the call count (SPEC 6, SPEC 10)."""
    bench = _attention_torch()
    fields = bench.timing_fields([float(i) for i in range(1, 51)])
    assert fields == {
        "median_ms": 25.5,
        "p10_ms": 6.0,
        "p25_ms": 13.0,
        "p75_ms": 38.0,
        "p90_ms": 45.0,
        "iters": 50,
    }
