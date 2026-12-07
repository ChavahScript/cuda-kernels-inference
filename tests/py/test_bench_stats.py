"""TESTING T7.5 (py): bench/attention_torch.py reports the order statistics of SPEC 6.

The rule is the one of bench/bench_util.h (tests/cuda/test_bench_util.cu): element
floor(q * (N - 1) + 0.5) of the sorted call times. Runs without a GPU (torch is imported
only inside the benchmark's main).
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _bench_module(name: str):
    path = ROOT / "bench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _attention_torch():
    return _bench_module("attention_torch")


def _shuffled(n: int) -> list[float]:
    """The times 1, 2, ..., n ms in a shuffled order (seed 7005, T7.5)."""
    times = [float(i) for i in range(1, n + 1)]
    random.Random(7005).shuffle(times)
    return times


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


def test_softmax_long_torch_takes_the_median_by_the_index_rule_too():
    """T7.5: bench/softmax_long_torch.py follows stats_of of bench_util.h for every statistic.

    N = 50: indices 5, 12, 25, 37, 44; N = 10: indices 1, 2, 5, 7, 8; N = 1: the one call.
    """
    bench = _bench_module("softmax_long_torch")
    assert bench.timing_fields(_shuffled(50)) == {
        "median_ms": 26.0,
        "p10_ms": 6.0,
        "p25_ms": 13.0,
        "p75_ms": 38.0,
        "p90_ms": 45.0,
        "iters": 50,
    }
    assert bench.timing_fields(_shuffled(10)) == {
        "median_ms": 6.0,
        "p10_ms": 2.0,
        "p25_ms": 3.0,
        "p75_ms": 8.0,
        "p90_ms": 9.0,
        "iters": 10,
    }
    one = {"median_ms": 2.5, "p10_ms": 2.5, "p25_ms": 2.5, "p75_ms": 2.5, "p90_ms": 2.5}
    assert bench.timing_fields([2.5]) == {**one, "iters": 1}


def test_trt_block_takes_the_median_by_the_index_rule_too():
    """T7.5: bench/trt_block.py (SPEC 15) follows stats_of of bench_util.h for every statistic."""
    bench = _bench_module("trt_block")
    assert bench.timing_fields(_shuffled(50)) == {
        "median_ms": 26.0,
        "p10_ms": 6.0,
        "p25_ms": 13.0,
        "p75_ms": 38.0,
        "p90_ms": 45.0,
        "iters": 50,
    }
    assert bench.timing_fields(_shuffled(10))["median_ms"] == 6.0
    assert bench.timing_fields([2.5]) == {
        "median_ms": 2.5,
        "p10_ms": 2.5,
        "p25_ms": 2.5,
        "p75_ms": 2.5,
        "p90_ms": 2.5,
        "iters": 1,
    }


def test_softmax_long_torch_divides_by_the_copy_kernel_of_its_directory(tmp_path):
    """SPEC 6: % of copy uses the copy kernel at 1 GiB in bandwidth.json next to the output.

    No silent fallback: a missing file or row stops the benchmark.
    """
    bench = _bench_module("softmax_long_torch")
    with pytest.raises(SystemExit):
        bench.copy_bandwidth_gbps(tmp_path)
    rows = [
        {"kernel": "copy_kernel", "shape": "256MiB", "gbps": 1.0},
        {"kernel": "memcpy", "shape": "1GiB", "gbps": 2.0},
    ]
    (tmp_path / "bandwidth.json").write_text(json.dumps({"meta": {}, "rows": rows}))
    with pytest.raises(SystemExit):
        bench.copy_bandwidth_gbps(tmp_path)
    rows.append({"kernel": "copy_kernel", "shape": "1GiB", "gbps": 228.324})
    (tmp_path / "bandwidth.json").write_text(json.dumps({"meta": {}, "rows": rows}))
    assert bench.copy_bandwidth_gbps(tmp_path) == 228.324


def test_softmax_long_torch_counts_one_read_and_one_write():
    """SPEC 14 (as SPEC 2): bytes moved = 2 * rows * cols * sizeof(dtype), 1 GB = 1e9 bytes."""
    bench = _bench_module("softmax_long_torch")
    # 64 x 2^20 fp16 elements in 1.25 ms: 2 * 2^26 * 2 bytes / 1.25e-3 s = 214.748... GB/s
    assert bench.gbps(64, 1048576, 2, 1.25) == pytest.approx(2 * 2**26 * 2 / 1.25e-3 / 1e9)
