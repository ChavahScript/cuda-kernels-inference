"""TESTING T7.4 and T7.7: what the kernel results files of the 2026-12-06 runs record.

`results/unlocked/` and `results/locked/` (SPEC 6, amendment of 2026-12-06) are read as committed.
T7.4: clocks, temperature, power and the clock-event counters before and after every run.
T7.7: quartiles in every row, in order; in the locked run the trace of the whole run has no
throttled sample and one SM clock while busy, and every benchmark started and ended at that clock
(steps 3 and 4 of the amendment, as corrected: the clock-event counters are not a measure of
throttling below a locked clock).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_FILES = [
    "bandwidth",
    "reduction",
    "softmax",
    "layernorm",
    "gemm",
    "attention",
    "attention-torch",
]
RUNS = ["unlocked", "locked"]
# SPEC 14: the long-row softmax and PyTorch's softmax, timed with locked clocks only (2026-12-07).
LONG_SOFTMAX_FILES = ["softmax-long", "softmax-long-torch"]
QUARTILE_KEYS = ("p10_ms", "p25_ms", "median_ms", "p75_ms", "p90_ms")


def _load(*parts: str) -> dict:
    path = ROOT.joinpath("results", *parts)
    assert path.is_file(), f"{path} is missing"
    return json.loads(path.read_text())


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", KERNEL_FILES)
def test_meta_records_clocks_and_clock_events(run, name):
    """T7.4: before and after every run."""
    meta = _load(run, f"{name}.json")["meta"]
    for key in ("clocks_before", "clocks_after", "clock_events_before", "clock_events_after"):
        value = meta.get(key)
        assert value and "[X]" not in value, f"{run}/{name}: meta.{key} = {value!r}"


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", KERNEL_FILES)
def test_rows_carry_ordered_quartiles(run, name):
    """T7.7: p10 <= p25 <= median <= p75 <= p90 in every row."""
    rows = _load(run, f"{name}.json")["rows"]
    assert rows
    for row in rows:
        values = [row[key] for key in QUARTILE_KEYS]
        assert values == sorted(values), f"{run}/{name}: {row}"


def _sm_and_mem_mhz(clocks: str) -> tuple[int, int]:
    """'1545 MHz, 6251 MHz, 47.56, 24.10 W' -> (1545, 6251)."""
    sm, mem = (int(cell.split()[0]) for cell in clocks.split(",")[:2])
    return sm, mem


def test_locked_trace_has_no_throttled_sample():
    """T7.7: the 500 ms trace of the whole locked run: no throttle reason, one busy SM clock."""
    s = _load("locked", "gpu-trace.json")
    assert s["throttled_samples"] == 0
    assert s["sm_mhz_busy"]["samples"] > 0
    assert s["sm_mhz_busy"]["min"] == s["sm_mhz_busy"]["max"]
    assert s["mem_mhz"] == {"min": 6251, "max": 6251}


@pytest.mark.parametrize("name", KERNEL_FILES)
def test_locked_benchmarks_start_and_end_at_the_locked_clock(name):
    """T7.7: clocks_before and clocks_after of every locked benchmark read the locked clocks."""
    locked_sm = _load("locked", "gpu-trace.json")["sm_mhz_busy"]["max"]
    meta = _load("locked", f"{name}.json")["meta"]
    for key in ("clocks_before", "clocks_after"):
        assert _sm_and_mem_mhz(meta[key]) == (locked_sm, 6251), f"{name}: {key} = {meta[key]}"


@pytest.mark.parametrize("name", LONG_SOFTMAX_FILES)
def test_long_softmax_meta_and_quartiles(name):
    """T7.4 and T7.7 for the SPEC 14 files: clocks and counters recorded, quartiles in order."""
    data = _load("locked", f"{name}.json")
    for key in ("clocks_before", "clocks_after", "clock_events_before", "clock_events_after"):
        value = data["meta"].get(key)
        assert value and "[X]" not in value, f"locked/{name}: meta.{key} = {value!r}"
    assert data["rows"]
    for row in data["rows"]:
        values = [row[key] for key in QUARTILE_KEYS]
        assert values == sorted(values), f"locked/{name}: {row}"


def test_long_softmax_trace_has_no_throttled_sample():
    """T7.7: the trace around the SPEC 14 run, at the clock of the locked run."""
    locked_sm = _load("locked", "gpu-trace.json")["sm_mhz_busy"]["max"]
    s = _load("locked", "gpu-trace-softmax-long.json")
    assert s["throttled_samples"] == 0
    assert s["sm_mhz_busy"]["samples"] > 0
    assert s["sm_mhz_busy"]["min"] == s["sm_mhz_busy"]["max"] == locked_sm
    assert s["mem_mhz"] == {"min": 6251, "max": 6251}


@pytest.mark.parametrize("name", LONG_SOFTMAX_FILES)
def test_long_softmax_benchmarks_start_and_end_at_the_locked_clock(name):
    """T7.7: clocks_before and clocks_after of the SPEC 14 benchmarks read the locked clocks."""
    locked_sm = _load("locked", "gpu-trace.json")["sm_mhz_busy"]["max"]
    meta = _load("locked", f"{name}.json")["meta"]
    for key in ("clocks_before", "clocks_after"):
        assert _sm_and_mem_mhz(meta[key]) == (locked_sm, 6251), f"{name}: {key} = {meta[key]}"
