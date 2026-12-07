"""TESTING T7.4 and T7.7: what the kernel results files of the 2026-12-06 runs record.

`results/unlocked/` and `results/locked/` (SPEC 6, amendment of 2026-12-06) are read as committed.
T7.4: clocks, temperature, power and the clock-event counters before and after every run.
T7.7: quartiles in every row, in order; in the locked run no clock-event counter grew and the
trace of the whole run has no throttled sample (step 4 of the amendment).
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


@pytest.mark.parametrize("name", KERNEL_FILES)
def test_locked_run_was_not_throttled(name):
    """T7.7: no clock-event counter grew during any locked benchmark."""
    meta = _load("locked", f"{name}.json")["meta"]
    assert meta["clock_events_before"] == meta["clock_events_after"], name


def test_locked_trace_has_no_throttled_sample():
    """T7.7: the 500 ms trace of the whole locked run: no throttle reason, one busy SM clock."""
    s = _load("locked", "gpu-trace.json")
    assert s["throttled_samples"] == 0
    assert all(v == 0 for v in s["counter_growth_s"].values()), s["counter_growth_s"]
    assert s["sm_mhz_busy"]["samples"] > 0
    assert s["sm_mhz_busy"]["min"] == s["sm_mhz_busy"]["max"]
