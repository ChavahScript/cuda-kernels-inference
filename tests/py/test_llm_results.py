"""TESTING T14.7: the files of SPEC 16 in results/nemotron/, as committed.

Q1: every level has the request count of SPEC 16 and a `checked` equal to T14.3's check of its
recorded requests; the locked runs held 810 and 6251 MHz (T7.7's condition on the per-file clocks
and on the trace). Q2: 1319 items, scored again with T14.1's scorer, and the verdict recomputed with
T14.2's rule. Q3: C, the bytes per request and both checks recomputed with T14.4's functions, and
the control's verdict. These tests fail until the runs of SPEC 16 are committed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm import capacity, gsm8k, metrics

ROOT = Path(__file__).resolve().parents[2]
NEMO = ROOT / "results" / "nemotron"
LOCKED_SM_MHZ, LOCKED_MEM_MHZ = 810, 6251
OUTPUT_TOKENS, PROMPT_TOKENS = 256, 1024
Q1_VLLM = [
    f"q1-vllm-{checkpoint}-{clocks}"
    for checkpoint in ("nemotron-bf16", "nemotron-fp8")
    for clocks in ("locked", "stock")
]
Q2_FILES = ["q2-nemotron-bf16", "q2-nemotron-fp8"]
Q3_MODELS = ["nemotron-bf16", "qwen3-8b"]
Q3_LENGTHS = [1024, 2048, 4096, 8192, 16384]
META_CLOCK_KEYS = ("clocks_before", "clocks_after", "clock_events_before", "clock_events_after")


def _load(name: str) -> dict:
    path = NEMO / f"{name}.json"
    assert path.is_file(), f"{path} is missing"
    return json.loads(path.read_text())


def _sm_and_mem_mhz(clocks: str) -> tuple[int, int]:
    """'810 MHz, 6251 MHz, 41.00, 30.12 W' -> (810, 6251)."""
    sm, mem = (int(cell.split()[0]) for cell in clocks.split(",")[:2])
    return sm, mem


@pytest.mark.parametrize("name", Q1_VLLM)
def test_q1_levels_are_complete_and_checked(name):
    data = _load(name)
    rows = data["rows"]
    assert [row["concurrency"] for row in rows] == [1, 8, 32]
    for row in rows:
        level = [r for r in data["requests"] if r["concurrency"] == row["concurrency"]]
        assert row["requests"] == len(level) == max(8, 4 * row["concurrency"])
        assert row["checked"] is metrics.level_check(level, OUTPUT_TOKENS), (name, row)


@pytest.mark.parametrize("name", Q1_VLLM + Q2_FILES)
def test_meta_records_clocks_and_clock_events(name):
    meta = _load(name)["meta"]
    for key in META_CLOCK_KEYS:
        value = meta.get(key)
        assert value and "[X]" not in value, f"{name}: meta.{key} = {value!r}"


@pytest.mark.parametrize("name", [n for n in Q1_VLLM if n.endswith("-locked")])
def test_locked_runs_held_the_clock(name):
    meta = _load(name)["meta"]
    for key in ("clocks_before", "clocks_after"):
        assert _sm_and_mem_mhz(meta[key]) == (LOCKED_SM_MHZ, LOCKED_MEM_MHZ), (name, key)
    trace = _load(f"gpu-trace-{name}")
    assert trace["throttled_samples"] == 0
    assert trace["sm_mhz_busy"]["samples"] > 0
    assert trace["sm_mhz_busy"]["min"] == trace["sm_mhz_busy"]["max"] == LOCKED_SM_MHZ
    assert trace["mem_mhz"] == {"min": LOCKED_MEM_MHZ, "max": LOCKED_MEM_MHZ}


def test_trtllm_has_rows_or_a_record():
    rows = list(NEMO.glob("q1-trtllm-*.json"))
    record = NEMO / "trtllm.json"
    assert rows or record.is_file()
    if record.is_file() and not rows:
        assert json.loads(record.read_text())["status"] == "not completed"


@pytest.mark.parametrize("name", Q2_FILES)
def test_q2_file_is_scored_by_the_rule(name):
    data = _load(name)
    rows = data["rows"]
    assert [row["index"] for row in rows] == list(range(1319))
    for row in rows:
        again = gsm8k.score(row["reference"], row["response"])
        assert (row["prediction"], row["correct"]) == (again["prediction"], again["correct"])
    summary = gsm8k.summarize(rows)
    assert {key: data[key] for key in summary} == summary


def test_q2_verdict_is_the_rule_applied():
    bf16, fp8 = (_load(name)["rows"] for name in Q2_FILES)
    recorded = _load("q2-verdict")
    again = gsm8k.compare(bf16, fp8)
    assert {key: recorded[key] for key in again} == json.loads(json.dumps(again))


@pytest.mark.parametrize("model", Q3_MODELS)
@pytest.mark.parametrize("length", Q3_LENGTHS)
def test_q3_file_is_the_rule_applied(model, length):
    data = _load(f"q3-{model}-{length}")
    assert data["output_tokens"] == length and data["prompt_tokens"] == PROMPT_TOKENS
    assert data["capacity"] == capacity.capacity(data["log"]["max_concurrency"])
    tokens = PROMPT_TOKENS + length
    assert data["log"]["max_model_len"] == tokens
    assert data["bytes_per_request_config"] == capacity.bytes_per_request(data["config"], tokens)
    c = data["capacity"]
    if c == 0:
        assert data["verified"] is False
        return
    fits, limit = data["check_c"], data["check_c_plus_1"]
    before, after = fits["preemptions_before"], fits["preemptions_after"]
    f = capacity.fits_verdict(c, fits["samples"], before, after, fits["outputs_ok"])
    lim = capacity.limit_verdict(
        c, limit["samples"], limit["preemptions_before"], limit["preemptions_after"]
    )
    assert fits["passed"] is f["passed"] and limit["shown"] is lim["shown"]
    assert data["verified"] is (f["passed"] and lim["shown"])


def test_q3_control_is_the_rule_applied():
    dummy = _load("q3-nemotron-bf16-16384")
    real = _load("q3-nemotron-bf16-real-16384")
    again = capacity.control_verdict(
        {"kv_cache_gib": dummy["log"]["kv_cache_gib"], "capacity": dummy["capacity"]},
        {"kv_cache_gib": real["log"]["kv_cache_gib"], "capacity": real["capacity"]},
    )
    assert real["control"]["passed"] is again["passed"]
