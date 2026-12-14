"""SPEC 16, Q1: request and level metrics, server-sent events and Prometheus text.

Pure functions (TESTING T14.3). Standard library only.
"""

from __future__ import annotations

import json
import re


def percentile(ordered: list[float], q: float) -> float:
    """Element at index floor(q * (n - 1) + 0.5) of the sorted values (SPEC 6)."""
    return ordered[int(q * (len(ordered) - 1) + 0.5)]


def parse_sse_line(line: bytes | str) -> dict | str | None:
    """One line of a server-sent event stream: the JSON of a `data:` line, "DONE" for
    `data: [DONE]`, None for anything else (blank lines, comments, other fields)."""
    if isinstance(line, bytes):
        line = line.decode("utf-8")
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:") :].strip()
    if payload == "[DONE]":
        return "DONE"
    return json.loads(payload)


def request_record(*, t0, t1, t2, tokens, status, finish_reason) -> dict:
    """SPEC 16: TTFT = t1 - t0, decode speed = (tokens - 1) / (t2 - t1); times in seconds."""
    ttft = None if t1 is None else 1000.0 * (t1 - t0)
    decode = None
    if t1 is not None and t2 is not None and tokens and tokens > 1 and t2 > t1:
        decode = (tokens - 1) / (t2 - t1)
    return {
        "t0": t0,
        "t1": t1,
        "t2": t2,
        "ttft_ms": ttft,
        "decode_tok_s": decode,
        "tokens": tokens,
        "status": status,
        "finish_reason": finish_reason,
    }


def level_check(records: list[dict], expected_tokens: int) -> bool:
    """SPEC 16: every request answered 200 and stopped at the length limit with the tokens asked."""
    return bool(records) and all(
        r["status"] == 200 and r["finish_reason"] == "length" and r["tokens"] == expected_tokens
        for r in records
    )


def level_row(records, *, concurrency, expected_tokens, t_begin, t_end) -> dict:
    """One level of Q1: TTFT median, p10, p90, median decode speed, output throughput."""
    ttft = sorted(r["ttft_ms"] for r in records if r["ttft_ms"] is not None)
    decode = sorted(r["decode_tok_s"] for r in records if r["decode_tok_s"] is not None)
    wall = t_end - t_begin
    tokens = sum(r["tokens"] or 0 for r in records)
    return {
        "concurrency": concurrency,
        "requests": len(records),
        "ttft_ms_median": percentile(ttft, 0.5) if ttft else None,
        "ttft_ms_p10": percentile(ttft, 0.1) if ttft else None,
        "ttft_ms_p90": percentile(ttft, 0.9) if ttft else None,
        "decode_tok_s_median": percentile(decode, 0.5) if decode else None,
        "output_tok_s": tokens / wall if wall > 0 else None,
        "wall_s": wall,
        "checked": level_check(records, expected_tokens),
    }


_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Prometheus text format: {metric name: value}, the label sets of one name summed."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            continue
        name, value = match.group(1), float(match.group(3))
        values[name] = values.get(name, 0.0) + value
    return values


def metric_value(values: dict[str, float], name: str) -> float | None:
    """A metric by name; a counter is also found under its `_total` name."""
    if name in values:
        return values[name]
    return values.get(f"{name}_total")


def max_running_waiting(samples: list[dict]) -> dict:
    """The largest running and waiting counts over the samples (None without samples)."""
    running = [s["running"] for s in samples if s.get("running") is not None]
    waiting = [s["waiting"] for s in samples if s.get("waiting") is not None]
    return {
        "max_running": max(running) if running else None,
        "max_waiting": max(waiting) if waiting else None,
    }
