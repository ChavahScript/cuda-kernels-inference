"""SPEC 16, Q1: request and level metrics, server-sent events, Prometheus text (stub)."""

from __future__ import annotations


def parse_sse_line(line: bytes | str) -> dict | str | None:
    raise NotImplementedError


def request_record(*, t0, t1, t2, tokens, status, finish_reason) -> dict:
    raise NotImplementedError


def level_check(records: list[dict], expected_tokens: int) -> bool:
    raise NotImplementedError


def level_row(records, *, concurrency, expected_tokens, t_begin, t_end) -> dict:
    raise NotImplementedError


def parse_prometheus(text: str) -> dict[str, float]:
    raise NotImplementedError


def metric_value(values: dict[str, float], name: str) -> float | None:
    raise NotImplementedError


def max_running_waiting(samples: list[dict]) -> dict:
    raise NotImplementedError
