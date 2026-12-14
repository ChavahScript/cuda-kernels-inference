"""SPEC 16: a small HTTP client for an OpenAI-compatible server (standard library only).

Streamed completions with per-request times (Q1), plain JSON requests (Q2, Q3), a sampler of the
server's /metrics, and a closed loop that keeps at most `concurrency` requests in flight.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from llm import metrics

TIMEOUT_S = 3600.0


def post_json(host: str, port: int, path: str, body: dict, timeout: float = TIMEOUT_S):
    """POST a JSON body; (status, parsed JSON or the raw text)."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw
    finally:
        conn.close()


def get_text(host: str, port: int, path: str, timeout: float = 10.0) -> tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def stream_completion(host: str, port: int, body: dict, timeout: float = TIMEOUT_S) -> dict:
    """One streamed /v1/completions request: SPEC 16's t0, t1, t2, tokens and finish reason.

    t0 just before the request is sent; t1 and t2 when the first and the last event that carries
    a choice arrive; t_done when the stream has ended. Tokens from the final usage event."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t1 = t2 = None
    tokens = finish = None
    text: list[str] = []
    try:
        t0 = time.perf_counter()
        conn.request(
            "POST",
            "/v1/completions",
            body=json.dumps(body),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            error = resp.read().decode("utf-8", errors="replace")[:500]
            rec = metrics.request_record(
                t0=t0, t1=None, t2=None, tokens=0, status=status, finish_reason=None
            )
            return rec | {"t_done": time.perf_counter(), "error": error}
        while True:
            line = resp.readline()
            if not line:
                break
            event = metrics.parse_sse_line(line)
            if event is None:
                continue
            if event == "DONE":
                break
            now = time.perf_counter()
            choices = event.get("choices") or []
            if choices:
                t1 = now if t1 is None else t1
                t2 = now
                text.append(choices[0].get("text") or "")
                finish = choices[0].get("finish_reason") or finish
            usage = event.get("usage")
            if usage:
                tokens = usage.get("completion_tokens")
        t_done = time.perf_counter()
    finally:
        conn.close()
    rec = metrics.request_record(
        t0=t0, t1=t1, t2=t2, tokens=tokens, status=status, finish_reason=finish
    )
    return rec | {"t_done": t_done, "text_chars": len("".join(text))}


def closed_loop(jobs: list[Callable[[], dict]], concurrency: int) -> list[dict]:
    """Run the jobs with at most `concurrency` in flight; a new one starts when one ends.
    Results in the jobs' order."""
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(lambda job: job(), jobs))


class MetricsSampler:
    """Samples vLLM's /metrics every `interval_s` seconds: running, waiting, preemptions."""

    def __init__(self, host: str, port: int, interval_s: float):
        self.host, self.port, self.interval_s = host, port, interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def read(self) -> dict:
        status, text = get_text(self.host, self.port, "/metrics")
        if status != 200:
            return {"running": None, "waiting": None, "preemptions": None}
        values = metrics.parse_prometheus(text)
        get = metrics.metric_value
        return {
            "running": _int(get(values, "vllm:num_requests_running")),
            "waiting": _int(get(values, "vllm:num_requests_waiting")),
            "preemptions": _int(get(values, "vllm:num_preemptions")),
        }

    def _run(self) -> None:
        t_start = time.perf_counter()
        while not self._stop.is_set():
            try:
                sample = self.read()
            except OSError:
                sample = {"running": None, "waiting": None, "preemptions": None}
            sample["t_s"] = round(time.perf_counter() - t_start, 3)
            self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> MetricsSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def _int(value: float | None) -> int | None:
    return None if value is None else int(value)
