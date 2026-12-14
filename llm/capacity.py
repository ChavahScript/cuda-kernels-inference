"""SPEC 16, Q3: cache bytes per request, vLLM's log figures and the checks of C (stub)."""

from __future__ import annotations


def layer_counts(config: dict) -> dict:
    raise NotImplementedError


def attention_bytes_per_token(config: dict) -> int:
    raise NotImplementedError


def mamba_bytes_per_request(config: dict) -> int:
    raise NotImplementedError


def bytes_per_request(config: dict, tokens: int) -> int:
    raise NotImplementedError


def parse_vllm_log(text: str) -> dict:
    raise NotImplementedError


def capacity(max_concurrency: float) -> int:
    raise NotImplementedError


def fits_verdict(k, samples, preemptions_before, preemptions_after, outputs_ok) -> dict:
    raise NotImplementedError


def limit_verdict(c, samples, preemptions_before, preemptions_after) -> dict:
    raise NotImplementedError


def control_verdict(dummy: dict, real: dict) -> dict:
    raise NotImplementedError
