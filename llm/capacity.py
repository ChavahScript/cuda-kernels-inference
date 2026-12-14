"""SPEC 16, Q3: cache bytes per request, vLLM's log figures and the checks of C.

Pure functions (TESTING T14.4). Standard library only.
"""

from __future__ import annotations

import math
import re

CACHE_BYTES = 2  # BF16 KV cache and Mamba convolution state (SPEC 16)
SSM_BYTES = 4  # the Mamba SSM state in fp32 (--mamba-ssm-cache-dtype float32)
CONTROL_POOL_TOLERANCE = 0.01  # SPEC 16: the real-weights pool within 1 % of the dummy run's


def layer_counts(config: dict) -> dict:
    """Mamba, attention and MLP layers: Nemotron-H from `hybrid_override_pattern` (M, *, -),
    a plain transformer one attention and one MLP per layer."""
    pattern = config.get("hybrid_override_pattern")
    if pattern is None:
        n = config["num_hidden_layers"]
        return {"mamba": 0, "attention": n, "mlp": n}
    if len(pattern) != config["num_hidden_layers"] or set(pattern) - set("M*-"):
        raise ValueError(f"unexpected hybrid_override_pattern {pattern!r}")
    return {"mamba": pattern.count("M"), "attention": pattern.count("*"), "mlp": pattern.count("-")}


def _head_dim(config: dict) -> int:
    return config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]


def attention_bytes_per_token(config: dict) -> int:
    """2 (K and V) x attention layers x key-value heads x head size x 2 bytes."""
    layers = layer_counts(config)["attention"]
    return 2 * layers * config["num_key_value_heads"] * _head_dim(config) * CACHE_BYTES


def mamba_bytes_per_request(config: dict) -> int:
    """Per Mamba-2 layer, a convolution state of (conv_kernel - 1) x (heads * head_dim +
    2 * n_groups * state) BF16 values and an SSM state of heads x head_dim x state fp32 values
    (vLLM 0.35.0's mamba2_state_shape); independent of the request's length."""
    layers = layer_counts(config)["mamba"]
    if layers == 0:
        return 0
    heads, head_dim = config["mamba_num_heads"], config["mamba_head_dim"]
    state = config["ssm_state_size"]
    conv_dim = heads * head_dim + 2 * config["n_groups"] * state
    conv = (config["conv_kernel"] - 1) * conv_dim * CACHE_BYTES
    ssm = heads * head_dim * state * SSM_BYTES
    return layers * (conv + ssm)


def bytes_per_request(config: dict, tokens: int) -> int:
    return attention_bytes_per_token(config) * tokens + mamba_bytes_per_request(config)


_LOG = {
    "weights_gib": re.compile(r"Model loading took ([0-9.]+) GiB memory"),
    "kv_cache_profiled_gib": re.compile(r"Available KV cache memory: ([0-9.]+) GiB"),
    # SPEC 16, amendment of 2026-12-13: the pool committed after warm-up.
    "committed": re.compile(r"Extended KV cache to ([0-9]+) blocks \(([0-9.]+) GiB\)"),
    "capacity": re.compile(
        r"KV cache size: ([0-9,]+) tokens, Maximum concurrency for ([0-9,]+) tokens per request: "
        r"([0-9.]+)x"
    ),
}


def parse_vllm_log(text: str) -> dict:
    """The figures of SPEC 16 from a vLLM 0.35.0 server log (the first of each line); the pool
    `kv_cache_gib` is the one committed after warm-up (SPEC 16, amendment of 2026-12-13)."""
    found = {key: pattern.search(text) for key, pattern in _LOG.items()}
    missing = [key for key, match in found.items() if match is None]
    if missing:
        raise ValueError(f"vLLM log lines not found: {missing}")
    cap, committed = found["capacity"], found["committed"]
    return {
        "weights_gib": float(found["weights_gib"].group(1)),
        "kv_cache_profiled_gib": float(found["kv_cache_profiled_gib"].group(1)),
        "kv_cache_blocks": int(committed.group(1)),
        "kv_cache_gib": float(committed.group(2)),
        "kv_cache_tokens": int(cap.group(1).replace(",", "")),
        "max_model_len": int(cap.group(2).replace(",", "")),
        "max_concurrency": float(cap.group(3)),
    }


def capacity(max_concurrency: float) -> int:
    """C: the integer part of vLLM's maximum concurrency."""
    return math.floor(max_concurrency)


def _max_running(samples: list[dict]) -> int:
    return max((s["running"] for s in samples if s.get("running") is not None), default=0)


def fits_verdict(k, samples, preemptions_before, preemptions_after, outputs_ok) -> dict:
    """The check of C: K requests all running at once, no preemption, every output complete."""
    top = _max_running(samples)
    preempted = preemptions_after > preemptions_before
    return {
        "passed": top >= k and not preempted and bool(outputs_ok),
        "max_running": top,
        "preempted": preempted,
    }


def limit_verdict(c, samples, preemptions_before, preemptions_after) -> dict:
    """The check of C + 1: the server shows its limit, at most C running or a preemption."""
    top = _max_running(samples)
    preempted = preemptions_after > preemptions_before
    return {"shown": top <= c or preempted, "max_running": top, "preempted": preempted}


def control_verdict(dummy: dict, real: dict) -> dict:
    """SPEC 16's control: the real-weights pool within 1 % of the dummy run's, and the same C."""
    ratio = real["kv_cache_gib"] / dummy["kv_cache_gib"]
    return {
        "passed": abs(ratio - 1.0) <= CONTROL_POOL_TOLERANCE
        and real["capacity"] == dummy["capacity"],
        "pool_ratio": ratio,
        "capacity_dummy": dummy["capacity"],
        "capacity_real": real["capacity"],
    }
