"""Time torch.nn.functional.scaled_dot_product_attention at the SPEC 5 benchmark shapes.

    flock /tmp/gpu-timing.lock uv run --group gpu python bench/attention_torch.py \
        --out results/attention-torch.json

Same shapes, FLOP convention, warm-up (10) and iterations (50) as bench/bench_attention.cu.
PyTorch picks the backend; it is read from the names of the CUDA kernels that one call launches
and written into every row (`backend`: a short label, `backend_kernel`: the kernel name).
Needs the `gpu` dependency group (torch with CUDA).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

BATCH, HEADS, DIM = 4, 16, 64
SEQ_LENGTHS = (512, 1024, 2048, 4096)
WARMUP, ITERS = 10, 50
CLOCK_QUERY = (
    "nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
)
# Microseconds the clocks were held down by the SW power cap, SW thermal, HW thermal and HW
# power brake, in that order (SPEC 6), as bench/bench_util.h records them.
CLOCK_EVENT_QUERY = (
    "nvidia-smi --query-gpu=clocks_event_reasons_counters.sw_power_cap,"
    "clocks_event_reasons_counters.sw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_power_brake_slowdown --format=csv,noheader"
)


def shell(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()


def percentile(sorted_ms: list[float], q: float) -> float:
    """Same rule as bench_util.h: element at index floor(q * (n - 1) + 0.5)."""
    return sorted_ms[int(q * (len(sorted_ms) - 1) + 0.5)]


def timing_fields(ms: list[float]) -> dict[str, float | int]:
    """Median, p10, p25, p75, p90 (ms) and the call count of one row (SPEC 6, TESTING T7.5)."""
    ordered = sorted(ms)
    fields: dict[str, float | int] = {"median_ms": round(statistics.median(ordered), 6)}
    for name, q in (("p10_ms", 0.1), ("p25_ms", 0.25), ("p75_ms", 0.75), ("p90_ms", 0.9)):
        fields[name] = round(percentile(ordered, q), 6)
    fields["iters"] = len(ordered)
    return fields


def time_call(fn, torch) -> list[float]:
    """CUDA events around one call each, after WARMUP untimed calls (SPEC 6)."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    for i in range(ITERS):
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) for a, b in zip(starts, stops, strict=True))


def backend_of(fn, torch) -> tuple[str, str]:
    """(label, kernel name) of the attention kernel PyTorch launched for one call (profiler)."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"})
    joined = "; ".join(names)
    lowered = joined.lower()
    if "flash_fwd" in lowered:
        label = "flash_attention"
    elif "cudnn" in lowered:
        label = "cudnn"
    elif "fmha" in lowered or "efficient" in lowered:
        label = "mem_efficient"
    else:
        label = "other"
    return label, joined[:160]


def checked(q, k, v, causal: bool, torch, F) -> bool:
    """One (batch, head) slice against the fp64 key, tolerance 3e-3 + 3e-3 |ref| (SPEC 5)."""
    out = F.scaled_dot_product_attention(q[:1, :1], k[:1, :1], v[:1, :1], is_causal=causal)
    ref = F.scaled_dot_product_attention(
        q[:1, :1].double(), k[:1, :1].double(), v[:1, :1].double(), is_causal=causal
    )
    return bool(((out.double() - ref).abs() <= 3e-3 + 3e-3 * ref.abs()).all().item())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore", message="Warning: Profiler clears events")
    clocks_before = shell(CLOCK_QUERY)
    clock_events_before = shell(CLOCK_EVENT_QUERY)
    rows = []
    gen = torch.Generator(device="cuda").manual_seed(1600)
    for seq in SEQ_LENGTHS:
        shape = (BATCH, HEADS, seq, DIM)
        q, k, v = (
            torch.randn(shape, device="cuda", dtype=torch.float16, generator=gen) for _ in range(3)
        )
        for causal in (0, 1):

            def call(causal=causal, q=q, k=k, v=v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=bool(causal))

            ok = checked(q, k, v, bool(causal), torch, F)
            backend, backend_kernel = backend_of(call, torch)
            ms = time_call(call, torch)
            flops = (2.0 if causal else 4.0) * BATCH * HEADS * seq * seq * DIM
            median = statistics.median(ms)
            row = {
                "kernel": "attention",
                "version": "torch_sdpa",
                "dtype": "f16",
                "shape": f"{BATCH}x{HEADS}x{seq}x{DIM}",
                "causal": causal,
                **timing_fields(ms),
                "l2_flushed": False,
                "checked": ok,
                "tflops": round(flops / (median * 1e-3) / 1e12, 4),
                "backend": backend,
                "backend_kernel": backend_kernel,
            }
            print(f"torch sdpa S={seq} causal {causal}: {row['tflops']:.3f} TFLOP/s ({backend})")
            rows.append(row)

    meta = {
        "command": " ".join(sys.argv),
        "git": os.environ.get("CK_GIT", "unknown"),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "driver": shell("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1"),
        "cuda": f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        "clocks_before": clocks_before,
        "clocks_after": shell(CLOCK_QUERY),
        "clock_events_before": clock_events_before,
        "clock_events_after": shell(CLOCK_EVENT_QUERY),
    }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
