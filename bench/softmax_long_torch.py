"""Time torch.softmax at the long-row benchmark shapes of SPEC 14.

    flock /tmp/gpu-timing.lock uv run --group gpu python bench/softmax_long_torch.py \
        --out results/locked/softmax-long-torch.json

Same shapes, dtypes, input class (`normal`), byte count and protocol as bench/bench_softmax_long.cu
(SPEC 6): 10 untimed calls, then 50 calls with one CUDA event pair each and a 128 MiB buffer
written before every timed call, outside the event pair; percentile q of the call times is the
element at index floor(q * (N - 1) + 0.5) of the sorted times, the median included, as stats_of in
bench/bench_util.h. % of copy divides by the copy kernel at 1 GiB in bandwidth.json next to the
output file. Every row is checked once against the fp64 key, and the names of the CUDA kernels
one call launches are recorded (`backend_kernel`). Needs the `gpu` dependency group.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SHAPES = ((2048, 32768), (256, 262144), (64, 1048576), (16, 4194304))
DTYPES = ("f32", "f16")
ELEM_BYTES = {"f32": 4, "f16": 2}
WARMUP, ITERS = 10, 50
FLUSH_BYTES = 128 << 20
CHECKED_ROWS = 16
# (atol, rtol) of SPEC 14.
TOLERANCE = {"f32": (1e-30, 1e-5), "f16": (2**-24, 2e-3)}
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
    """Element at index floor(q * (n - 1) + 0.5) of the sorted times (SPEC 6)."""
    return sorted_ms[int(q * (len(sorted_ms) - 1) + 0.5)]


def timing_fields(ms: list[float]) -> dict[str, float | int]:
    """Median, p10, p25, p75, p90 (ms) and the call count, all by the index rule (TESTING T7.5)."""
    ordered = sorted(ms)
    names = (("median_ms", 0.5), ("p10_ms", 0.1), ("p25_ms", 0.25), ("p75_ms", 0.75))
    fields: dict[str, float | int] = {
        name: round(percentile(ordered, q), 6) for name, q in (*names, ("p90_ms", 0.9))
    }
    fields["iters"] = len(ordered)
    return fields


def gbps(rows: int, cols: int, elem_bytes: int, median_ms: float) -> float:
    """SPEC 14: one read and one write of every element; 1 GB = 1e9 bytes."""
    return 2.0 * rows * cols * elem_bytes / (median_ms * 1e-3) / 1e9


def copy_bandwidth_gbps(directory: Path) -> float:
    """The copy kernel at 1 GiB in DIRECTORY/bandwidth.json: the 100 % of SPEC 6. No fallback."""
    path = Path(directory) / "bandwidth.json"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run bench_bandwidth into that directory first")
    for row in json.loads(path.read_text()).get("rows", []):
        if row.get("kernel") == "copy_kernel" and row.get("shape") == "1GiB":
            return float(row["gbps"])
    raise SystemExit(f"{path} has no copy_kernel 1GiB row")


def sample_rows(rows: int, count: int) -> list[int]:
    """Up to `count` distinct rows: the first, the last, the rest evenly spread (bench_util.h)."""
    picks: list[int] = []
    for i in range(count):
        r = (rows - 1) * i // max(count - 1, 1)
        if not picks or picks[-1] != r:
            picks.append(r)
    return picks


def checked(x, y, dtype: str, torch) -> bool:
    """Sampled rows of y against torch.softmax of the same values in fp64 (SPEC 14 tolerances)."""
    atol, rtol = TOLERANCE[dtype]
    for r in sample_rows(x.shape[0], CHECKED_ROWS):
        ref = torch.softmax(x[r].double(), dim=-1)
        if not bool(((y[r].double() - ref).abs() <= atol + rtol * ref.abs()).all().item()):
            return False
    return True


def kernels_of(fn, torch) -> str:
    """Names of the CUDA kernels one call launches, from the PyTorch profiler."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"})
    return "; ".join(names)[:160]


def time_call(fn, flush, torch) -> list[float]:
    """CUDA events around one call each, the L2 flushed before each timed call (SPEC 6)."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    for i in range(ITERS):
        flush.zero_()  # 128 MiB written, outside the event pair
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in zip(starts, stops, strict=True)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    copy = copy_bandwidth_gbps(args.out.parent)

    import torch

    clocks_before = shell(CLOCK_QUERY)
    clock_events_before = shell(CLOCK_EVENT_QUERY)
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(1400)
    rows_out = []
    exit_code = 0
    for rows, cols in SHAPES:
        x32 = torch.randn((rows, cols), device="cuda", generator=gen)  # `normal`
        for dtype in DTYPES:
            x = x32 if dtype == "f32" else x32.half()

            def call(x=x):
                return torch.softmax(x, dim=-1)

            ok = checked(x, call(), dtype, torch)
            backend_kernel = kernels_of(call, torch)
            fields = timing_fields(time_call(call, flush, torch))
            rate = gbps(rows, cols, ELEM_BYTES[dtype], fields["median_ms"])
            row = {
                "kernel": "softmax",
                "version": "torch_softmax",
                "dtype": dtype,
                "shape": f"{rows}x{cols}",
                **fields,
                "l2_flushed": True,
                "checked": ok,
                "gbps": round(rate, 3),
                "pct_copy": round(100.0 * rate / copy, 2),
                "backend_kernel": backend_kernel,
            }
            if rows * cols * ELEM_BYTES[dtype] < l2_bytes:
                row["output_fits_l2"] = True
            print(
                f"torch softmax {dtype} {rows}x{cols}: {row['gbps']:.1f} GB/s = "
                f"{row['pct_copy']:.1f} % of copy (median {fields['median_ms']:.3f} ms, "
                f"checked {ok}) [{backend_kernel}]"
            )
            # T7.2: above 105 % of copy is an error unless the output fits in the L2 (SPEC 7).
            if row["pct_copy"] > 105.0 and not row.get("output_fits_l2"):
                print(f"T7.2 FAILED: {row['pct_copy']:.1f} % of copy", file=sys.stderr)
                exit_code = 4
            rows_out.append(row)
        del x32

    meta = {
        "command": " ".join(sys.argv),
        "git": os.environ.get("CK_GIT", "unknown"),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "driver": shell("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1"),
        "cuda": f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        "l2_cache_bytes": l2_bytes,
        "copy_gbps": copy,
        "clocks_before": clocks_before,
        "clocks_after": shell(CLOCK_QUERY),
        "clock_events_before": clock_events_before,
        "clock_events_after": shell(CLOCK_EVENT_QUERY),
    }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": rows_out}, f, indent=2)
        f.write("\n")
    print(f"wrote {args.out} ({len(rows_out)} rows)")
    return exit_code if exit_code else (0 if all(r["checked"] for r in rows_out) else 1)


if __name__ == "__main__":
    sys.exit(main())
