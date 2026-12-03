"""Summarise results/ncu/*.csv into results/ncu/summary.json (SPEC 8).

    uv run --no-project --python 3.13 scripts/ncu_summary.py

Each CSV is `ncu --import <rep> --csv --page raw`: a header row, a units row, then one row per
profiled kernel launch. A version may launch several kernels (the reduction has two, naive
attention three); the summary keeps the launch with the longest duration as the main one and
records the number of launches and the total duration. Standard library only.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

NCU_DIR = Path(__file__).resolve().parent.parent / "results" / "ncu"

# summary key -> metric names to try, first one present wins (ncu renamed some metrics
# between versions).
METRICS = {
    "dram_throughput_pct_of_peak": [
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    ],
    "sm_throughput_pct_of_peak": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "achieved_occupancy_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "registers_per_thread": ["launch__registers_per_thread"],
    "static_shared_bytes_per_block": ["launch__shared_mem_per_block_static"],
    "dynamic_shared_bytes_per_block": ["launch__shared_mem_per_block_dynamic"],
    "dram_bytes_read": ["dram__bytes_read.sum"],
    "dram_bytes_write": ["dram__bytes_write.sum"],
    "tensor_pipe_pct_of_peak": [
        "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"
    ],
}
DURATION = "gpu__time_duration.sum"
TO_MS = {
    "ns": 1e-6,
    "us": 1e-3,
    "ms": 1.0,
    "s": 1e3,
    "nsecond": 1e-6,
    "usecond": 1e-3,
    "msecond": 1.0,
    "second": 1e3,
}
TO_BYTES = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
KERNEL_NAME = "Kernel Name"


def number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def summarise(path: Path) -> dict:
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    # ncu prints a few non-CSV lines (==PROF== ...) before the header; find it.
    start = next(i for i, r in enumerate(rows) if KERNEL_NAME in r)
    header, units, launches = rows[start], rows[start + 1], rows[start + 2 :]
    col = {name: i for i, name in enumerate(header)}
    scale = TO_MS.get(units[col[DURATION]])
    if scale is None:
        raise SystemExit(f"{path}: unknown duration unit {units[col[DURATION]]!r}")
    durations = [(number(r[col[DURATION]]) or 0.0) * scale for r in launches]
    main = max(range(len(launches)), key=lambda i: durations[i])
    out: dict = {
        "kernel": launches[main][col[KERNEL_NAME]],
        "launches": len(launches),
        "duration_ms": durations[main],
        "total_duration_ms": sum(durations),
    }
    for key, names in METRICS.items():
        name = next((n for n in names if n in col), None)
        value = number(launches[main][col[name]]) if name else None
        if value is not None and units[col[name]] in TO_BYTES:  # ncu prints Kbyte, Mbyte, ...
            value *= TO_BYTES[units[col[name]]]
        out[key] = value
    return out


def main() -> int:
    summary = {}
    for path in sorted(NCU_DIR.glob("*.csv")):
        summary[path.stem] = summarise(path)
    out = NCU_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out} ({len(summary)} kernels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
