"""Summarise a GPU trace and choose the locked graphics clock (SPEC 6, amendment of 2026-12-06).

    python3 scripts/gpu_trace.py summary results/locked/gpu-trace.csv \
        --out results/locked/gpu-trace.json      (several CSVs: parts of one run, in order)
    python3 scripts/gpu_trace.py choose --supported results/locked/supported-clocks.txt \
        --summary results/unlocked/gpu-trace.json

The trace is the CSV that scripts/gpu_trace.sh records with nvidia-smi every 500 ms; the
supported clocks are the text of `nvidia-smi -q -d SUPPORTED_CLOCKS`. Parsing, summary and
choice are pure functions (TESTING T7.6). Standard library only: runs on the host and the Mac.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

# Columns of scripts/gpu_trace.sh, in order (units in brackets are dropped from the header).
COLUMNS = (
    "timestamp",
    "clocks.current.sm",
    "clocks.current.memory",
    "temperature.gpu",
    "power.draw",
    "utilization.gpu",
    "clocks_event_reasons.active",
    "clocks_event_reasons_counters.sw_power_cap",
    "clocks_event_reasons_counters.sw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_power_brake_slowdown",
)
COUNTERS = ("sw_power_cap", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
# Clock-event reason bits of nvml.h. Throttle reasons pull the clock below the requested one for
# power or heat: SW power cap, HW slowdown, SW thermal, HW thermal, HW power brake. Idle (0x1)
# and the applications-clocks setting (0x2) are not throttling.
POWER_CAP = 0x4
THROTTLE = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
# A sample is "busy" when a kernel ran for at least this share of the sample period.
BUSY_PCT = 90


def _number(cell: str) -> float:
    """'2040 MHz', '72.30 W', '100 %', '900100 us' or '45.00' -> the number."""
    return float(cell.split()[0])


def parse(text: str) -> list[dict]:
    """Samples of a trace, in order; `t_s` is the time since the first sample."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty trace")
    header = tuple(cell.split("[")[0].strip() for cell in lines[0].split(","))
    if header != COLUMNS:
        raise ValueError(f"unexpected trace columns: {header}")
    samples: list[dict] = []
    t0 = None
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(COLUMNS):
            raise ValueError(f"expected {len(COLUMNS)} columns: {line!r}")
        t = datetime.strptime(cells[0], "%Y/%m/%d %H:%M:%S.%f")
        t0 = t0 or t
        sample = {
            "t_s": (t - t0).total_seconds(),
            "sm_mhz": int(_number(cells[1])),
            "mem_mhz": int(_number(cells[2])),
            "temperature_c": _number(cells[3]),
            "power_w": _number(cells[4]),
            "utilization_pct": int(_number(cells[5])),
            "reasons": int(cells[6], 16),
        }
        for name, cell in zip(COUNTERS, cells[7:], strict=True):
            sample[f"{name}_us"] = int(_number(cell))
        samples.append(sample)
    return samples


def _spread(values: list[float]) -> dict:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def summarize(*parts: list[dict]) -> dict:
    """What SPEC 6 needs from a run: clocks, power, heat, throttling and counter growth.

    A run continued after a stop is traced in several parts; durations and counter growth are
    summed within each part, so the time between parts (no benchmark running) is not counted.
    """
    if not parts or any(not part for part in parts):
        raise ValueError("the trace has no samples")
    samples = [s for part in parts for s in part]
    busy = [s["sm_mhz"] for s in samples if s["utilization_pct"] >= BUSY_PCT]
    capped = [s["sm_mhz"] for s in samples if s["reasons"] & POWER_CAP]
    return {
        "parts": len(parts),
        "samples": len(samples),
        "seconds": round(sum(part[-1]["t_s"] - part[0]["t_s"] for part in parts), 3),
        "sm_mhz": _spread([s["sm_mhz"] for s in samples]),
        "sm_mhz_busy": {"samples": len(busy), **(_spread(busy) if busy else {})},
        "busy_threshold_pct": BUSY_PCT,
        "mem_mhz": {
            "min": min(s["mem_mhz"] for s in samples),
            "max": max(s["mem_mhz"] for s in samples),
        },
        "power_w_max": max(s["power_w"] for s in samples),
        "temperature_c_max": max(s["temperature_c"] for s in samples),
        "power_capped_samples": len(capped),
        "throttled_samples": sum(1 for s in samples if s["reasons"] & THROTTLE),
        "sm_mhz_median_power_capped": statistics.median(capped) if capped else None,
        "counter_growth_s": {
            name: sum(part[-1][f"{name}_us"] - part[0][f"{name}_us"] for part in parts) / 1e6
            for name in COUNTERS
        },
    }


def parse_supported(text: str) -> dict[int, list[int]]:
    """`nvidia-smi -q -d SUPPORTED_CLOCKS` -> {memory MHz: [graphics MHz, ...] as listed}."""
    clocks: dict[int, list[int]] = {}
    memory = None
    for line in text.splitlines():
        match = re.match(r"\s*(Memory|Graphics)\s*:\s*(\d+) MHz\s*$", line)
        if match is None:
            continue
        mhz = int(match.group(2))
        if match.group(1) == "Memory":
            memory = mhz
            clocks.setdefault(memory, [])
        elif memory is None:
            raise ValueError("a Graphics clock before any Memory clock")
        else:
            clocks[memory].append(mhz)
    if not clocks:
        raise ValueError("no supported clocks in the text")
    return clocks


def choose_clock(graphics: list[int], s_mhz: float, margin: float) -> int:
    """The highest supported graphics clock at or below margin * s_mhz (SPEC 6, step 2)."""
    limit = margin * s_mhz
    candidates = [g for g in graphics if g <= limit]
    if not candidates:
        raise ValueError(f"no supported graphics clock at or below {limit:.2f} MHz")
    return max(candidates)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    summary = sub.add_parser("summary", help="summarise a run's trace CSVs into JSON")
    summary.add_argument("trace", type=Path, nargs="+", help="one CSV, or the parts of one run")
    summary.add_argument("--out", type=Path, required=True)
    choose = sub.add_parser("choose", help="the graphics clock to lock (SPEC 6, steps 2 and 3)")
    choose.add_argument("--supported", type=Path, required=True)
    source = choose.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary", type=Path, help="trace summary: S = power-capped median")
    source.add_argument("--mhz", type=float, help="S given directly (a failed probe's F)")
    choose.add_argument("--memory", type=int, default=6251)
    choose.add_argument("--margin", type=float, default=0.95)
    args = ap.parse_args(argv)

    if args.cmd == "summary":
        result = summarize(*(parse(path.read_text()) for path in args.trace))
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out} ({result['samples']} samples)")
        return 0

    graphics = parse_supported(args.supported.read_text()).get(args.memory)
    if not graphics:
        raise SystemExit(f"no graphics clocks listed for memory clock {args.memory} MHz")
    if args.summary is not None:
        s_mhz = json.loads(args.summary.read_text())["sm_mhz_median_power_capped"]
        if s_mhz is None:
            raise SystemExit("no power-capped sample in the trace: S is undefined (SPEC 6, step 2)")
    else:
        s_mhz = args.mhz
    f_mhz = choose_clock(graphics, s_mhz, args.margin)
    print(f"S = {s_mhz} MHz, {args.margin} * S = {args.margin * s_mhz:.2f} MHz, F = {f_mhz} MHz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
