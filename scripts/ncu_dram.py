"""Sum the DRAM bytes of Nsight Compute CSVs per kernel, over all launches (SPEC 14).

    python3 scripts/ncu_dram.py results/ncu/dram-softmax-long-f32-64x1048576.csv \
        results/ncu/dram-softmax-long-f16-64x1048576.csv --out results/ncu/dram-softmax-long.json

Each CSV is `ncu --import <rep> --csv --page raw` with the metrics dram__bytes_read.sum and
dram__bytes_write.sum: a header row, a units row, one row per kernel launch. One call of the
long-row softmax launches two kernels per group of rows, so its traffic is the sum over all of
them; per kernel name, the sum shows how much of it each pass caused. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

KERNEL_NAME = "Kernel Name"
READ, WRITE = "dram__bytes_read.sum", "dram__bytes_write.sum"
TO_BYTES = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}


def _bytes(cell: str, unit: str, path: Path) -> float:
    if unit not in TO_BYTES:
        raise SystemExit(f"{path}: unknown byte unit {unit!r}")
    return float(cell.replace(",", "")) * TO_BYTES[unit]


def dram_bytes(path: Path) -> dict:
    """{"launches", "read", "write", "kernels": {name: {"launches", "read", "write"}}} in bytes."""
    with Path(path).open(newline="") as f:
        rows = list(csv.reader(f))
    start = next(i for i, r in enumerate(rows) if KERNEL_NAME in r)
    header, units, launches = rows[start], rows[start + 1], rows[start + 2 :]
    col = {name: i for i, name in enumerate(header)}
    kernels: dict[str, dict] = {}
    for r in launches:
        k = kernels.setdefault(r[col[KERNEL_NAME]], {"launches": 0, "read": 0.0, "write": 0.0})
        k["launches"] += 1
        k["read"] += _bytes(r[col[READ]], units[col[READ]], path)
        k["write"] += _bytes(r[col[WRITE]], units[col[WRITE]], path)
    return {
        "launches": len(launches),
        "read": sum(k["read"] for k in kernels.values()),
        "write": sum(k["write"] for k in kernels.values()),
        "kernels": kernels,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    summary = {path.stem: dram_bytes(path) for path in args.csv}
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out} ({len(summary)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
