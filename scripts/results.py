"""Write or check the README results table from results/*.json (SPEC 10, 11).

    uv run --no-project --python 3.13 scripts/results.py --write README.md
    uv run --no-project --python 3.13 scripts/results.py --check README.md

The table sits between BEGIN and END below. A value whose file or row is missing is [X].
Kernel rows: clocks locked (results/locked-sm89/) and unlocked (results/unlocked-sm89/), the runs
of the sm_89 build (SPEC 12, amendment of 2026-12-07), each with its spread, the interquartile
range of the timed calls as % of their median (SPEC 6, 11). Transformer block rows (SPEC 15):
results/locked-sm89/trt-block.json, and since 2026-12-13 two rows of the second block engine from
results/locked-sm89/trt-block-f32acc.json (SPEC 15, amendment of 2026-12-13). The compute_75 runs
in results/locked/ and results/unlocked/ fill none of these cells. Inference rows: results/; the
locked Kokoro rows: results/locked/. Standard library only, so it runs anywhere without the GPU
packages.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

BEGIN = "<!-- results:begin -->"
END = "<!-- results:end -->"
MISSING = "[X]"
ROOT = Path(__file__).resolve().parent.parent
# Kernel runs of SPEC 6 (amendment of 2026-12-06), in the order of the table's column groups: since
# 2026-12-07 those of the sm_89 build (SPEC 12, amendment of 2026-12-07). results/locked/ and
# results/unlocked/ keep the runs of the compute_75 build as the record; the table does not read
# them.
KERNEL_RUNS = ("locked-sm89", "unlocked-sm89")


@dataclass(frozen=True)
class Cell:
    """One table cell: the first row of `file` whose keys equal `match`, field `field`."""

    file: str
    match: tuple[tuple[str, object], ...]
    field: str
    fmt: str  # format spec, e.g. ".1f"


@dataclass(frozen=True)
class Line:
    label: str
    value: Cell
    relative: Cell | None  # second column (% of copy, % of cuBLAS, ...) or None
    relative_name: str
    unit: str


def _m(**kw: object) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(kw.items()))


def _kernel_line(label, file, unit, field, rel_field, rel_name, fmt=".1f", **match) -> Line:
    rel = Cell(file, _m(**match), rel_field, ".1f") if rel_field else None
    return Line(label, Cell(file, _m(**match), field, fmt), rel, rel_name, unit)


# The table. Shapes are the profiled/benchmark shapes of SPEC 1-5, 7.
LINES: list[Line] = [
    _kernel_line(
        "Copy kernel, float4, 1 GiB",
        "bandwidth.json",
        "GB/s",
        "gbps",
        None,
        "",
        kernel="copy_kernel",
        shape="1GiB",
    ),
    _kernel_line(
        "cudaMemcpy device to device, 1 GiB",
        "bandwidth.json",
        "GB/s",
        "gbps",
        None,
        "",
        kernel="memcpy",
        shape="1GiB",
    ),
    _kernel_line(
        "Reduction fp32, n = 2^28",
        "reduction.json",
        "GB/s",
        "gbps",
        "pct_copy",
        "% of copy",
        kernel="reduce_sum",
        dtype="f32",
        shape="268435456",
    ),
    _kernel_line(
        "Softmax fp32, 8192 x 4096",
        "softmax.json",
        "GB/s",
        "gbps",
        "pct_copy",
        "% of copy",
        kernel="softmax",
        dtype="f32",
        shape="8192x4096",
    ),
    _kernel_line(
        "Softmax fp16, 8192 x 4096",
        "softmax.json",
        "GB/s",
        "gbps",
        "pct_copy",
        "% of copy",
        kernel="softmax",
        dtype="f16",
        shape="8192x4096",
    ),
    # SPEC 14: long rows, split across blocks, and PyTorch's softmax at the same shape.
    *[
        _kernel_line(
            f"Softmax {name}, 64 x 1048576, {who}",
            file,
            "GB/s",
            "gbps",
            "pct_copy",
            "% of copy",
            kernel="softmax",
            version=version,
            dtype=dtype,
            shape="64x1048576",
        )
        for version, who, file in [
            ("split_rows", "rows split across blocks", "softmax-long.json"),
            ("torch_softmax", "PyTorch", "softmax-long-torch.json"),
        ]
        for dtype, name in [("f32", "fp32"), ("f16", "fp16")]
    ],
    _kernel_line(
        "LayerNorm fp32, 8192 x 4096",
        "layernorm.json",
        "GB/s",
        "gbps",
        "pct_copy",
        "% of copy",
        kernel="layernorm",
        dtype="f32",
        shape="8192x4096",
    ),
    _kernel_line(
        "LayerNorm fp16, 8192 x 4096",
        "layernorm.json",
        "GB/s",
        "gbps",
        "pct_copy",
        "% of copy",
        kernel="layernorm",
        dtype="f16",
        shape="8192x4096",
    ),
    *[
        _kernel_line(
            f"GEMM {name}, 4096^3, fp16 in, fp32 out",
            "gemm.json",
            "TFLOP/s",
            "tflops",
            "pct_cublas",
            "% of cuBLAS",
            fmt=".2f",
            kernel="gemm",
            version=version,
            shape="4096x4096x4096",
        )
        for name, version in [
            ("v1 naive", "v1_naive"),
            ("v2 shared-memory tiles", "v2_smem_tiled"),
            ("v3 register blocking", "v3_reg_blocked"),
            ("v4 tensor cores", "v4_tensor_core"),
            ("cuBLAS", "cublas"),
        ]
    ],
    *[
        _kernel_line(
            f"Attention {name}, B 4, H 16, S 2048, D 64, causal {c}",
            file,
            "TFLOP/s",
            "tflops",
            None,
            "",
            fmt=".2f",
            kernel="attention",
            version=version,
            shape="4x16x2048x64",
            causal=c,
        )
        for c in (0, 1)
        for name, version, file in [
            ("naive", "naive", "attention.json"),
            ("fused", "fused", "attention.json"),
            ("PyTorch SDPA", "torch_sdpa", "attention-torch.json"),
        ]
    ],
]

# SPEC 15: the transformer block and its parts, clocks locked only; since 2026-12-07 the run of the
# sm_89 build (results/locked-sm89/trt-block.json).
BLOCK_RUN = "locked-sm89"
BLOCK_FILE = "trt-block.json"
# SPEC 15, amendment of 2026-12-13: the second block engine, every product in fp32, and the PyTorch
# eager control of its own run.
BLOCK_F32ACC_FILE = "trt-block-f32acc.json"


@dataclass(frozen=True)
class BlockLine:
    label: str
    part: str
    version: str
    relative_name: str  # the part's PyTorch reference, as `pct_torch` in the file
    tflops: bool = True  # LayerNorm has no FLOP count (SPEC 15)
    file: str = BLOCK_FILE


BLOCK_LINES: list[BlockLine] = [
    BlockLine("Block, TensorRT 10.16 engine", "block", "trt", "% of PyTorch eager"),
    BlockLine("Block, PyTorch eager", "block", "torch_eager", "% of PyTorch eager"),
    BlockLine(
        "Block, TensorRT 10.16 engine, products in fp32",
        "block",
        "trt_f32acc",
        "% of PyTorch eager",
        file=BLOCK_F32ACC_FILE,
    ),
    BlockLine(
        "Block, PyTorch eager, run of the fp32 engine",
        "block",
        "torch_eager",
        "% of PyTorch eager",
        file=BLOCK_F32ACC_FILE,
    ),
    *[
        BlockLine(
            f"Attention 4 x 16 x 2048 x 64, {name}", "attention", version, "% of PyTorch SDPA"
        )
        for name, version in [
            ("TensorRT engine", "trt"),
            ("PyTorch SDPA", "torch_sdpa"),
            ("fused kernel of this repository", "ck_fused"),
        ]
    ],
    *[
        BlockLine(f"{gemm}, fp32 out, {name}", part, version, "% of cuBLAS")
        for gemm, part in [
            ("MLP GEMM 1, 8192 x 8192 x 1024", "fc1"),
            ("MLP GEMM 2, 8192 x 1024 x 8192", "fc2"),
        ]
        for name, version in [("cuBLAS", "torch_mm_f32"), ("GEMM v4 of this repository", "ck_v4")]
    ],
    BlockLine("LayerNorm 8192 x 1024, PyTorch", "ln1", "torch_layer_norm", "% of PyTorch", False),
    BlockLine(
        "LayerNorm 8192 x 1024, this repository", "ln1", "ck_layernorm", "% of PyTorch", False
    ),
]

# Inference: one line per provider, `long` text (SPEC 9).
PROVIDERS = [
    ("cpu", "CPU, 4 vCPUs"),
    ("cuda", "GPU, CUDA provider"),
    ("cuda-fp32", "GPU, CUDA provider, TF32 off"),
    ("trt", "GPU, TensorRT"),
]
# Kokoro-82M with the clocks locked (SPEC 9, amendment of 2026-12-07): results/locked/ only. ONNX
# Runtime runs no kernel of this repository, so the sm_89 build did not change these runs.
INFERENCE_LOCKED_RUN = "locked"
LOCKED_PROVIDERS = [
    ("cpu", "CPU, 4 vCPUs"),
    ("cuda", "GPU, CUDA provider"),
    ("trt-split", "GPU, TensorRT, three engines"),
    ("trt-split-fp32", "GPU, TensorRT, three engines, TF32 off"),
    ("trt-split-sin", "GPU, TensorRT, three engines, sine argument reduced"),
]
INFERENCE_FIELDS = [
    ("ttfa_ms", "Time to first audio (ms)", ".1f"),
    ("rtf", "Real-time factor", ".3f"),
    ("audio_s_per_s", "Audio s per wall s", ".2f"),
    ("usd_per_audio_hour", "$ per audio hour", ".4f"),
]


def _load(results: Path, name: str) -> dict | None:
    path = results / name
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# TESTING T7.2: a memory-bound row above this share of the bandwidth of its own kind of traffic
# is investigated and not published.
T72_LIMIT_PCT = 105.0


def fails_t72(row: dict) -> bool:
    """TESTING T7.2: the reduction is held to the read kernel (`pct_read`), softmax and LayerNorm
    to the copy kernel (`pct_copy`); a row whose output fits in the L2 (SPEC 7) is exempt."""
    if row.get("output_fits_l2") is True:
        return False
    value = row.get("pct_read" if row.get("kernel") == "reduce_sum" else "pct_copy")
    return _is_number(value) and value > T72_LIMIT_PCT


def _row(results: Path, cell: Cell, cache: dict[str, dict | None]) -> dict | None:
    """The first row of `cell.file` whose keys equal `cell.match`; None if missing, unchecked
    (TESTING T7.3) or above the bandwidth ceiling of T7.2."""
    if cell.file not in cache:
        cache[cell.file] = _load(results, cell.file)
    data = cache[cell.file]
    if not data:
        return None
    for row in data.get("rows", []):
        if all(row.get(k) == v for k, v in cell.match):
            return None if row.get("checked") is False or fails_t72(row) else row
    return None


def lookup(results: Path, cell: Cell, cache: dict[str, dict | None]) -> str:
    """Formatted value of `cell`, or [X] if the file, row or field is missing."""
    row = _row(results, cell, cache)
    value = None if row is None else row.get(cell.field)
    return format(value, cell.fmt) if _is_number(value) else MISSING


def spread(results: Path, cell: Cell, cache: dict[str, dict | None]) -> str:
    """Interquartile range of the row's timed calls as % of their median (SPEC 6), or [X]."""
    row = _row(results, cell, cache)
    if row is None:
        return MISSING
    p25, p75, median = (row.get(key) for key in ("p25_ms", "p75_ms", "median_ms"))
    if not (_is_number(p25) and _is_number(p75) and _is_number(median)) or median <= 0:
        return MISSING
    return format(100.0 * (p75 - p25) / median, ".2f")


def _validity(results: Path, provider: str, cache: dict[str, dict | None]) -> str:
    """Rule C (SPEC 9 amendment) decides when its file exists."""
    if provider == "cpu":
        return "reference"
    for key in ("inference-check.json", "inference-check-c.json"):
        if key not in cache:
            cache[key] = _load(results, key)
    rule_a, rule_c = cache["inference-check.json"], cache["inference-check-c.json"]
    run = cache.setdefault(
        f"inference-{provider}.json", _load(results, f"inference-{provider}.json")
    )
    if run and run.get("status") == "not completed":
        return "not completed"
    a = (rule_a or {}).get("providers", {}).get(provider)
    c = (rule_c or {}).get("providers", {}).get(provider)
    if c is None:
        if a is None:
            return MISSING
        return "matches CPU" if a.get("valid") is True else "NOT VALID"
    verdict = "VALID (rule C)" if c.get("valid") is True else "NOT VALID (rule C)"
    if a is not None and a.get("valid") is not True:
        verdict += ", rule A failed"
    return verdict


def _kernel_cells(results: Path, line: Line, cache: dict[str, dict | None]) -> list[str]:
    """Value, relative figure and spread of one kernel line in one run directory."""
    value = f"{lookup(results, line.value, cache)} {line.unit}"
    rel = ""
    if line.relative is not None:
        rel = f"{lookup(results, line.relative, cache)} {line.relative_name}"
    return [value, rel, f"{spread(results, line.value, cache)} %"]


def _block_cells(results: Path, line: BlockLine, cache: dict[str, dict | None]) -> list[str]:
    """Median, TFLOP/s, relative figure, spread and output check of one transformer-block line.
    A row whose check failed shows no number (TESTING T7.3) and says so; for the second engine
    (SPEC 15, amendment of 2026-12-13) also when its output passes and its kernel screen fails."""
    match = _m(part=line.part, version=line.version)
    cell = Cell(line.file, match, "median_ms", ".3f")
    median = lookup(results, cell, cache)
    tflops = lookup(results, Cell(line.file, match, "tflops", ".2f"), cache) if line.tflops else ""
    pct = lookup(results, Cell(line.file, match, "pct_torch", ".1f"), cache)
    rel = f"{pct} {line.relative_name}"
    data = cache.get(line.file) or {}
    raw = next(
        (r for r in data.get("rows", []) if all(r.get(k) == v for k, v in match)),
        None,
    )
    if raw is None or not isinstance(raw.get("checked"), bool):
        check = MISSING
    elif raw["checked"]:
        check = "passes"
    elif raw.get("accuracy_valid") is True:
        check = "output passes, kernel screen fails: not shown"
    else:
        check = "fails: not shown"
    return [median, tflops, rel, f"{spread(results, cell, cache)} %", check]


def build_table(results: Path) -> str:
    caches: dict[str, dict[str, dict | None]] = {run: {} for run in KERNEL_RUNS}
    out = [
        "| Kernel | Clocks locked | Relative | IQR | Clocks unlocked | Relative | IQR | File |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for line in LINES:
        cells = [
            cell for run in KERNEL_RUNS for cell in _kernel_cells(results / run, line, caches[run])
        ]
        out.append(f"| {line.label} | {' | '.join(cells)} | `{line.value.file}` |")
    out.append("")
    out.append(
        "| Transformer block, fp16, clocks locked | Median (ms) | TFLOP/s | Relative | IQR "
        "| Output check | File |"
    )
    out.append("|---|---|---|---|---|---|---|")
    block_cache: dict[str, dict | None] = {}
    for line in BLOCK_LINES:
        cells = _block_cells(results / BLOCK_RUN, line, block_cache)
        out.append(f"| {line.label} | {' | '.join(cells)} | `{line.file}` |")
    out.append("")
    cache: dict[str, dict | None] = {}
    header = " | ".join(name for _, name, _ in INFERENCE_FIELDS)
    out.append(f"| Kokoro-82M, `long` text | {header} | Output check | Results file |")
    out.append("|---" * (len(INFERENCE_FIELDS) + 3) + "|")
    for provider, label in PROVIDERS:
        file = f"inference-{provider}.json"
        cells = [
            lookup(results, Cell(file, _m(text="long"), field, fmt), cache)
            for field, _, fmt in INFERENCE_FIELDS
        ]
        status = _validity(results, provider, cache)
        out.append(f"| {label} | {' | '.join(cells)} | {status} | `results/{file}` |")
    out.append("")
    locked, locked_cache = results / INFERENCE_LOCKED_RUN, {}
    title = "Kokoro-82M, `long` text, clocks locked"
    out.append(f"| {title} | {header} | Output check | Results file |")
    out.append("|---" * (len(INFERENCE_FIELDS) + 3) + "|")
    for provider, label in LOCKED_PROVIDERS:
        file = f"inference-{provider}.json"
        status = _validity(locked, provider, locked_cache)
        shown = status == "reference" or status.startswith("VALID")  # rule C before any number
        cells = [
            lookup(locked, Cell(file, _m(text="long"), field, fmt), locked_cache)
            if shown
            else MISSING
            for field, _, fmt in INFERENCE_FIELDS
        ]
        out.append(f"| {label} | {' | '.join(cells)} | {status} | `results/locked/{file}` |")
    return "\n".join(out) + "\n"


def replace_block(text: str, table: str) -> str:
    start, end = text.find(BEGIN), text.find(END)
    if start < 0 or end < start:
        raise SystemExit(f"README needs the lines {BEGIN} and {END}")
    return text[: start + len(BEGIN)] + "\n" + table + text[end:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="README", type=Path)
    mode.add_argument("--check", metavar="README", type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)
    readme: Path = args.write or args.check
    text = readme.read_text()
    new = replace_block(text, build_table(args.results))
    if args.write:
        readme.write_text(new)
        return 0
    if new != text:
        print(
            f"{readme}: results table differs from {args.results}; run with --write",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
