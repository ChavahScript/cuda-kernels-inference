"""TESTING T9.1 and T9.2: the README table is generated from results/ and nothing else.

Since 2026-12-06 (SPEC 11) the kernel rows come from a locked and an unlocked run, each with its
spread (interquartile range of the timed calls as % of their median, SPEC 6); since the sm_89 build
(SPEC 12, amendment of 2026-12-07) those are results/locked-sm89/ and results/unlocked-sm89/, which
also hold the transformer-block table's run. The runs of the compute_75 build in results/locked/
and results/unlocked/ fill none of those cells. The inference rows still come from results/, the
locked Kokoro rows from results/locked/.
"""

from __future__ import annotations

import json
from pathlib import Path

import results

ROOT = Path(__file__).resolve().parents[2]
LOCKED, UNLOCKED = "locked-sm89", "unlocked-sm89"  # the runs the kernel and block tables read


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": {}, "rows": rows}))


def test_readme_table_matches_results_files():
    """T9.1: README equals what scripts/results.py produces from results/."""
    assert results.main(["--check", str(ROOT / "README.md")]) == 0


def test_missing_files_give_placeholder(tmp_path):
    """T9.2: an empty results directory gives [X] in every value cell, locked and unlocked."""
    table = results.build_table(tmp_path)
    assert "[X] GB/s" in table and "[X] TFLOP/s" in table
    # Kernel-table lines carry a value with its unit; the block table of SPEC 15 has neither.
    kernel_lines = [ln for ln in table.splitlines() if "[X] GB/s" in ln or "[X] TFLOP/s" in ln]
    assert kernel_lines
    for ln in kernel_lines:
        cells = [c.strip() for c in ln.split("|")]
        assert cells[2].startswith("[X]") and cells[5].startswith("[X]"), ln
        assert cells[4] == "[X] %" and cells[7] == "[X] %", ln


def test_value_is_read_from_matching_row(tmp_path):
    """T9.2: the matching row's value appears, formatted as LINES says."""
    rows = [
        {"kernel": "copy_kernel", "shape": "256MiB", "gbps": 1.0},
        {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 123.456},
    ]
    _write(tmp_path / LOCKED / "bandwidth.json", rows)
    table = results.build_table(tmp_path)
    assert "| Copy kernel, float4, 1 GiB | 123.5 GB/s |" in table


def test_locked_and_unlocked_columns_with_spread(tmp_path):
    """SPEC 11: value, relative and IQR from the locked run, then the same from the unlocked."""
    locked = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 200.04}
    locked |= {"median_ms": 10.0, "p25_ms": 9.9, "p75_ms": 10.1}  # IQR 0.2 / 10 = 2 %
    unlocked = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 230.0}
    unlocked |= {"median_ms": 8.0, "p25_ms": 7.0, "p75_ms": 9.0}  # IQR 2 / 8 = 25 %
    _write(tmp_path / LOCKED / "bandwidth.json", [locked])
    _write(tmp_path / UNLOCKED / "bandwidth.json", [unlocked])
    gemm = {"kernel": "gemm", "version": "v4_tensor_core", "shape": "4096x4096x4096"}
    gemm |= {"tflops": 28.2149, "pct_cublas": 63.59, "median_ms": 4.0, "p25_ms": 3.99}
    gemm |= {"p75_ms": 4.01}  # IQR 0.02 / 4 = 0.5 %
    _write(tmp_path / LOCKED / "gemm.json", [gemm])
    table = results.build_table(tmp_path)
    assert (
        "| Copy kernel, float4, 1 GiB | 200.0 GB/s |  | 2.00 % | 230.0 GB/s |  | 25.00 % "
        "| `bandwidth.json` |" in table
    )
    assert (
        "| GEMM v4 tensor cores, 4096^3, fp16 in, fp32 out | 28.21 TFLOP/s | 63.6 % of cuBLAS "
        "| 0.50 % | [X] TFLOP/s | [X] % of cuBLAS | [X] % | `gemm.json` |" in table
    )


def test_kernel_rows_do_not_fall_back_to_the_first_run(tmp_path):
    """No silent fallback: results/*.json (the run of 2026-12-03) never fills a kernel column."""
    _write(tmp_path / "bandwidth.json", [{"kernel": "copy_kernel", "shape": "1GiB", "gbps": 230.8}])
    table = results.build_table(tmp_path)
    assert (
        "| Copy kernel, float4, 1 GiB | [X] GB/s |  | [X] % | [X] GB/s |  | [X] % "
        "| `bandwidth.json` |" in table
    )


def test_kernel_and_block_rows_do_not_read_the_compute_75_runs(tmp_path):
    """SPEC 11, 12 (amendment of 2026-12-07): results/locked/ and results/unlocked/ hold the runs of
    the compute_75 build and fill no kernel or block cell; the sm_89 runs are read instead."""
    row = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 228.3}
    row |= {"median_ms": 9.4, "p25_ms": 9.39, "p75_ms": 9.41}
    _write(tmp_path / "locked" / "bandwidth.json", [row])
    _write(tmp_path / "unlocked" / "bandwidth.json", [row])
    _write(tmp_path / "locked" / "trt-block.json", [_block_row("block", "torch_eager", 11.0)])
    table = results.build_table(tmp_path)
    assert (
        "| Copy kernel, float4, 1 GiB | [X] GB/s |  | [X] % | [X] GB/s |  | [X] % "
        "| `bandwidth.json` |" in table
    )
    assert "| Block, PyTorch eager | [X] | [X] | [X] % of PyTorch eager | [X] % | [X] |" in table


def test_spread_needs_quartiles(tmp_path):
    """SPEC 6: without p25 and p75 (files before 2026-12-06) the spread is [X]."""
    row = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 230.8, "median_ms": 9.3}
    row |= {"p10_ms": 9.2, "p90_ms": 9.4}
    _write(tmp_path / LOCKED / "bandwidth.json", [row])
    table = results.build_table(tmp_path)
    assert "| Copy kernel, float4, 1 GiB | 230.8 GB/s |  | [X] % |" in table


def test_long_row_softmax_lines(tmp_path):
    """SPEC 14: rows split across blocks and PyTorch at 64 x 1048576, each read from its own file
    and matched by `version` (a one-block row of the same dtype and shape is not used)."""
    split = {"kernel": "softmax", "version": "split_rows", "dtype": "f32", "shape": "64x1048576"}
    split |= {"gbps": 220.04, "pct_copy": 96.37, "median_ms": 2.0, "p25_ms": 1.99, "p75_ms": 2.01}
    one_block = split | {"version": "one_block", "gbps": 1.0, "pct_copy": 0.4}
    torch_row = {"kernel": "softmax", "version": "torch_softmax", "dtype": "f16"}
    torch_row |= {"shape": "64x1048576", "gbps": 150.0, "pct_copy": 65.7}
    torch_row |= {"median_ms": 1.0, "p25_ms": 0.99, "p75_ms": 1.01}
    _write(tmp_path / LOCKED / "softmax-long.json", [one_block, split])
    _write(tmp_path / LOCKED / "softmax-long-torch.json", [torch_row])
    table = results.build_table(tmp_path)
    assert (
        "| Softmax fp32, 64 x 1048576, rows split across blocks | 220.0 GB/s | 96.4 % of copy "
        "| 1.00 % | [X] GB/s | [X] % of copy | [X] % | `softmax-long.json` |" in table
    )
    assert (
        "| Softmax fp16, 64 x 1048576, PyTorch | 150.0 GB/s | 65.7 % of copy | 2.00 % "
        "| [X] GB/s | [X] % of copy | [X] % | `softmax-long-torch.json` |" in table
    )
    assert "| Softmax fp16, 64 x 1048576, rows split across blocks | [X] GB/s |" in table
    assert "| Softmax fp32, 64 x 1048576, PyTorch | [X] GB/s |" in table


def test_row_that_fails_t72_is_not_shown(tmp_path):
    """TESTING T7.2: a memory-bound row above 105 % of the bandwidth of its own kind of traffic is
    not published (softmax and LayerNorm: % of copy; the reduction: % of the read kernel, so its %
    of copy may exceed 105). A row marked output_fits_l2 (SPEC 7) is exempt; 105 % itself passes."""
    split = {"kernel": "softmax", "version": "split_rows", "dtype": "f32", "shape": "64x1048576"}
    split |= {"gbps": 244.0, "pct_copy": 105.81, "median_ms": 2.0, "p25_ms": 1.99, "p75_ms": 2.01}
    at_limit = split | {"dtype": "f16", "gbps": 241.0, "pct_copy": 105.0}
    torch_row = split | {"version": "torch_softmax", "gbps": 120.9, "pct_copy": 52.5}
    _write(tmp_path / UNLOCKED / "softmax-long.json", [split, at_limit])
    _write(tmp_path / UNLOCKED / "softmax-long-torch.json", [torch_row])
    reduction = {"kernel": "reduce_sum", "dtype": "f32", "shape": "268435456", "gbps": 250.5}
    reduction |= {"pct_copy": 108.64, "pct_read": 99.36}
    _write(tmp_path / UNLOCKED / "reduction.json", [reduction])
    _write(tmp_path / LOCKED / "reduction.json", [reduction | {"pct_read": 105.2}])
    fits = {"kernel": "layernorm", "dtype": "f32", "shape": "8192x4096", "gbps": 258.0}
    fits |= {"pct_copy": 112.0, "output_fits_l2": True}
    _write(tmp_path / LOCKED / "layernorm.json", [fits])
    table = results.build_table(tmp_path)
    assert (
        "| Softmax fp32, 64 x 1048576, rows split across blocks | [X] GB/s | [X] % of copy | [X] % "
        "| [X] GB/s | [X] % of copy | [X] % | `softmax-long.json` |" in table
    )
    assert (
        "| Softmax fp16, 64 x 1048576, rows split across blocks | [X] GB/s | [X] % of copy | "
        "[X] % | 241.0 GB/s | 105.0 % of copy | 1.00 % |" in table
    )
    assert (
        "| Softmax fp32, 64 x 1048576, PyTorch | [X] GB/s | [X] % of copy | [X] % | 120.9 GB/s "
        "| 52.5 % of copy | 1.00 % |" in table
    )
    assert (
        "| Reduction fp32, n = 2^28 | [X] GB/s | [X] % of copy | [X] % | 250.5 GB/s "
        "| 108.6 % of copy | [X] % | `reduction.json` |" in table
    )
    assert "| LayerNorm fp32, 8192 x 4096 | 258.0 GB/s | 112.0 % of copy |" in table


def test_unchecked_row_is_not_shown(tmp_path):
    """T7.3: a row with checked == false is shown as [X], value, relative and spread."""
    row = {
        "kernel": "gemm",
        "version": "cublas",
        "shape": "4096x4096x4096",
        "tflops": 50.0,
        "pct_cublas": 100.0,
        "median_ms": 3.0,
        "p25_ms": 2.9,
        "p75_ms": 3.1,
        "checked": False,
    }
    _write(tmp_path / LOCKED / "gemm.json", [row])
    _write(tmp_path / UNLOCKED / "gemm.json", [row])
    table = results.build_table(tmp_path)
    assert (
        "| GEMM cuBLAS, 4096^3, fp16 in, fp32 out | [X] TFLOP/s | [X] % of cuBLAS | [X] % "
        "| [X] TFLOP/s | [X] % of cuBLAS | [X] % | `gemm.json` |" in table
    )


def test_invalid_provider_is_flagged(tmp_path):
    """T8.2: a provider that fails the output check is marked NOT VALID."""
    (tmp_path / "inference-check.json").write_text(
        json.dumps({"providers": {"cuda": {"valid": False}}})
    )
    table = results.build_table(tmp_path)
    assert "| GPU, CUDA provider | [X] | [X] | [X] | [X] | NOT VALID |" in table


def test_rule_c_decides_and_rule_a_failure_stays_visible(tmp_path):
    """SPEC 9 amendment: rule C gives the label; a failed rule A is still said."""
    (tmp_path / "inference-check.json").write_text(
        json.dumps({"providers": {"cuda": {"valid": False}}})
    )
    (tmp_path / "inference-check-c.json").write_text(
        json.dumps({"providers": {"cuda": {"valid": True}}})
    )
    table = results.build_table(tmp_path)
    assert "| VALID (rule C), rule A failed |" in table


def _block_row(part: str, version: str, median: float, checked: bool = True, **extra) -> dict:
    row = {"kernel": "block", "part": part, "version": version, "median_ms": median}
    row |= {"p25_ms": median * 0.99, "p75_ms": median * 1.01, "checked": checked}
    return row | extra


def test_block_table_from_the_locked_run(tmp_path):
    """SPEC 11, 15: the transformer-block table reads results/locked-sm89/trt-block.json: median,
    TFLOP/s, % of the part's PyTorch reference, IQR and the output check of each row."""
    rows = [
        _block_row("block", "trt", 10.0, checked=False, tflops=41.2, pct_torch=110.0),
        _block_row("block", "torch_eager", 11.0, tflops=37.5, pct_torch=100.0),
        _block_row("attention", "ck_fused", 22.4816, tflops=3.0567, pct_torch=8.32),
        _block_row("ln1", "ck_layernorm", 0.1576, pct_torch=68.2),
    ]
    _write(tmp_path / LOCKED / "trt-block.json", rows)
    table = results.build_table(tmp_path)
    assert (
        "| Transformer block, fp16, clocks locked | Median (ms) | TFLOP/s | Relative | IQR "
        "| Output check | File |" in table
    )
    # T7.3: a row that fails its check shows no number, and says why.
    assert (
        "| Block, TensorRT 10.16 engine | [X] | [X] | [X] % of PyTorch eager | [X] % "
        "| fails: not shown | `trt-block.json` |" in table
    )
    assert (
        "| Block, PyTorch eager | 11.000 | 37.50 | 100.0 % of PyTorch eager | 2.00 % "
        "| passes | `trt-block.json` |" in table
    )
    assert (
        "| Attention 4 x 16 x 2048 x 64, fused kernel of this repository | 22.482 | 3.06 "
        "| 8.3 % of PyTorch SDPA | 2.00 % | passes | `trt-block.json` |" in table
    )
    # LayerNorm has no FLOP count (SPEC 15): the TFLOP/s cell stays empty, not [X].
    assert (
        "| LayerNorm 8192 x 1024, this repository | 0.158 |  | 68.2 % of PyTorch | 2.00 % "
        "| passes | `trt-block.json` |" in table
    )
    # A row that is not in the file: [X] everywhere, check included.
    assert (
        "| Attention 4 x 16 x 2048 x 64, PyTorch SDPA | [X] | [X] | [X] % of PyTorch SDPA | [X] % "
        "| [X] | `trt-block.json` |" in table
    )


def test_block_table_reads_only_the_locked_run(tmp_path):
    """SPEC 11: the block rows come from results/locked-sm89/ only, never from another directory."""
    row = _block_row("block", "torch_eager", 11.0, tflops=37.5, pct_torch=100.0)
    for directory in ("locked", "unlocked", UNLOCKED):
        _write(tmp_path / directory / "trt-block.json", [row])
    _write(tmp_path / "trt-block.json", [row])
    table = results.build_table(tmp_path)
    assert "| Block, PyTorch eager | [X] | [X] | [X] % of PyTorch eager | [X] % | [X] |" in table


def test_block_table_rows_of_the_fp32_engine(tmp_path):
    """SPEC 11 and SPEC 15 (amendment of 2026-12-13): two rows from
    results/locked-sm89/trt-block-f32acc.json, after the first engine's block rows; the engine's
    row shows numbers only if `checked` is true, and its check cell says which check failed."""
    engine_line = "| Block, TensorRT 10.16 engine, products in fp32 |"
    control_line = "| Block, PyTorch eager, run of the fp32 engine |"
    table = results.build_table(tmp_path)  # no file: [X] everywhere, check included
    assert (
        f"{engine_line} [X] | [X] | [X] % of PyTorch eager | [X] % | [X] "
        "| `trt-block-f32acc.json` |" in table
    )
    first = [_block_row("block", "torch_eager", 11.0, tflops=37.5, pct_torch=100.0)]
    _write(tmp_path / LOCKED / "trt-block.json", first)
    engine = _block_row(
        "block", "trt_f32acc", 20.0, tflops=20.6, pct_torch=55.0, accuracy_valid=True
    )
    control = _block_row("block", "torch_eager", 11.1, tflops=37.15, pct_torch=100.0)
    path = tmp_path / LOCKED / "trt-block-f32acc.json"
    _write(path, [engine, control])
    table = results.build_table(tmp_path)
    assert (
        f"{engine_line} 20.000 | 20.60 | 55.0 % of PyTorch eager | 2.00 % | passes "
        "| `trt-block-f32acc.json` |" in table
    )
    assert (
        f"{control_line} 11.100 | 37.15 | 100.0 % of PyTorch eager | 2.00 % | passes "
        "| `trt-block-f32acc.json` |" in table
    )
    # The first engine's rows still come from trt-block.json.
    assert (
        "| Block, PyTorch eager | 11.000 | 37.50 | 100.0 % of PyTorch eager | 2.00 % "
        "| passes | `trt-block.json` |" in table
    )
    labels = [ln.split("|")[1].strip() for ln in table.splitlines() if ln.startswith("| ")]
    first_rows = labels.index("Block, TensorRT 10.16 engine"), labels.index("Block, PyTorch eager")
    new_rows = labels.index(engine_line.strip("| ")), labels.index(control_line.strip("| "))
    attention = labels.index("Attention 4 x 16 x 2048 x 64, TensorRT engine")
    assert max(first_rows) < min(new_rows) and max(new_rows) < attention
    # Check 1 fails: no number, "fails".
    _write(path, [engine | {"checked": False, "accuracy_valid": False}, control])
    assert (
        f"{engine_line} [X] | [X] | [X] % of PyTorch eager | [X] % | fails: not shown "
        "| `trt-block-f32acc.json` |" in results.build_table(tmp_path)
    )
    # Check 1 passes and the kernel screen fails: no number, and the cell says so.
    _write(path, [engine | {"checked": False, "accuracy_valid": True}, control])
    assert (
        f"{engine_line} [X] | [X] | [X] % of PyTorch eager | [X] % "
        "| output passes, kernel screen fails: not shown | `trt-block-f32acc.json` |"
        in results.build_table(tmp_path)
    )


def test_fp32_engine_rows_read_only_the_locked_sm89_run(tmp_path):
    """SPEC 11: the rows of the second engine come from results/locked-sm89/ only."""
    row = _block_row("block", "trt_f32acc", 20.0, tflops=20.6, pct_torch=55.0)
    for directory in ("locked", "unlocked", UNLOCKED):
        _write(tmp_path / directory / "trt-block-f32acc.json", [row])
    _write(tmp_path / "trt-block-f32acc.json", [row])
    table = results.build_table(tmp_path)
    assert (
        "| Block, TensorRT 10.16 engine, products in fp32 | [X] | [X] | [X] % of PyTorch eager "
        "| [X] % | [X] |" in table
    )


def _inference_run(path: Path, ttfa: float) -> None:
    row = {"text": "long", "ttfa_ms": ttfa, "rtf": 0.04, "audio_s_per_s": 25.0}
    row["usd_per_audio_hour"] = 0.0322
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": {}, "status": "ok", "rows": [row]}))


def test_locked_inference_table(tmp_path):
    """SPEC 9 (amendment of 2026-12-07), SPEC 11: the locked Kokoro rows come from
    results/locked/ only; a GPU row shows numbers only when rule C passes there."""
    locked = tmp_path / "locked"
    for provider, ttfa in (("cpu", 1400.0), ("cuda", 160.0), ("trt-split", 90.0)):
        _inference_run(locked / f"inference-{provider}.json", ttfa)
    _inference_run(tmp_path / "inference-trt-split.json", 999.0)  # not read: not locked
    check = {"providers": {"cuda": {"valid": True}, "trt-split": {"valid": False}}}
    (locked / "inference-check-c.json").write_text(json.dumps(check))
    table = results.build_table(tmp_path)
    assert (
        "| Kokoro-82M, `long` text, clocks locked | Time to first audio (ms) | Real-time factor "
        "| Audio s per wall s | $ per audio hour | Output check | Results file |" in table
    )
    assert (
        "| CPU, 4 vCPUs | 1400.0 | 0.040 | 25.00 | 0.0322 | reference "
        "| `results/locked/inference-cpu.json` |" in table
    )
    assert (
        "| GPU, CUDA provider | 160.0 | 0.040 | 25.00 | 0.0322 | VALID (rule C) "
        "| `results/locked/inference-cuda.json` |" in table
    )
    assert (
        "| GPU, TensorRT, three engines | [X] | [X] | [X] | [X] | NOT VALID (rule C) "
        "| `results/locked/inference-trt-split.json` |" in table
    )
    check["providers"]["trt-split"]["valid"] = True
    (locked / "inference-check-c.json").write_text(json.dumps(check))
    assert (
        "| GPU, TensorRT, three engines | 90.0 | 0.040 | 25.00 | 0.0322 | VALID (rule C) "
        "| `results/locked/inference-trt-split.json` |" in results.build_table(tmp_path)
    )
    # A provider without a run file: [X] everywhere, check included.
    assert (
        "| GPU, TensorRT, three engines, TF32 off | [X] | [X] | [X] | [X] | [X] "
        "| `results/locked/inference-trt-split-fp32.json` |" in results.build_table(tmp_path)
    )
    assert (
        "| GPU, TensorRT, three engines, sine argument reduced | [X] | [X] | [X] | [X] | [X] "
        "| `results/locked/inference-trt-split-sin.json` |" in results.build_table(tmp_path)
    )
    # Without a rule C file the GPU rows show no number.
    (locked / "inference-check-c.json").unlink()
    assert (
        "| GPU, CUDA provider | [X] | [X] | [X] | [X] | [X] "
        "| `results/locked/inference-cuda.json` |" in results.build_table(tmp_path)
    )


# ---------------------------------------------------------------------------------------------
# TESTING T14.6: the three tables of SPEC 16 (Nemotron Nano 2), read from results/nemotron/.

NEMO = "nemotron"


def _q1(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": {}, "rows": rows, "requests": []}))


def _level(c: int, ttft: float, out: float, dec: float, running: int | None, checked=True) -> dict:
    return {
        "concurrency": c,
        "requests": max(8, 4 * c),
        "ttft_ms_median": ttft,
        "output_tok_s": out,
        "decode_tok_s_median": dec,
        "max_running": running,
        "checked": checked,
    }


def _q1_pair(root: Path, engine: str, checkpoint: str, scale: float = 1.0) -> None:
    for clocks, k in (("locked", 1.0), ("stock", 0.5)):
        rows = [_level(c, 100.0 * c * k * scale, 10.0 * c / k, 12.34 / k, c) for c in (1, 8, 32)]
        _q1(root / NEMO / f"q1-{engine}-{checkpoint}-{clocks}.json", rows)


def _line(table: str, start: str) -> list[str]:
    hits = [ln for ln in table.splitlines() if ln.startswith(start)]
    assert len(hits) == 1, (start, hits)
    return [c.strip() for c in hits[0].split("|")[1:-1]]


def test_nemotron_tables_without_files(tmp_path):
    """T14.6: an empty results directory gives [X] in the three tables of SPEC 16."""
    table = results.build_table(tmp_path)
    cells = _line(table, "| vLLM 0.35.0, BF16 | 1 |")
    assert cells[2:9] == ["[X]"] * 7
    assert _line(table, "| BF16 |")[1:3] == ["[X]", "[X]"]
    q3 = _line(table, "| 1024 + 16384 |")
    assert q3[1:5] == ["[X]"] * 4


def test_q1_rows_locked_and_stock(tmp_path):
    """T14.6: TTFT, output tokens per second and decode speed, locked then stock; most running."""
    _q1_pair(tmp_path, "vllm", "nemotron-bf16")
    table = results.build_table(tmp_path)
    cells = _line(table, "| vLLM 0.35.0, BF16 | 8 |")
    assert cells[2:9] == ["800.0", "80.0", "12.3", "400.0", "160.0", "24.7", "8"]
    assert cells[9] == "`q1-vllm-nemotron-bf16-*.json`"


def test_q1_unchecked_level_is_not_shown(tmp_path):
    """T14.6: a level with checked false shows [X] in its clock group only."""
    _q1_pair(tmp_path, "vllm", "nemotron-bf16")
    path = tmp_path / NEMO / "q1-vllm-nemotron-bf16-locked.json"
    data = json.loads(path.read_text())
    data["rows"][0]["checked"] = False
    path.write_text(json.dumps(data))
    cells = _line(results.build_table(tmp_path), "| vLLM 0.35.0, BF16 | 1 |")
    assert cells[2:5] == ["[X]"] * 3
    assert cells[5:8] == ["50.0", "20.0", "24.7"]


def _verdict(root: Path, passed: bool) -> None:
    (root / NEMO).mkdir(parents=True, exist_ok=True)
    verdict = {"drop_items": 30 if not passed else 10, "limit_items": 26, "passed": passed}
    verdict |= {"drop_pct": 2.2745 if not passed else 0.7582}
    (root / NEMO / "q2-verdict.json").write_text(json.dumps(verdict))


def test_fp8_rows_need_q2_to_pass(tmp_path):
    """T14.6 and SPEC 16: FP8 speed only with a passing Q2 verdict."""
    _q1_pair(tmp_path, "vllm", "nemotron-fp8")
    label = "| vLLM 0.35.0, FP8 (NVIDIA's checkpoint)"
    missing = _line(results.build_table(tmp_path), label + " | 1 |")  # no verdict yet
    assert missing[2:9] == ["[X]"] * 7
    _verdict(tmp_path, passed=False)
    hidden = _line(
        results.build_table(tmp_path), label + " (FP8 outside Q2's limit: not shown) | 1 |"
    )
    assert "FP8 outside Q2's limit: not shown" in hidden[0]
    assert hidden[2:9] == ["[X]"] * 7
    _verdict(tmp_path, passed=True)
    shown = _line(results.build_table(tmp_path), label + " | 32 |")
    assert shown[2:9] == ["3200.0", "320.0", "12.3", "1600.0", "640.0", "24.7", "32"]


def test_trtllm_rows_say_not_completed(tmp_path):
    """T14.6: TensorRT-LLM's rows are [X] and say so when its record is `not completed`."""
    (tmp_path / NEMO).mkdir(parents=True)
    (tmp_path / NEMO / "trtllm.json").write_text(json.dumps({"status": "not completed"}))
    cells = _line(results.build_table(tmp_path), "| TensorRT-LLM 1.3.0, BF16 (not completed) | 1 |")
    assert cells[2:9] == ["[X]"] * 7


def test_trtllm_label_follows_each_checkpoint(tmp_path):
    """T14.6: with a status per checkpoint in the record, only the checkpoint that did not complete
    says so; a checkpoint that ran keeps its numbers and its plain label (SPEC 16: BF16 and FP8 are
    started one after the other, so one can fail while the other runs)."""
    root = tmp_path / NEMO
    root.mkdir(parents=True)
    record = {
        "status": "not completed",
        "checkpoints": {
            "nemotron-bf16": {"status": "not completed"},
            "nemotron-fp8": {"status": "completed"},
        },
    }
    (root / "trtllm.json").write_text(json.dumps(record))
    _verdict(tmp_path, passed=True)
    row = {"concurrency": 1, "ttft_ms_median": 250.0, "output_tok_s": 25.0}
    row |= {"decode_tok_s_median": 25.5, "max_running": None, "checked": True}
    for clocks in ("locked", "stock"):
        path = root / f"q1-trtllm-nemotron-fp8-{clocks}.json"
        path.write_text(json.dumps({"rows": [row]}))
    table = results.build_table(tmp_path)
    bf16 = _line(table, "| TensorRT-LLM 1.3.0, BF16 (not completed) | 1 |")
    assert bf16[2:9] == ["[X]"] * 7
    fp8 = _line(table, "| TensorRT-LLM 1.3.0, FP8 (NVIDIA's checkpoint) | 1 |")
    assert fp8[2:8] == ["250.0", "25.0", "25.5", "250.0", "25.0", "25.5"]
    fp8_lines = [ln for ln in table.splitlines() if "TensorRT-LLM 1.3.0, FP8" in ln]
    assert len(fp8_lines) == 3 and not any("(not completed)" in ln for ln in fp8_lines)


def test_trtllm_file_cell_names_the_record(tmp_path):
    """T14.6: a TensorRT-LLM checkpoint that did not complete has no Q1 file; its File cell names
    trtllm.json, which records why. A checkpoint that ran names its own Q1 files."""
    root = tmp_path / NEMO
    root.mkdir(parents=True)
    record = {
        "status": "not completed",
        "checkpoints": {
            "nemotron-bf16": {"status": "not completed"},
            "nemotron-fp8": {"status": "completed"},
        },
    }
    (root / "trtllm.json").write_text(json.dumps(record))
    _verdict(tmp_path, passed=True)
    _q1_pair(tmp_path, "trtllm", "nemotron-fp8")
    table = results.build_table(tmp_path)
    for level in (1, 8, 32):
        bf16 = _line(table, f"| TensorRT-LLM 1.3.0, BF16 (not completed) | {level} |")
        assert bf16[9] == "`trtllm.json`"
        fp8 = _line(table, f"| TensorRT-LLM 1.3.0, FP8 (NVIDIA's checkpoint) | {level} |")
        assert fp8[9] == "`q1-trtllm-nemotron-fp8-*.json`"
    # SPEC 16's first case: a record with one status and no Q1 file names the record in both.
    alone = tmp_path / "alone"
    (alone / NEMO).mkdir(parents=True)
    (alone / NEMO / "trtllm.json").write_text(json.dumps({"status": "not completed"}))
    for label in ("BF16", "FP8 (NVIDIA's checkpoint)"):
        cells = _line(
            results.build_table(alone), f"| TensorRT-LLM 1.3.0, {label} (not completed) | 1 |"
        )
        assert cells[9] == "`trtllm.json`"


def test_q2_rows(tmp_path):
    """T14.6: items right of 1319, accuracy, answers cut at 2048 tokens, drop and verdict."""
    root = tmp_path / NEMO
    root.mkdir(parents=True)
    for name, correct, cut in (("nemotron-bf16", 1180, 2), ("nemotron-fp8", 1170, 3)):
        summary = {"items": 1319, "correct": correct, "accuracy_pct": 100 * correct / 1319}
        (root / f"q2-{name}.json").write_text(json.dumps(summary | {"finish_length": cut}))
    _verdict(tmp_path, passed=True)
    table = results.build_table(tmp_path)
    assert _line(table, "| BF16 |")[1:6] == ["1180 of 1319", "89.46 %", "2", "", "reference"]
    fp8 = _line(table, "| FP8 (NVIDIA's checkpoint) |")
    drop = "10 items (0.76 points), limit 26"
    assert fp8[1:6] == ["1170 of 1319", "88.70 %", "3", drop, "passes"]
    _verdict(tmp_path, passed=False)
    assert _line(results.build_table(tmp_path), "| FP8 (NVIDIA's checkpoint) |")[5] == "fails"


def test_q2_repeat_row(tmp_path):
    """T14.6: the BF16 repeat is information, compared with the first BF16 run."""
    root = tmp_path / NEMO
    root.mkdir(parents=True)
    summary = {"items": 1319, "correct": 1179, "accuracy_pct": 100 * 1179 / 1319}
    summary["finish_length"] = 2
    (root / "q2-nemotron-bf16-repeat.json").write_text(json.dumps(summary))
    repeat = {"a_correct": 1180, "b_correct": 1179, "verdict_changed": 9, "same_response": 1200}
    (root / "q2-repeat.json").write_text(json.dumps(repeat))
    cells = _line(results.build_table(tmp_path), "| BF16, repeat |")
    drop = "1 item; 9 verdicts changed"
    assert cells[1:6] == ["1179 of 1319", "89.39 %", "2", drop, "information"]


def _q3(root: Path, model: str, length: int, c: int, verified: bool, b_cfg: int, b_vllm: float):
    path = root / NEMO / f"q3-{model}-{length}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"output_tokens": length, "capacity": c, "verified": verified}
    row |= {"bytes_per_request_config": b_cfg, "bytes_per_request_vllm": b_vllm}
    path.write_text(json.dumps(row))


def test_q3_rows_and_control(tmp_path):
    """T14.6: MiB per request (configuration, vLLM), C and whether it was verified; the control."""
    _q3(tmp_path, "nemotron-bf16", 2048, 16, True, 177_102_848, 180_000_000.0)
    _q3(tmp_path, "qwen3-8b", 2048, 14, False, 452_984_832, 460_000_000.0)
    table = results.build_table(tmp_path)
    cells = _line(table, "| 1024 + 2048 |")
    assert cells[1:5] == [
        "168.9 MiB (vLLM 171.7 MiB)",
        "16, verified",
        "432.0 MiB (vLLM 438.7 MiB)",
        "14, not verified",
    ]
    assert cells[5] == "`q3-*-2048.json`"
    assert _line(table, "| Control: Nemotron with its real weights, 1024 + 16384 |")[1] == "[X]"
    (tmp_path / NEMO / "q3-nemotron-bf16-real-16384.json").write_text(
        json.dumps({"control": {"passed": False}})
    )
    control = _line(results.build_table(tmp_path), "| Control: Nemotron with its real weights")
    assert control[1] == "fails"
