"""TESTING T9.1 and T9.2: the README table is generated from results/ and nothing else.

Since 2026-12-06 (SPEC 11) the kernel rows come from results/locked/ and results/unlocked/, each
with its spread (interquartile range of the timed calls as % of their median, SPEC 6); the
inference rows still come from results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import results

ROOT = Path(__file__).resolve().parents[2]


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
    kernel_lines = [ln for ln in table.splitlines() if "GB/s" in ln or "TFLOP/s" in ln]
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
    _write(tmp_path / "locked" / "bandwidth.json", rows)
    table = results.build_table(tmp_path)
    assert "| Copy kernel, float4, 1 GiB | 123.5 GB/s |" in table


def test_locked_and_unlocked_columns_with_spread(tmp_path):
    """SPEC 11: value, relative and IQR from results/locked/, then the same from unlocked/."""
    locked = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 200.04}
    locked |= {"median_ms": 10.0, "p25_ms": 9.9, "p75_ms": 10.1}  # IQR 0.2 / 10 = 2 %
    unlocked = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 230.0}
    unlocked |= {"median_ms": 8.0, "p25_ms": 7.0, "p75_ms": 9.0}  # IQR 2 / 8 = 25 %
    _write(tmp_path / "locked" / "bandwidth.json", [locked])
    _write(tmp_path / "unlocked" / "bandwidth.json", [unlocked])
    gemm = {"kernel": "gemm", "version": "v4_tensor_core", "shape": "4096x4096x4096"}
    gemm |= {"tflops": 28.2149, "pct_cublas": 63.59, "median_ms": 4.0, "p25_ms": 3.99}
    gemm |= {"p75_ms": 4.01}  # IQR 0.02 / 4 = 0.5 %
    _write(tmp_path / "locked" / "gemm.json", [gemm])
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


def test_spread_needs_quartiles(tmp_path):
    """SPEC 6: without p25 and p75 (files before 2026-12-06) the spread is [X]."""
    row = {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 230.8, "median_ms": 9.3}
    row |= {"p10_ms": 9.2, "p90_ms": 9.4}
    _write(tmp_path / "locked" / "bandwidth.json", [row])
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
    _write(tmp_path / "locked" / "softmax-long.json", [one_block, split])
    _write(tmp_path / "locked" / "softmax-long-torch.json", [torch_row])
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
    _write(tmp_path / "locked" / "gemm.json", [row])
    _write(tmp_path / "unlocked" / "gemm.json", [row])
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
