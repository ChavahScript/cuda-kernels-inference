"""TESTING T9.1 and T9.2: the README table is generated from results/ and nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import results

ROOT = Path(__file__).resolve().parents[2]


def test_readme_table_matches_results_files():
    """T9.1: README equals what scripts/results.py produces from results/."""
    assert results.main(["--check", str(ROOT / "README.md")]) == 0


def test_missing_files_give_placeholder(tmp_path):
    """T9.2: an empty results directory gives [X] in every value cell."""
    table = results.build_table(tmp_path)
    assert "[X] GB/s" in table and "[X] TFLOP/s" in table
    kernel_lines = [ln for ln in table.splitlines() if "GB/s" in ln or "TFLOP/s" in ln]
    assert kernel_lines and all(ln.split("|")[2].strip().startswith("[X]") for ln in kernel_lines)


def test_value_is_read_from_matching_row(tmp_path):
    """T9.2: the matching row's value appears, formatted as LINES says."""
    rows = [
        {"kernel": "copy_kernel", "shape": "256MiB", "gbps": 1.0},
        {"kernel": "copy_kernel", "shape": "1GiB", "gbps": 123.456},
    ]
    (tmp_path / "bandwidth.json").write_text(json.dumps({"meta": {}, "rows": rows}))
    table = results.build_table(tmp_path)
    assert "| Copy kernel, float4, 1 GiB | 123.5 GB/s |" in table


def test_unchecked_row_is_not_shown(tmp_path):
    """T7.3: a row with checked == false is shown as [X]."""
    row = {
        "kernel": "gemm",
        "version": "cublas",
        "shape": "4096x4096x4096",
        "tflops": 50.0,
        "pct_cublas": 100.0,
        "checked": False,
    }
    (tmp_path / "gemm.json").write_text(json.dumps({"meta": {}, "rows": [row]}))
    table = results.build_table(tmp_path)
    assert "| GEMM cuBLAS, 4096^3, fp16 in, fp32 out | [X] TFLOP/s |" in table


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
