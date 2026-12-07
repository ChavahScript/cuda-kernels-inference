"""SPEC 14: scripts/ncu_dram.py sums the DRAM bytes of an ncu CSV per kernel, over its launches.

The CSV is `ncu --import <rep> --csv --page raw`: maybe a few ==PROF== lines, a header row, a units
row, then one row per launch. The expected values are worked out in the comments.
"""

from __future__ import annotations

import json

import ncu_dram
import pytest

CSV = """==PROF== Disconnected from process 1
"ID","Kernel Name","dram__bytes_read.sum","dram__bytes_write.sum"
"","","Mbyte","Kbyte"
"0","void stats_kernel<float>(const float *, int, int, float2 *)","12.5","1.5"
"1","void write_kernel<float>(const float *, float *, int, int, const float2 *)","0.25","12,000"
"2","void stats_kernel<float>(const float *, int, int, float2 *)","12","0.5"
"""


def test_bytes_per_kernel_and_in_all(tmp_path):
    path = tmp_path / "dram.csv"
    path.write_text(CSV)
    out = ncu_dram.dram_bytes(path)
    stats = "void stats_kernel<float>(const float *, int, int, float2 *)"
    write = "void write_kernel<float>(const float *, float *, int, int, const float2 *)"
    # stats: 12.5 + 12 Mbyte read, 1.5 + 0.5 Kbyte written, two launches
    assert out["kernels"][stats] == {"launches": 2, "read": 24.5e6, "write": 2e3}
    # write: 0.25 Mbyte read, 12,000 Kbyte (thousands separator) written, one launch
    assert out["kernels"][write] == {"launches": 1, "read": 0.25e6, "write": 12e6}
    assert out["launches"] == 3
    assert out["read"] == pytest.approx(24.75e6)
    assert out["write"] == pytest.approx(12.002e6)


def test_unknown_unit_is_an_error(tmp_path):
    path = tmp_path / "dram.csv"
    path.write_text(CSV.replace('"Mbyte"', '"Pbyte"'))
    with pytest.raises(SystemExit):
        ncu_dram.dram_bytes(path)


def test_main_writes_one_entry_per_file(tmp_path):
    path = tmp_path / "dram-a.csv"
    path.write_text(CSV)
    out = tmp_path / "out.json"
    assert ncu_dram.main([str(path), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert list(data) == ["dram-a"]
    assert data["dram-a"]["launches"] == 3
