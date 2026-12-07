"""TESTING 13: the transformer block of SPEC 15 (TensorRT, PyTorch, this repository's kernels).

T13.1-T13.3 and T13.7 run anywhere, CI included (no torch). T13.4 needs torch, a CPU is enough.
T13.5 and T13.6 need the GPU host with the `trt` group: they skip only when tensorrt_bindings
cannot be imported, and with TensorRT installed a missing engine fails.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
# T13.7: the run of 2026-12-07 (compute_75 build) and the parts of the sm_89 build (SPEC 12,
# amendment of 2026-12-07), timed on the same engines; the build record is in results/locked/.
RUNS = ["locked", "locked-sm89"]
QUARTILE_KEYS = ("p10_ms", "p25_ms", "median_ms", "p75_ms", "p90_ms")


@functools.cache
def _bench():
    """bench/trt_block.py, loaded once: TensorRT keeps the first logger the module gives it."""
    path = ROOT / "bench" / "trt_block.py"
    spec = importlib.util.spec_from_file_location("trt_block", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- T13.1 to T13.3: pure functions ---------------------------------------------------------


def test_flop_counts_and_gemm_shapes():
    """T13.1: SPEC 15's GEMMs (M x N x K) and FLOP counts."""
    tb = _bench()
    assert tb.gemm_shapes() == {
        "qkv": (8192, 3072, 1024),
        "proj": (8192, 1024, 1024),
        "fc1": (8192, 8192, 1024),
        "fc2": (8192, 1024, 8192),
    }
    assert sum(tb.gemm_flops(*s) for s in tb.gemm_shapes().values()) == 343_597_383_680
    assert tb.attention_flops() == 68_719_476_736
    assert tb.block_flops() == 412_316_860_416


def test_block_rule():
    """T13.2: at most twice the control's maximum and RMS error; the control within 2^-5, 2^-9."""
    tb = _bench()
    control = {"max_abs": 4e-3, "rms": 5e-4, "nonfinite": 0}
    at_limit = {"max_abs": 8e-3, "rms": 1e-3, "nonfinite": 0}
    verdict = tb.block_verdict(at_limit, control)
    assert verdict["valid"] is True and verdict["control_valid"] is True
    assert tb.block_verdict({**at_limit, "max_abs": 8.001e-3}, control)["valid"] is False
    assert tb.block_verdict({**at_limit, "rms": 1.001e-3}, control)["valid"] is False
    assert tb.block_verdict({**at_limit, "nonfinite": 1}, control)["valid"] is False
    # A control outside its own bounds fails the check as a control failure.
    for bad in ({"max_abs": 2**-5 * 1.001}, {"rms": 2**-9 * 1.001}, {"nonfinite": 3}):
        verdict = tb.block_verdict(at_limit, {**control, **bad})
        assert verdict["valid"] is False and verdict["control_valid"] is False, bad
    edge = {"max_abs": 2**-5, "rms": 2**-9, "nonfinite": 0}  # a control at its bounds is valid
    assert tb.block_verdict(edge, edge)["valid"] is True


@pytest.mark.parametrize(
    "name, pytorch",
    [
        ("void at::native::vectorized_elementwise_kernel<4, at::native::AddFunctor<float>>", True),
        ("void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4>>", True),
        ("void cunn_SoftMaxForward<4, float, float, float, Epilogue>(float*, int)", True),
        ("fmha_cutlassF_f16_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel)", True),
        ("__myl_CastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x01ffba792b43450d470ecbf3616", False),
        ("_gemm_mha_v2_0x5350cdc9ff45fb4afaf9206d299bd65e", False),
        (
            "sm80_xmma_gemm_f16f16_f16f16_f16_tn_n_tilesize32x32x64_stage6_warpsize2x2x1_"
            "tensor16x8x16_execute_kernel_trt",
            False,
        ),
        (
            "sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize128x256x32_stage3_warpsize2x4x1_"
            "tensor16x8x16_kernel",
            False,
        ),
        ("ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_nn", False),
    ],
)
def test_pytorch_kernel_screen(name, pytorch):
    """T13.3: which kernel names are PyTorch's (SPEC 15, check 3)."""
    assert _bench().is_pytorch_kernel(name) is pytorch


# --- T13.4: the block's definition against loops ----------------------------------------------


def _loop_block(x, p, heads):
    """SPEC 15's block in Python floats: explicit sums, math.erf, a max-subtracted softmax.

    x: [B][S][d]; p: the weights as nested lists in PyTorch's layouts ([out][in] for W).
    """
    d = len(x[0][0])
    dh = d // heads

    def layer_norm(row, g, b):
        mu = sum(row) / d
        var = sum((v - mu) ** 2 for v in row) / d
        return [(v - mu) / math.sqrt(var + 1e-5) * g[i] + b[i] for i, v in enumerate(row)]

    def linear(row, w):
        return [sum(w_o[i] * row[i] for i in range(len(row))) for w_o in w]

    def gelu(v):
        return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))

    out = []
    for seq in x:
        n = len(seq)
        qkv = [linear(layer_norm(row, p["ln1_w"], p["ln1_b"]), p["w_qkv"]) for row in seq]
        attn = [[0.0] * d for _ in range(n)]
        for j in range(heads):  # features [q | k | v], each split into heads of dh
            for i in range(n):
                scores = [
                    sum(qkv[i][j * dh + t] * qkv[s][d + j * dh + t] for t in range(dh))
                    / math.sqrt(dh)
                    for s in range(n)
                ]
                top = max(scores)
                e = [math.exp(sc - top) for sc in scores]
                z = sum(e)
                for t in range(dh):
                    v_col = [qkv[s][2 * d + j * dh + t] for s in range(n)]
                    attn[i][j * dh + t] = sum(e[s] / z * v_col[s] for s in range(n))
        rows = []
        for i in range(n):
            x1 = [a + b for a, b in zip(seq[i], linear(attn[i], p["w_o"]), strict=True)]
            hidden = [gelu(u) for u in linear(layer_norm(x1, p["ln2_w"], p["ln2_b"]), p["w_1"])]
            rows.append([a + b for a, b in zip(x1, linear(hidden, p["w_2"]), strict=True)])
        out.append(rows)
    return out


def test_block_matches_a_loop_implementation():
    """T13.4: block_forward in fp64 equals the loops of _loop_block within 1e-10."""
    torch = pytest.importorskip("torch")
    tb = _bench()
    dims = {"batch": 2, "seq": 5, "heads": 2, "head_dim": 4, "ff": 16}
    x, p = tb.make_inputs(13004, dtype=torch.float64, **dims)
    got = tb.block_forward(x, p, heads=dims["heads"])
    want = _loop_block(x.tolist(), {k: v.tolist() for k, v in p.items()}, dims["heads"])
    assert tuple(got.shape) == (2, 5, 8)
    flat_want = [v for seq in want for row in seq for v in row]
    worst = max(abs(a - b) for a, b in zip(got.flatten().tolist(), flat_want, strict=True))
    print(f"largest difference from the loops: {worst:.2e}")
    assert worst <= 1e-10


# --- T13.5 and T13.6: the engines on the GPU host ---------------------------------------------


def _engine_ready(tb, name: str, trt) -> Path:
    """The engine file of `name`, checked against its record and the ONNX file beside it."""
    engine = tb.engine_dir() / f"{name}.engine"
    assert engine.is_file(), f"{engine} is missing: run bench/trt_block.py build on the GPU host"
    record = json.loads((tb.engine_dir() / f"{name}.json").read_text())
    assert record["tensorrt"] == trt.__version__
    assert tb.sha256_file(tb.engine_dir() / f"{name}.onnx") == record["onnx_sha256"]
    assert tb.sha256_file(engine) == record["engine_sha256"]
    return engine


@pytest.mark.gpu
def test_block_engine():
    """T13.5: the block engine against the fp64 key, PyTorch's fp16 run as the control."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb = _bench()
    engine = _engine_ready(tb, "block", trt)
    _, p = tb.make_inputs(tb.SEED)  # the weights the engine holds
    p = {k: v.cuda() for k, v in p.items()}
    x = tb.make_x(13005).cuda()
    stream = torch.cuda.Stream()
    calls = tb.BlockCalls(engine, x, p, stream)
    shape = (tb.BATCH, tb.SEQ, tb.MODEL_DIM)
    assert calls.runner.io() == [("x", "input", "HALF", shape), ("y", "output", "HALF", shape)]
    with torch.cuda.stream(stream):
        y_trt = calls.trt().clone()
        y_torch = calls.torch_eager()
        kernels = tb.kernels_of(calls.trt, torch)
    stream.synchronize()
    ref = tb.reference_block(x, p)
    trt_err, torch_err = tb.error_stats(y_trt, ref), tb.error_stats(y_torch, ref)
    verdict = tb.block_verdict(trt_err, torch_err)
    print(f"TensorRT {trt_err}, PyTorch fp16 {torch_err}: {verdict}")
    assert verdict["valid"], verdict
    assert kernels, "the profiler saw no kernel in the TensorRT call"
    pytorch_kernels = [k["name"] for k in kernels if tb.is_pytorch_kernel(k["name"])]
    assert not pytorch_kernels, f"PyTorch kernels in the TensorRT call: {pytorch_kernels}"


@pytest.mark.gpu
def test_attention_engine():
    """T13.6: the attention engine against F.scaled_dot_product_attention in fp64 (SPEC 5)."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb = _bench()
    engine = _engine_ready(tb, "attention", trt)
    q, k, v = (t.cuda() for t in tb.make_qkv(13006))
    stream = torch.cuda.Stream()
    calls = tb.AttentionCalls(engine, q, k, v, stream)
    shape = (tb.BATCH, tb.HEADS, tb.SEQ, tb.HEAD_DIM)
    assert calls.runner.io() == [
        ("q", "input", "HALF", shape),
        ("k", "input", "HALF", shape),
        ("v", "input", "HALF", shape),
        ("o", "output", "HALF", shape),
    ]
    with torch.cuda.stream(stream):
        o = calls.trt().clone()
        kernels = tb.kernels_of(calls.trt, torch)
    stream.synchronize()
    ref = tb.reference_attention(q, k, v)
    own = torch.nn.functional.scaled_dot_product_attention(q, k, v).double()  # printed, not checked
    print(
        f"largest |o - ref|: TensorRT {(o.double() - ref).abs().max().item():.3e}, "
        f"PyTorch fp16 {(own - ref).abs().max().item():.3e}"
    )
    assert torch.isfinite(o).all()
    assert torch.all((o.double() - ref).abs() <= 3e-3 + 3e-3 * ref.abs())
    assert kernels and not any(tb.is_pytorch_kernel(kn["name"]) for kn in kernels)


# --- T13.7: the committed results -------------------------------------------------------------


def _load(name: str, directory: str = "locked") -> dict:
    path = RESULTS / directory / name
    assert path.is_file(), f"{path} is missing"
    return json.loads(path.read_text())


def _sm_and_mem_mhz(clocks: str) -> tuple[int, int]:
    """'810 MHz, 6251 MHz, 47.56, 24.10 W' -> (810, 6251)."""
    sm, mem = (int(cell.split()[0]) for cell in clocks.split(",")[:2])
    return sm, mem


def test_build_record():
    """T13.7: both engines built by TensorRT 10.16.1.11, no parser error, fp16 inputs, outputs."""
    build = _load("trt-block-build.json")
    assert build["status"] == "ok"
    assert build["meta"]["tensorrt"] == "10.16.1.11"
    for name in ("block", "attention"):
        engine = build["engines"][name]
        assert engine["parser_errors"] == []
        assert engine["layers"], f"{name}: the inspector listed no layer"
        assert {t["dtype"] for t in engine["inputs"] + engine["outputs"]} == {"HALF"}


@pytest.mark.parametrize("directory", RUNS)
def test_run_file(directory):
    """T13.7: rows, the block verdict, the kernels of the TensorRT rows, clocks and counters, and
    the engines of the build record."""
    tb = _bench()
    run = _load("trt-block.json", directory)
    assert run["status"] == "ok"
    locked_sm = _load("gpu-trace.json", directory)["sm_mhz_busy"]["max"]
    meta = run["meta"]
    build = _load("trt-block-build.json")
    for name in ("block", "attention"):
        engine = build["engines"][name]["engine_sha256"]
        assert meta["engines"][name]["engine_sha256"] == engine, f"{name}: another engine"
    for key in ("clocks_before", "clocks_after", "clock_events_before", "clock_events_after"):
        assert meta.get(key) and "[X]" not in meta[key], f"meta.{key} = {meta.get(key)!r}"
    for key in ("clocks_before", "clocks_after"):
        assert _sm_and_mem_mhz(meta[key]) == (locked_sm, 6251), f"{key} = {meta[key]}"
    assert meta["tensorrt"] == "10.16.1.11"
    assert run["rows"]
    for row in run["rows"]:
        assert row["iters"] == 50, row
        values = [row[key] for key in QUARTILE_KEYS]
        assert values == sorted(values), row
        if row["version"] == "trt":
            assert row["kernels"], f"{row['part']}: no kernel listed"
            names = [k["name"] for k in row["kernels"]]
            assert not any(tb.is_pytorch_kernel(n) for n in names), f"{row['part']}: {names}"
    acc = run["accuracy"]
    verdict = tb.block_verdict(acc["trt"], acc["torch_eager"])
    assert acc["verdict"] == verdict
    block_trt = [r for r in run["rows"] if r["part"] == "block" and r["version"] == "trt"]
    assert len(block_trt) == 1 and block_trt[0]["checked"] is verdict["valid"]


def test_sm89_build_record_is_the_copy():
    """SPEC 12 (amendment of 2026-12-07): the engines were not built again; `run` read a copy of
    the build record of 2026-12-07."""
    copy = RESULTS / "locked-sm89" / "trt-block-build.json"
    assert copy.is_file(), f"{copy} is missing"
    assert copy.read_bytes() == (RESULTS / "locked" / "trt-block-build.json").read_bytes()


@pytest.mark.parametrize("directory", RUNS)
def test_trace(directory):
    """T13.7 (T7.7): the trace around the run, no throttled sample, at the locked clocks."""
    locked_sm = _load("gpu-trace.json", directory)["sm_mhz_busy"]["max"]
    s = _load("gpu-trace-trt-block.json", directory)
    assert s["throttled_samples"] == 0
    assert s["sm_mhz_busy"]["samples"] > 0
    assert s["sm_mhz_busy"]["min"] == s["sm_mhz_busy"]["max"] == locked_sm
    assert s["mem_mhz"] == {"min": 6251, "max": 6251}
