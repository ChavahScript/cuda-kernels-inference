"""TESTING 13: the transformer block of SPEC 15 (TensorRT, PyTorch, this repository's kernels).

T13.1-T13.3 and T13.7 run anywhere, CI included (no torch). T13.4 needs torch, a CPU is enough.
T13.5 and T13.6 need the GPU host with the `trt` group: they skip only when tensorrt_bindings
cannot be imported, and with TensorRT installed a missing engine fails. Each is a kernel screen,
which must pass, and an accuracy check that the first engines fail as recorded, marked
xfail(strict=True) for that reason only (TESTING 13, 2026-12-13).
T13.8 to T13.11 (2026-12-13): the second block engine of SPEC 15's amendment of 2026-12-13, every
matrix product in fp32. T13.8 and T13.11 run anywhere; T13.9 needs torch, onnx and onnxscript;
T13.10 needs the GPU host with the `trt` group, as T13.5.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path

import gpu_trace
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


def _engine_ready(tb, name: str, trt, directory: Path | None = None) -> Path:
    """The engine file of `name`, checked against its record and the ONNX file beside it."""
    directory = tb.engine_dir() if directory is None else directory
    engine = directory / f"{name}.engine"
    assert engine.is_file(), f"{engine} is missing: run bench/trt_block.py build on the GPU host"
    record = json.loads((directory / f"{name}.json").read_text())
    assert record["tensorrt"] == trt.__version__
    assert tb.sha256_file(directory / f"{name}.onnx") == record["onnx_sha256"]
    assert tb.sha256_file(engine) == record["engine_sha256"]
    return engine


# The xfail marks of T13.5 and T13.6 (TESTING 13): no exception counts as the expected failure,
# so a missing engine or any other failure fails; a test that fails exactly as recorded declares
# it with pytest.xfail() and its measured figures, which `pytest -rx` prints (SPEC 10). A pass
# fails the suite (strict).
NO_EXCEPTION = ()
RMS_REASON = "RMS error above twice the control's"  # T13.5: the verdict's only recorded reason
# T13.6: 0.9 and 1.1 times the largest error recorded for seed 13006, 1.128e-2, rounded outward.
ATTENTION_ERROR_BAND = (1.015e-2, 1.241e-2)
BLOCK_ENGINE_FAILS = (
    "the first block engine fails SPEC 15's check 1: its RMS error is 2.72 times PyTorch's fp16 "
    "error on the benchmark input, limit 2 (largest error 1.88 times, within); "
    "results/locked/trt-block.json"
)
ATTENTION_ENGINE_FAILS = (
    "the attention engine is outside SPEC 5's tolerance 3e-3 + 3e-3*|ref|: largest error 9.396e-3 "
    "on the benchmark input (results/locked/trt-block.json), 1.128e-2 on this test's "
    "(results/tests-python.txt as written at a8e8a7b)"
)


def _block_engine_call(torch, trt):
    """T13.5's set-up: the engine checked against its record, x of seed 13005, one call of the
    engine and of `torch_eager`, and the kernels of one engine call."""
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
    return tb, x, p, y_trt, y_torch, kernels


@pytest.mark.gpu
def test_block_engine_kernels():
    """T13.5, SPEC 15 check 3: one call of the block engine launches kernels, none of them
    PyTorch's. Must pass; it catches a runner that falls back to PyTorch (TESTING 11)."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb, *_, kernels = _block_engine_call(torch, trt)
    assert kernels, "the profiler saw no kernel in the TensorRT call"
    pytorch_kernels = [k["name"] for k in kernels if tb.is_pytorch_kernel(k["name"])]
    assert not pytorch_kernels, f"PyTorch kernels in the TensorRT call: {pytorch_kernels}"


@pytest.mark.gpu
@pytest.mark.xfail(raises=NO_EXCEPTION, strict=True, reason=BLOCK_ENGINE_FAILS)
def test_block_engine():
    """T13.5, SPEC 15 check 1: the block engine against the fp64 key, PyTorch's fp16 run as the
    control. Expected to fail with exactly the recorded verdict, a valid control and the RMS error
    above twice the control's as its only reason; any other outcome fails."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb, x, p, y_trt, y_torch, _ = _block_engine_call(torch, trt)
    ref = tb.reference_block(x, p)
    trt_err, torch_err = tb.error_stats(y_trt, ref), tb.error_stats(y_torch, ref)
    verdict = tb.block_verdict(trt_err, torch_err)
    figures = (
        f"seed 13005: TensorRT largest {trt_err['max_abs']:.4e}, RMS {trt_err['rms']:.4e}; "
        f"PyTorch fp16 largest {torch_err['max_abs']:.4e}, RMS {torch_err['rms']:.4e}; "
        f"ratios {trt_err['max_abs'] / torch_err['max_abs']:.3f} and "
        f"{trt_err['rms'] / torch_err['rms']:.3f}; nonfinite {trt_err['nonfinite']}; "
        f"control valid {verdict['control_valid']}; reasons {verdict['reasons']}"
    )
    print(figures)
    if verdict["control_valid"] and verdict["reasons"] == [RMS_REASON]:
        pytest.xfail(f"as recorded: {figures}")
    assert verdict["valid"], figures


def _attention_engine_call(torch, trt):
    """T13.6's set-up: the engine checked, q, k, v of seed 13006, one call and its kernels."""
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
    return tb, q, k, v, o, kernels


@pytest.mark.gpu
def test_attention_engine_kernels():
    """T13.6: one call of the attention engine launches kernels, none of them PyTorch's."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb, *_, kernels = _attention_engine_call(torch, trt)
    assert kernels, "the profiler saw no kernel in the TensorRT call"
    pytorch_kernels = [kn["name"] for kn in kernels if tb.is_pytorch_kernel(kn["name"])]
    assert not pytorch_kernels, f"PyTorch kernels in the TensorRT call: {pytorch_kernels}"


@pytest.mark.gpu
@pytest.mark.xfail(raises=NO_EXCEPTION, strict=True, reason=ATTENTION_ENGINE_FAILS)
def test_attention_engine():
    """T13.6: the attention engine against F.scaled_dot_product_attention in fp64 (SPEC 5).
    Expected to fail with finite outputs outside the tolerance and the largest error within
    ATTENTION_ERROR_BAND of the recorded one; any other outcome fails."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb, q, k, v, o, _ = _attention_engine_call(torch, trt)
    ref = tb.reference_attention(q, k, v)
    own = torch.nn.functional.scaled_dot_product_attention(q, k, v).double()  # printed, not checked
    err = (o.double() - ref).abs()
    largest = err.max().item()
    figures = (
        f"seed 13006: largest |o - ref| TensorRT {largest:.4e}, "
        f"PyTorch fp16 {(own - ref).abs().max().item():.4e}"
    )
    print(figures)
    assert torch.isfinite(o).all(), figures
    within = bool(torch.all(err <= 3e-3 + 3e-3 * ref.abs()))
    low, high = ATTENTION_ERROR_BAND
    if not within and low <= largest <= high:
        pytest.xfail(f"as recorded: {figures}")
    assert within, f"outside the tolerance, with an error of another size than recorded: {figures}"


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


# --- T13.8 to T13.11: the second block engine, every product in fp32 (2026-12-13) ---------------

# Kernel names: the first engine's (results/locked-sm89/trt-block.json), cuBLAS's and CUTLASS's
# naming, and made-up names for the cases the screen must also refuse.
XMMA_F32 = (
    "sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize192x128x32_stage3_warpsize4x2x1_"
    "tensor16x8x16_execute_kernel_trt"
)
XMMA_TF32 = (
    "sm80_xmma_gemm_f32f32_tf32f32_f32_nn_n_tilesize128x128x16_stage4_warpsize2x2x1_"
    "tensor16x8x8_execute_kernel_trt"
)
XMMA_F16 = (
    "sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize256x128x32_stage3_warpsize4x2x1_"
    "tensor16x8x16_fused"
)
MHA = "_gemm_mha_v2_0x61fe53373d8c5698758afa6666067dd5"
LAYER_NORM = "__myl_CastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x11ab4ac06feda51345df46605bdc840a"


@pytest.mark.parametrize(
    "name, product, fp32",
    [
        (XMMA_F32, True, True),
        (XMMA_TF32, True, True),
        ("sm80_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x32_kernel", True, True),
        (XMMA_F16, True, False),
        (MHA, True, False),
        ("__myl_MatmulAdd_0x5d1c9e0aa3f6b2e1", True, False),
        ("ampere_fp16_s1688gemm_fp16_128x128_ldg8_f2f_stages_32x1_tn", True, True),
        ("ampere_tf32_s1688gemm_tf32_256x128_16x3_nn", True, True),
        ("cutlass_80_tensorop_s16816gemm_f16_128x128_32x3_nn_align8", True, True),
        ("ampere_sgemm_128x64_nn", True, True),
        ("ampere_h16816gemm_256x128_ldg8_stages_32x3_nn", True, False),
        (LAYER_NORM, False, False),
        ("__myl_TranSlicSlicReshMoveTranSlicReshMoveReshMove_0xe952388e34bcd422", False, False),
        (
            "void splitKreduce_kernel<32, 16, int, float, float, float, float, true, false>",
            False,
            False,
        ),
    ],
)
def test_fp32_accumulation_names(name, product, fp32):
    """T13.8: matrix-product kernels by name, and the names that state an fp32 accumulator."""
    tb = _bench()
    assert tb.is_matrix_product_kernel(name) is product
    if product:
        assert tb.states_fp32_accumulation(name) is fp32


def _k(name: str, launches: int = 1) -> dict:
    return {"name": name, "launches": launches, "total_ms": 0.1}


def test_fp32_accumulation_screen():
    """T13.8: a call passes only with no PyTorch kernel, every matrix-product kernel stating fp32
    accumulation and at least four launches of them."""
    tb = _bench()
    passing = [_k(LAYER_NORM), _k(XMMA_F32, 3), _k(XMMA_TF32, 2)]
    screen = tb.fp32_accumulation_screen(passing)
    assert screen["passed"] is True and screen["reasons"] == []
    assert screen["product_launches"] == 5
    assert sorted(screen["product_kernels"]) == sorted([XMMA_F32, XMMA_TF32])
    assert screen["not_fp32"] == [] and screen["pytorch_kernels"] == []
    first_engine = [_k(LAYER_NORM), _k(XMMA_F32, 3), _k(MHA), _k(XMMA_F16)]
    screen = tb.fp32_accumulation_screen(first_engine)
    assert screen["passed"] is False and sorted(screen["not_fp32"]) == sorted([MHA, XMMA_F16])
    assert tb.fp32_accumulation_screen([_k(LAYER_NORM), _k(XMMA_F32, 3)])["passed"] is False
    pytorch = "void at::native::vectorized_elementwise_kernel<4, at::native::AddFunctor<float>>"
    screen = tb.fp32_accumulation_screen([_k(XMMA_F32, 4), _k(pytorch)])
    assert screen["passed"] is False and screen["pytorch_kernels"] == [pytorch]
    assert tb.fp32_accumulation_screen([])["passed"] is False


def test_exported_products(tmp_path):
    """T13.9: every MatMul and Gemm of the fp32-product graph has fp32 inputs and output, the graph
    keeps fp16 at its edges, the fp16 graph's products are fp16, and block_forward with
    product_dtype=float32 stores every tensor of the block in fp16."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    tb = _bench()
    heads = 2
    dims = {"batch": 2, "seq": 8, "heads": heads, "head_dim": 4, "ff": 16}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, p = tb.make_inputs(13009, **dims)
    x, p = x.to(device), {name: w.to(device) for name, w in p.items()}
    parts: dict = {}
    with torch.inference_mode():
        y = tb.block_forward(x, p, heads=heads, parts=parts, product_dtype=torch.float32)
    assert y.dtype == torch.float16
    stored = ("h", "q", "k", "v", "a", "h2", "g")
    assert {name: parts[name].dtype for name in stored} == dict.fromkeys(stored, torch.float16)
    found = {}
    for label, product_dtype in (("f32", torch.float32), ("f16", None)):
        path = tmp_path / f"block-{label}.onnx"
        module = tb._block_module(p, heads=heads, product_dtype=product_dtype)
        tb.export_onnx(module, (x,), path, ["x"], ["y"])
        found[label] = tb.product_types(path)
    f32 = found["f32"]
    print(f"fp32 graph: {f32}")
    assert f32["inputs"] == {"x": "FLOAT16"} and f32["outputs"] == {"y": "FLOAT16"}
    assert len(f32["products"]) >= 6
    for product in f32["products"]:
        assert set(product["inputs"]) == {"FLOAT"} and product["output"] == "FLOAT", product
    f16 = found["f16"]
    assert len(f16["products"]) >= 6
    assert all(product["output"] == "FLOAT16" for product in f16["products"]), f16


@pytest.mark.gpu
def test_f32acc_engine():
    """T13.10: the second block engine against the fp64 key, PyTorch's fp16 run as the control,
    with the first engine's rule; one call's kernels pass the screen of the amendment."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt_bindings")
    tb = _bench()
    engine = _engine_ready(tb, "block", trt, tb.engine_dir_f32acc())
    _, p = tb.make_inputs(tb.SEED)  # the weights the engine holds
    p = {k: v.cuda() for k, v in p.items()}
    x = tb.make_x(13010).cuda()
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
    screen = tb.fp32_accumulation_screen(kernels)
    print(f"TensorRT, products in fp32 {trt_err}, PyTorch fp16 {torch_err}: {verdict}")
    print(f"screen: {screen}")
    assert verdict["valid"], verdict
    assert screen["passed"], screen


F32ACC_RUN = "locked-sm89"


def test_f32acc_build_record():
    """T13.11: the engine built by TensorRT 10.16.1.11 with no parser error, fp16 at its edges,
    the TF32 flag recorded, and every product of its ONNX graph in fp32."""
    build = _load("trt-block-f32acc-build.json", F32ACC_RUN)
    assert build["status"] == "ok"
    assert build["meta"]["tensorrt"] == "10.16.1.11"
    engine = build["engines"]["block"]
    assert engine["status"] == "ok" and engine["parser_errors"] == []
    assert engine["layers"], "the inspector listed no layer"
    assert {t["dtype"] for t in engine["inputs"] + engine["outputs"]} == {"HALF"}
    assert isinstance(engine["tf32"], bool)
    graph = engine["products"]
    assert graph["inputs"] == {"x": "FLOAT16"} and graph["outputs"] == {"y": "FLOAT16"}
    assert len(graph["products"]) >= 6
    for product in graph["products"]:
        assert set(product["inputs"]) == {"FLOAT"} and product["output"] == "FLOAT", product


def test_f32acc_run_file():
    """T13.11: the rows, the verdict and the screen recomputed from what the file records,
    `accuracy_valid` and `checked`, the clocks and counters, and the engine of the build record."""
    tb = _bench()
    run = _load("trt-block-f32acc.json", F32ACC_RUN)
    build = _load("trt-block-f32acc-build.json", F32ACC_RUN)
    assert run["status"] == "ok"
    meta = run["meta"]
    engine_sha = build["engines"]["block"]["engine_sha256"]
    assert meta["engines"]["block"]["engine_sha256"] == engine_sha
    for key in ("clocks_before", "clocks_after", "clock_events_before", "clock_events_after"):
        assert meta.get(key) and "[X]" not in meta[key], f"meta.{key} = {meta.get(key)!r}"
    locked_sm = _load("gpu-trace.json", F32ACC_RUN)["sm_mhz_busy"]["max"]
    for key in ("clocks_before", "clocks_after"):
        assert _sm_and_mem_mhz(meta[key]) == (locked_sm, 6251), f"{key} = {meta[key]}"
    assert meta["tensorrt"] == "10.16.1.11"
    rows = run["rows"]
    assert sorted((r["part"], r["version"]) for r in rows) == [
        ("block", "torch_eager"),
        ("block", "trt_f32acc"),
    ]
    for row in rows:
        assert row["iters"] == 50, row
        values = [row[key] for key in QUARTILE_KEYS]
        assert values == sorted(values), row
        assert row["kernels"], f"{row['version']}: no kernel listed"
    acc = run["accuracy"]
    verdict = tb.block_verdict(acc["trt_f32acc"], acc["torch_eager"])
    assert acc["verdict"] == verdict
    engine_row = next(r for r in rows if r["version"] == "trt_f32acc")
    control_row = next(r for r in rows if r["version"] == "torch_eager")
    screen = tb.fp32_accumulation_screen(engine_row["kernels"])
    assert run["screen"] == screen
    assert engine_row["accuracy_valid"] is verdict["valid"]
    assert engine_row["checked"] is (verdict["valid"] and screen["passed"])
    assert control_row["checked"] is verdict["control_valid"]


def test_f32acc_trace():
    """T13.11 (T7.7, T7.8): the trace around the run: no throttled sample, every busy sample at the
    locked SM clock and at memory 6251 MHz."""
    locked_sm = _load("gpu-trace.json", F32ACC_RUN)["sm_mhz_busy"]["max"]
    s = _load("gpu-trace-trt-block-f32acc.json", F32ACC_RUN)
    assert s["throttled_samples"] == 0
    assert s["sm_mhz_busy"]["samples"] > 0
    assert s["sm_mhz_busy"]["min"] == s["sm_mhz_busy"]["max"] == locked_sm
    csv = RESULTS / F32ACC_RUN / "gpu-trace-trt-block-f32acc.csv"
    busy = [
        x for x in gpu_trace.parse(csv.read_text()) if x["utilization_pct"] >= gpu_trace.BUSY_PCT
    ]
    assert busy and all(x["mem_mhz"] == 6251 for x in busy)
