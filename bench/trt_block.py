"""SPEC 15: a transformer block in TensorRT, PyTorch and this repository's kernels.

    flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py build \
        --out results/locked/trt-block-build.json
    flock /tmp/gpu-timing.lock uv run --group gpu --group trt python bench/trt_block.py run \
        --out results/locked/trt-block.json

`build` exports the fp16 block and its attention to ONNX (torch.onnx.export, dynamo, opset 18)
and builds a strongly typed TensorRT engine of each in models/trt-block/ (or $CK_TRT_DIR), with a
record beside each engine. `run` checks and times the block (TensorRT, PyTorch eager) and its parts
(attention, the four GEMMs, the first LayerNorm) on the block's own tensors: SPEC 6's protocol on
one non-default stream. `build-f32acc` and `run-f32acc` (SPEC 15, amendment of 2026-12-13) build,
check and time a second block engine whose matrix products all take fp32 operands, in
models/trt-block-f32acc/ (or $CK_TRT_F32ACC_DIR), next to PyTorch eager; their --out files are
results/locked-sm89/trt-block-f32acc-build.json and results/locked-sm89/trt-block-f32acc.json.
torch, tensorrt_bindings, onnx and ckernels are imported inside the functions that use them, so
the pure functions run without them (TESTING 13, T7.5).
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCH, SEQ, HEADS, HEAD_DIM, FF_DIM = 4, 2048, 16, 64, 8192
MODEL_DIM = HEADS * HEAD_DIM
TOKENS = BATCH * SEQ
EPS = 1e-5  # LayerNorm, as SPEC 3
SEED = 1700  # weights and input of the benchmark
OPSET = 18
WARMUP, ITERS = 10, 50
# Block check of SPEC 15: at most FACTOR times the control's error; the control within its bounds.
FACTOR, CONTROL_MAX, CONTROL_RMS = 2.0, 2.0**-5, 2.0**-9
# Substrings of the CUDA kernels PyTorch launches itself (ATen, its FlashAttention, its softmax,
# its memory-efficient attention). cuBLAS kernels carry none of them.
PYTORCH_KERNEL_MARKERS = ("at::", "pytorch_flash::", "cunn_", "fmha_cutlass")
# SPEC 15, amendment of 2026-12-13, check 2. A kernel whose lower-case name holds one of these is a
# matrix-product kernel. Its name states an fp32 accumulator if it is an xmma GEMM whose second
# group of types (<A><B>_<C><accumulator>_) ends in f32, or a cuBLAS / CUTLASS name with
# s<digits>gemm (s16816gemm, s1688gemm) or sgemm. Every other matrix-product name does not.
MATRIX_PRODUCT_MARKERS = ("gemm", "matmul", "mma", "mha")
XMMA_TYPES = re.compile(r"xmma_gemm_[a-z0-9]+_([a-z0-9]+)_")
SASS_FP32_ACCUMULATOR = re.compile(r"(?:^|[^a-z0-9])(?:s\d+gemm|sgemm)")
# The block's four linear layers depend on each other: at least four launches of products.
MIN_PRODUCT_LAUNCHES = 4
GEMM_SAMPLES = 64  # sampled elements of a GEMM part checked against fp64 dot products (SPEC 15)
CLOCK_QUERY = (
    "nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader"
)
# Microseconds the clocks were held down by the SW power cap, SW thermal, HW thermal and HW
# power brake, in that order (SPEC 6), as bench/bench_util.h records them.
CLOCK_EVENT_QUERY = (
    "nvidia-smi --query-gpu=clocks_event_reasons_counters.sw_power_cap,"
    "clocks_event_reasons_counters.sw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_thermal_slowdown,"
    "clocks_event_reasons_counters.hw_power_brake_slowdown --format=csv,noheader"
)


# --- Pure functions (no torch) ------------------------------------------------------------------


def engine_dir() -> Path:
    """Where the ONNX files, engines and engine records live (git-ignored)."""
    return Path(os.environ.get("CK_TRT_DIR", ROOT / "models" / "trt-block"))


def engine_dir_f32acc() -> Path:
    """The second block engine of SPEC 15's amendment of 2026-12-13 (every product in fp32), its
    ONNX file and record: a directory of its own, so no file of the first engines is written."""
    return Path(os.environ.get("CK_TRT_F32ACC_DIR", ROOT / "models" / "trt-block-f32acc"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gemm_shapes() -> dict[str, tuple[int, int, int]]:
    """The block's GEMMs as M x N x K: M tokens, K the input width, N the output width."""
    t, d, f = TOKENS, MODEL_DIM, FF_DIM
    return {"qkv": (t, 3 * d, d), "proj": (t, d, d), "fc1": (t, f, d), "fc2": (t, d, f)}


def gemm_flops(m: int, n: int, k: int) -> int:
    return 2 * m * n * k


def attention_flops() -> int:
    """SPEC 5's convention, no mask: 4 * B * H * S^2 * D."""
    return 4 * BATCH * HEADS * SEQ * SEQ * HEAD_DIM


def block_flops() -> int:
    """GEMMs and attention; LayerNorm, softmax, GELU and the adds are not counted (SPEC 15)."""
    return sum(gemm_flops(*s) for s in gemm_shapes().values()) + attention_flops()


def block_verdict(impl: dict, control: dict) -> dict:
    """SPEC 15, check 1. Each argument: {"max_abs", "rms", "nonfinite"} against the fp64 key."""
    reasons = []
    control_valid = (
        control["nonfinite"] == 0
        and control["max_abs"] <= CONTROL_MAX
        and control["rms"] <= CONTROL_RMS
    )
    if not control_valid:
        reasons.append("control outside 2^-5 (max) or 2^-9 (RMS), or not finite")
    if impl["nonfinite"]:
        reasons.append(f"{impl['nonfinite']} outputs are inf or NaN")
    if impl["max_abs"] > FACTOR * control["max_abs"]:
        reasons.append("largest error above twice the control's")
    if impl["rms"] > FACTOR * control["rms"]:
        reasons.append("RMS error above twice the control's")
    return {
        "valid": control_valid and not reasons,
        "control_valid": control_valid,
        "reasons": reasons,
    }


def is_pytorch_kernel(name: str) -> bool:
    """SPEC 15, check 3: a kernel PyTorch launched itself."""
    return any(marker in name for marker in PYTORCH_KERNEL_MARKERS)


def is_matrix_product_kernel(name: str) -> bool:
    """SPEC 15, amendment of 2026-12-13, check 2: a matrix-product kernel by its name."""
    lower = name.lower()
    return any(marker in lower for marker in MATRIX_PRODUCT_MARKERS)


def states_fp32_accumulation(name: str) -> bool:
    """SPEC 15, amendment of 2026-12-13, check 2: the name states an fp32 accumulator."""
    lower = name.lower()
    xmma = XMMA_TYPES.search(lower)
    if xmma:
        return xmma.group(1).endswith("f32")
    return SASS_FP32_ACCUMULATOR.search(lower) is not None


def fp32_accumulation_screen(kernels: list[dict]) -> dict:
    """SPEC 15, amendment of 2026-12-13, check 2, on one call's kernels (`kernels_of`): passes
    with no PyTorch kernel, every matrix-product kernel stating fp32 accumulation, and at least
    MIN_PRODUCT_LAUNCHES launches of them."""
    products = [k for k in kernels if is_matrix_product_kernel(k["name"])]
    launches = sum(int(k["launches"]) for k in products)
    pytorch = [k["name"] for k in kernels if is_pytorch_kernel(k["name"])]
    not_fp32 = [k["name"] for k in products if not states_fp32_accumulation(k["name"])]
    reasons = []
    if not kernels:
        reasons.append("no kernel listed")
    if pytorch:
        reasons.append(f"{len(pytorch)} of PyTorch's kernels in the call")
    if not_fp32:
        reasons.append(f"{len(not_fp32)} matrix-product kernels do not state fp32 accumulation")
    if launches < MIN_PRODUCT_LAUNCHES:
        reasons.append(f"{launches} launches of matrix-product kernels, fewer than four")
    return {
        "passed": not reasons,
        "product_kernels": [k["name"] for k in products],
        "product_launches": launches,
        "not_fp32": not_fp32,
        "pytorch_kernels": pytorch,
        "reasons": reasons,
    }


def percentile(sorted_ms: list[float], q: float) -> float:
    """Element at index floor(q * (n - 1) + 0.5) of the sorted times (SPEC 6)."""
    return sorted_ms[int(q * (len(sorted_ms) - 1) + 0.5)]


def timing_fields(ms: list[float]) -> dict[str, float | int]:
    """Median, p10, p25, p75, p90 (ms) and the call count, all by the index rule (TESTING T7.5)."""
    ordered = sorted(ms)
    names = (("median_ms", 0.5), ("p10_ms", 0.1), ("p25_ms", 0.25), ("p75_ms", 0.75))
    fields: dict[str, float | int] = {
        name: round(percentile(ordered, q), 6) for name, q in (*names, ("p90_ms", 0.9))
    }
    fields["iters"] = len(ordered)
    return fields


def shell(command: str) -> str:
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()


# --- The block in PyTorch -------------------------------------------------------------------------


def make_inputs(
    seed: int,
    *,
    batch: int = BATCH,
    seq: int = SEQ,
    heads: int = HEADS,
    head_dim: int = HEAD_DIM,
    ff: int = FF_DIM,
    dtype=None,
):
    """x and the weights of SPEC 15: drawn in fp32 on the CPU in a fixed order, rounded once to
    `dtype` (fp16 unless given). Weights in PyTorch's layouts: W is [out, in]."""
    import torch

    dtype = torch.float16 if dtype is None else dtype
    d = heads * head_dim
    gen = torch.Generator().manual_seed(seed)

    def normal(shape, mean: float = 0.0, std: float = 1.0):
        return torch.randn(shape, generator=gen) * std + mean

    x = normal((batch, seq, d))
    p = {"ln1_w": normal((d,), 1.0, 0.1), "ln1_b": normal((d,), 0.0, 0.1)}
    w_qkv = normal((3 * d, d), std=d**-0.5)
    w_qkv[: 2 * d] *= 2.0**0.5  # query and key rows: variance 2/in, scores of standard deviation 2
    p["w_qkv"] = w_qkv
    p["w_o"] = normal((d, d), std=d**-0.5)
    p["ln2_w"] = normal((d,), 1.0, 0.1)
    p["ln2_b"] = normal((d,), 0.0, 0.1)
    p["w_1"] = normal((ff, d), std=d**-0.5)
    p["w_2"] = normal((d, ff), std=ff**-0.5)
    return x.to(dtype), {name: w.to(dtype) for name, w in p.items()}


def make_x(seed: int):
    """An input of the benchmark's shape, N(0, 1), fp16 (the tests' own inputs, TESTING 13)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    return torch.randn((BATCH, SEQ, MODEL_DIM), generator=gen).half()


def make_qkv(seed: int):
    """q, k ~ N(0, 2) and v ~ N(0, 1), fp16 [B, H, S, D], as the block's attention sees them."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    shape = (BATCH, HEADS, SEQ, HEAD_DIM)
    q, k = (torch.randn(shape, generator=gen) * 2.0**0.5 for _ in range(2))
    v = torch.randn(shape, generator=gen)
    return q.half(), k.half(), v.half()


def block_forward(x, p: dict, heads: int = HEADS, parts: dict | None = None, product_dtype=None):
    """SPEC 15's pre-LayerNorm block. x: [B, S, d]. If `parts` is a dict, the block's
    intermediate tensors are put in it (the inputs of the timed parts). With `product_dtype`
    (SPEC 15, amendment of 2026-12-13), every matrix product takes its operands cast to that type
    and its result is cast back to x's type: the four linear layers, and the attention, whose two
    products and softmax then run in that type. Everything else keeps x's type."""
    import torch.nn.functional as F

    def linear(a, w):
        if product_dtype is None:
            return F.linear(a, w)
        return F.linear(a.to(product_dtype), w.to(product_dtype)).to(a.dtype)

    def attention(q, k, v):
        if product_dtype is None:
            return F.scaled_dot_product_attention(q, k, v)
        c = product_dtype
        return F.scaled_dot_product_attention(q.to(c), k.to(c), v.to(c)).to(q.dtype)

    bsz, seq, d = x.shape
    h = F.layer_norm(x, (d,), p["ln1_w"], p["ln1_b"], EPS)
    # Output features are [q | k | v], each H heads of D: view as [B, S, 3, H, D].
    qkv = linear(h, p["w_qkv"]).view(bsz, seq, 3, heads, d // heads)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # [B, H, S, D] each
    a = attention(q, k, v).transpose(1, 2).reshape(bsz, seq, d)
    x1 = x + linear(a, p["w_o"])
    h2 = F.layer_norm(x1, (d,), p["ln2_w"], p["ln2_b"], EPS)
    g = F.gelu(linear(h2, p["w_1"]))
    y = x1 + linear(g, p["w_2"])
    if parts is not None:
        parts.update(h=h, q=q, k=k, v=v, a=a, h2=h2, g=g)
    return y


def reference_block(x, p: dict):
    """The fp64 key: the same block on the upcast weights and input, one sequence at a time."""
    import torch

    p64 = {name: w.double() for name, w in p.items()}
    with torch.inference_mode():
        return torch.cat([block_forward(x[b : b + 1].double(), p64) for b in range(x.shape[0])])


def reference_attention(q, k, v):
    """The fp64 key of the attention part (SPEC 5), one batch at a time."""
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[b : b + 1].double(), k[b : b + 1].double(), v[b : b + 1].double()
                )
                for b in range(q.shape[0])
            ]
        )


def error_stats(y, ref) -> dict:
    """Largest and RMS error of y against the fp64 key (over the finite outputs) and the number
    of outputs that are inf or NaN."""
    import torch

    diff = y.double() - ref
    finite = torch.isfinite(diff)
    nonfinite = int((~finite).sum().item())
    diff = diff[finite]
    return {
        "max_abs": float(diff.abs().max().item()),
        "rms": float(diff.pow(2).mean().sqrt().item()),
        "nonfinite": nonfinite,
    }


def kernels_of(fn, torch) -> list[dict]:
    """The CUDA kernels (and copies) one call of `fn` runs, from the PyTorch profiler: name,
    launches and total time of that call in ms (SPEC 15, check 3)."""
    from torch.profiler import ProfilerActivity, profile

    warnings.filterwarnings("ignore", message="Warning: Profiler clears events")
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    found: dict[str, dict] = {}
    for event in prof.events():
        if event.device_type.name != "CUDA":
            continue
        entry = found.setdefault(event.name, {"name": event.name, "launches": 0, "total_ms": 0.0})
        entry["launches"] += 1
        entry["total_ms"] += (event.time_range.end - event.time_range.start) / 1000.0
    return [{**e, "total_ms": round(e["total_ms"], 4)} for e in found.values()]


def time_call(fn, stream, torch) -> list[float]:
    """SPEC 6 on `stream`: WARMUP untimed calls, then ITERS calls with one event pair each."""
    with torch.cuda.stream(stream):
        for _ in range(WARMUP):
            fn()
        stream.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
        stops = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
        for i in range(ITERS):
            starts[i].record(stream)
            fn()
            stops[i].record(stream)
        stream.synchronize()
    return [a.elapsed_time(b) for a, b in zip(starts, stops, strict=True)]


# --- TensorRT ---------------------------------------------------------------------------------


TRT_MESSAGES: list[str] = []  # TensorRT's warnings and errors of this process, in order


@functools.cache
def _trt_logger():
    """The process's one TensorRT logger (TensorRT keeps the first logger it is given and ignores
    later ones): prints warnings and errors and keeps them in TRT_MESSAGES."""
    import tensorrt_bindings as trt

    class Logger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, severity, msg):
            if int(severity) <= int(trt.ILogger.Severity.WARNING):
                line = f"{severity.name}: {msg}"
                TRT_MESSAGES.append(line[:400])
                print(f"[TensorRT] {line}", file=sys.stderr)

    return Logger()


class TrtRunner:
    """A deserialised engine with one execution context; device buffers are bound once."""

    def __init__(self, engine_path: Path):
        import tensorrt_bindings as trt

        self.trt = trt
        self.runtime = trt.Runtime(_trt_logger())
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialise {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"TensorRT could not create an execution context for {engine_path}")
        self.bound: dict = {}

    def io(self) -> list[tuple[str, str, str, tuple[int, ...]]]:
        """(name, input or output, data type, shape) of every input and output, in order."""
        out = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            is_input = self.engine.get_tensor_mode(name) == self.trt.TensorIOMode.INPUT
            dtype = self.engine.get_tensor_dtype(name).name
            out.append(
                (
                    name,
                    "input" if is_input else "output",
                    dtype,
                    tuple(self.engine.get_tensor_shape(name)),
                )
            )
        return out

    def bind(self, tensors: dict) -> None:
        """Bind contiguous fp16 CUDA tensors of the engine's shapes to its inputs and outputs."""
        import torch

        expected = {name: shape for name, _, _, shape in self.io()}
        if set(tensors) != set(expected):
            raise ValueError(f"engine tensors are {sorted(expected)}, got {sorted(tensors)}")
        for name, t in tensors.items():
            if not (t.is_cuda and t.is_contiguous() and t.dtype == torch.float16):
                raise ValueError(f"{name}: expected a contiguous fp16 CUDA tensor")
            if tuple(t.shape) != expected[name]:
                raise ValueError(f"{name}: shape {tuple(t.shape)}, engine {expected[name]}")
            if not self.context.set_tensor_address(name, t.data_ptr()):
                raise RuntimeError(f"TensorRT refused the address of {name}")
        self.bound = dict(tensors)  # keeps the buffers alive

    def execute(self, stream) -> None:
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("execute_async_v3 returned False")


class BlockCalls:
    """The two block implementations of SPEC 15 as callables on one stream."""

    def __init__(self, engine_path: Path, x, p: dict, stream):
        import torch

        self.x, self.p, self.stream = x, p, stream
        self.runner = TrtRunner(engine_path)
        self.y_trt = torch.empty_like(x)
        self.runner.bind({"x": x, "y": self.y_trt})

    def trt(self):
        self.runner.execute(self.stream)
        return self.y_trt

    def torch_eager(self):
        import torch

        with torch.cuda.stream(self.stream), torch.inference_mode():
            return block_forward(self.x, self.p)


@functools.cache
def _ck():
    """libck.so through py/ckernels.py (argument types declared there), loaded once."""
    sys.path.insert(0, str(ROOT / "py"))
    import ckernels

    return ckernels.lib()


def _ptr(t) -> ctypes.c_void_p:
    if not (t.is_cuda and t.is_contiguous()):
        raise ValueError("expected a contiguous CUDA tensor")
    return ctypes.c_void_p(t.data_ptr())


def _ck_status(name: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{name} returned {status}")


class AttentionCalls:
    """The attention part: TensorRT's attention engine, PyTorch's SDPA and the fused kernel of
    this repository (SPEC 5), on the same contiguous q, k, v."""

    def __init__(self, engine_path: Path, q, k, v, stream):
        import torch

        self.q, self.k, self.v, self.stream = q, k, v, stream
        self.runner = TrtRunner(engine_path)
        self.o_trt = torch.empty_like(q)
        self.o_ck = torch.empty_like(q)
        self.runner.bind({"q": q, "k": k, "v": v, "o": self.o_trt})

    def trt(self):
        self.runner.execute(self.stream)
        return self.o_trt

    def torch_sdpa(self):
        import torch
        import torch.nn.functional as F

        with torch.cuda.stream(self.stream), torch.inference_mode():
            return F.scaled_dot_product_attention(self.q, self.k, self.v)

    def ck_fused(self):
        status = _ck().ck_attention_fused_f16(
            _ptr(self.q), _ptr(self.k), _ptr(self.v), _ptr(self.o_ck),
            BATCH, HEADS, SEQ, 0, ctypes.c_void_p(self.stream.cuda_stream),
        )  # fmt: skip
        _ck_status("ck_attention_fused_f16", status)
        return self.o_ck


# --- build: ONNX export and engines -------------------------------------------------------------


def _block_module(p: dict, heads: int = HEADS, product_dtype=None):
    import torch

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, w in p.items():
                self.register_parameter(name, torch.nn.Parameter(w, requires_grad=False))

        def forward(self, x):
            weights = {name: getattr(self, name) for name in p}
            return block_forward(x, weights, heads=heads, product_dtype=product_dtype)

    return Block().eval()


def _attention_module():
    import torch
    import torch.nn.functional as F

    class Attention(torch.nn.Module):
        def forward(self, q, k, v):
            return F.scaled_dot_product_attention(q, k, v)

    return Attention().eval()


def export_onnx(module, args: tuple, path: Path, inputs: list[str], outputs: list[str]) -> None:
    """torch.onnx.export as SPEC 15 fixes it: the dynamo exporter, opset 18, weights inside."""
    import torch

    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=inputs,
        output_names=outputs,
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
    )


def product_types(onnx_path: Path) -> dict:
    """SPEC 15, amendment of 2026-12-13: the MatMul and Gemm nodes of an ONNX graph with the
    element types of their inputs and output (after ONNX shape inference), and the graph's input
    and output types. Types are ONNX's names: FLOAT, FLOAT16."""
    import onnx

    graph = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path))).graph
    name = onnx.TensorProto.DataType.Name
    types = {v.name: name(v.type.tensor_type.elem_type) for v in graph.value_info}
    types |= {v.name: name(v.type.tensor_type.elem_type) for v in (*graph.input, *graph.output)}
    types |= {t.name: name(t.data_type) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    types[node.output[0]] = name(attr.t.data_type)
    return {
        "inputs": {v.name: types[v.name] for v in graph.input},
        "outputs": {v.name: types[v.name] for v in graph.output},
        "products": [
            {
                "node": node.name,
                "op": node.op_type,
                "inputs": [types.get(i, "UNKNOWN") for i in node.input if i],
                "output": types.get(node.output[0], "UNKNOWN"),
            }
            for node in graph.node
            if node.op_type in ("MatMul", "Gemm")
        ],
    }


def _io_list(engine, trt) -> tuple[list[dict], list[dict]]:
    ins, outs = [], []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        item = {
            "name": name,
            "dtype": engine.get_tensor_dtype(name).name,
            "shape": list(engine.get_tensor_shape(name)),
        }
        (ins if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else outs).append(item)
    return ins, outs


def build_engine(name: str, onnx_path: Path, directory: Path | None = None) -> dict:
    """Parse the ONNX file into a strongly typed network and build the engine (SPEC 15) into
    `directory` (engine_dir() if not given), with TensorRT's warnings and errors of this build in
    the record's `log`."""
    first_message = len(TRT_MESSAGES)
    record = _build_engine(name, onnx_path, engine_dir() if directory is None else directory)
    record["log"] = TRT_MESSAGES[first_message:]
    return record


def _build_engine(name: str, onnx_path: Path, directory: Path) -> dict:
    """The record says what happened; a parser error or a failed build is `not completed`."""
    import onnx
    import tensorrt_bindings as trt

    logger = _trt_logger()
    graph = onnx.load(str(onnx_path))
    record: dict = {
        "status": "not completed",
        "tensorrt": trt.__version__,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_opset": [[o.domain, o.version] for o in graph.opset_import],
        "onnx_ops": dict(sorted(Counter(n.op_type for n in graph.graph.node).items())),
        "parser_errors": [],
    }
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    parsed = parser.parse_from_file(str(onnx_path))
    record["parser_errors"] = [str(parser.get_error(i)) for i in range(parser.num_errors)]
    if not parsed or record["parser_errors"]:
        return record
    record["network_layers"] = network.num_layers
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    record["builder_optimization_level"] = config.builder_optimization_level
    record["tf32"] = config.get_flag(trt.BuilderFlag.TF32)  # left at TensorRT's default
    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    record["build_s"] = round(time.perf_counter() - t0, 3)
    if plan is None:
        return record
    engine_path = directory / f"{name}.engine"
    with engine_path.open("wb") as f:
        f.write(plan)
    engine = trt.Runtime(logger).deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        return record
    inspector = engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    ins, outs = _io_list(engine, trt)
    record.update(
        status="ok",
        engine_bytes=engine_path.stat().st_size,
        engine_sha256=sha256_file(engine_path),
        inputs=ins,
        outputs=outs,
        layers=info.get("Layers", []),
    )
    return record


def _meta(command: list[str]) -> dict:
    import torch

    return {
        "command": " ".join(command),
        "git": os.environ.get("CK_GIT", "unknown"),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "driver": shell("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1"),
        "cuda": f"torch {torch.__version__}, CUDA {torch.version.cuda}",
    }


def _versions() -> dict:
    import onnx
    import onnxscript
    import tensorrt_bindings as trt
    import torch

    return {
        "tensorrt": trt.__version__,
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxscript": onnxscript.__version__,
        "python": sys.version.split()[0],
    }


def build(out: Path, command: list[str]) -> int:
    """Export the block and its attention, build both engines, write the build record."""
    directory = engine_dir()
    directory.mkdir(parents=True, exist_ok=True)
    result: dict = {"meta": {**_meta(command), **_versions()}, "status": "not completed"}
    result["meta"]["clocks_before"] = shell(CLOCK_QUERY)
    x, p = make_inputs(SEED)
    x, p = x.cuda(), {name: w.cuda() for name, w in p.items()}
    q, k, v = (t.cuda() for t in make_qkv(SEED))
    jobs = [
        ("block", _block_module(p), (x,), ["x"], ["y"]),
        ("attention", _attention_module(), (q, k, v), ["q", "k", "v"], ["o"]),
    ]
    engines = {}
    for name, module, args, inputs, outputs in jobs:
        onnx_path = directory / f"{name}.onnx"
        export_onnx(module, args, onnx_path, inputs, outputs)
        record = build_engine(name, onnx_path)
        engines[name] = record
        sidecar = {key: value for key, value in record.items() if key != "layers"}
        (directory / f"{name}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
        print(f"{name}: {record['status']}, parser errors {len(record['parser_errors'])}")
        if record["status"] != "ok":
            break  # SPEC 15 stop line: the error is the result
    result["engines"] = engines
    result["meta"]["clocks_after"] = shell(CLOCK_QUERY)
    if len(engines) == len(jobs) and all(e["status"] == "ok" for e in engines.values()):
        result["status"] = "ok"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}: status {result['status']}")
    return 0 if result["status"] == "ok" else 1


# --- run: checks and timing -----------------------------------------------------------------------


def _row(kernel: str, part: str, version: str, dtype: str, shape: str, ms: list[float]) -> dict:
    return {
        "kernel": kernel,
        "part": part,
        "version": version,
        "dtype": dtype,
        "shape": shape,
        **timing_fields(ms),
        "l2_flushed": False,
    }


def _gemm_check(a, b, c, k: int, fp16_out: bool, seed: int) -> tuple[bool, float]:
    """SPEC 4's bound on GEMM_SAMPLES sampled elements of C = A B (B stored [K, N]), plus the
    output rounding for an fp16 C (SPEC 15). Returns (pass, largest |C - ref|)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    rows = torch.randint(0, a.shape[0], (GEMM_SAMPLES,), generator=gen).tolist()
    cols = torch.randint(0, b.shape[1], (GEMM_SAMPLES,), generator=gen).tolist()
    gamma = 2.0 * k * 2.0**-22
    ok, worst = True, 0.0
    for i, j in zip(rows, cols, strict=True):
        ai, bj = a[i].double(), b[:, j].double()
        ref = float((ai * bj).sum())
        bound = gamma * float((ai.abs() * bj.abs()).sum())
        if fp16_out:
            bound += 2.0**-11 * (abs(ref) + bound)
        err = abs(float(c[i, j]) - ref)
        worst = max(worst, err)
        ok = ok and err <= bound
    return ok, worst


def run(out: Path, command: list[str]) -> int:
    import torch
    import torch.nn.functional as F

    build_record = json.loads((out.parent / "trt-block-build.json").read_text())
    if build_record.get("status") != "ok":
        raise SystemExit(f"{out.parent / 'trt-block-build.json'}: the engines were not built")
    directory = engine_dir()
    for name in ("block", "attention"):
        sidecar = json.loads((directory / f"{name}.json").read_text())
        if sidecar["engine_sha256"] != sha256_file(directory / f"{name}.engine"):
            raise SystemExit(f"{name}.engine differs from its record: build again")
        if sidecar["engine_sha256"] != build_record["engines"][name]["engine_sha256"]:
            raise SystemExit(f"{name}.engine is not the one in the build record: build again")

    clocks_before, events_before = shell(CLOCK_QUERY), shell(CLOCK_EVENT_QUERY)
    first_message = len(TRT_MESSAGES)
    stream = torch.cuda.Stream()
    x, p = make_inputs(SEED)
    x, p = x.cuda(), {name: w.cuda() for name, w in p.items()}
    torch.cuda.synchronize()
    rows: list[dict] = []
    timed: list[tuple[dict, object]] = []  # (row, callable), timed after every check

    # Block: TensorRT and PyTorch eager on the same input, against the fp64 key.
    block = BlockCalls(directory / "block.engine", x, p, stream)
    with torch.cuda.stream(stream):
        y_trt = block.trt().clone()
        y_torch = block.torch_eager()
    stream.synchronize()
    ref = reference_block(x, p)
    accuracy = {"trt": error_stats(y_trt, ref), "torch_eager": error_stats(y_torch, ref)}
    accuracy["verdict"] = block_verdict(accuracy["trt"], accuracy["torch_eager"])
    del ref, y_trt
    print(f"block check: {accuracy}")
    shape = f"{BATCH}x{SEQ}x{MODEL_DIM}"
    for version, fn, ok in (
        ("trt", block.trt, accuracy["verdict"]["valid"]),
        ("torch_eager", block.torch_eager, accuracy["verdict"]["control_valid"]),
    ):
        row = {"kernel": "block", "part": "block", "version": version, "dtype": "f16"}
        row |= {"shape": shape, "checked": ok, "max_abs_err": accuracy[version]["max_abs"]}
        timed.append((row, fn))

    # Parts, on the block's own tensors (fp16 forward once).
    parts: dict = {}
    with torch.cuda.stream(stream), torch.inference_mode():
        block_forward(x, p, parts=parts)
    stream.synchronize()

    q, k, v = (parts[n].contiguous() for n in ("q", "k", "v"))
    # PyTorch's streams do not wait for the default stream: finish its copies before `stream`
    # reads them (here and below).
    torch.cuda.synchronize()
    attn = AttentionCalls(directory / "attention.engine", q, k, v, stream)
    ref = reference_attention(q, k, v)
    for version, fn in (
        ("trt", attn.trt),
        ("torch_sdpa", attn.torch_sdpa),
        ("ck_fused", attn.ck_fused),
    ):
        with torch.cuda.stream(stream):
            o = fn().clone()
        stream.synchronize()
        diff = (o.double() - ref).abs()
        ok = bool(torch.isfinite(o).all()) and bool((diff <= 3e-3 + 3e-3 * ref.abs()).all())
        row = {"kernel": "attention", "part": "attention", "version": version, "dtype": "f16"}
        row |= {"shape": f"{BATCH}x{HEADS}x{SEQ}x{HEAD_DIM}", "checked": ok}
        row["max_abs_err"] = float(diff[torch.isfinite(diff)].max())
        timed.append((row, fn))
    del ref

    lib = _ck()
    activations = {"qkv": parts["h"], "proj": parts["a"], "fc1": parts["h2"], "fc2": parts["g"]}
    weights = {"qkv": "w_qkv", "proj": "w_o", "fc1": "w_1", "fc2": "w_2"}
    for gi, (gname, (m, n, kk)) in enumerate(gemm_shapes().items()):
        a = activations[gname].reshape(m, kk).contiguous()
        w = p[weights[gname]]  # [N, K]
        b = w.t().contiguous()  # [K, N]
        c32 = torch.empty((m, n), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()

        def ck_v4(a=a, b=b, c32=c32, m=m, n=n, kk=kk):
            st = lib.ck_gemm_f16f32(
                4, _ptr(a), _ptr(b), _ptr(c32), m, n, kk, ctypes.c_void_p(stream.cuda_stream)
            )
            _ck_status("ck_gemm_f16f32", st)
            return c32

        def torch_mm_f32(a=a, b=b):
            with torch.cuda.stream(stream), torch.inference_mode():
                return torch.mm(a, b, out_dtype=torch.float32)

        def torch_linear(a=a, w=w):
            with torch.cuda.stream(stream), torch.inference_mode():
                return F.linear(a, w)

        for version, fn, dtype in (
            ("ck_v4", ck_v4, "f16f32"),
            ("torch_mm_f32", torch_mm_f32, "f16f32"),
            ("torch_linear", torch_linear, "f16"),
        ):
            with torch.cuda.stream(stream):
                c = fn().clone()
            stream.synchronize()
            ok, worst = _gemm_check(a, b, c, kk, dtype == "f16", seed=SEED + 10 + gi)
            row = {"kernel": "gemm", "part": gname, "version": version, "dtype": dtype}
            row |= {"shape": f"{m}x{n}x{kk}", "checked": ok and bool(torch.isfinite(c).all())}
            row["max_abs_err"] = worst
            timed.append((row, fn))

    xl = x.reshape(TOKENS, MODEL_DIM)
    y_ln = torch.empty_like(xl)
    torch.cuda.synchronize()

    def ck_layernorm():
        st = lib.ck_layernorm_f16(
            _ptr(xl), _ptr(p["ln1_w"]), _ptr(p["ln1_b"]), _ptr(y_ln), TOKENS, MODEL_DIM,
            ctypes.c_float(EPS), ctypes.c_void_p(stream.cuda_stream),
        )  # fmt: skip
        _ck_status("ck_layernorm_f16", st)
        return y_ln

    def torch_layer_norm():
        with torch.cuda.stream(stream), torch.inference_mode():
            return F.layer_norm(xl, (MODEL_DIM,), p["ln1_w"], p["ln1_b"], EPS)

    ref = F.layer_norm(xl.double(), (MODEL_DIM,), p["ln1_w"].double(), p["ln1_b"].double(), EPS)
    for version, fn in (("ck_layernorm", ck_layernorm), ("torch_layer_norm", torch_layer_norm)):
        with torch.cuda.stream(stream):
            y = fn().clone()
        stream.synchronize()
        diff = (y.double() - ref).abs()
        ok = bool(torch.isfinite(y).all()) and bool((diff <= 2e-3 + 2e-3 * ref.abs()).all())
        row = {"kernel": "layernorm", "part": "ln1", "version": version, "dtype": "f16"}
        row |= {"shape": f"{TOKENS}x{MODEL_DIM}", "checked": ok, "max_abs_err": float(diff.max())}
        timed.append((row, fn))
    del ref
    torch.cuda.synchronize()

    # What each row runs (profiler), then the timing, every row the same way (SPEC 6).
    for row, fn in timed:
        with torch.cuda.stream(stream):
            row["kernels"] = kernels_of(fn, torch)
    for row, fn in timed:
        row.update(timing_fields(time_call(fn, stream, torch)))
        row["iters"] = ITERS
        row["l2_flushed"] = False
        median, checked = row["median_ms"], row["checked"]
        print(f"{row['part']:9} {row['version']:16} median {median:.4f} ms, checked {checked}")
        rows.append(row)

    # Derived figures: TFLOP/s and the speed as % of the part's PyTorch reference (SPEC 15).
    flops = {"block": block_flops(), "attention": attention_flops()}
    flops |= {g: gemm_flops(*s) for g, s in gemm_shapes().items()}
    reference = {"block": "torch_eager", "attention": "torch_sdpa", "ln1": "torch_layer_norm"}
    reference |= {g: "torch_mm_f32" for g in gemm_shapes()}
    for row in rows:
        if row["part"] in flops:
            row["tflops"] = round(flops[row["part"]] / (row["median_ms"] * 1e-3) / 1e12, 4)
        ref_row = next(
            r for r in rows if r["part"] == row["part"] and r["version"] == reference[row["part"]]
        )
        row["pct_torch"] = round(100.0 * ref_row["median_ms"] / row["median_ms"], 2)

    matmul = torch.backends.cuda.matmul
    meta = {**_meta(command), **_versions()}
    meta |= {
        "stream": "one non-default CUDA stream for every call (SPEC 15)",
        "fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "clocks_before": clocks_before,
        "clocks_after": shell(CLOCK_QUERY),
        "clock_events_before": events_before,
        "clock_events_after": shell(CLOCK_EVENT_QUERY),
        "engines": {
            name: {
                key: build_record["engines"][name][key]
                for key in ("onnx_sha256", "engine_sha256", "build_s")
            }
            for name in ("block", "attention")
        },
    }
    result = {"meta": meta, "status": "ok", "accuracy": accuracy, "rows": rows}
    result["trt_log"] = TRT_MESSAGES[first_message:]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")
    return 0 if all(row["checked"] for row in rows) else 1


# --- The second block engine: every product in fp32 (SPEC 15, amendment of 2026-12-13) ---------


F32ACC = "trt_f32acc"  # the engine's `version`


def build_f32acc(out: Path, command: list[str]) -> int:
    """Export the block with every product in fp32 (product_dtype=float32) and build its engine in
    engine_dir_f32acc(), as `build` builds the first engines; the record adds the graph's products
    and their types."""
    import torch

    directory = engine_dir_f32acc()
    directory.mkdir(parents=True, exist_ok=True)
    result: dict = {"meta": {**_meta(command), **_versions()}, "status": "not completed"}
    result["meta"]["clocks_before"] = shell(CLOCK_QUERY)
    x, p = make_inputs(SEED)
    x, p = x.cuda(), {name: w.cuda() for name, w in p.items()}
    onnx_path = directory / "block.onnx"
    export_onnx(_block_module(p, product_dtype=torch.float32), (x,), onnx_path, ["x"], ["y"])
    products = product_types(onnx_path)
    record = build_engine("block", onnx_path, directory)
    record["products"] = products
    sidecar = {key: value for key, value in record.items() if key != "layers"}
    (directory / "block.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    n_fp32 = sum(
        set(pr["inputs"]) == {"FLOAT"} and pr["output"] == "FLOAT" for pr in products["products"]
    )
    print(
        f"block (products in fp32): {record['status']}, parser errors "
        f"{len(record['parser_errors'])}, {n_fp32} of {len(products['products'])} products fp32"
    )
    result["engines"] = {"block": record}
    result["meta"]["clocks_after"] = shell(CLOCK_QUERY)
    if record["status"] == "ok":
        result["status"] = "ok"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}: status {result['status']}")
    return 0 if result["status"] == "ok" else 1


def run_f32acc(out: Path, command: list[str]) -> int:
    """Check and time the second block engine next to PyTorch eager in one process (SPEC 15,
    amendment of 2026-12-13): check 1 with the first engine's rule, the kernel screen, then SPEC 6's
    protocol on one non-default stream."""
    import torch

    build_path = out.parent / "trt-block-f32acc-build.json"
    build_record = json.loads(build_path.read_text())
    if build_record.get("status") != "ok":
        raise SystemExit(f"{build_path}: the engine was not built")
    directory = engine_dir_f32acc()
    engine_path = directory / "block.engine"
    sidecar = json.loads((directory / "block.json").read_text())
    if sidecar["engine_sha256"] != sha256_file(engine_path):
        raise SystemExit(f"{engine_path} differs from its record: build again")
    if sidecar["engine_sha256"] != build_record["engines"]["block"]["engine_sha256"]:
        raise SystemExit(f"{engine_path} is not the one in {build_path}: build again")

    clocks_before, events_before = shell(CLOCK_QUERY), shell(CLOCK_EVENT_QUERY)
    first_message = len(TRT_MESSAGES)
    stream = torch.cuda.Stream()
    x, p = make_inputs(SEED)
    x, p = x.cuda(), {name: w.cuda() for name, w in p.items()}
    torch.cuda.synchronize()

    # Check 1, as for the first engine: the engine and PyTorch eager against the fp64 key.
    block = BlockCalls(engine_path, x, p, stream)
    with torch.cuda.stream(stream):
        y_trt = block.trt().clone()
        y_torch = block.torch_eager()
    stream.synchronize()
    ref = reference_block(x, p)
    accuracy = {F32ACC: error_stats(y_trt, ref), "torch_eager": error_stats(y_torch, ref)}
    accuracy["verdict"] = block_verdict(accuracy[F32ACC], accuracy["torch_eager"])
    del ref, y_trt
    print(f"block check: {accuracy}")

    shape = f"{BATCH}x{SEQ}x{MODEL_DIM}"
    timed: list[tuple[dict, object]] = []
    for version, fn in ((F32ACC, block.trt), ("torch_eager", block.torch_eager)):
        row = {"kernel": "block", "part": "block", "version": version, "dtype": "f16"}
        row |= {"shape": shape, "max_abs_err": accuracy[version]["max_abs"]}
        timed.append((row, fn))
    torch.cuda.synchronize()

    # What each row runs (profiler), the screen of check 2, then the timing (SPEC 6).
    for row, fn in timed:
        with torch.cuda.stream(stream):
            row["kernels"] = kernels_of(fn, torch)
    engine_row, control_row = timed[0][0], timed[1][0]
    screen = fp32_accumulation_screen(engine_row["kernels"])
    print(f"kernel screen: {screen}")
    engine_row["accuracy_valid"] = accuracy["verdict"]["valid"]
    engine_row["checked"] = accuracy["verdict"]["valid"] and screen["passed"]
    control_row["checked"] = accuracy["verdict"]["control_valid"]
    rows: list[dict] = []
    for row, fn in timed:
        row.update(timing_fields(time_call(fn, stream, torch)))
        row["iters"] = ITERS
        row["l2_flushed"] = False
        median, checked = row["median_ms"], row["checked"]
        print(f"block     {row['version']:16} median {median:.4f} ms, checked {checked}")
        rows.append(row)
    for row in rows:
        row["tflops"] = round(block_flops() / (row["median_ms"] * 1e-3) / 1e12, 4)
        row["pct_torch"] = round(100.0 * control_row["median_ms"] / row["median_ms"], 2)

    engine = build_record["engines"]["block"]
    matmul = torch.backends.cuda.matmul
    meta = {**_meta(command), **_versions()}
    meta |= {
        "stream": "one non-default CUDA stream for every call (SPEC 15)",
        "fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "clocks_before": clocks_before,
        "clocks_after": shell(CLOCK_QUERY),
        "clock_events_before": events_before,
        "clock_events_after": shell(CLOCK_EVENT_QUERY),
        "engines": {"block": {k: engine[k] for k in ("onnx_sha256", "engine_sha256", "build_s")}},
        "tf32": engine.get("tf32"),
    }
    result = {"meta": meta, "status": "ok", "accuracy": accuracy, "screen": screen, "rows": rows}
    result["trt_log"] = TRT_MESSAGES[first_message:]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")
    return 0 if all(row["checked"] for row in rows) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("build", "run", "build-f32acc", "run-f32acc"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    command = ["python", "bench/trt_block.py", *(argv if argv is not None else sys.argv[1:])]
    steps = {"build": build, "run": run, "build-f32acc": build_f32acc, "run-f32acc": run_f32acc}
    return steps[args.step](args.out, command)


if __name__ == "__main__":
    sys.exit(main())
