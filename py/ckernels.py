"""ctypes binding of kernels/ck.h (SPEC 0) for the Python tests.

Pass PyTorch CUDA tensors; their data pointers go straight to the C API. The library is
build/libck.so unless CK_LIB names another path. Every call synchronises the current
stream afterwards, so a test sees the result and any launch error at once.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

CK_OK = 0
CK_ERR_INVALID = -1
CK_ERR_NOT_IMPLEMENTED = -2

GEMM_NAIVE, GEMM_SMEM_TILED, GEMM_REG_BLOCKED, GEMM_TENSOR_CORE = 1, 2, 3, 4

_ROOT = Path(__file__).resolve().parent.parent
_lib: ctypes.CDLL | None = None


class CkError(RuntimeError):
    """A C API call returned a non-zero status."""

    def __init__(self, name: str, status: int) -> None:
        super().__init__(f"{name} returned {status}")
        self.status = status


def lib() -> ctypes.CDLL:
    """Load libck.so once and declare the argument types of every function."""
    global _lib
    if _lib is not None:
        return _lib
    path = os.environ.get("CK_LIB", str(_ROOT / "build" / "libck.so"))
    handle = ctypes.CDLL(path)
    p, i, i64, f, sz = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_size_t,
    )
    signatures = {
        "ck_reduce_sum_f32_workspace_bytes": ([i64], sz),
        "ck_reduce_sum_f32": ([p, i64, p, p, sz, p], i),
        "ck_softmax_rows_f32": ([p, p, i, i, p], i),
        "ck_softmax_rows_f16": ([p, p, i, i, p], i),
        "ck_softmax_long_workspace_bytes": ([i, i], sz),
        "ck_softmax_long_f32": ([p, p, i, i, p, sz, p], i),
        "ck_softmax_long_f16": ([p, p, i, i, p, sz, p], i),
        "ck_layernorm_f32": ([p, p, p, p, i, i, f, p], i),
        "ck_layernorm_f16": ([p, p, p, p, i, i, f, p], i),
        "ck_gemm_f16f32": ([i, p, p, p, i, i, i, p], i),
        "ck_attention_naive_workspace_bytes": ([i, i, i], sz),
        "ck_attention_naive_f16": ([p, p, p, p, i, i, i, i, p, p], i),
        "ck_attention_fused_f16": ([p, p, p, p, i, i, i, i, p], i),
    }
    for name, (args, res) in signatures.items():
        fn = getattr(handle, name)
        fn.argtypes, fn.restype = args, res
    _lib = handle
    return handle


def _stream():
    import torch

    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _call(name: str, *args) -> None:
    import torch

    status = getattr(lib(), name)(*args)
    torch.cuda.current_stream().synchronize()
    if status != CK_OK:
        raise CkError(name, status)


def _ptr(t) -> ctypes.c_void_p:
    if not (t.is_cuda and t.is_contiguous()):
        raise ValueError("expected a contiguous CUDA tensor")
    return ctypes.c_void_p(t.data_ptr())


def reduce_sum_f32(x):
    """SPEC 1. x: 1-D float32 CUDA tensor. Returns a 1-element float32 tensor."""
    import torch

    n = x.numel()
    out = torch.empty(1, dtype=torch.float32, device=x.device)
    nbytes = lib().ck_reduce_sum_f32_workspace_bytes(n)
    ws = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=x.device)
    _call("ck_reduce_sum_f32", _ptr(x), n, _ptr(out), _ptr(ws), nbytes, _stream())
    return out


def softmax_rows(x):
    """SPEC 2. x: 2-D float32 or float16 CUDA tensor. Returns y of the same dtype."""
    import torch

    y = torch.empty_like(x)
    name = {torch.float32: "ck_softmax_rows_f32", torch.float16: "ck_softmax_rows_f16"}[x.dtype]
    _call(name, _ptr(x), _ptr(y), x.shape[0], x.shape[1], _stream())
    return y


def softmax_long(x):
    """SPEC 14. x: 2-D float32 or float16 CUDA tensor (long rows). Returns y, same dtype."""
    import torch

    rows, cols = x.shape
    y = torch.empty_like(x)
    nbytes = lib().ck_softmax_long_workspace_bytes(rows, cols)
    ws = torch.empty(max(nbytes, 1), dtype=torch.uint8, device=x.device)
    name = {torch.float32: "ck_softmax_long_f32", torch.float16: "ck_softmax_long_f16"}[x.dtype]
    _call(name, _ptr(x), _ptr(y), rows, cols, _ptr(ws), nbytes, _stream())
    return y


def layernorm(x, gamma, beta, eps: float = 1e-5):
    """SPEC 3. x: 2-D, gamma and beta: 1-D, all float32 or all float16."""
    import torch

    y = torch.empty_like(x)
    name = {torch.float32: "ck_layernorm_f32", torch.float16: "ck_layernorm_f16"}[x.dtype]
    _call(
        name,
        _ptr(x),
        _ptr(gamma),
        _ptr(beta),
        _ptr(y),
        x.shape[0],
        x.shape[1],
        ctypes.c_float(eps),
        _stream(),
    )
    return y


def gemm(version: int, a, b):
    """SPEC 4. a: M x K float16, b: K x N float16. Returns M x N float32."""
    import torch

    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    _call("ck_gemm_f16f32", version, _ptr(a), _ptr(b), _ptr(c), m, n, k, _stream())
    return c


def attention(q, k, v, causal: bool, fused: bool = True):
    """SPEC 5. q, k, v: [B, H, S, 64] float16. Returns o of the same shape."""
    import torch

    bsz, heads, seq, _ = q.shape
    o = torch.empty_like(q)
    if fused:
        _call(
            "ck_attention_fused_f16",
            _ptr(q),
            _ptr(k),
            _ptr(v),
            _ptr(o),
            bsz,
            heads,
            seq,
            int(causal),
            _stream(),
        )
    else:
        nbytes = lib().ck_attention_naive_workspace_bytes(bsz, heads, seq)
        ws = torch.empty(max(nbytes // 4, 1), dtype=torch.float32, device=q.device)
        _call(
            "ck_attention_naive_f16",
            _ptr(q),
            _ptr(k),
            _ptr(v),
            _ptr(o),
            bsz,
            heads,
            seq,
            int(causal),
            _ptr(ws),
            _stream(),
        )
    return o
