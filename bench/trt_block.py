"""SPEC 15: a transformer block in TensorRT, PyTorch and this repository's kernels.

Stub: the constants of SPEC 15 and the functions TESTING 13 calls, not written yet.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCH, SEQ, HEADS, HEAD_DIM, FF_DIM = 4, 2048, 16, 64, 8192
MODEL_DIM = HEADS * HEAD_DIM
SEED = 1700


def _todo(*_args, **_kwargs):
    raise NotImplementedError("SPEC 15: bench/trt_block.py is not written yet")


engine_dir = sha256_file = gemm_shapes = gemm_flops = attention_flops = block_flops = _todo
block_verdict = is_pytorch_kernel = timing_fields = _todo
make_inputs = make_x = make_qkv = block_forward = reference_block = reference_attention = _todo
error_stats = kernels_of = BlockCalls = AttentionCalls = _todo
