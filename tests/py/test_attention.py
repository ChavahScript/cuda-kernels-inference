"""T5.5 (TESTING 5): both attention kernels against F.scaled_dot_product_attention on fp64."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped
F = torch.nn.functional

pytestmark = pytest.mark.gpu

SHAPES = [(2, 4, 128), (1, 3, 200), (2, 8, 1000)]


@pytest.mark.parametrize("fused", [False, True], ids=["naive", "fused"])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("shape", SHAPES)
def test_against_torch_sdpa(shape, causal, fused):
    b, h, s = shape
    gen = torch.Generator().manual_seed(5005)
    q, k, v = (
        torch.randn((b, h, s, 64), generator=gen).to(torch.float16).to("cuda") for _ in range(3)
    )
    got = ckernels.attention(q, k, v, causal, fused=fused).double()
    ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=causal)
    torch_fp16 = F.scaled_dot_product_attention(q, k, v, is_causal=causal).double()
    print(
        f"max error {shape} causal={causal}: ours {(got - ref).abs().max().item():.2e}, "
        f"PyTorch fp16 {(torch_fp16 - ref).abs().max().item():.2e}"
    )
    assert torch.all((got - ref).abs() <= 3e-3 + 3e-3 * ref.abs())
