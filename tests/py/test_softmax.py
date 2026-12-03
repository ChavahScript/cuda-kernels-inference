"""T2.5 (TESTING 2): fp32 and fp16 softmax against torch.softmax on fp64 inputs."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped

pytestmark = pytest.mark.gpu

SHAPES = [(3, 1000), (64, 4097), (2, 65536)]
# (atol, rtol) from SPEC 2: fp32 1e-6 / 1e-5, fp16 1e-4 / 2e-3.
TOLERANCE = {torch.float32: (1e-6, 1e-5), torch.float16: (1e-4, 2e-3)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_against_torch_softmax(shape, dtype):
    gen = torch.Generator().manual_seed(2005)
    x = torch.randn(shape, generator=gen).to(dtype).to("cuda")
    got = ckernels.softmax_rows(x).double()
    ref = torch.softmax(x.double(), dim=-1)  # the same fp16/fp32 values, upcast
    atol, rtol = TOLERANCE[dtype]
    assert torch.all((got - ref).abs() <= atol + rtol * ref.abs())
    row_sums = got.sum(dim=-1)
    sum_tol = 1e-5 if dtype == torch.float32 else shape[1] * 2**-11 + 1e-3
    assert torch.all((row_sums - 1).abs() <= sum_tol)


def test_masked_entries_are_exactly_zero():
    gen = torch.Generator().manual_seed(2006)
    x = torch.randn((64, 4097), generator=gen)
    x[torch.rand(x.shape, generator=gen) < 0.5] = float("-inf")
    x[:, 0] = 0.0  # every row keeps one finite entry
    x = x.to("cuda")
    got = ckernels.softmax_rows(x)
    assert torch.all(got[torch.isinf(x)] == 0)
