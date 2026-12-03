"""T1.7 (TESTING 1): the reduction against torch.sum on fp64. Needs a GPU and build/libck.so."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("n", [1, 1025, 1_000_003])
def test_uniform_against_torch_sum(n):
    gen = torch.Generator().manual_seed(1007)  # seed 1000*n + m with n = 1, m = 7
    x = (torch.rand(n, generator=gen) * 2 - 1).to("cuda")  # uniform in [-1, 1), fp32
    got = ckernels.reduce_sum_f32(x).item()
    ref = torch.sum(x.double()).item()
    bound = 1e-5 * x.abs().double().sum().item() + 1e-30
    assert abs(got - ref) <= bound
