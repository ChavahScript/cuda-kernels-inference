"""T4.6 (TESTING 4): every GEMM version against A.double() @ B.double()."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped

pytestmark = pytest.mark.gpu

SHAPES = [(127, 129, 255), (513, 257, 1023)]


@pytest.mark.parametrize("version", [1, 2, 3, 4])
@pytest.mark.parametrize("shape", SHAPES)
def test_against_fp64_product(shape, version):
    m, n, k = shape
    gen = torch.Generator().manual_seed(4006)
    a = (torch.rand((m, k), generator=gen) * 2 - 1).to(torch.float16).to("cuda")
    b = (torch.rand((k, n), generator=gen) * 2 - 1).to(torch.float16).to("cuda")
    got = ckernels.gemm(version, a, b).double()
    ref = a.double() @ b.double()
    bound = 2 * k * 2**-22 * (a.double().abs() @ b.double().abs())  # SPEC 4
    assert torch.all((got - ref).abs() <= bound)
