"""T3.5 (TESTING 3): fp32 and fp16 LayerNorm against F.layer_norm on fp64 inputs."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped
F = torch.nn.functional

pytestmark = pytest.mark.gpu

SHAPES = [(128, 768), (64, 4097)]
EPS = 1e-5
# (atol, rtol) from SPEC 3: fp32 normal 1e-4 / 1e-4, fp32 offset 5e-3 / 1e-3, fp16 2e-3 / 2e-3.
TOLERANCE = {
    (torch.float32, "normal"): (1e-4, 1e-4),
    (torch.float32, "offset"): (5e-3, 1e-3),
    (torch.float16, "normal"): (2e-3, 2e-3),
    (torch.float16, "offset"): (2e-3, 2e-3),
}


@pytest.mark.parametrize("kind", ["normal", "offset"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
def test_against_torch_layer_norm(shape, dtype, kind):
    gen = torch.Generator().manual_seed(3005)
    shift = 0.0 if kind == "normal" else (1000.0 if dtype == torch.float32 else 100.0)
    x = (shift + torch.randn(shape, generator=gen)).to(dtype).to("cuda")
    gamma = (1 + 0.1 * torch.randn(shape[1], generator=gen)).to(dtype).to("cuda")
    beta = (0.1 * torch.randn(shape[1], generator=gen)).to(dtype).to("cuda")
    got = ckernels.layernorm(x, gamma, beta, EPS).double()
    ref = F.layer_norm(x.double(), (shape[1],), gamma.double(), beta.double(), EPS)
    atol, rtol = TOLERANCE[(dtype, kind)]
    assert torch.all((got - ref).abs() <= atol + rtol * ref.abs())
