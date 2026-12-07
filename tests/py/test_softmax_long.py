"""T12.8 (TESTING 12): the long-row softmax of SPEC 14 against torch.softmax on fp64 inputs."""

from __future__ import annotations

import ckernels
import pytest

torch = pytest.importorskip("torch")  # the `gpu` group: absent in CI, then skipped

pytestmark = pytest.mark.gpu

SHAPES = [(3, 32769), (2, 1048577)]
CHUNK = 4096  # SPEC 14: columns per block
SEED = 12008  # T12.8


def tolerance(dtype) -> tuple[float, float]:
    """(atol, rtol) of SPEC 14: fp32 1e-30 / 1e-5, fp16 2^-24 / 2e-3."""
    return (1e-30, 1e-5) if dtype == torch.float32 else (2**-24, 2e-3)


def row_sum_tolerance(dtype, cols: int) -> float:
    """SPEC 14: fp32 1e-5; fp16 2^-11 + cols * 2^-25 + 1e-5."""
    return 1e-5 if dtype == torch.float32 else 2**-11 + cols * 2**-25 + 1e-5


def make_input(kind: str, shape: tuple[int, int], dtype, gen):
    """SPEC 14 inputs `normal` and `offset`, rounded once to the final dtype."""
    x = torch.randn(shape, generator=gen, dtype=torch.float64)
    if kind == "offset":  # whole rows far above 0 (even rows) or far below (odd rows)
        shift, scale = (1e4, 1.0) if dtype == torch.float32 else (3e4, 1e3)
        sign = 1.0 - 2.0 * (torch.arange(shape[0], dtype=torch.float64) % 2)
        x = x * scale + sign[:, None] * shift
    return x.to(dtype)


@pytest.mark.parametrize("kind", ["normal", "offset"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["f32", "f16"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_against_torch_softmax(shape, dtype, kind):
    gen = torch.Generator().manual_seed(SEED)
    x = make_input(kind, shape, dtype, gen).to("cuda")
    got = ckernels.softmax_long(x).double()
    ref = torch.softmax(x.double(), dim=-1)  # the same fp32/fp16 values, upcast
    own = torch.softmax(x, dim=-1).double()  # PyTorch's own result at this dtype, not checked
    print(
        f"largest error {kind} {shape} {dtype}: ours {(got - ref).abs().max().item():.2e}, "
        f"PyTorch {(own - ref).abs().max().item():.2e}"
    )
    atol, rtol = tolerance(dtype)
    assert torch.all((got - ref).abs() <= atol + rtol * ref.abs())
    assert torch.all((got.sum(dim=-1) - 1).abs() <= row_sum_tolerance(dtype, shape[1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["f32", "f16"])
def test_masked_entries_are_exactly_zero(dtype):
    rows, cols = 2, 1048577
    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn((rows, cols), generator=gen)
    x[torch.rand(x.shape, generator=gen) < 0.5] = float("-inf")
    x[:, :CHUNK] = float("-inf")  # the whole first chunk
    x[:, (cols - 1) // CHUNK * CHUNK :] = float("-inf")  # the whole last chunk
    x[:, CHUNK] = 0.0  # every row keeps a finite entry
    x = x.to(dtype).to("cuda")
    got = ckernels.softmax_long(x)
    assert torch.all(got[torch.isinf(x)] == 0)
    ref = torch.softmax(x.double(), dim=-1)
    atol, rtol = tolerance(dtype)
    assert torch.all((got.double() - ref).abs() <= atol + rtol * ref.abs())
