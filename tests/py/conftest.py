"""Shared pytest set-up. Tests marked `gpu` skip when torch, CUDA or libck.so is missing."""

from __future__ import annotations

import pytest


def _gpu_ready() -> str | None:
    try:
        import torch
    except ImportError:
        return "torch is not installed (uv sync --group gpu)"
    if not torch.cuda.is_available():
        return "no CUDA device"
    try:
        import ckernels

        ckernels.lib()
    except OSError as exc:
        return f"libck.so not loadable: {exc}"
    return None


def pytest_collection_modifyitems(config, items):
    gpu_items = [item for item in items if "gpu" in item.keywords]
    if not gpu_items:
        return
    reason = _gpu_ready()
    if reason is None:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in gpu_items:
        item.add_marker(skip)
