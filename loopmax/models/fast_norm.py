"""Fused RMSNorm patch for SenseNova/Qwen3.5 inference on CUDA.

The remote stack calls a multi-op Python RMSNorm (float cast, pow, mean,
rsqrt, mul, cast) for every norm in every layer-execution.  PyTorch's fused
``F.rms_norm`` implements the same math in one kernel; this saves hundreds of
launches per token.  Set ``SNL_FAST_NORM=0`` to keep the original path.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_PATCHED = False


def _fast_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    # Qwen3_5RMSNorm stores a zero-centred weight: output = rmsnorm(x) * (1 + w)
    return F.rms_norm(x, (x.shape[-1],), weight=(1.0 + self.weight), eps=self.eps)


def patch_rmsnorm(model: torch.nn.Module, *, enabled: bool = True) -> int:
    global _PATCHED
    if not enabled or os.environ.get("SNL_FAST_NORM", "1") == "0":
        return 0
    patched = 0
    seen = set()
    for module in model.modules():
        cls = module.__class__
        if cls.__name__ == "Qwen3_5RMSNorm" and cls not in seen:
            seen.add(cls)
            cls.forward = _fast_rmsnorm_forward  # type: ignore[assignment]
            patched += 1
    return patched
