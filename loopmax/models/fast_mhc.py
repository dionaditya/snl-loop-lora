"""Fast inference path for SenseNova's dual-stream mHC routers.

The remote ``MHCRouter`` implements 20 iterations of log-space Sinkhorn on a
2x2 matrix with explicit Python-loop ``logsumexp`` calls.  On a decoder that
executes the looped block twice there are 96 router calls per token, each
launching ~80 tiny kernels; that dominates token latency (~440 ms/token on a
V100, while the 9B GEMMs take ~35 ms).

For ``streams == 2`` the Sinkhorn limit has a closed form: every 2x2 doubly
stochastic matrix is ``[[a, 1-a], [1-a, a]]`` and the Sinkhorn cross-ratio is
invariant, so

    logit(a) = 0.5 * (l00 + l11 - l01 - l10),   a = sigmoid(logit(a)).

This yields the exact Sinkhorn fixed point (the 20-iteration loop differs
only by its unconverged residual; set ``SNL_FAST_MHC=0`` to keep the original
loop for reference runs).  ``fixed_identity`` and ``streams != 2`` support
the original formula.  Both target-only and speculative paths share the
patched router class, so equivalence tests compare identical routers.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _sinkhorn_loop(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    logits = logits.float()
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


def _fast_forward(self, residual):
    if self.weight.dtype != torch.float32 or self.bias.dtype != torch.float32:
        raise RuntimeError("mHC routers require FP32 parameters; configure FSDP per-module precision")
    from contextlib import nullcontext

    ac = (torch.autocast(device_type=residual.device.type, enabled=False)
          if residual.device.type in ("cuda", "cpu") else nullcontext())
    with ac:
        flat = residual.flatten(-2).float()
        if residual.device.type == "cuda":
            normalized = F.rms_norm(flat, (flat.shape[-1],), weight=None, eps=1e-6)
        else:
            normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
        logits = F.linear(normalized, self.weight, self.bias)
        streams = self.streams
        pre = logits[..., :streams].sigmoid()
        post = 2 * logits[..., streams:2 * streams].sigmoid()
        if self.fixed_identity:
            mix = torch.eye(streams, device=flat.device, dtype=torch.float32).expand(
                *flat.shape[:-1], streams, streams
            )
        elif streams == 2:
            l = logits[..., 2 * streams:].unflatten(-1, (2, 2))
            la = 0.5 * (l[..., 0, 0] + l[..., 1, 1] - l[..., 0, 1] - l[..., 1, 0])
            a = torch.sigmoid(la)
            one_minus = 1.0 - a
            mix = torch.stack(
                (torch.stack((a, one_minus), dim=-1),
                 torch.stack((one_minus, a), dim=-1)),
                dim=-2,
            )
        else:
            mix = _sinkhorn_loop(logits[..., 2 * streams:].unflatten(-1, (streams, streams)),
                                 self.iterations)
        branch = torch.matmul(pre.to(residual.dtype).unsqueeze(-2), residual).squeeze(-2)
        if self.pre_scale != 1.0:
            branch = branch * self.pre_scale
    return branch, post, mix


def patch_mhc_modules(model: torch.nn.Module, *, enabled: bool = True) -> int:
    """Replace the class forward of every MHCRouter in ``model`` with fast path."""
    if not enabled or os.environ.get("SNL_FAST_MHC", "1") == "0":
        return 0
    patched = 0
    seen = set()
    for module in model.modules():
        cls = module.__class__
        if cls.__name__ != "MHCRouter" or cls in seen:
            continue
        seen.add(cls)
        cls.forward = _fast_forward  # type: ignore[assignment]
        patched += 1
    return patched
