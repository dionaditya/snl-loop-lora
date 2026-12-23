"""Small-block fast path for the gated-delta linear attention layers.

FLA's ``chunk_gated_delta_rule`` pads every sequence to a multiple of 64 and
launches one heavy Triton kernel per call.  During speculative verification
the block is only 2..17 tokens, so padding wastes most of the work on a V100
(measured ~36 ms of a 102 ms L=9 forward).  For short blocks we route to
FLA's ``fused_recurrent_gated_delta_rule``, which supports arbitrary T in one
kernel and matches the same recurrence.  Long prefill still uses the chunk
kernel.  The patch is idempotent and applied at model load time.
"""
from __future__ import annotations

import torch

_ORIGINAL = None


def patch_linear_attention(model: torch.nn.Module, *, max_short_tokens: int = 48) -> int:
    global _ORIGINAL
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    except Exception:
        return 0
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    except Exception:
        return 0
    if _ORIGINAL is None:
        _ORIGINAL = hf.torch_chunk_gated_delta_rule
    original = _ORIGINAL

    def fast_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None,
                   output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        # Only shortcut the single-sequence short-block case; anything unusual
        # (cu_seqlens, long prefill) goes through the stock kernel.
        if (query.ndim == 4 and query.shape[0] == 1
                and query.shape[1] <= max_short_tokens
                and kwargs.get("cu_seqlens") is None):
            out, state = fused_recurrent_gated_delta_rule(
                q=query, k=key, v=value, g=g, beta=beta,
                scale=query.shape[-1] ** -0.5,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            return out.to(query.dtype), state
        return original(query, key, value, g, beta, chunk_size=chunk_size,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)

    hf.torch_chunk_gated_delta_rule = fast_chunk
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ == "Qwen3_5GatedDeltaNet":
            patched += 1
    return patched
