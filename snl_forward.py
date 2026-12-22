"""Segment-checkpointed forward for the SenseNova-Loop text backbone.

The stock path (transformers `GradientCheckpointingLayer`) stores the input of
every decoder-layer *execution*.  The looped block executes 24 physical layers
twice, so at 32k tokens that is 48 x (2 streams x 4096) x 2 bytes ≈ 26 GB of
saved activations -- more than an RTX 4090 has free once the 4-bit base model
is loaded.

A checkpointed segment stores only its own input.  Grouping the execution
plan into 4 segments ([0..start), loop pass 1, loop pass 2, [end..num_layers))
reduces the saved activation to ~1.6 GB at 32k with *the same* recompute cost
(one extra forward pass through the whole stack), because per-layer
checkpointing already recomputes every layer once.

The forward below mirrors `SenseNovaLoopTextModel.forward` (transformers
5.18.0) for the training case: no cache, no attention capture, single sequence.
`tests/test_segment_forward.py` checks logits parity against the stock forward.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _checkpoint(fn, *args, offload: bool = False, **kwargs):
    if offload:
        from torch.autograd.graph import save_on_cpu
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        with save_on_cpu(pin_memory=torch.cuda.is_available(), device_type=device_type):
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, **kwargs)
    return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, **kwargs)


def segments_from_plan(plan: Sequence[int], max_layers: int = 8) -> List[Tuple[int, int]]:
    """Split the execution plan into checkpoint segments of <= max_layers.

    A checkpointed segment stores only its own input; inside the segment the
    layers run without per-layer checkpointing, so the backward replay
    materialises that segment's activations transiently.  Peak memory is
    therefore  saved_segments x input_size  +  one segment's activations.

    max_layers=8 on the 9B plan (56 layer-executions, 2-stream mHC inputs of
    8192 fp16 values/token) at 32k: 7 segments x 0.54 GB saved + ~4.3 GB peak
    replay -- about 8 GB, vs 28 GB for per-layer checkpointing.
    """
    max_layers = max(1, int(max_layers))
    segs: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, len(plan) + 1):
        if i - start >= max_layers:
            segs.append((start, i))
            start = i
    if start < len(plan):
        segs.append((start, len(plan)))
    return segs


def build_masks(lm, inputs_embeds: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """Reproduce the mask dict the stock text-model forward builds."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    text_positions = torch.arange(
        inputs_embeds.shape[1], device=inputs_embeds.device
    ).unsqueeze(0)
    mask_args = dict(
        config=lm._loop_cache_config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=text_positions,
    )
    return {
        "full_attention": hf.create_causal_mask(**mask_args),
        "linear_attention": hf.create_recurrent_attention_mask(**mask_args),
    }


def forward_hidden(
    lm,
    input_ids: torch.Tensor,
    *,
    segment_checkpoint: bool = True,
    segment_layers: int = 8,
    segment_offload: bool = False,
    return_masks: bool = False,
):
    """Run the text backbone and return the final (post-norm) hidden states.

    input_ids: (B, L) long, B must be 1 (the trainer runs one sample at a time).
    Returns (hidden (B, L, H), segments) if return_masks else hidden.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("segment forward expects batch size 1")
    inputs_embeds = lm.embed_tokens(input_ids)
    B, L, _ = inputs_embeds.shape

    plan = list(lm._loop_plan)
    layer_types = lm.config.layer_types

    # text positions + mRoPE positions (4, B, L): text, t, h, w
    pos = torch.arange(L, device=input_ids.device)
    text_positions = pos.unsqueeze(0)  # (1, L)
    position_ids = pos.view(1, 1, -1).expand(3, B, -1)  # (3, B, L): t,h,w == text
    # the stock forward builds position_ids as (4,B,L) = [text, t, h, w] then
    # passes positions [1:] (3,B,L) to rotary_emb and text positions alone to
    # the layers.  Match that exactly.
    full_positions = torch.cat([text_positions.unsqueeze(0), position_ids], dim=0)
    text_pos = full_positions[0]
    rope_pos = full_positions[1:]
    position_embeddings = lm.rotary_emb(inputs_embeds, rope_pos)

    masks = build_masks(lm, inputs_embeds, attention_mask=None)

    segments = segments_from_plan(plan, segment_layers) if segment_checkpoint else [(0, len(plan))]
    hidden = inputs_embeds

    for seg_idx, (a, b) in enumerate(segments):
        physicals = plan[a:b]
        types = [layer_types[p] for p in physicals]

        if segment_checkpoint:
            def run_seg(h, _physicals=physicals, _types=types):
                out = h
                for phys, ltype in zip(_physicals, _types):
                    out = lm.layers[phys](
                        out,
                        position_embeddings=position_embeddings,
                        attention_mask=masks[ltype],
                        position_ids=text_pos,
                        past_key_values=None,
                        use_cache=False,
                    )
                return out

            hidden = _checkpoint(run_seg, hidden, offload=segment_offload)
        else:
            for phys, ltype in zip(physicals, types):
                hidden = lm.layers[phys](
                    hidden,
                    position_embeddings=position_embeddings,
                    attention_mask=masks[ltype],
                    position_ids=text_pos,
                    past_key_values=None,
                    use_cache=False,
                )

    hidden = lm.norm(hidden)
    if return_masks:
        return hidden, segments
    return hidden


def segment_report(plan: Sequence[int], max_layers: int = 8) -> str:
    segs = segments_from_plan(plan, max_layers)
    return ", ".join(f"[{a}:{b}]x{b-a}" for a, b in segs)
