"""Load a target + draft head once and generate with the target's chat template.

LoopMax-compatible API with the SenseNova-Loop-9B profile and
``SenseNovaLoopDecoder`` registered in ``DECODER_REGISTRY``.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch

from ..models.profiles import (HUGINN_MODEL, PROFILES, SENSENOVA_MODEL,
                               TargetProfile, load_model, load_tokenizer,
                               resolve_snapshot)
from .checkpoint import load_drafter, read_config


def _resolve_decoder_class(profile: TargetProfile):
    if profile.architecture == "sensenova_loop":
        from .sensenova import SenseNovaLoopDecoder
        return SenseNovaLoopDecoder
    if profile.model_id == HUGINN_MODEL:
        from .huginn import HuginnDecoder  # type: ignore
        return HuginnDecoder
    from .ouro import OuroDecoder  # type: ignore
    return OuroDecoder


class LoopMax:
    """High-level facade: ``LoopMax.from_pretrained(checkpoint=...)``."""

    def __init__(self, decoder, tokenizer, eos_token_ids, profile: TargetProfile):
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.eos_token_ids = set(int(x) for x in eos_token_ids)
        self.profile = profile

    @classmethod
    def from_pretrained(cls, model: Optional[str] = None, checkpoint: Optional[str] = None, *,
                        model_path: Optional[str] = None, device: str = "cuda",
                        gamma: int = 4, shallow_depth: Optional[int] = None,
                        dtype: torch.dtype = torch.bfloat16,
                        token: Optional[str] = None,
                        require_cuda: bool = False) -> "LoopMax":
        """Open a draft head (Hub ID, export or training run), optionally checking target ID."""
        if checkpoint is None:
            raise ValueError("Pass a drafter with checkpoint=...")
        if model is not None and model not in PROFILES:
            raise ValueError(f"Unknown target model: {model}")
        cfg, _ = read_config(checkpoint, PROFILES.get(model))
        profile = PROFILES[cfg["target_model"]]
        if profile.model_id != SENSENOVA_MODEL:
            raise NotImplementedError(
                "This vendored facade only registers the SenseNova-Loop-9B decoder; "
                "use upstream haiquanlu/LoopMax for Ouro/Huginn."
            )
        if shallow_depth is not None and shallow_depth != profile.shallow_depth:
            raise ValueError(
                f"Unsupported shallow verification depth for {profile.model_id}: {shallow_depth}"
            )
        dev = torch.device(device)
        if require_cuda and (dev.type != "cuda" or not torch.cuda.is_available()):
            raise ValueError("CUDA GPU required for this load path")
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but torch.cuda.is_available() is False")
        path = resolve_snapshot(profile, model_path, token=token)
        tokenizer = load_tokenizer(profile, path, token=token)
        target = load_model(profile, path, device=dev, dtype=dtype, token=token)
        drafter = load_drafter(target, profile, checkpoint, device=dev)
        decoder_cls = _resolve_decoder_class(profile)
        eos_ids = profile.eos_token_ids or (
            int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 248046,
        )
        decoder = decoder_cls(target, drafter, eos_token_ids=eos_ids, gamma=gamma, device=dev)
        return cls(decoder, tokenizer, eos_ids, profile)

    def render_prompt(self, prompt, *, max_prompt_tokens: Optional[int] = None) -> list[int]:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                       or not isinstance(m.get("content"), str) for m in messages)
                or messages[-1]["role"] != "user" or not messages[-1]["content"].strip()):
            raise ValueError("Expected a chat ending with a nonempty user message")
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.flatten().tolist()
        if max_prompt_tokens and len(ids) > max_prompt_tokens:
            ids = ids[-max_prompt_tokens:]
        return list(ids)

    def generate(self, prompt, *, max_new_tokens: int = 128, temperature: float = 0.0,
                 top_p: float = 0.7, seed: int = 1234, gamma: Optional[int] = None,
                 speculative: bool = True, max_prompt_tokens: Optional[int] = None):
        from .generate import generate_ids

        ids = self.render_prompt(prompt, max_prompt_tokens=max_prompt_tokens)
        output = generate_ids(
            self.decoder, ids, max_new_tokens=max_new_tokens,
            eos_token_ids=sorted(self.eos_token_ids), temperature=temperature,
            top_p=top_p, seed=seed, speculative=speculative, gamma=gamma,
        )
        return self.tokenizer.decode(output.token_ids, skip_special_tokens=True)


# Registration table used by callers that dispatch by profile architecture.
from .sensenova import SenseNovaLoopDecoder  # noqa: E402

DECODER_REGISTRY: Dict[str, Any] = {
    "sensenova_loop": SenseNovaLoopDecoder,
}
