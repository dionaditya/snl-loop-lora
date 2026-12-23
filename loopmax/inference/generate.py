"""LoopMax-style generate_ids entry point for SenseNovaLoopDecoder."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import torch

from .sensenova import Generation, SenseNovaLoopDecoder


@torch.inference_mode()
def generate_ids(target: SenseNovaLoopDecoder,
                 prompt_ids: Union[Sequence[int], torch.Tensor], *,
                 max_new_tokens: int = 128,
                 eos_token_ids: Sequence[int] = (248046, 248044),
                 temperature: float = 0.0,
                 top_p: float = 0.7,
                 seed: int = 1234,
                 speculative: bool = True,
                 gamma: Optional[int] = None,
                 stop: Optional[Callable[[list[int]], bool]] = None) -> Generation:
    """Generate one unpadded sequence; the prompt is excluded from the result."""
    return target.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        speculative=speculative,
        gamma=gamma,
        eos_token_ids=eos_token_ids,
        stop=stop,
    )
