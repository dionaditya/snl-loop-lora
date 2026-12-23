"""SenseNova-Loop-9B speculative decoder with exact state rollback.

Architecture notes (verified against sensenova/SenseNova-Loop-9B @
ca05fa026b14e19a897afaa0c38d07809e84aabb and transformers 5.18.0):

* 32 physical layers execute as 56 virtual cache slots:
  ``0..3, 4..27, 4..27, 28..31``.  The remote ``SenseNovaLoopTextModel``
  maps each visit to its own cache slot through ``_VisitCache``; a
  ``DynamicCache`` must therefore be created from ``lm._loop_cache_config``
  (56 layer slots) and tagged with ``_loop_execution_plan``.
* The middle block (physical 4..27) runs dual-stream mHC residuals.  mHC
  carries no cross-token state: it expands 4096 -> 2x4096 at physical layer
  4, routes through ``MHCRouter`` (FP32 parameters, forced at load), reduces
  by mean at physical layer 27, then re-expands on the second loop visit.
  Verification and draft passes therefore share state only through the
  cache slots (and the drafter's conditioning hidden state); mHC itself
  needs no rollback snapshot.
* 42 of the 56 slots are linear-attention (gated delta rule) layers with
  per-slot ``conv_states`` (kernel 4) and FP32 ``recurrent_states``
  ``[1, 32, 128, 128]``.  Transformers 5.18 ``crop`` cannot roll these back
  (recurrent states are not croppable), so verification snapshots all
  linear states and replays the accepted prefix only when a draft token is
  rejected.
* 14 slots are full-attention layers with dynamic KV banks; rejected suffix
  rows are removed with a direct slice (no copy of the accepted prefix).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .drafter import DraftHead


@dataclass
class Generation:
    token_ids: List[int] = field(default_factory=list)
    verification_rounds: int = 0
    draft_blocks: int = 0
    proposed_tokens: int = 0
    accepted_draft_tokens: int = 0
    rollbacks: int = 0
    replayed_tokens: int = 0
    ttft_seconds: float = 0.0
    decode_seconds: float = 0.0
    total_seconds: float = 0.0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    speculative: bool = True

    @property
    def alpha(self) -> float:
        if self.verification_rounds == 0:
            return 0.0
        return self.accepted_draft_tokens / self.verification_rounds

    @property
    def tau(self) -> float:
        """Mean tokens committed per verification round including the bonus token."""
        if self.verification_rounds == 0:
            return 0.0
        return (self.accepted_draft_tokens + self.verification_rounds) / self.verification_rounds

    @property
    def tokens_per_second(self) -> float:
        if self.decode_seconds <= 0:
            return 0.0
        return max(0, len(self.token_ids) - 1) / self.decode_seconds

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "token_ids": list(self.token_ids),
            "verification_rounds": self.verification_rounds,
            "draft_blocks": self.draft_blocks,
            "proposed_tokens": self.proposed_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "rollbacks": self.rollbacks,
            "replayed_tokens": self.replayed_tokens,
            "ttft_seconds": self.ttft_seconds,
            "decode_seconds": self.decode_seconds,
            "total_seconds": self.total_seconds,
            "draft_seconds": self.draft_seconds,
            "verify_seconds": self.verify_seconds,
            "speculative": self.speculative,
            "alpha": self.alpha,
            "tau": self.tau,
            "tokens_per_second": self.tokens_per_second,
            "num_tokens": len(self.token_ids),
        }
        return data


# --------------------------------------------------------------------------- #
# Sampling helpers (same semantics as LoopMax's sampling.py)
# --------------------------------------------------------------------------- #

def sampling_probs(logits: Tensor, temperature: float, top_p: float = 1.0,
                   *, include_cutoff_ties: bool = False) -> Tensor:
    if temperature <= 0:
        raise ValueError("sampling_probs requires a positive temperature")
    scaled = logits.float()
    if temperature != 1.0:
        scaled = (scaled - scaled.amax(dim=-1, keepdim=True)) / max(
            temperature, torch.finfo(scaled.dtype).tiny
        )
    probs = scaled.softmax(dim=-1)
    if top_p < 1.0:
        if include_cutoff_ties:
            sorted_probs = probs.sort(dim=-1, descending=True).values
            cumulative = sorted_probs.cumsum(dim=-1)
            thresholds = torch.full_like(cumulative[..., :1], top_p)
            index = torch.searchsorted(cumulative, thresholds).clamp_max_(probs.shape[-1] - 1)
            cutoff = sorted_probs.gather(-1, index)
            probs.masked_fill_(probs < cutoff, 0)
            probs /= probs.sum(dim=-1, keepdim=True)
        else:
            sorted_probs, order = probs.sort(dim=-1, descending=True, stable=True)
            cumulative = sorted_probs.cumsum(dim=-1)
            sorted_probs[..., 1:].masked_fill_(cumulative[..., :-1] >= top_p, 0)
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            probs.scatter_(-1, order, sorted_probs)
    return probs


def sample_probs(probs: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
    original = probs.shape
    draws = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return draws.reshape(original[:-1])


# --------------------------------------------------------------------------- #
# Cache state snapshot / rollback helpers
# --------------------------------------------------------------------------- #

def _is_linear_layer(layer: Any) -> bool:
    return hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states")


def snapshot_linear_states(cache: Any) -> Dict[int, Dict[str, Any]]:
    """Clone conv + recurrent state of every linear-attention cache slot."""
    snap: Dict[int, Dict[str, Any]] = {}
    for idx, layer in enumerate(cache.layers):
        if not _is_linear_layer(layer):
            continue
        k = layer.number_of_states if hasattr(layer, "number_of_states") else 1
        conv = {}
        rec = {}
        for s in range(k):
            c = layer.conv_states.get(s) if hasattr(layer, "conv_states") else None
            r = layer.recurrent_states.get(s) if hasattr(layer, "recurrent_states") else None
            conv[s] = c.detach().clone() if c is not None else None
            rec[s] = r.detach().clone() if r is not None else None
        has_prev = dict(layer.has_previous_state) if hasattr(layer, "has_previous_state") else {}
        snap[idx] = {"conv": conv, "rec": rec, "has_prev": has_prev}
    return snap


def restore_linear_states(cache: Any, snap: Dict[int, Dict[str, Any]]) -> None:
    """Restore the cloned linear states, preserving tensor addresses where possible."""
    for idx, data in snap.items():
        layer = cache.layers[idx]
        for s, saved_conv in data["conv"].items():
            if saved_conv is None:
                continue
            current = layer.conv_states.get(s)
            if current is not None and current.shape == saved_conv.shape:
                current.copy_(saved_conv)
            else:
                layer.conv_states[s] = saved_conv.clone()
        for s, saved_rec in data["rec"].items():
            if saved_rec is None:
                continue
            current = layer.recurrent_states.get(s)
            if current is not None and current.shape == saved_rec.shape:
                current.copy_(saved_rec)
            else:
                layer.recurrent_states[s] = saved_rec.clone()
        for s, flag in data["has_prev"].items():
            if s in layer.has_previous_state:
                layer.has_previous_state[s] = flag


def crop_full_kv(cache: Any, tokens_to_remove: int) -> None:
    """Remove the last ``tokens_to_remove`` rows from every dynamic KV layer."""
    if tokens_to_remove <= 0:
        return
    for layer in cache.layers:
        if _is_linear_layer(layer):
            continue
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None:
            continue
        current = keys.shape[-2]
        if current < tokens_to_remove:
            raise RuntimeError(
                f"KV rollback {tokens_to_remove} exceeds cache length {current}"
            )
        layer.keys = keys[..., : current - tokens_to_remove, :]
        layer.values = values[..., : current - tokens_to_remove, :]


class _CacheLayersView:
    """Expose one virtual cache slot when a physical layer looks up its index."""

    def __init__(self, cache: Any, physical: int, virtual: int):
        self.cache, self.physical, self.virtual = cache, physical, virtual

    def __getitem__(self, index: int):
        if index != self.physical:
            raise IndexError("A physical layer may only access its assigned virtual cache slot")
        return self.cache.layers[self.virtual]


class _SlotCacheView:
    """Minimal Cache view mapping a physical layer_idx to one execution slot."""

    def __init__(self, cache: Any, physical: int, virtual: int):
        self.cache, self.physical, self.virtual = cache, physical, virtual
        self.layers = _CacheLayersView(cache, physical, virtual)

    def has_previous_state(self, layer_idx=None, **kwargs):
        return self.cache.has_previous_state(self.virtual, **kwargs)

    def update_conv_state(self, conv_states, layer_idx, **kwargs):
        return self.cache.update_conv_state(conv_states, self.virtual, **kwargs)

    def update_recurrent_state(self, recurrent_states, layer_idx, **kwargs):
        return self.cache.update_recurrent_state(recurrent_states, self.virtual, **kwargs)

    def get_conv_state(self, layer_idx, **kwargs):
        if hasattr(self.cache, "get_conv_state"):
            return self.cache.get_conv_state(self.virtual, **kwargs)
        return self.cache.layers[self.virtual].conv_states[0]

    def get_recurrent_state(self, layer_idx, **kwargs):
        if hasattr(self.cache, "get_recurrent_state"):
            return self.cache.get_recurrent_state(self.virtual, **kwargs)
        return self.cache.layers[self.virtual].recurrent_states[0]

    def is_recording_past(self, layer_idx):
        if hasattr(self.cache, "is_recording_past"):
            return self.cache.is_recording_past(self.virtual)
        return False


# --------------------------------------------------------------------------- #
# Decoder
# --------------------------------------------------------------------------- #

class SenseNovaLoopDecoder:
    """Speculative decoder for SenseNova-Loop-9B (HF Transformers target).

    Parameters
    ----------
    target:
        Frozen ``SenseNovaLoopForConditionalGeneration`` loaded in BF16 (or
        FP32 for tiny CPU tests).
    drafter:
        Optional :class:`DraftHead`.  Without one the decoder still runs the
        exact autoregressive path (``speculative=False``).
    eos_token_ids:
        Stop IDs; default is ``{248046, 248044}`` = ``<|im_end|>`` (turn stop)
        and ``<|endoftext|>`` (pad / text_config eos).
    """

    include_cutoff_ties = False

    def __init__(self, target: torch.nn.Module, drafter: Optional[DraftHead] = None,
                 eos_token_ids: Sequence[int] = (248046, 248044), gamma: int = 4,
                 device: Optional[torch.device] = None,
                 dtype: Optional[torch.dtype] = None):
        self.target = target
        self.drafter = drafter
        self.eos_token_ids = set(int(x) for x in eos_token_ids)
        self.gamma = int(gamma)
        self.lm = target.model.language_model
        self.head = target.lm_head
        if device is None:
            device = next(target.parameters()).device
        self.device = torch.device(device)
        if dtype is None:
            for p in target.parameters():
                dtype = p.dtype
                break
        self.dtype = dtype or torch.bfloat16
        self.context = int(getattr(target.config, "max_position_embeddings",
                                   getattr(target.config.text_config, "max_position_embeddings", 0)))
        self._plan = tuple(self.lm._loop_plan)
        self._cache_config = self.lm._loop_cache_config
        self._cache = None
        # exposed for tests/diagnostics
        self.last_rollback_snapshot = None
        self.cache_checks = 0
        # Fast causal rollback rebuilds only linear states from captured layer
        # inputs (no full replay).  Disable on CPU/non-CUDA where the reference
        # chunk/recurrent kernels differ by bf16 rounding across block sizes.
        fast_rollback = os.environ.get("SNL_FAST_ROLLBACK", "1") != "0"
        self.fast_rollback = bool(fast_rollback and self.device.type == "cuda")

    # ------------------------------------------------------------------ #
    # cache / forward
    # ------------------------------------------------------------------ #
    def new_cache(self):
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache(config=self._cache_config)
        cache._loop_execution_plan = self._plan
        return cache

    @torch.inference_mode()
    def _forward(self, ids: Tensor, cache: Any) -> Tuple[Tensor, Tensor]:
        out = self.lm(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=False,
        )
        hidden = out.last_hidden_state[0]  # [T, H]
        logits = self.head(hidden).float()  # [T, V]
        return hidden, logits

    def prefill(self, prompt_ids: torch.Tensor) -> Tuple[Tensor, Tensor]:
        """Prefill a prompt (1D or [1, P]); returns (last_logits [V], last_hidden [H])."""
        ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("prefill expects one nonempty sequence")
        self._cache = self.new_cache()
        hidden, logits = self._forward(ids, self._cache)
        self.last_rollback_snapshot = None
        return logits[-1], hidden[-1]

    # ------------------------------------------------------------------ #
    # drafting
    # ------------------------------------------------------------------ #
    def draft_block(self, cond_hidden: Tensor, pending_token: int, gamma: int,
                    *, temperature: float = 0.0, top_p: float = 0.7,
                    generator: Optional[torch.Generator] = None
                    ) -> Tuple[List[int], List[Optional[Tensor]]]:
        """Autoregressively propose up to ``gamma`` tokens with the tiny head."""
        if self.drafter is None or gamma <= 0:
            return [], []
        self.drafter.eval()
        head = self.drafter
        kv: List[Dict[str, Optional[Tensor]]] = [
            {"k": None, "v": None} for _ in head.blocks
        ]
        cond = head.encode_cond(
            cond_hidden.to(device=self.device, dtype=head.cond_proj.weight.dtype)[None]
        )
        draft_ids: List[int] = []
        draft_probs: List[Optional[Tensor]] = []
        token = int(pending_token)
        with torch.inference_mode():
            for j in range(gamma):
                tok_t = torch.tensor([[token]], dtype=torch.long, device=self.device)
                out_h = head.forward_with_cond(
                    cond, tok_t, self.lm.embed_tokens, kv, position_offset=j
                )
                logits = self.head(
                    out_h[:, -1, :].to(self.head.weight.dtype)
                )[0].float()
                if temperature and temperature > 0:
                    probs = sampling_probs(
                        logits, temperature, top_p,
                        include_cutoff_ties=self.include_cutoff_ties,
                    )
                    token = int(sample_probs(probs, generator).item())
                    draft_probs.append(probs)
                else:
                    token = int(logits.argmax().item())
                    draft_probs.append(None)
                draft_ids.append(token)
        return draft_ids, draft_probs

    # ------------------------------------------------------------------ #
    # verification + rollback
    # ------------------------------------------------------------------ #
    def verify(self, cond_hidden: Tensor, pending_token: int, draft_ids: List[int],
               draft_probs: Optional[List[Optional[Tensor]]] = None, *,
               temperature: float = 0.0, top_p: float = 0.7,
               generator: Optional[torch.Generator] = None
               ) -> Tuple[List[int], int, Tensor, int]:
        """Verify a draft block against the full-depth target.

        Returns ``(accepted_ids, bonus_token, last_hidden, accepted_count)``.
        ``last_hidden`` is the target hidden state at the last *cached* token
        (position of the last accepted draft, or pending when none accepted);
        ``bonus_token`` is emitted but remains pending (not cached).
        """
        if self._cache is None:
            raise RuntimeError("Call prefill() before verify()")
        gamma = len(draft_ids)
        base_len = int(self._cache.get_seq_length())
        inp = torch.tensor([[int(pending_token), *[int(t) for t in draft_ids]]],
                           dtype=torch.long, device=self.device)

        snapshot = snapshot_linear_states(self._cache)
        # Capture inputs entering each linear-attention layer execution when
        # using the fast causal rollback.  The model is causal, so for accepted
        # prefix positions these activations are identical to a fresh forward
        # over just the accepted prefix; we can rebuild recurrent/conv states
        # without a full replay.
        captured: Dict[Tuple[int, int], Tensor] = {}
        counters: Dict[int, int] = {}
        handles = []

        def _make_hook(phys: int):
            def hook(module, args, kwargs, output):
                visit = counters.get(phys, 0)
                counters[phys] = visit + 1
                hs = kwargs.get("hidden_states")
                if hs is None:
                    hs = args[0] if args else None
                if hs is not None:
                    captured[(phys, visit)] = hs.detach()
            return hook

        if self.fast_rollback:
            seen_phys = set()
            for phys in self._plan:
                if phys in seen_phys:
                    continue
                layer = self.lm.layers[phys]
                if hasattr(layer, "linear_attn"):
                    seen_phys.add(phys)
                    handles.append(layer.linear_attn.register_forward_hook(
                        _make_hook(phys), with_kwargs=True))
        try:
            hidden, logits = self._forward(inp, self._cache)
        finally:
            for handle in handles:
                handle.remove()

        if temperature and temperature > 0:
            if draft_probs is None or len(draft_probs) != gamma or any(p is None for p in draft_probs):
                raise ValueError("Sampling verification requires proposal probabilities for every draft token")
            p_all = sampling_probs(
                logits, temperature, top_p,
                include_cutoff_ties=self.include_cutoff_ties,
            )  # [gamma+1, V]
            accepted = 0
            bonus: Optional[int] = None
            for i in range(gamma):
                q = draft_probs[i]
                tok = int(draft_ids[i])
                q_tok = float(q[tok].item())
                p_tok = float(p_all[i, tok].item())
                if q_tok > 0:
                    ratio = min(1.0, p_tok / q_tok)
                else:
                    ratio = 0.0
                u = float(torch.rand((), device=self.device, generator=generator).item())
                if u < ratio:
                    accepted += 1
                    continue
                residual = (p_all[i] - q).clamp_min(0)
                if float(residual.sum().item()) <= 0.0:
                    residual = p_all[i]
                bonus = int(sample_probs(residual, generator).item())
                break
            if bonus is None:
                bonus = int(sample_probs(p_all[gamma], generator).item())
        else:
            predictions = logits.argmax(dim=-1)  # [gamma+1]
            accepted = 0
            for i in range(gamma):
                if int(draft_ids[i]) == int(predictions[i].item()):
                    accepted += 1
                else:
                    break
            bonus = int(predictions[accepted].item())

        accepted_ids = [int(t) for t in draft_ids[:accepted]]
        rejected = gamma - accepted
        if rejected > 0:
            # Rewind linear states to the pre-window snapshot and drop rejected
            # full-attention KV rows.
            restore_linear_states(self._cache, snapshot)
            if self.fast_rollback:
                # Rebuild only linear-attention states over the accepted prefix
                # from captured causal inputs (no full-depth replay).
                crop_full_kv(self._cache, rejected)
                lin_execs: List[Tuple[int, int, int]] = []
                lin_counts: Dict[int, int] = {}
                for virtual_index, phys in enumerate(self._plan):
                    layer = self.lm.layers[phys]
                    if not hasattr(layer, "linear_attn"):
                        continue
                    visit = lin_counts.get(phys, 0)
                    lin_counts[phys] = visit + 1
                    lin_execs.append((virtual_index, phys, visit))
                with torch.inference_mode():
                    for virtual_index, phys, visit in lin_execs:
                        hs = captured.get((phys, visit))
                        if hs is None:
                            raise RuntimeError(
                                f"Missing captured linear-attention input for layer {phys} visit {visit}"
                            )
                        sub = hs[:, : accepted + 1, :]
                        view = _SlotCacheView(self._cache, phys, virtual_index)
                        self.lm.layers[phys].linear_attn(
                            hidden_states=sub, cache_params=view, attention_mask=None
                        )
                # Causal hidden states for accepted prefix positions are unchanged.
                last_hidden = hidden[accepted]
            else:
                # Reference path: remove the whole window and replay accepted prefix.
                crop_full_kv(self._cache, gamma + 1)
                replay_ids = inp[:, : accepted + 1]
                hidden, _ = self._forward(replay_ids, self._cache)
                last_hidden = hidden[-1]
        else:
            # All draft tokens accepted: the cache already holds pending+drafts.
            last_hidden = hidden[accepted]

        expected_len = base_len + accepted + 1
        actual_len = int(self._cache.get_seq_length())
        if actual_len != expected_len:
            raise RuntimeError(
                f"Cache/state desync after verification: length {actual_len} != {expected_len} "
                f"(base={base_len}, accepted={accepted}, gamma={gamma})"
            )
        if self.last_rollback_snapshot is None:
            self.last_rollback_snapshot = snapshot
        return accepted_ids, int(bonus), last_hidden, accepted

    # ------------------------------------------------------------------ #
    # generation
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def generate(self, prompt_ids: Sequence[int] | torch.Tensor, *,
                 max_new_tokens: int = 64,
                 temperature: float = 0.0,
                 top_p: float = 0.7,
                 seed: int = 1234,
                 gamma: Optional[int] = None,
                 eos_token_ids: Optional[Sequence[int]] = None,
                 speculative: bool = True,
                 stop: Optional[Callable[[List[int]], bool]] = None) -> Generation:
        """Generate one sequence; returned ``token_ids`` exclude the prompt."""
        if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("Expected a nonnegative finite temperature and top_p in (0, 1]")
        if max_new_tokens < 1:
            return Generation()
        gamma = self.gamma if gamma is None else int(gamma)
        eos = set(self.eos_token_ids if eos_token_ids is None else eos_token_ids)
        ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=self.device)
        if ids.ndim != 1 or ids.numel() < 1:
            raise ValueError("Expected a nonempty 1D prompt")
        if self.context and ids.numel() >= self.context:
            raise ValueError("Prompt exceeds target context")
        budget = int(max_new_tokens)
        if self.context:
            budget = min(budget, self.context - int(ids.numel()))
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        sampling = temperature > 0

        gen = Generation(speculative=bool(speculative and self.drafter is not None and gamma > 0))
        use_events = self.device.type == "cuda" and torch.cuda.is_available()
        draft_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        verify_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
        if use_events:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_ttft = torch.cuda.Event(enable_timing=True)
            ev_decode_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            t_start = time.perf_counter()
        else:
            t_start = time.perf_counter()

        first_logits, last_hidden = self.prefill(ids[None])
        if sampling:
            probs = sampling_probs(first_logits, temperature, top_p,
                                   include_cutoff_ties=self.include_cutoff_ties)
            first = int(sample_probs(probs, rng).item())
        else:
            first = int(first_logits.argmax().item())
        gen.token_ids.append(first)
        if use_events:
            ev_ttft.record()
            ev_decode_start.record()
        else:
            gen.ttft_seconds = time.perf_counter() - t_start
        pending = first
        done = first in eos or (stop is not None and stop(gen.token_ids))
        decode_start = time.perf_counter()

        while len(gen.token_ids) < budget and not done:
            remaining = budget - len(gen.token_ids)
            use_spec = gen.speculative and remaining >= 1
            if not use_spec:
                # Exact autoregressive step with the same full-depth HF path.
                if use_events:
                    v0, v1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    v0.record()
                else:
                    t_v = time.perf_counter()
                hidden, logits = self._forward(
                    torch.tensor([[pending]], dtype=torch.long, device=self.device),
                    self._cache,
                )
                if sampling:
                    probs = sampling_probs(logits[0], temperature, top_p,
                                           include_cutoff_ties=self.include_cutoff_ties)
                    nxt = int(sample_probs(probs, rng).item())
                else:
                    nxt = int(logits[0].argmax().item())
                if use_events:
                    v1.record()
                    verify_pairs.append((v0, v1))
                else:
                    gen.verify_seconds += time.perf_counter() - t_v
                gen.verification_rounds += 1
                last_hidden = hidden[0]
                gen.token_ids.append(nxt)
                pending = nxt
                done = nxt in eos or (stop is not None and stop(gen.token_ids))
                continue

            gamma_eff = min(gamma, remaining)
            if use_events:
                d0, d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                d0.record()
            else:
                t_d = time.perf_counter()
            draft_ids, draft_probs = self.draft_block(
                last_hidden, pending, gamma_eff,
                temperature=temperature if sampling else 0.0,
                top_p=top_p, generator=rng,
            )
            if use_events:
                d1.record()
                draft_pairs.append((d0, d1))
            else:
                gen.draft_seconds += time.perf_counter() - t_d
            gen.draft_blocks += 1
            gen.proposed_tokens += len(draft_ids)

            if use_events:
                v0, v1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                v0.record()
            else:
                t_v = time.perf_counter()
            accepted_ids, bonus, new_hidden, accepted_count = self.verify(
                last_hidden, pending, draft_ids, draft_probs,
                temperature=temperature if sampling else 0.0,
                top_p=top_p, generator=rng,
            )
            if use_events:
                v1.record()
                verify_pairs.append((v0, v1))
            else:
                gen.verify_seconds += time.perf_counter() - t_v
            gen.verification_rounds += 1
            gen.accepted_draft_tokens += accepted_count
            if accepted_count < len(draft_ids):
                gen.rollbacks += 1
                # replay length for accepted prefix is accepted+1 when rolled back
                gen.replayed_tokens += accepted_count + 1
            last_hidden = new_hidden

            emitted = accepted_ids + [bonus]
            for tok in emitted:
                if len(gen.token_ids) >= budget:
                    break
                gen.token_ids.append(tok)
                pending = tok
                if tok in eos or (stop is not None and stop(gen.token_ids)):
                    done = True
                    break

        if use_events:
            ev_end.record()
            torch.cuda.synchronize()
            gen.ttft_seconds = ev_start.elapsed_time(ev_ttft) / 1000.0
            gen.decode_seconds = ev_decode_start.elapsed_time(ev_end) / 1000.0
            gen.total_seconds = ev_start.elapsed_time(ev_end) / 1000.0
            gen.draft_seconds = sum(a.elapsed_time(b) for a, b in draft_pairs) / 1000.0
            gen.verify_seconds = sum(a.elapsed_time(b) for a, b in verify_pairs) / 1000.0
        else:
            gen.decode_seconds = time.perf_counter() - decode_start
            gen.total_seconds = time.perf_counter() - t_start
        return gen

    # baseline alias used by eval harness
    def generate_autoregressive(self, prompt_ids, **kwargs) -> Generation:
        kwargs["speculative"] = False
        return self.generate(prompt_ids, **kwargs)
