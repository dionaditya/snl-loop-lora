"""Lightweight LoopMax-style draft head for SenseNova-Loop-9B.

The head conditions on the frozen target's final normalised hidden state at
the last cached token position and autoregressively proposes up to ``gamma``
tokens.  It is deliberately tiny (a handful of million parameters, 2 causal
blocks) compared with the 9.4B target, uses the frozen target embedding and
LM head so that draft logits live in the target vocabulary, and never owns or
modifies target weights.

Training alignment (see ``train_sensenova_drafter.py``):

    cond   = H_target[t]                     (hidden at last cached token t)
    input  = tokens x[t+1 .. t+gamma]        (pending token first)
    output j predicts x[t+2+j]
    teacher logits for j = lm_head(H_target[t+1+j])

At decoding time ``t`` is the last cached token, ``x[t+1]`` is the pending
anchor token, and output 0 predicts the first draft token at position t+2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


@dataclass
class DraftConfig:
    hidden_size: int = 4096
    draft_dim: int = 1024
    num_layers: int = 2
    num_heads: int = 8
    ffn_dim: int = 2048
    max_positions: int = 32
    vocab_size: int = 248320
    dropout: float = 0.0
    use_target_lm_head: bool = True
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    mlp_bias: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DraftConfig":
        valid = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"Unknown DraftConfig keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.draft_dim % self.num_heads != 0:
            raise ValueError("draft_dim must be divisible by num_heads")
        if self.max_positions < 2:
            raise ValueError("max_positions must be >= 2")
        if min(self.hidden_size, self.draft_dim, self.num_layers, self.num_heads,
               self.ffn_dim, self.vocab_size) < 1:
            raise ValueError("DraftConfig dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with optional single-block KV cache.

    ``kv_cache`` is a dict with ``k``/``v`` tensors of shape
    ``[batch, heads, past_len, head_dim]`` or ``None``.  New keys/values are
    appended in-place on the dict so the draft loop keeps a tiny cache.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = dropout
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)

    def _split(self, x: Tensor) -> Tensor:
        n, t, _ = x.shape
        return x.view(n, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, kv_cache: Optional[Dict[str, Optional[Tensor]]] = None) -> Tensor:
        n, t, _ = x.shape
        q = self._split(self.q_proj(x))
        k = self._split(self.k_proj(x))
        v = self._split(self.v_proj(x))
        if kv_cache is not None:
            past_k, past_v = kv_cache.get("k"), kv_cache.get("v")
            if past_k is not None and past_k.shape[0] == n:
                k_all = torch.cat((past_k, k), dim=2)
                v_all = torch.cat((past_v, v), dim=2)
                past_len = past_k.shape[2]
            else:
                k_all, v_all = k, v
                past_len = 0
            kv_cache["k"] = k_all
            kv_cache["v"] = v_all
            # A single new query can attend to the whole cached prefix.  A
            # multi-token chunk is only used for training (cache is None).
            is_causal = past_len == 0 and t > 1
        else:
            k_all, v_all = k, v
            is_causal = t > 1
        out = F.scaled_dot_product_attention(
            q, k_all, v_all,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            scale=self.scaling,
        )
        out = out.transpose(1, 2).reshape(n, t, self.num_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=bias)
        self.up_proj = nn.Linear(dim, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftBlock(nn.Module):
    def __init__(self, cfg: DraftConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.draft_dim, cfg.rms_norm_eps)
        self.self_attn = CausalSelfAttention(
            cfg.draft_dim, cfg.num_heads, dropout=cfg.dropout, bias=cfg.attention_bias
        )
        self.post_attention_layernorm = RMSNorm(cfg.draft_dim, cfg.rms_norm_eps)
        self.mlp = MLP(cfg.draft_dim, cfg.ffn_dim, bias=cfg.mlp_bias)

    def forward(self, x: Tensor, kv_cache: Optional[Dict[str, Optional[Tensor]]] = None) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), kv_cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class DraftHead(nn.Module):
    """Tiny causal draft head over target hidden states + target token embeddings."""

    def __init__(self, cfg: DraftConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.cond_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.cond_proj = nn.Linear(cfg.hidden_size, cfg.draft_dim, bias=False)
        self.tok_proj = nn.Linear(cfg.hidden_size, cfg.draft_dim, bias=False)
        self.pos_emb = nn.Embedding(cfg.max_positions, cfg.draft_dim)
        self.blocks = nn.ModuleList([DraftBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.draft_dim, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(cfg.draft_dim, cfg.hidden_size, bias=False)
        self.gradient_checkpointing = False

    # ------------------------------------------------------------------ #
    # conditioning / embeddings
    # ------------------------------------------------------------------ #
    def encode_cond(self, hidden: Tensor) -> Tensor:
        """Project target final hidden state(s) [..., H] -> [..., draft_dim]."""
        return self.cond_proj(self.cond_norm(hidden))

    def embed_tokens(self, embeddings: nn.Module, input_ids: Tensor) -> Tensor:
        return embeddings(input_ids)

    def _input_repr(self, cond: Tensor, input_ids: Tensor, embeddings: nn.Module,
                    position_offset: int = 0) -> Tensor:
        tok = self.embed_tokens(embeddings, input_ids).to(self.tok_proj.weight.dtype)
        tok = self.tok_proj(tok)
        t = input_ids.shape[1]
        positions = torch.arange(position_offset, position_offset + t, device=input_ids.device)
        if int(positions.max()) >= self.cfg.max_positions:
            raise ValueError(
                f"Draft position {int(positions.max())} exceeds max_positions={self.cfg.max_positions}"
            )
        return tok + cond.unsqueeze(1) + self.pos_emb(positions).unsqueeze(0)

    def forward_with_cond(self, cond: Tensor, input_ids: Tensor, embeddings: nn.Module,
                          kv_cache: Optional[List[Dict[str, Optional[Tensor]]]] = None,
                          position_offset: int = 0,
                          residual: Optional[Tensor] = None) -> Tensor:
        """Run the draft blocks; returns [batch, T, hidden_size] (pre-LM-head).

        ``residual`` (target hidden state at the anchor) is added elementwise so
        the head learns a delta around the frozen target representation.
        """
        x = self._input_repr(cond, input_ids, embeddings, position_offset)
        for i, block in enumerate(self.blocks):
            cache = kv_cache[i] if kv_cache is not None else None
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = grad_checkpoint(block, x, cache, use_reentrant=False)
            else:
                x = block(x, cache)
        out = self.out_proj(self.final_norm(x))
        if residual is not None:
            out = out + residual.to(out.dtype).unsqueeze(1)
        return out

    def forward(self, cond_hidden: Tensor, input_ids: Tensor, embeddings: nn.Module) -> Tensor:
        """Training forward: cond_hidden [N, H], input_ids [N, T] -> [N, T, H]."""
        cond = self.encode_cond(cond_hidden.to(self.cond_proj.weight.dtype))
        return self.forward_with_cond(cond, input_ids, embeddings, kv_cache=None, position_offset=0)

    # ------------------------------------------------------------------ #
    # parameter accounting / dtype helpers
    # ------------------------------------------------------------------ #
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def lm_head_logits(hidden: Tensor, lm_head: nn.Module) -> Tensor:
        return lm_head(hidden.to(lm_head.weight.dtype))

    def state_dict_cpu(self) -> Dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}


def make_draft_head(cfg: DraftConfig, *, device, dtype=torch.bfloat16) -> DraftHead:
    head = DraftHead(cfg)
    head = head.to(device=device, dtype=dtype)
    return head
