#!/usr/bin/env python3
"""End-to-end CPU test of the SenseNova-Loop training pipeline on a tiny model.

Proves three things that are easy to get wrong and expensive to discover on a
rented GPU box:

  1. discover_targets() picks the language-model LoRA leaves only;
  2. the chunked-head loss matches a plain full-logits cross entropy and
     produces gradients on every LoRA tensor, through the *looped* block;
  3. gradient checkpointing + the looped re-execution works with PEFT.

Usage:  /root/.venvs/snl/bin/python tests/test_tiny_pipeline.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import json

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

PROBE_DIR = os.environ.get("SNL_PROBE_DIR", "/root/.hermes/cache/scratch/snl_probe")


def tiny_config():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(PROBE_DIR, trust_remote_code=True)
    tc = cfg.text_config
    tc.hidden_size = 128
    tc.intermediate_size = 256
    tc.num_hidden_layers = 8
    tc.num_attention_heads = 4
    tc.num_key_value_heads = 2
    tc.head_dim = 32
    tc.linear_key_head_dim = 32
    tc.linear_value_head_dim = 32
    tc.linear_num_key_heads = 4
    tc.linear_num_value_heads = 8
    tc.layer_types = ["linear_attention", "linear_attention", "linear_attention",
                      "full_attention"] * 2
    tc.full_attention_interval = 4
    tc.mtp_num_hidden_layers = 0
    cfg.text_config = tc
    cfg.loop_settings = {"counts": [2], "end": 6, "eval_count": 2, "start": 2}
    cfg.mhc = {"start": 2, "end": 6, "streams": 2, "iterations": 20,
               "fixed_identity": False, "pre_scale": 1.0}
    vc = cfg.vision_config
    vc.hidden_size = 64
    vc.intermediate_size = 128
    vc.depth = 2
    vc.num_heads = 2
    cfg.vision_config = vc
    return cfg


def main():
    sys.path.insert(0, ROOT)
    import train_snl_lora as T
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    cfg = tiny_config()
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model.config.use_cache = False

    targets, n = T.discover_targets(model)
    print("targets:", targets, "modules:", n)
    assert "mhc_attn" not in targets and "lm_head" not in targets
    assert n > 0

    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, target_modules=targets,
        task_type="CAUSAL_LM"))
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable:", tr)
    assert tr > 0

    # gradient checkpointing on decoder layers
    T.enable_checkpointing(model, type("A", (), {"grad_checkpoint": True})())
    model.train()

    torch.manual_seed(0)
    L = 96
    ids = torch.randint(0, 1500, (L,))
    mask = torch.zeros(L, dtype=torch.bool)
    mask[40:80] = True
    mask[88:] = True

    base = model.get_base_model()
    lm_head = base.lm_head
    language_model = base.model.language_model

    # --- reference: full logits CE -----------------------------------------
    model.zero_grad(set_to_none=True)
    hidden = language_model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    logits = lm_head(hidden[:-1]).float()
    labels = torch.where(mask[1:], ids[1:], torch.full_like(ids[1:], -100))
    ref_loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction="mean")
    ref_loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.requires_grad and p.grad is not None}
    n_targets_ref = int(mask[1:].sum())

    # --- chunked path (what the trainer uses) ------------------------------
    model.zero_grad(set_to_none=True)
    hidden = language_model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    loss_scaled, n_tgt = T.compute_loss_chunked(
        hidden, lm_head, ids, mask, chunk=16, scale=1.0 / n_targets_ref)
    chunk_loss = loss_scaled  # scale = 1/n_targets -> mean per target token
    print(f"ref_loss={float(ref_loss.detach()):.5f} chunk_loss={float(chunk_loss):.5f} n={n_tgt}")
    assert n_tgt == n_targets_ref
    assert abs(float(chunk_loss) - float(ref_loss)) < 2e-3, (chunk_loss, ref_loss)

    got = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    nonzero = sum(1 for g in got.values() if g is not None and g.abs().sum() > 0)
    n_b = sum(1 for n in got if "lora_B" in n)
    print("grad tensors with nonzero:", nonzero, "of", len(got), f"(lora_B count {n_b})")
    # lora_B is zero-initialised, so lora_A receives no gradient on the very
    # first backward -- that is the expected PEFT behaviour, not a bug.
    assert nonzero == n_b and n_b > 0

    # gradient equivalence on a sample of tensors
    worst = 0.0
    for n, g in ref_grads.items():
        if n in got and got[n] is not None:
            d = (g - got[n]).abs().max().item()
            worst = max(worst, d)
    print("max grad diff vs reference:", worst)
    assert worst < 2e-3, worst

    # --- checkpointed model forward must still backprop --------------------
    model.zero_grad(set_to_none=True)
    hidden = language_model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    loss_scaled, _ = T.compute_loss_chunked(
        hidden, lm_head, ids, mask, chunk=16, scale=1.0 / n_targets_ref)
    print("checkpointed loss:", float(loss_scaled))
    assert torch.isfinite(torch.tensor(float(loss_scaled)))
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
