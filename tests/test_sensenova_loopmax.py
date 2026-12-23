#!/usr/bin/env python3
"""CPU parity tests for the SenseNova LoopMax decoder + draft head.

Uses a tiny copy of the SenseNova-Loop architecture (same loop plan, mHC
routing and linear/full attention mix) so the exact rollback logic can be
verified without a GPU:

  1. greedy speculative output == greedy standalone target output (lossless);
  2. rollback keeps linear-attention + full-attention cache in sync;
  3. draft-head forward/backward works and checkpoint save/load is bitwise;
  4. draft head parameters receive gradients (bf16/fp32 on CPU in fp32).

Run:  /root/.venvs/snl/bin/python tests/test_sensenova_loopmax.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

PROBE_DIR = os.environ.get("SNL_PROBE_DIR", "/root/.hermes/cache/scratch/snl_probe")


def tiny_config(vocab_size: int = 2048):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(PROBE_DIR, trust_remote_code=True)
    tc = cfg.text_config
    tc.vocab_size = vocab_size
    tc.pad_token_id = 0
    tc.eos_token_id = 1
    tc.bos_token_id = None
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
    cfg.vocab_size = vocab_size
    cfg.pad_token_id = 0
    cfg.eos_token_id = 1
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
    from transformers import AutoModelForCausalLM
    from loopmax.inference.drafter import DraftConfig, DraftHead
    from loopmax.inference.sensenova import SenseNovaLoopDecoder

    torch.manual_seed(0)
    cfg = tiny_config()
    target = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    target.eval().requires_grad_(False)
    print("plan:", tuple(target.model.language_model._loop_plan))

    dcfg = DraftConfig(hidden_size=128, draft_dim=64, num_layers=2, num_heads=4,
                       ffn_dim=128, max_positions=16, vocab_size=cfg.text_config.vocab_size)
    drafter = DraftHead(dcfg).to(torch.float32).eval().requires_grad_(False)
    # give the draft head non-trivial output so not every token matches
    with torch.no_grad():
        for p in drafter.parameters():
            p.normal_(0, 0.05)

    dec = SenseNovaLoopDecoder(target, drafter, eos_token_ids={1999}, gamma=2,
                               device=torch.device("cpu"), dtype=torch.float32)
    prompt = torch.randint(1, 1900, (24,))
    base = dec.generate(prompt, max_new_tokens=8, temperature=0.0,
                        speculative=False, seed=1234)
    print("baseline:", base.token_ids)
    for gamma in (1, 2, 3, 4):
        gen = dec.generate(prompt, max_new_tokens=8, temperature=0.0,
                           speculative=True, gamma=gamma, seed=1234)
        print(f"gamma={gamma}: {gen.token_ids} alpha={gen.alpha:.2f} "
              f"rollbacks={gen.rollbacks} replays={gen.replayed_tokens}")
        assert gen.token_ids == base.token_ids, (gamma, gen.token_ids, base.token_ids)
        # cache should hold prompt + all generated except the pending last token
        assert dec._cache.get_seq_length() == len(prompt) + len(gen.token_ids) - 1
        # next-step distribution parity against a fresh cache on the committed prefix
        fresh = dec.new_cache()
        committed = torch.cat([prompt, torch.tensor(gen.token_ids[:-1])])[None]
        dec._forward(committed, fresh)
        pending = torch.tensor([[gen.token_ids[-1]]])
        _, logits_after = dec._forward(pending, dec._cache)
        _, logits_fresh = dec._forward(pending, fresh)
        d = (logits_fresh[-1] - logits_after[-1]).abs().max().item()
        print(f"  cached-prefix vs fresh maxdiff: {d:.3e}")
        # Tiny test target is bf16; incremental vs batched causal kernels differ
        # by bf16 rounding (~1e-2 on logits) even though greedy tokens match.
        assert d < 2e-2, d

    # sampling runs (lossless rejection path executes, no exact RNG expectation)
    gen_s = dec.generate(prompt, max_new_tokens=6, temperature=1.0, top_p=0.9,
                         speculative=True, gamma=2, seed=7)
    print("sampling run:", gen_s.token_ids, "alpha", gen_s.alpha)
    assert len(gen_s.token_ids) == 6

    # draft head training step
    drafter.train().requires_grad_(True)
    ids = torch.randint(1, 1900, (2, 12))
    cond = torch.randn(2, 128)
    h_out = drafter(cond, ids[:, :4], target.model.language_model.embed_tokens)
    logits = target.lm_head(h_out.to(target.lm_head.weight.dtype)).float()
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           ids[:, 1:5].reshape(-1))
    loss.backward()
    grads = [p.grad for p in drafter.parameters() if p.grad is not None]
    print("draft trainable params:", drafter.num_parameters(),
          "grad tensors:", len(grads), "loss:", float(loss.detach()))
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # checkpoint save/load bitwise parity
    from loopmax.inference.checkpoint import save_drafter, load_drafter
    from loopmax.models.profiles import SENSENOVA_PROFILE, TargetProfile
    fake_profile = TargetProfile(
        model_id="test/tiny-snl", revision="rev", layers=8, hidden_size=128,
        vocab_size=cfg.text_config.vocab_size, full_depth=2, shallow_depth=1,
        config_hash="", tokenizer_hash="", architecture="sensenova_loop",
    )
    drafter.eval().requires_grad_(False)
    with tempfile.TemporaryDirectory() as td:
        save_drafter(td, drafter, fake_profile, metrics={"step": 1})
        loaded = load_drafter(target, fake_profile, td, device=torch.device("cpu"),
                              dtype=torch.float32)
        with torch.no_grad():
            a = drafter(cond, ids[:, :4], target.model.language_model.embed_tokens)
            b = loaded(cond, ids[:, :4], target.model.language_model.embed_tokens)
        d = (a - b).abs().max().item()
        print("checkpoint reload maxdiff:", d)
        assert d == 0.0

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
