#!/usr/bin/env python3
"""Parity test for snl_forward.forward_hidden against the stock text forward.

Run:  /root/.venvs/snl/bin/python tests/test_segment_forward.py
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from test_tiny_pipeline import tiny_config  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
import snl_forward as SF  # noqa: E402


def main():
    cfg = tiny_config()
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    lm = m.model.language_model
    print("plan", tuple(lm._loop_plan))
    print("segments(max=4)", SF.segment_report(lm._loop_plan, 4))
    print("segments(max=2)", SF.segment_report(lm._loop_plan, 2))

    torch.manual_seed(0)
    ids = torch.randint(0, 1500, (1, 64))
    with torch.no_grad():
        ref = lm(input_ids=ids, use_cache=False).last_hidden_state
        out = SF.forward_hidden(lm, ids, segment_checkpoint=False)
    d = (ref - out).abs().max().item()
    print("stock vs segment-off maxdiff:", d)
    assert d < 1e-5, d

    # segment-on forward must equal segment-off forward numerically
    m.train()
    h = SF.forward_hidden(lm, ids, segment_checkpoint=True, segment_layers=4)
    assert h.shape == ref.shape, h.shape
    with torch.no_grad():
        h_eval = SF.forward_hidden(lm, ids, segment_checkpoint=False)
    d2 = (h.detach() - h_eval).abs().max().item()
    print("segment-ckpt(train) vs plain(eval) maxdiff:", d2)
    assert d2 < 1e-5, d2

    m.zero_grad(set_to_none=True)
    loss = h.float().square().mean()
    loss.backward()
    n_grad = sum(1 for n, p in m.named_parameters()
                 if p.grad is not None and p.grad.abs().sum() > 0)
    print("params with nonzero grad:", n_grad)
    assert n_grad > 100

    # and gradient parity against the stock path (segment off)
    m.zero_grad(set_to_none=True)
    h2 = SF.forward_hidden(lm, ids, segment_checkpoint=False)
    (h2.float().square().mean()).backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in m.named_parameters()
                 if p.grad is not None}

    m.zero_grad(set_to_none=True)
    h3 = SF.forward_hidden(lm, ids, segment_checkpoint=True, segment_layers=2)
    (h3.float().square().mean()).backward()
    worst = 0.0
    for n, p in m.named_parameters():
        if p.grad is not None and n in grads_ref:
            worst = max(worst, (p.grad - grads_ref[n]).abs().max().item())
    print("grad parity maxdiff:", worst)
    assert worst < 1e-4, worst
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
