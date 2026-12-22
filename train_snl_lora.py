#!/usr/bin/env python3
"""LoRA SFT for SenseNova-Loop-9B (sensenova_loop / Qwen3.5 hybrid stack).

Written for a single 48 GB Ada GPU (L40S) but works on any sm80+ card.

Key design choices, all forced by the architecture:

  * The text backbone is a Qwen3.5 hybrid: 24 gated-delta-net (linear attention)
    layers + 8 full-attention layers, with a *looped* middle block (layers
    4..27 execute twice, sharing weights), two-stream mHC residual routing, and
    a 27-layer vision tower that is frozen here.
  * LoRA targets are discovered from the graph (nn.Linear leaves) restricted to
    the language model: linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,
    out_proj}, mlp.{gate,up,down}_proj, self_attn.{q,k,v,o}_proj.  Nothing
    inside the vision tower, no lm_head, no embeddings.
  * The logits tensor for a 32k sequence would be 16 GB in bf16 and 32 GB in
    fp32, so the head + cross-entropy is computed in position chunks against a
    detached copy of the final hidden state; only the masked (assistant) tokens
    contribute.  This keeps the peak below ~2 GB.
  * Gradient checkpointing is enabled for the decoder layers only; the looped
    block is executed twice per forward, so checkpointing is what makes 32k
    fit at all.
  * No HF Trainer: the loop is 60 lines and gives exact control over the
    token-per-step budget, chunked CE and the checkpoint layout.

Usage:
  python train_snl_lora.py --data-dir ./data --output-dir ./out/snl-lora \
      --max-seq-len 32768 --tokens-per-step 65536 --max-steps 400
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def _default_token():
    import os
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    p = os.path.expanduser("~/.hf_token")
    if os.path.exists(p):
        return open(p).read().strip()
    return None


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

class IndexedJsonl:
    """Random-access reader over a JSONL of {"ids","mask","src"} rows."""

    def __init__(self, path: str, idx_path: str, max_len: int):
        self.path = path
        self.entries: List[Dict[str, Any]] = []
        with open(idx_path) as f:
            for line in f:
                e = json.loads(line)
                if 0 < e["n"] <= max_len:
                    self.entries.append(e)
        self._fh = open(path, "rb")
        self.by_src: Dict[str, List[int]] = {}
        for i, e in enumerate(self.entries):
            self.by_src.setdefault(e["s"], []).append(i)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, i: int) -> Dict[str, Any]:
        e = self.entries[i]
        self._fh.seek(e["o"])
        return json.loads(self._fh.readline())


def length_bucket_order(idx: IndexedJsonl, rng: random.Random, macro_batch: int) -> List[int]:
    """Shuffle, then sort into length buckets inside each macro-batch.

    Every sample is still visited once per epoch; sorting inside a window keeps
    the micro-batch cost predictable so the token budget per step can be hit
    without padding waste.
    """
    order = list(range(len(idx)))
    rng.shuffle(order)
    out: List[int] = []
    for i in range(0, len(order), macro_batch):
        chunk = order[i:i + macro_batch]
        chunk.sort(key=lambda j: idx.entries[j]["n"])
        out.extend(chunk)
    return out


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def discover_targets(model: torch.nn.Module) -> Tuple[List[str], int]:
    """Return sorted LoRA leaf names (language model only) and module count."""
    leaves = set()
    n = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if ".language_model.layers." not in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("lm_head",):
            continue
        leaves.add(leaf)
        n += 1
    return sorted(leaves), n


def load_model_and_tokenizer(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True,
                                        token=args.hf_token or True)
    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True,
                                     token=args.hf_token or True)
    kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        attn_implementation=args.attn_impl,
        token=args.hf_token or True,
        dtype=dtype,
    )
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_storage=torch.uint8,
            llm_int8_skip_modules=["lm_head"],
        )
        kwargs["device_map"] = {"": args.device}
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **kwargs)

    # mHC routers must stay in fp32 (their forward raises otherwise).  The
    # loader keeps `_keep_in_fp32_modules` in fp32 for dense loads, but 4-bit
    # quantisation can leave them in bf16 -- enforce it here.
    for name, mod in model.named_modules():
        if mod.__class__.__name__ == "MHCRouter":
            mod.weight.data = mod.weight.data.float()
            mod.bias.data = mod.bias.data.float()
    # the loop gate logits are read in fp32 as well
    for name, p in model.named_parameters():
        if name.endswith("loop_gate.logits"):
            p.data = p.data.float()

    if not args.load_4bit:
        model = model.to(args.device)
    model.config.use_cache = False
    return model, tok


def apply_lora(model, args):
    from peft import LoraConfig, get_peft_model

    targets, n_mods = discover_targets(model)
    log(f"LoRA targets ({n_mods} modules): {targets}")
    if not targets:
        raise SystemExit("no target modules found -- check the model structure")
    cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=targets,
        task_type="CAUSAL_LM",
        exclude_modules=["mhc_attn", "mhc_ffn"],
    )
    model = get_peft_model(model, cfg)
    trainable = 0
    total = 0
    for n, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    log(f"trainable {trainable:,} / {total:,} ({100.0 * trainable / total:.3f}%)")
    return model


def enable_checkpointing(model, args) -> None:
    """Gradient checkpoint the text decoder layers only.

    `GradientCheckpointingLayer.__call__` is what transformers 5.x hooks into;
    the looped block re-invokes the same instances, so both visits are
    checkpointed.  The vision tower is frozen and never runs for text data.
    """
    if not args.grad_checkpoint:
        return
    from transformers.modeling_layers import GradientCheckpointingLayer

    text = model
    if hasattr(model, "base_model"):
        text = model.base_model
    inner = text.model if hasattr(text, "model") else text
    lm = getattr(inner, "language_model", None)
    if lm is None:
        lm = getattr(inner, "model", inner)

    n = 0
    if args.ckpt_offload:
        from torch.autograd.graph import save_on_cpu
        device_type = "cuda" if torch.cuda.is_available() else "cpu"

        def ckpt_func(function, *a, **kw):
            with save_on_cpu(pin_memory=torch.cuda.is_available(), device_type=device_type):
                return torch.utils.checkpoint.checkpoint(
                    function, *a, use_reentrant=False, **kw)

        for mod in lm.modules():
            if isinstance(mod, GradientCheckpointingLayer):
                mod.gradient_checkpointing = True
                mod._gradient_checkpointing_func = ckpt_func
                n += 1
        log("checkpoint activations offloaded to pinned CPU memory")
    else:
        for mod in lm.modules():
            if isinstance(mod, GradientCheckpointingLayer):
                mod.gradient_checkpointing = True
                mod._gradient_checkpointing_func = lambda fn, *a, **kw: torch.utils.checkpoint.checkpoint(
                    fn, *a, use_reentrant=False, **kw
                )
                n += 1
    # the runners expect the top-level flag as well
    for m in (model, getattr(model, "base_model", None), inner):
        if m is not None and hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = True
    log(f"gradient checkpointing on {n} decoder layers")
    if n == 0:
        log("WARNING: no GradientCheckpointingLayer found; expect high VRAM")


# --------------------------------------------------------------------------- #
# Forward / loss
# --------------------------------------------------------------------------- #

def compute_loss_chunked(hidden: torch.Tensor, lm_head: torch.nn.Module,
                         ids: torch.Tensor, mask: torch.Tensor,
                         chunk: int, scale: float) -> Tuple[float, int]:
    """Cross-entropy over masked positions with chunked lm_head projection.

    ``hidden`` is the final RMSNorm output of the language model with shape
    (L, H).  Returns (sum_loss * scale, n_targets).  Gradients flow into
    ``hidden`` via its .grad, and from there into the LoRA adapters.  ``scale``
    should be 1 / (tokens per optimizer step) so that accumulated sums form a
    token-level mean over the step.
    """
    L = ids.shape[0]
    total = 0.0
    n_targets = 0
    h = hidden.detach().requires_grad_(True)
    for a in range(1, L, chunk):
        b = min(L, a + chunk)
        target = ids[a:b]
        keep = mask[a:b]
        if not bool(keep.any()):
            continue
        sl = h[a - 1:b - 1]  # (chunk, H); position t-1 predicts t
        logits = lm_head(sl)
        labels = torch.where(keep, target, torch.full_like(target, -100))
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                   labels, ignore_index=-100, reduction="sum")
        loss_sum.backward()
        total += float(loss_sum.detach())
        n_targets += int(keep.sum())
    if n_targets == 0:
        return 0.0, 0
    # carry d(mean loss)/d hidden back into the graph
    if h.grad is not None:
        hidden.backward(h.grad * scale)
    return total * scale, n_targets


@torch.no_grad()
def evaluate(model, idx: IndexedJsonl, args, max_rows: int = 200) -> float:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.lm_head
    language_model = base.model.language_model

    device = args.device
    model.eval()
    if args.segment_layers > 0:
        import snl_forward

        def run_hidden(ids_t):
            return snl_forward.forward_hidden(
                language_model, ids_t, segment_checkpoint=False)[0]
    else:
        def run_hidden(ids_t):
            return language_model(
                input_ids=ids_t, use_cache=False, output_hidden_states=False
            ).last_hidden_state[0]
    rng = random.Random(args.seed + 7)
    order = list(range(len(idx)))
    rng.shuffle(order)
    order = order[:max_rows]
    tot = 0.0
    cnt = 0
    for j in order:
        rec = idx.get(j)
        ids_l, mask_l = rec["ids"], rec["mask"]
        if len(ids_l) > args.max_seq_len:
            continue
        ids = torch.tensor(ids_l, dtype=torch.long, device=device)
        mask = torch.zeros(len(ids_l), dtype=torch.bool, device=device)
        for s, e in mask_l:
            mask[s:e] = True
        hidden = run_hidden(ids.unsqueeze(0))
        L = ids.shape[0]
        lm = lm_head
        for a in range(1, L, args.logit_chunk):
            b = min(L, a + args.logit_chunk)
            keep = mask[a:b]
            if not bool(keep.any()):
                continue
            logits = lm(hidden[a - 1:b - 1]).float()
            labels = torch.where(keep, ids[a:b], torch.full_like(ids[a:b], -100))
            tot += float(F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum"))
            cnt += int(keep.sum())
    model.train()
    return tot / max(1, cnt)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="sensenova/SenseNova-Loop-9B")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--output-dir", default="./out/snl-lora")
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--tokens-per-step", type=int, default=65536,
                   help="tokens (including prompt) per optimizer step")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--logit-chunk", type=int, default=512)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-rows", type=int, default=100)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--resume-base", action="store_true",
                   help="with --resume: load the base model + adapter from that dir")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true", default=True)
    p.add_argument("--segment-layers", type=int, default=8,
                   help="checkpoint granularity in layer-executions (0 = per-layer "
                        "transformers checkpointing). 8 keeps 32k training inside "
                        "24 GB; the recompute cost is identical to per-layer.")
    p.add_argument("--ckpt-offload", action="store_true",
                   help="keep saved checkpoint activations in pinned host memory "
                        "(transformers save_on_cpu) -- trades speed for VRAM at long seq")
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p.add_argument("--device", default="cuda")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or _default_token())
    p.add_argument("--smoke", action="store_true", help="tiny run, verbose timings")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.hf_token:
        os.environ.setdefault("HF_TOKEN", args.hf_token)

    log(f"torch {torch.__version__} cuda {torch.cuda.is_available()} device={args.device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        log(f"GPU {props.total_memory / 2**30:.1f} GiB, sm_{props.major}{props.minor}")
        try:
            from transformers.utils import is_flash_attn_2_available
            log(f"flash_attn2 available: {is_flash_attn_2_available()}")
        except Exception:
            pass
        torch.backends.cuda.matmul.allow_tf32 = True

    from peft import PeftModel

    model, tok = load_model_and_tokenizer(args)
    if args.resume:
        adir = args.resume
        if args.resume_base:
            # adapter dir only: reload the base model from --model-id, attach
            log(f"resuming adapter (base reloaded): {adir}")
            model = PeftModel.from_pretrained(model, adir, is_trainable=True)
        elif os.path.exists(os.path.join(adir, "adapter_config.json")):
            log(f"resuming adapter from {adir} (base reloaded from --model-id)")
            model = PeftModel.from_pretrained(model, adir, is_trainable=True)
        else:
            log(f"resuming full checkpoint (merged adapter weights): {adir}")
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                adir, trust_remote_code=True, attn_implementation=args.attn_impl,
                dtype=torch.bfloat16, token=args.hf_token or True,
            ).to(args.device)
            model = apply_lora(model, args)
        model.config.use_cache = False
    else:
        model = apply_lora(model, args)
    if args.segment_layers > 0:
        log(f"segment checkpointing: {args.segment_layers} layer-executions per segment, "
            f"offload={args.ckpt_offload}; transformers per-layer checkpointing stays off")
    else:
        enable_checkpointing(model, args)
    model.train()

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.lm_head
    language_model = base.model.language_model

    if args.segment_layers > 0:
        import snl_forward

        def run_hidden(ids_t):
            return snl_forward.forward_hidden(
                language_model, ids_t, segment_checkpoint=True,
                segment_layers=args.segment_layers,
                segment_offload=args.ckpt_offload)[0]
    else:
        def run_hidden(ids_t):
            return language_model(
                input_ids=ids_t, use_cache=False, output_hidden_states=False
            ).last_hidden_state[0]

    train_idx = IndexedJsonl(os.path.join(args.data_dir, "train.jsonl"),
                             os.path.join(args.data_dir, "train.idx.jsonl"),
                             args.max_seq_len)
    valid_idx = IndexedJsonl(os.path.join(args.data_dir, "valid.jsonl"),
                             os.path.join(args.data_dir, "valid.idx.jsonl"),
                             args.max_seq_len)
    log(f"train rows {len(train_idx)}  valid rows {len(valid_idx)}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total_steps = args.max_steps
    warmup = max(1, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(
            0.05, 1.0 - (s - warmup) / max(1, total_steps - warmup))
    )

    rng = random.Random(args.seed)
    macro = 16
    order = length_bucket_order(train_idx, rng, macro_batch=macro)
    cursor = 0
    step = 0
    tok_seen = 0
    t_start = time.time()
    history: List[Dict[str, Any]] = []
    last_eval = None

    while step < total_steps:
        # refill the order when the epoch ends
        if cursor >= len(order):
            rng = random.Random(args.seed + step)
            order = length_bucket_order(train_idx, rng, macro_batch=macro)
            cursor = 0

        opt.zero_grad(set_to_none=True)
        step_tokens = 0
        step_loss = 0.0
        step_targets = 0
        n_samples = 0
        micro = 0
        t0 = time.time()

        while step_tokens < args.tokens_per_step and cursor < len(order):
            j = order[cursor]
            cursor += 1
            rec = train_idx.get(j)
            ids_l, mask_l = rec["ids"], rec["mask"]
            if len(ids_l) > args.max_seq_len or not mask_l:
                continue
            ids = torch.tensor(ids_l, dtype=torch.long, device=args.device)
            mask = torch.zeros(len(ids_l), dtype=torch.bool, device=args.device)
            for s, e in mask_l:
                mask[s:e] = True

            hidden = run_hidden(ids.unsqueeze(0))  # (L, H)
            n_tgt = int(mask[1:].sum()) if len(ids) > 1 else 0
            if n_tgt == 0:
                del hidden, ids, mask
                continue
            loss_scaled, n_tgt = compute_loss_chunked(
                hidden, lm_head, ids, mask, args.logit_chunk,
                scale=1.0 / args.tokens_per_step,
            )
            step_loss += loss_scaled
            step_targets += n_tgt
            step_tokens += len(ids_l)
            n_samples += 1
            micro += 1
            del hidden, ids, mask
            if micro % 8 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if step_tokens == 0:
            log("ran out of data")
            break
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        opt.step()
        sched.step()
        step += 1
        tok_seen += step_tokens
        dt = time.time() - t0
        lr_now = sched.get_last_lr()[0]
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        rec = dict(step=step, loss=round(step_loss, 4), samples=n_samples,
                   tokens=step_tokens, targets=step_targets,
                   sec=round(dt, 1), tok_s=round(step_tokens / max(dt, 1e-6)),
                   lr=round(lr_now, 7), vram_gib=round(mem, 2),
                   elapsed_min=round((time.time() - t_start) / 60, 1))
        history.append(rec)
        log(f"step {step}/{total_steps} loss={rec['loss']:.4f} tok={step_tokens} "
            f"{rec['tok_s']} tok/s {dt:.1f}s lr={lr_now:.2e} peak={mem:.1f}GiB")

        if args.eval_every and step % args.eval_every == 0 and len(valid_idx):
            ev = evaluate(model, valid_idx, args, max_rows=args.eval_rows)
            last_eval = ev
            log(f"eval step {step}: loss={ev:.4f}")
            history.append(dict(step=step, eval_loss=round(ev, 4)))

        if args.save_every and step % args.save_every == 0:
            ck = os.path.join(args.output_dir, f"checkpoint-{step}")
            model.save_pretrained(ck)
            with open(os.path.join(args.output_dir, "train_metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            log(f"saved {ck}")
            if torch.cuda.is_available():
                with torch.no_grad():
                    torch.cuda.empty_cache()

    # final save
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    _args = dict(vars(args))
    if _args.get("hf_token"):  # never persist the token into metrics/card artifacts
        _args["hf_token"] = "[REDACTED]"
    metrics = dict(args=_args, steps=step, tokens_seen=tok_seen,
                   last_eval_loss=last_eval, history=history,
                   peak_vram_gib=(round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                  if torch.cuda.is_available() else None))
    with open(os.path.join(args.output_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"done: {step} steps, {tok_seen/1e6:.2f}M tokens, "
        f"{round((time.time()-t_start)/60,1)} min, saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
