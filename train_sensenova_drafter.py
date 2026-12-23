#!/usr/bin/env python3
"""Train a lightweight LoopMax-style draft head for SenseNova-Loop-9B.

The 9.4B target backbone is fully frozen.  Only the small draft head (target
final hidden state + token embeddings -> causal draft transformer -> frozen
target LM head) is trained with:

  * KL distillation against the target's next-token distributions,
  * optional hard CE on the ground-truth continuation tokens,
  * optional speculative-acceptance loss (CE toward the target argmax, which
    is what greedy verification checks).

Design choices for a single 24-48 GB GPU:
  * target hidden states are precomputed once under ``torch.inference_mode``
    and stored in BF16 on CPU; training steps never run the 9.4B backbone;
  * teacher logits and student logits are computed with the frozen target LM
    head; the student has only ~10M-30M trainable parameters;
  * BF16 AMP (optional), gradient checkpointing through the draft blocks,
    AdamW + warmup/cosine schedule, JSONL metrics, periodic + final saves;
  * final checkpoint is reloaded into a fresh DraftHead and checked for
    bitwise output parity (save/load sanity check).

Example (sanity):
  python train_sensenova_drafter.py --model-path models/sensenova-loop \
      --data-jsonl data/sanity_slice.jsonl --output-dir out/snl-drafter \
      --max-steps 300 --max-seq-len 512 --gamma 4 --anchors-per-step 4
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

from loopmax.inference.checkpoint import load_drafter, save_drafter
from loopmax.inference.drafter import DraftConfig, DraftHead
from loopmax.models.profiles import (SENSENOVA_PROFILE, load_model,
                                     load_tokenizer, resolve_snapshot)


def log(msg: str) -> None:
    print(f"[train-drafter] {msg}", flush=True)


def _default_token() -> Optional[str]:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    p = os.path.expanduser("~/.hf_token")
    if os.path.exists(p):
        return open(p).read().strip()
    return None


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_rows(path: str, tokenizer, *, max_seq_len: int, max_rows: int = 0) -> List[Dict[str, Any]]:
    """Read JSONL rows (messages / prompt+response / text) -> token IDs."""
    rows: List[Dict[str, Any]] = []
    with open(path) as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no + 1}: invalid JSON: {exc}") from exc
            if "messages" in obj and isinstance(obj["messages"], list):
                ids = tokenizer.apply_chat_template(
                    obj["messages"], tokenize=True, add_generation_prompt=False, return_dict=False
                )
            elif "prompt" in obj and "response" in obj:
                msgs = [
                    {"role": "user", "content": str(obj["prompt"])},
                    {"role": "assistant", "content": str(obj["response"])},
                ]
                ids = tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=False, return_dict=False
                )
            elif "text" in obj:
                ids = tokenizer(str(obj["text"]), add_special_tokens=False)["input_ids"]
                if tokenizer.eos_token_id is not None:
                    ids = list(ids) + [int(tokenizer.eos_token_id)]
            else:
                continue
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            if isinstance(ids, torch.Tensor):
                ids = ids.flatten().tolist()
            ids = [int(x) for x in ids][:max_seq_len]
            if len(ids) >= 4:
                rows.append({"ids": ids, "source": os.path.basename(path), "line": line_no + 1})
            if max_rows and len(rows) >= max_rows:
                break
    return rows


@torch.inference_mode()
def precompute_hidden(target, rows: List[Dict[str, Any]], *, device,
                      autocast_dtype: Optional[torch.dtype],
                      store_dtype: torch.dtype, log_every: int = 10) -> List[torch.Tensor]:
    """Run the frozen backbone once per row; return CPU hidden states."""
    from contextlib import nullcontext

    lm = target.model.language_model
    lm.eval()
    out_hidden: List[torch.Tensor] = []
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        ids = torch.tensor(row["ids"], dtype=torch.long, device=device)[None]
        ctx = (torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=True)
               if (autocast_dtype is not None and device.type == "cuda") else nullcontext())
        with ctx:
            hidden = lm(input_ids=ids, use_cache=False, output_hidden_states=False).last_hidden_state[0]
        out_hidden.append(hidden.to(device="cpu", dtype=store_dtype))
        if (i + 1) % log_every == 0 or i + 1 == len(rows):
            log(f"precompute {i + 1}/{len(rows)} rows, "
                f"{sum(len(r['ids']) for r in rows[:i + 1])} tokens, "
                f"{time.perf_counter() - t0:.1f}s")
    return out_hidden


def sample_anchor_batch(rows: List[Dict[str, Any]], hidden: List[torch.Tensor],
                        indices: List[int], rng: random.Random, gamma: int,
                        anchors: int) -> Dict[str, torch.Tensor]:
    """Sample anchor positions -> cond hidden [N,H], input ids [N,gamma], labels, teacher hidden."""
    cond_list, in_list, lab_list, teacher_list = [], [], [], []
    for _ in range(anchors):
        for _attempt in range(50):
            idx = indices[rng.randrange(len(indices))]
            ids = rows[idx]["ids"]
            # t = last cached token; need tokens t+1 .. t+gamma+1
            max_t = len(ids) - gamma - 2
            if max_t < 0:
                continue
            t = rng.randint(0, max_t)
            h = hidden[idx]
            cond_list.append(h[t])
            in_list.append(torch.tensor(ids[t + 1: t + 1 + gamma], dtype=torch.long))
            lab_list.append(torch.tensor(ids[t + 2: t + 2 + gamma], dtype=torch.long))
            teacher_list.append(h[t + 1: t + 1 + gamma])
            break
    if not cond_list:
        raise RuntimeError("No valid anchors: sequences shorter than gamma+2 tokens")
    return {
        "cond": torch.stack(cond_list),
        "input_ids": torch.stack(in_list),
        "labels": torch.stack(lab_list),
        "teacher_hidden": torch.stack(teacher_list),
    }


def fixed_anchor_batch(rows: List[Dict[str, Any]], hidden: List[torch.Tensor],
                       indices: List[int], gamma: int, anchors: int, seed: int):
    rng = random.Random(seed)
    return sample_anchor_batch(rows, hidden, indices, rng, gamma, anchors)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #

def draft_loss_terms(head: DraftHead, lm_head: torch.nn.Module, embeddings: torch.nn.Module,
                     batch: Dict[str, torch.Tensor], *, device,
                     weights: torch.Tensor, kl_weight: float, ce_weight: float,
                     accept_weight: float, hidden_weight: float,
                     amp_dtype: Optional[torch.dtype],
                     chunk_anchors: int = 2) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Distillation loss, chunked over anchors to bound [N,gamma,vocab] memory."""
    from contextlib import nullcontext

    cond_all = batch["cond"].to(device, non_blocking=True)
    in_all = batch["input_ids"].to(device, non_blocking=True)
    lab_all = batch["labels"].to(device, non_blocking=True)
    teacher_all = batch["teacher_hidden"].to(device, non_blocking=True)
    n = cond_all.shape[0]
    gamma = in_all.shape[1]
    total_numerator = cond_all.new_zeros((), dtype=torch.float32)
    total_weight = 0.0
    ce_sum = kl_sum = acc_sum = hidden_sum = 0.0
    correct = 0
    count = 0
    ctx = (torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
           if (amp_dtype is not None and device.type == "cuda") else nullcontext())
    for start in range(0, n, max(1, chunk_anchors)):
        end = min(n, start + max(1, chunk_anchors))
        cond = cond_all[start:end]
        input_ids = in_all[start:end]
        labels = lab_all[start:end]
        teacher_hidden = teacher_all[start:end]
        with ctx:
            student_hidden = head(cond, input_ids, embeddings)  # [n,gamma,H]
        student_logits = DraftHead.lm_head_logits(student_hidden, lm_head).float()
        hidden_mse = (student_hidden.float() - teacher_hidden.float()).pow(2).mean(dim=-1)
        with torch.no_grad():
            teacher_logits = DraftHead.lm_head_logits(
                teacher_hidden.to(lm_head.weight.dtype), lm_head
            ).float()
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
        student_logp = F.log_softmax(student_logits, dim=-1)
        kl = (teacher_prob * (teacher_logp - student_logp)).sum(dim=-1)  # [n, gamma]
        ce = F.cross_entropy(
            student_logits.reshape(-1, student_logits.shape[-1]),
            labels.reshape(-1), reduction="none"
        ).reshape(end - start, gamma)
        if accept_weight > 0:
            teacher_argmax = teacher_logits.argmax(dim=-1)
            accept_ce = F.cross_entropy(
                student_logits.reshape(-1, student_logits.shape[-1]),
                teacher_argmax.reshape(-1), reduction="none"
            ).reshape(end - start, gamma)
        else:
            accept_ce = torch.zeros_like(ce)
        with torch.no_grad():
            pred = student_logits.argmax(dim=-1)
            correct += int((pred == labels).sum().item())
            count += int(labels.numel())
            ce_sum += float(ce.detach().mean().item()) * (end - start)
            kl_sum += float(kl.detach().mean().item()) * (end - start)
            acc_sum += float(accept_ce.detach().mean().item()) * (end - start)
            hidden_sum += float(hidden_mse.detach().mean().item()) * (end - start)
        per_pos = (kl_weight * kl + ce_weight * ce + accept_weight * accept_ce
                   + hidden_weight * hidden_mse)
        weighted = per_pos * weights[None, :]
        denom = weights.sum() * (end - start)
        total_numerator = total_numerator + (weighted.sum() / denom)
        total_weight += 1.0
    loss = total_numerator / max(1.0, total_weight)
    metrics = {
        "loss": float(loss.detach().item()),
        "kl": kl_sum / max(1, n),
        "ce": ce_sum / max(1, n),
        "accept_ce": acc_sum / max(1, n),
        "hidden_mse": hidden_sum / max(1, n),
        "teacher_accept_rate": correct / max(1, count),
    }
    return loss, metrics


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default=SENSENOVA_PROFILE.model_id)
    p.add_argument("--model-path", default=None, help="local snapshot dir (optional)")
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--data-jsonl", default="data/sanity_slice.jsonl")
    p.add_argument("--output-dir", default="out/snl-drafter")
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--gamma", type=int, default=4, help="draft block length used in training")
    p.add_argument("--anchors-per-step", type=int, default=4)
    p.add_argument("--loss-chunk-anchors", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--val-rows", type=int, default=2)
    p.add_argument("--val-anchors", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=15)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=0.9)
    p.add_argument("--ce-weight", type=float, default=0.1)
    p.add_argument("--accept-weight", type=float, default=0.0,
                   help="optional speculative acceptance loss (CE toward target argmax)")
    p.add_argument("--hidden-weight", type=float, default=0.0,
                   help="hidden-state distillation MSE against target hidden")
    p.add_argument("--loss-decay-gamma", type=float, default=7.0)
    p.add_argument("--draft-dim", type=int, default=1024)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--ffn-dim", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--max-positions", type=int, default=32)
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p.add_argument("--grad-checkpoint", dest="grad_checkpoint", action="store_true", default=True)
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto: bf16 on sm80+, fp16 on V100/sm70, fp32 on CPU")
    p.add_argument("--no-bf16", dest="dtype", action="store_const", const="fp16")
    p.add_argument("--bf16", dest="dtype", action="store_const", const="bf16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--hf-token", default=_default_token())
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.skip_hash_check:
        os.environ["SNL_SKIP_HASH_CHECK"] = "1"
    os.makedirs(args.output_dir, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.hf_token:
        os.environ.setdefault("HF_TOKEN", args.hf_token)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.dtype == "auto":
        if device.type == "cuda":
            cap = torch.cuda.get_device_capability()
            use_bf16 = cap[0] >= 8 and torch.cuda.is_bf16_supported()
            compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
        else:
            compute_dtype = torch.float32
    else:
        compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                         "fp32": torch.float32}[args.dtype]
    amp_dtype = compute_dtype if (device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)) else None
    target_dtype = compute_dtype
    store_dtype = compute_dtype if device.type == "cuda" else torch.float32
    log(f"compute dtype={compute_dtype} amp={amp_dtype} target={target_dtype}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    profile = SENSENOVA_PROFILE
    if args.model_id != profile.model_id:
        raise SystemExit(f"This trainer targets {profile.model_id}, got {args.model_id}")
    path = resolve_snapshot(profile, args.model_path, token=args.hf_token)
    tokenizer = load_tokenizer(profile, path, token=args.hf_token)
    log(f"loading frozen target from {path} dtype={target_dtype}")
    target = load_model(profile, path, device=device, dtype=target_dtype, token=args.hf_token)
    lm = target.model.language_model
    lm_head = target.lm_head

    rows = load_rows(args.data_jsonl, tokenizer, max_seq_len=args.max_seq_len,
                     max_rows=args.max_rows)
    if len(rows) < 2:
        raise SystemExit(f"Need at least 2 usable rows in {args.data_jsonl} (got {len(rows)})")
    log(f"loaded {len(rows)} rows from {args.data_jsonl}; "
        f"tokens min/mean/max = {min(len(r['ids']) for r in rows)}/"
        f"{sum(len(r['ids']) for r in rows) / len(rows):.0f}/"
        f"{max(len(r['ids']) for r in rows)}")

    # Reserve the tail rows for validation.
    val_n = min(max(1, args.val_rows), max(1, len(rows) // 4))
    train_rows = rows[:-val_n]
    val_rows_list = rows[-val_n:]
    train_hidden = precompute_hidden(target, train_rows, device=device, autocast_dtype=amp_dtype, store_dtype=store_dtype)
    val_hidden = precompute_hidden(target, val_rows_list, device=device, autocast_dtype=amp_dtype, store_dtype=store_dtype)
    train_indices = list(range(len(train_rows)))
    val_indices = list(range(len(val_rows_list)))
    train_gamma = max(2, int(args.gamma))
    val_batch = fixed_anchor_batch(
        val_rows_list, val_hidden, val_indices, train_gamma,
        min(args.val_anchors, max(1, len(val_rows_list) * 4)), seed=args.seed + 17,
    )

    dcfg = DraftConfig(
        hidden_size=profile.hidden_size,
        draft_dim=args.draft_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        max_positions=max(args.max_positions, train_gamma + 2),
        vocab_size=profile.vocab_size,
        dropout=args.dropout,
        use_target_lm_head=True,
    )
    # Keep master weights in FP32 for stable AdamW (FP16 optimiser state can
    # underflow/overflow on the first step); autocast handles FP16/BF16 compute.
    draft_dtype = torch.float32
    infer_dtype = compute_dtype
    head = DraftHead(dcfg).to(device=device, dtype=draft_dtype)
    head.gradient_checkpointing = bool(args.grad_checkpoint)
    head.train()
    n_params = head.num_parameters()
    log(f"draft head: {n_params:,} params ({100 * n_params / 9.4e9:.3f}% of 9.4B target), "
        f"dim={dcfg.draft_dim} layers={dcfg.num_layers} heads={dcfg.num_heads}")

    weights = torch.exp(
        -torch.arange(train_gamma, dtype=torch.float32, device=device) / max(1e-6, args.loss_decay_gamma)
    )
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return args.lr * max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    @torch.inference_mode()
    def evaluate() -> Dict[str, float]:
        head.eval()
        _, m = draft_loss_terms(
            head, lm_head, lm.embed_tokens, val_batch, device=device, weights=weights,
            kl_weight=args.kl_weight, ce_weight=args.ce_weight,
            accept_weight=args.accept_weight, hidden_weight=args.hidden_weight,
            amp_dtype=amp_dtype,
            chunk_anchors=args.loss_chunk_anchors,
        )
        head.train()
        return m

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    mf = open(metrics_path, "a")
    rng = random.Random(args.seed)
    t_start = time.perf_counter()
    last_eval = None
    best_eval = float("inf")
    step_times: List[float] = []

    for step in range(args.max_steps):
        t0 = time.time()
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        batch = sample_anchor_batch(
            train_rows, train_hidden, train_indices, rng, train_gamma, args.anchors_per_step
        )
        loss, terms = draft_loss_terms(
            head, lm_head, lm.embed_tokens, batch, device=device, weights=weights,
            kl_weight=args.kl_weight, ce_weight=args.ce_weight,
            accept_weight=args.accept_weight, hidden_weight=args.hidden_weight,
            amp_dtype=amp_dtype,
            chunk_anchors=args.loss_chunk_anchors,
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        step_t = time.time() - t0
        step_times.append(step_t)
        rec = {
            "step": step + 1,
            "loss": terms["loss"],
            "kl": terms["kl"],
            "ce": terms["ce"],
            "accept_ce": terms["accept_ce"],
            "hidden_mse": terms["hidden_mse"],
            "teacher_accept_rate": terms["teacher_accept_rate"],
            "lr": lr,
            "grad_norm": float(grad_norm),
            "step_seconds": step_t,
            "elapsed_seconds": time.perf_counter() - t_start,
        }
        if device.type == "cuda":
            rec["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
        mf.write(json.dumps(rec) + "\n")
        mf.flush()

        if (step + 1) % 10 == 0 or step == 0:
            log(f"step {step + 1}/{args.max_steps} loss={terms['loss']:.4f} "
                f"kl={terms['kl']:.3f} ce={terms['ce']:.3f} "
                f"accept_rate={terms['teacher_accept_rate']:.3f} "
                f"lr={lr:.2e} {step_t:.2f}s/step")
        if (step + 1) % args.eval_every == 0:
            last_eval = evaluate()
            log(f"eval @{step + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in last_eval.items()))
            if last_eval["loss"] < best_eval:
                best_eval = last_eval["loss"]
                save_drafter(args.output_dir, head, profile,
                             metrics={"step": step + 1, "eval": last_eval},
                             block_size=16)
                log(f"  saved best checkpoint (eval_loss={best_eval:.4f})")
        if (step + 1) % args.save_every == 0:
            save_drafter(args.output_dir, head, profile,
                         metrics={"step": step + 1, "eval": last_eval}, block_size=16)
    mf.close()

    if last_eval is None:
        last_eval = evaluate()
    summary = {
        "model_id": profile.model_id,
        "model_revision": profile.revision,
        "steps": args.max_steps,
        "gamma": train_gamma,
        "max_seq_len": args.max_seq_len,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows_list),
        "draft_parameters": n_params,
        "dtype": str(compute_dtype),
        "draft_config": dcfg.to_dict(),
        "train_loss_last": rec["loss"],
        "val_loss": last_eval,
        "best_val_loss": best_eval,
        "learning_rate": args.lr,
        "kl_weight": args.kl_weight,
        "ce_weight": args.ce_weight,
        "accept_weight": args.accept_weight,
        "hidden_weight": args.hidden_weight,
        "seconds": time.perf_counter() - t_start,
        "mean_step_seconds": sum(step_times) / max(1, len(step_times)),
        "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0,
    }
    save_drafter(args.output_dir, head, profile,
                 metrics={"step": args.max_steps, "eval": last_eval, "summary": summary},
                 block_size=16)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Cast master weights to the inference dtype (bf16/fp16) for export, then
    # save/load sanity check: reload into a fresh head and compare outputs.
    head = head.to(device=device, dtype=infer_dtype)
    save_drafter(args.output_dir, head, profile,
                 metrics={"step": args.max_steps, "eval": last_eval, "summary": summary},
                 block_size=16)
    head.eval().requires_grad_(False)
    loaded = load_drafter(target, profile, args.output_dir, device=device, dtype=infer_dtype)
    with torch.no_grad():
        cond = batch["cond"][:2].to(device).to(infer_dtype)
        input_ids = batch["input_ids"][:2].to(device)
        a = head(cond, input_ids, lm.embed_tokens)
        b = loaded(cond, input_ids, lm.embed_tokens)
    parity = float((a.float() - b.float()).abs().max().item())
    log(f"checkpoint reload parity maxdiff={parity:.3e} -> {args.output_dir}")
    if parity != 0.0:
        raise SystemExit("Checkpoint reload parity check failed")
    log(f"DONE val_loss={last_eval['loss']:.4f} "
        f"time={summary['seconds']:.1f}s peak={summary['peak_vram_gib']:.1f}GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
