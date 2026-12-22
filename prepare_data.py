#!/usr/bin/env python3
"""Build long-context SFT data for SenseNova-Loop-9B (/ Qwen3.5 family).

Design points that differ from the 2048-token LFM3 run:

  * no mid-content truncation: a sample that renders longer than ``--max-seq-len``
    is dropped and counted, never cut.  (Report the drop rate per source; if it
    is high, raise --max-seq-len instead of cutting.)
  * datasets are limited by *rows*, not by tokens.
  * assistant-only loss: masks are computed against the real chat template by
    rendering prefix/suffix boundaries, so the model is trained on its own
    answer tokens (including <|im_end|>) and nothing else.
  * rows are stored pre-tokenised, with the loss mask as [start, end) ranges,
    so the trainer never has to re-tokenise on the GPU box.

Outputs (in --out-dir):
  train.jsonl / valid.jsonl   {"ids": [...], "mask": [[s,e],...], "src": key}
  manifest.json               per-source counts, drop stats, token by source
  manifest.txt                human-readable summary

Usage:
  python prepare_data.py --out-dir ./data --max-seq-len 32768 \
      --rows-per-source 4000 --valid-rows 400
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets_snl import DATASETS, iter_rows  # noqa: E402

ROLES = {"system", "user", "assistant", "tool"}


def _default_token() -> str | None:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    p = os.path.expanduser("~/.hf_token")
    if os.path.exists(p):
        return open(p).read().strip()
    return None


def log(msg: str) -> None:
    print(f"[data] {msg}", flush=True)


def sanitize(msgs: Any) -> Optional[List[Dict[str, str]]]:
    """Normalise a message list into something the SenseNova template accepts."""
    if isinstance(msgs, str):
        return [{"role": "user", "content": msgs.strip()}] if msgs.strip() else None
    if not isinstance(msgs, list) or not msgs:
        return None
    out: List[Dict[str, str]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).lower()
        if role not in ROLES:
            role = "user" if role in ("human", "input") else "assistant"
        content = m.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        if not content.strip() and role != "assistant":
            continue
        out.append({"role": role, "content": content})
    if not out:
        return None
    # system only allowed first; fold any later system message into the next user turn
    first_sys = out[0]["role"] == "system"
    clean: List[Dict[str, str]] = []
    for i, m in enumerate(out):
        if m["role"] == "system" and i != 0:
            if first_sys:
                continue
            clean.append({"role": "user", "content": m["content"]})
            continue
        clean.append(m)
    if not any(m["role"] == "user" for m in clean):
        return None
    if not any(m["role"] == "assistant" and m["content"].strip() for m in clean):
        return None
    # the template raises on an assistant turn with no preceding user turn
    if clean[0]["role"] == "assistant":
        clean.insert(0, {"role": "user", "content": "Continue."})
    return clean


def render(tok, msgs: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=add_generation_prompt
    )


ASSIST_HDR = "<|im_start|>assistant\n"
IM_END = "<|im_end|>\n"


def tokenize_with_mask(tok, msgs: List[Dict[str, str]], max_len: int) -> Optional[Tuple[List[int], List[List[int]]]]:
    """Tokenise a conversation and return (ids, loss ranges over assistant blocks).

    The chat template has no ``{% generation %}`` markers, so the assistant
    blocks are located in the rendered text (each starts at the assistant
    header and ends at the terminating ``<|im_end|>\\n``) and then mapped to
    token spans through the tokenizer's offset mapping.  Character-level spans
    are used because prefix tokenisation is not stable: ``\\n`` + ``\\n`` merges
    into one ``\\n\\n`` token across the header boundary.
    """
    try:
        full = render(tok, msgs)
    except Exception:
        return None
    if not full:
        return None
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if not ids or len(ids) > max_len:
        return None
    offsets = enc["offset_mapping"]

    char_spans: List[Tuple[int, int]] = []
    cursor = 0
    for m in msgs:
        if m["role"] != "assistant":
            continue
        hdr = full.find(ASSIST_HDR, cursor)
        if hdr < 0:
            return None
        start = hdr + len(ASSIST_HDR)  # the header is on the prompt side
        end = full.find(IM_END, start)
        if end < 0:
            return None
        end += len(IM_END)
        # an assistant turn with empty content still has a header+im_end span;
        # mask it anyway -- the model should learn to stop, not loop.
        if end > start:
            char_spans.append((start, end))
        cursor = end

    if not char_spans:
        return None

    ranges: List[List[int]] = []
    for cs, ce in char_spans:
        idxs = [i for i, (a, b) in enumerate(offsets) if b > cs and a < ce]
        if not idxs:
            continue
        s, e = idxs[0], idxs[-1] + 1
        if ranges and s < ranges[-1][1]:
            s = ranges[-1][1]
        if e > s:
            ranges.append([s, e])
    if not ranges:
        return None
    return ids, ranges


def pct(vals: List[int], q: float) -> int:
    if not vals:
        return 0
    vals = sorted(vals)
    k = min(len(vals) - 1, int(q * (len(vals) - 1)))
    return vals[k]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="./data")
    p.add_argument("--model-id", default="sensenova/SenseNova-Loop-9B")
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--rows-per-source", type=int, default=4000,
                   help="row cap per source; 0 = whole dataset")
    p.add_argument("--token-budget", type=int, default=0,
                   help="total token budget across sources (0 = row caps only). "
                        "Each source gets budget/n_sources and stops when it is "
                        "reached, so one huge repo cannot eat the corpus. "
                        "This limits *rows*, never a sample: nothing is truncated.")
    p.add_argument("--rows-scale", type=float, default=1.0,
                   help="multiplier on --rows-per-source (per-source cap only)")
    p.add_argument("--valid-rows", type=int, default=300,
                   help="target number of validation rows")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--streaming", action="store_true", default=True)
    p.add_argument("--no-streaming", dest="streaming", action="store_false")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN") or _default_token())
    p.add_argument("--list-datasets", action="store_true")
    args = p.parse_args()

    if args.list_datasets:
        for d in DATASETS:
            print(f"{d['key']:22s} {d['repo']:60s} limit={d.get('limit')}")
        return 0

    if args.hf_token:
        os.environ.setdefault("HF_TOKEN", args.hf_token)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True,
                                        token=args.hf_token or None)
    log(f"tokenizer loaded: vocab={len(tok)} template_ok={'<|im_start|>' in tok.chat_template}")

    selected = [d for d in DATASETS if (not args.only or d["key"] in args.only)
                and d["key"] not in args.skip]
    src_quota = int(args.token_budget / max(1, len(selected))) if args.token_budget else 0
    if src_quota:
        log(f"token budget {args.token_budget/1e6:.1f}M -> {src_quota/1e6:.2f}M per source "
            f"({len(selected)} sources)")

    rng = random.Random(args.seed)
    train_f = open(os.path.join(args.out_dir, "train.jsonl"), "wb")
    valid_f = open(os.path.join(args.out_dir, "valid.jsonl"), "wb")
    train_idx_f = open(os.path.join(args.out_dir, "train.idx.jsonl"), "w")
    valid_idx_f = open(os.path.join(args.out_dir, "valid.idx.jsonl"), "w")

    stats: Dict[str, Dict[str, int]] = {}
    lengths: List[int] = []
    per_src_lens: Dict[str, List[int]] = {}
    seen_src_tokens = 0
    valid_so_far = 0
    t0 = time.time()
    n_sent_train = 0
    n_sent_valid = 0

    for entry in selected:
        key = entry["key"]
        cap = args.rows_per_source
        if cap > 0:
            cap = max(1, int(cap * args.rows_scale))
        else:
            cap = entry.get("limit") or 10**9
        st = dict(rows=0, kept=0, too_long=0, empty=0, train=0, valid=0,
                  tokens=0, len_dropped_tokens=0, quota_hit=0)
        lens: List[int] = []
        try:
            it = iter_rows(entry, max_rows=cap, seed=rng.randint(0, 10**6),
                           streaming=args.streaming)
            for raw in it:
                st["rows"] += 1
                msgs = sanitize(raw)
                if msgs is None:
                    st["empty"] += 1
                    continue
                res = tokenize_with_mask(tok, msgs, args.max_seq_len)
                if res is None:
                    # distinguish too-long from malformed
                    try:
                        n = len(tok.encode(render(tok, msgs), add_special_tokens=False))
                    except Exception:
                        n = 0
                    if n > args.max_seq_len:
                        st["too_long"] += 1
                        st["len_dropped_tokens"] += n
                    else:
                        st["empty"] += 1
                    continue
                ids, mask = res
                rec = {"ids": ids, "mask": mask, "src": key}
                line = (json.dumps(rec) + "\n").encode()
                is_valid = (valid_so_far < args.valid_rows) and (
                    rng.random() < 2.0 / 17.0
                    or st["valid"] < max(0, args.valid_rows // max(1, len(selected)) - 1)
                )
                if is_valid:
                    off = valid_f.tell()
                    valid_f.write(line)
                    valid_idx_f.write(json.dumps({"o": off, "n": len(ids), "s": key}) + "\n")
                    st["valid"] += 1
                    valid_so_far += 1
                    n_sent_valid += 1
                else:
                    off = train_f.tell()
                    train_f.write(line)
                    train_idx_f.write(json.dumps({"o": off, "n": len(ids), "s": key}) + "\n")
                    st["train"] += 1
                    n_sent_train += 1
                st["kept"] += 1
                st["tokens"] += len(ids)
                lens.append(len(ids))
                lengths.append(len(ids))
                if src_quota and st["tokens"] >= src_quota:
                    st["quota_hit"] = 1
                    break
        except Exception as e:
            log(f"  [{key}] ERROR {type(e).__name__}: {str(e)[:200]}")
        stats[key] = st
        per_src_lens[key] = lens
        log(f"{key:22s} rows={st['rows']:6d} kept={st['kept']:6d} too_long={st['too_long']:5d} "
            f"train={st['train']:6d} valid={st['valid']:4d} tokens={st['tokens']/1e6:8.2f}M")

    train_f.close()
    valid_f.close()
    train_idx_f.close()
    valid_idx_f.close()

    total = len(lengths)
    manifest = {
        "model_id": args.model_id,
        "max_seq_len": args.max_seq_len,
        "rows_per_source": args.rows_per_source,
        "token_budget": args.token_budget,
        "rows_scale": args.rows_scale,
        "valid_rows": args.valid_rows,
        "streaming": args.streaming,
        "seed": args.seed,
        "total_kept": total,
        "train_rows": n_sent_train,
        "valid_rows_out": n_sent_valid,
        "total_tokens": sum(lengths),
        "tokens_kept": sum(lengths) - stats.get("_x", {}).get("tokens", 0),
        "length_p50": pct(lengths, 0.50),
        "length_p90": pct(lengths, 0.90),
        "length_p99": pct(lengths, 0.99),
        "length_max": max(lengths) if lengths else 0,
        "sources": stats,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        f"SenseNova-Loop-9B SFT data — max_seq_len={args.max_seq_len}",
        f"train={n_sent_train} valid={n_sent_valid} tokens={manifest['total_tokens']/1e6:.2f}M",
        f"len p50={manifest['length_p50']} p90={manifest['length_p90']} "
        f"p99={manifest['length_p99']} max={manifest['length_max']}",
        "",
        f"{'source':22s} {'rows':>7s} {'kept':>7s} {'too_long':>8s} {'train':>7s} {'valid':>5s} {'Mtok':>8s}",
    ]
    for k, st in stats.items():
        lines.append(f"{k:22s} {st['rows']:7d} {st['kept']:7d} {st['too_long']:8d} "
                     f"{st['train']:7d} {st['valid']:5d} {st['tokens']/1e6:8.2f}")
    with open(os.path.join(args.out_dir, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
