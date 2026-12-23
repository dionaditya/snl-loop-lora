#!/usr/bin/env python3
"""Verify and benchmark SenseNovaLoopDecoder against standalone SenseNova-Loop-9B.

Checks:
  * greedy output equivalence (exact token match) for each gamma;
  * prefill next-token distribution parity vs a standalone target forward
    (KLD and max |logit| difference, expected ~0 because the same forward is
    used);
  * benchmark: TTFT, decode tok/s, mean accepted draft length (alpha / tau),
    draft overhead, rollback/replay counts, speedup vs target-only decoding
    across gamma in {2, 4, 6, 8}, with warmup and CUDA event timing.

Example:
  python eval_sensenova_loopmax.py --model-path models/sensenova-loop \
      --checkpoint out/snl-drafter --data-jsonl data/sanity_slice.jsonl \
      --gammas 2,4,6,8 --max-new-tokens 64 --warmup 2 --out out/eval_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loopmax.inference.api import LoopMax
from loopmax.models.profiles import (SENSENOVA_PROFILE, load_model,
                                     load_tokenizer, resolve_snapshot)


def log(msg: str) -> None:
    print(f"[eval] {msg}", flush=True)


def _default_token() -> Optional[str]:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    p = os.path.expanduser("~/.hf_token")
    if os.path.exists(p):
        return open(p).read().strip()
    return None


def load_prompts(path: str, tokenizer, *, max_prompts: int, max_prompt_tokens: int) -> List[Dict[str, Any]]:
    prompts: List[Dict[str, Any]] = []
    with open(path) as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            preview = ""
            if "messages" in obj and isinstance(obj["messages"], list):
                msgs = [m for m in obj["messages"] if isinstance(m, dict)
                        and m.get("role") in ("system", "user", "assistant")
                        and isinstance(m.get("content"), str)]
                # Keep conversation up to the last user turn (drop trailing assistant).
                while msgs and msgs[-1]["role"] == "assistant":
                    msgs = msgs[:-1]
                if not msgs or msgs[-1]["role"] != "user":
                    continue
                preview = msgs[-1]["content"][:160]
                ids = tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, return_dict=False
                )
            elif "prompt" in obj:
                msgs = [{"role": "user", "content": str(obj["prompt"])}]
                preview = str(obj["prompt"])[:160]
                ids = tokenizer.apply_chat_template(
                    msgs, tokenize=True, add_generation_prompt=True, return_dict=False
                )
            elif "text" in obj:
                preview = str(obj["text"])[:160]
                ids = tokenizer(str(obj["text"]), add_special_tokens=False)["input_ids"]
            else:
                continue
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            if isinstance(ids, torch.Tensor):
                ids = ids.flatten().tolist()
            ids = [int(x) for x in ids]
            if max_prompt_tokens and len(ids) > max_prompt_tokens:
                ids = ids[-max_prompt_tokens:]
            if len(ids) < 2:
                continue
            prompts.append({"ids": ids, "preview": preview, "line": line_no + 1})
            if len(prompts) >= max_prompts:
                break
    if not prompts:
        raise SystemExit(f"No usable prompts found in {path}")
    return prompts


def kld_and_maxdiff(logits_target: torch.Tensor, logits_other: torch.Tensor) -> Tuple[float, float]:
    """KL(p_target || p_other) and max abs logit diff in FP32."""
    lt = logits_target.float()
    lo = logits_other.float()
    logp = F.log_softmax(lt, dim=-1)
    logq = F.log_softmax(lo, dim=-1)
    p = logp.exp()
    kld = float((p * (logp - logq)).sum(-1).item())
    maxdiff = float((lt - lo).abs().max().item())
    return kld, maxdiff


def summarize_runs(runs: List[Dict[str, Any]], baseline_seconds: Optional[List[float]] = None) -> Dict[str, Any]:
    keys = ["ttft_ms", "decode_ms", "total_ms", "decode_tok_s", "alpha", "tau",
            "draft_ms", "verify_ms", "draft_overhead_ratio", "rollbacks",
            "replayed_tokens", "proposed_tokens", "accepted_draft_tokens"]
    out: Dict[str, Any] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[f"{k}_mean"] = statistics.mean(vals)
        out[f"{k}_median"] = statistics.median(vals)
    if baseline_seconds is not None and len(baseline_seconds) == len(runs):
        speeds = [b / max(1e-9, float(r["decode_ms"]) / 1000.0)
                  for b, r in zip(baseline_seconds, runs)]
        out["speedup_mean"] = statistics.mean(speeds)
        out["speedup_median"] = statistics.median(speeds)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default=SENSENOVA_PROFILE.model_id)
    p.add_argument("--model-path", default=None)
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-jsonl", default="data/sanity_slice.jsonl")
    p.add_argument("--num-prompts", type=int, default=3)
    p.add_argument("--max-prompt-tokens", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--gammas", default="2,4,6,8")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--equiv-prompts", type=int, default=2)
    p.add_argument("--equiv-tokens", type=int, default=32)
    p.add_argument("--allow-mismatch", action="store_true")
    p.add_argument("--out", default="out/eval_results.json")
    p.add_argument("--opt-seed", type=int, default=None)
    p.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    args = p.parse_args(argv)

    if args.skip_hash_check:
        os.environ["SNL_SKIP_HASH_CHECK"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    token = _default_token()
    if token:
        os.environ.setdefault("HF_TOKEN", token)
    gammas = [int(x) for x in args.gammas.split(",") if x.strip()]
    if not gammas or any(g <= 0 for g in gammas):
        raise SystemExit("--gammas must list positive integers")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    log(f"torch {torch.__version__} device={device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        bf16_ok = bool(props.major >= 8 and torch.cuda.is_bf16_supported())
        target_dtype = torch.bfloat16 if bf16_ok else torch.float16
        log(f"GPU {torch.cuda.get_device_name(0)} {props.total_memory / 2**30:.1f} GiB "
            f"sm_{props.major}{props.minor} bf16={bf16_ok} dtype={target_dtype}")
    elif device.type == "mps":
        target_dtype = torch.float16
        log("Apple MPS target dtype=float16")
    else:
        target_dtype = torch.float32
        log("CPU target dtype=float32")

    # Load through the registered facade (also validates checkpoint contract).
    facade = LoopMax.from_pretrained(
        model=None, checkpoint=args.checkpoint, model_path=args.model_path,
        device=str(device), gamma=gammas[0], token=token,
        require_cuda=(device.type == "cuda"), dtype=target_dtype,
    )
    decoder = facade.decoder
    tokenizer = facade.tokenizer
    log(f"loaded profile={facade.profile.model_id}@{facade.profile.revision[:12]} "
        f"drafter_params={decoder.drafter.num_parameters():,} eos={sorted(facade.eos_token_ids)}")

    prompts = load_prompts(args.data_jsonl, tokenizer, max_prompts=args.num_prompts,
                           max_prompt_tokens=args.max_prompt_tokens)
    log(f"using {len(prompts)} prompts from {args.data_jsonl}")
    for i, pr in enumerate(prompts):
        log(f"  prompt {i}: {len(pr['ids'])} tokens | {pr['preview'][:80]!r}")

    results: Dict[str, Any] = {
        "meta": {
            "model_id": facade.profile.model_id,
            "model_revision": facade.profile.revision,
            "checkpoint": os.path.abspath(args.checkpoint),
            "data_jsonl": os.path.abspath(args.data_jsonl),
            "num_prompts": len(prompts),
            "max_new_tokens": args.max_new_tokens,
            "max_prompt_tokens": args.max_prompt_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "gammas": gammas,
            "gpu": (torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)),
            "gpu_vram_gib": (torch.cuda.get_device_properties(0).total_memory / 2**30
                             if device.type == "cuda" else 0.0),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        },
        "prompts": [{"tokens": len(pr["ids"]), "preview": pr["preview"]} for pr in prompts],
    }

    # ------------------------------------------------------------------ #
    # 1. Greedy / distribution equivalence vs standalone target
    # ------------------------------------------------------------------ #
    lm = decoder.lm
    equiv_prompts = prompts[:max(1, min(args.equiv_prompts, len(prompts)))]
    greedy_equiv: Dict[str, Any] = {}
    klds, maxdiffs = [], []
    for pr in equiv_prompts:
        ids = torch.tensor(pr["ids"], dtype=torch.long, device=device)
        with torch.inference_mode():
            hidden = lm(input_ids=ids[None], use_cache=False).last_hidden_state[0][-1]
            logits_standalone = decoder.head(hidden).float()
            logits_prefill, _ = decoder.prefill(ids)
        kld, md = kld_and_maxdiff(logits_standalone, logits_prefill)
        klds.append(kld)
        maxdiffs.append(md)
    results["equivalence"] = {
        "prefill_kld_max": max(klds),
        "prefill_kld_mean": statistics.mean(klds),
        "prefill_logit_maxdiff": max(maxdiffs),
        "greedy": {},
        "sampling_note": (
            "temperature>0 uses standard speculative rejection sampling "
            "(target/draft ratio with residual correction), so it is lossless "
            "but seeded token streams are not expected to be identical to "
            "autoregressive sampling due to different RNG draw order."
        ),
    }
    log(f"prefill parity: KLD max={max(klds):.3e} logit maxdiff={max(maxdiffs):.3e}")

    equiv_tokens = min(args.equiv_tokens, args.max_new_tokens)
    base_outputs: List[List[int]] = []
    for pr in equiv_prompts:
        gen = decoder.generate(pr["ids"], max_new_tokens=equiv_tokens, temperature=0.0,
                               speculative=False, seed=args.seed)
        base_outputs.append(gen.token_ids)
    for gamma in gammas:
        matched = 0
        mismatches = []
        for i, (pr, base_ids) in enumerate(zip(equiv_prompts, base_outputs)):
            gen = decoder.generate(pr["ids"], max_new_tokens=equiv_tokens, temperature=0.0,
                                   speculative=True, gamma=gamma, seed=args.seed)
            if gen.token_ids == base_ids:
                matched += 1
            else:
                first_bad = next(
                    (j for j, (a, b) in enumerate(zip(base_ids, gen.token_ids)) if a != b),
                    min(len(base_ids), len(gen.token_ids))
                )
                mismatches.append({
                    "prompt": i, "first_mismatch": first_bad,
                    "baseline": base_ids[:32], "speculative": gen.token_ids[:32],
                })
        greedy_equiv[str(gamma)] = {
            "matched_prompts": matched,
            "total_prompts": len(equiv_prompts),
            "all_match": matched == len(equiv_prompts),
            "mismatches": mismatches,
        }
        log(f"greedy equivalence gamma={gamma}: {matched}/{len(equiv_prompts)} prompts exact")
    results["equivalence"]["greedy"] = greedy_equiv
    greedy_all = all(v["all_match"] for v in greedy_equiv.values())

    # ------------------------------------------------------------------ #
    # 2. Benchmark target-only vs speculative across gammas
    # ------------------------------------------------------------------ #
    def timed_run(prompt_ids: List[int], gamma: int, speculative: bool, seed: int) -> Tuple[Dict[str, Any], List[int]]:
        if device.type == "cuda":
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        wall0 = time.perf_counter()
        gen = decoder.generate(
            prompt_ids, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p,
            seed=seed, speculative=speculative, gamma=gamma,
        )
        if device.type == "cuda":
            ev1.record()
            torch.cuda.synchronize()
            outer_ms = ev0.elapsed_time(ev1)
        else:
            outer_ms = (time.perf_counter() - wall0) * 1000.0
        rec = {
            "ttft_ms": gen.ttft_seconds * 1000.0,
            "decode_ms": gen.decode_seconds * 1000.0,
            "total_ms": gen.total_seconds * 1000.0,
            "outer_cuda_event_ms": outer_ms,
            "decode_tok_s": gen.tokens_per_second,
            "alpha": gen.alpha,
            "tau": gen.tau,
            "draft_ms": gen.draft_seconds * 1000.0,
            "verify_ms": gen.verify_seconds * 1000.0,
            "draft_overhead_ratio": (
                gen.draft_seconds / max(1e-9, gen.draft_seconds + gen.verify_seconds)
            ),
            "rollbacks": gen.rollbacks,
            "replayed_tokens": gen.replayed_tokens,
            "proposed_tokens": gen.proposed_tokens,
            "accepted_draft_tokens": gen.accepted_draft_tokens,
            "rounds": gen.verification_rounds,
            "num_tokens": len(gen.token_ids),
        }
        return rec, gen.token_ids

    base_runs: List[Dict[str, Any]] = []
    base_outputs_bench: List[List[int]] = []
    log("benchmark baseline target-only ...")
    for pi, pr in enumerate(prompts):
        for _ in range(args.warmup):
            decoder.generate(pr["ids"], max_new_tokens=min(16, args.max_new_tokens),
                             temperature=args.temperature, top_p=args.top_p,
                             seed=args.seed, speculative=False)
        for r in range(args.repeats):
            rec, toks = timed_run(pr["ids"], 0, False, args.seed + r)
            base_runs.append(rec)
            base_outputs_bench.append(toks)
            log(f"  baseline prompt {pi} rep {r}: tok/s={rec['decode_tok_s']:.2f} "
                f"ttft={rec['ttft_ms']:.1f}ms decode={rec['decode_ms']:.1f}ms "
                f"tokens={rec['num_tokens']}")
    baseline_summary = summarize_runs(base_runs)
    results["baseline"] = baseline_summary
    results["baseline_runs"] = base_runs

    benchmarks: Dict[str, Any] = {}
    spec_equiv_all: Dict[str, bool] = {}
    for gamma in gammas:
        runs: List[Dict[str, Any]] = []
        baseline_for_prompt: List[float] = []
        log(f"benchmark speculative gamma={gamma} ...")
        for pi, pr in enumerate(prompts):
            for _ in range(args.warmup):
                decoder.generate(pr["ids"], max_new_tokens=min(16, args.max_new_tokens),
                                 temperature=args.temperature, top_p=args.top_p,
                                 seed=args.seed, speculative=True, gamma=gamma)
            base_secs = [r["decode_ms"] / 1000.0 for r in base_runs[pi * args.repeats:(pi + 1) * args.repeats]]
            for r in range(args.repeats):
                rec, toks = timed_run(pr["ids"], gamma, True, args.seed + r)
                # Compare benchmark output with baseline output (greedy only;
                # seeded sampling uses a different RNG draw order by design).
                if args.temperature == 0:
                    base_tok = base_outputs_bench[pi * args.repeats + r]
                    rec["output_matches_baseline"] = (toks == base_tok)
                else:
                    rec["output_matches_baseline"] = None
                runs.append(rec)
                baseline_for_prompt.append(statistics.mean(base_secs))
                log(f"  gamma={gamma} prompt {pi} rep {r}: tok/s={rec['decode_tok_s']:.2f} "
                    f"alpha={rec['alpha']:.2f} tau={rec['tau']:.2f} "
                    f"ttft={rec['ttft_ms']:.1f}ms decode={rec['decode_ms']:.1f}ms "
                    f"draft={rec['draft_ms']:.1f}ms rollbacks={rec['rollbacks']}")
        summary = summarize_runs(runs, baseline_seconds=baseline_for_prompt)
        summary["output_exact_match_all"] = (
            all(bool(r["output_matches_baseline"]) for r in runs)
            if args.temperature == 0 else None
        )
        benchmarks[str(gamma)] = summary
        spec_equiv_all[str(gamma)] = bool(summary["output_exact_match_all"]) if args.temperature == 0 else True
        results[f"runs_gamma_{gamma}"] = runs
    results["benchmarks"] = benchmarks

    # ------------------------------------------------------------------ #
    # 3. Warnings / verdict
    # ------------------------------------------------------------------ #
    warnings: List[str] = []
    if not greedy_all:
        warnings.append("Greedy speculative output differs from standalone target output")
    if not all(spec_equiv_all.values()):
        warnings.append("Benchmark output token mismatch vs baseline for some prompt/gamma")
    if max(klds) > 1e-3 or max(maxdiffs) > 1e-2:
        warnings.append(f"Prefill distribution differs: KLD={max(klds):.3e}, logit={max(maxdiffs):.3e}")
    for gamma in gammas:
        b = benchmarks[str(gamma)]
        if b["alpha_mean"] < 0.2:
            warnings.append(f"gamma={gamma}: very low alpha={b['alpha_mean']:.3f}; drafter likely undertrained")
        if b["speedup_mean"] <= 1.0:
            warnings.append(f"gamma={gamma}: no speedup ({b['speedup_mean']:.2f}x); reduce gamma or train drafter")
        if b["rollbacks_mean"] > 0.7 * max(1.0, b["proposed_tokens_mean"] / max(1, gammas[0])):
            warnings.append(f"gamma={gamma}: high rollback rate -> frequent linear-state replay overhead")
    results["warnings"] = warnings
    results["greedy_exact_equiv_all"] = greedy_all
    results["verdict"] = "PASS" if greedy_all and not any(
        "mismatch" in w.lower() or "differs" in w.lower() for w in warnings
    ) else "FAIL"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== SenseNova-Loop-9B LoopMax evaluation ===")
    print(f"greedy exact equivalence: {'PASS' if greedy_all else 'FAIL'} | verdict={results['verdict']}")
    print(f"prefill KLD max={max(klds):.3e} logit_maxdiff={max(maxdiffs):.3e}")
    print(f"{'method':<12} {'tok/s':>8} {'TTFT ms':>9} {'decode ms':>10} {'alpha':>7} {'tau':>6} {'speedup':>8} {'draft%':>7}")
    print(f"{'target-only':<12} {baseline_summary['decode_tok_s_mean']:>8.2f} "
          f"{baseline_summary['ttft_ms_mean']:>9.1f} {baseline_summary['decode_ms_mean']:>10.1f} "
          f"{'-':>7} {'-':>6} {'1.00x':>8} {'-':>7}")
    for gamma in gammas:
        b = benchmarks[str(gamma)]
        print(f"{'gamma=' + str(gamma):<12} {b['decode_tok_s_mean']:>8.2f} "
              f"{b['ttft_ms_mean']:>9.1f} {b['decode_ms_mean']:>10.1f} "
              f"{b['alpha_mean']:>7.2f} {b['tau_mean']:>6.2f} "
              f"{b['speedup_mean']:>7.2f}x {100 * b['draft_overhead_ratio_mean']:>6.1f}%")
    if warnings:
        print("\nWarnings / failure modes:")
        for w in warnings:
            print("  - " + w)
    print(f"\nresults -> {os.path.abspath(args.out)}")

    if not greedy_all and not args.allow_mismatch:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
