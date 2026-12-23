# SenseNova-Loop-9B × LoopMax — Architecture & State-Handoff Audit

Reference reviewed: `haiquanlu/LoopMax` (Apache-2.0) `loopmax/inference/api.py`,
`inference/ouro.py`, `inference/huginn.py`, `inference/checkpoint.py`,
`inference/generate.py`, `inference/sampling.py`, `models/profiles.py`,
`models/ouro.py`, `training/objective.py`.
Target reviewed: `sensenova/SenseNova-Loop-9B` @ revision
`ca05fa026b14e19a897afaa0c38d07809e84aabb`
(`config.json`, `tokenizer_config.json`, `chat_template.jinja`,
`modeling_sensenova_loop.py`) running on `transformers==5.18.0` with the
Qwen3.5 hybrid stack (`transformers/models/qwen3_5/modeling_qwen3_5.py`).

## 1. LoopMax reference contract (what the decoder relies on)

- `models/profiles.py`: `TargetProfile` pins model ID, revision, layer count,
  hidden/vocab size, full/shallow loop depth, config/tokenizer hashes.
- `inference/api.py`: `LoopMax.from_pretrained(checkpoint=...)` resolves the
  drafter checkpoint metadata, loads target/drafter, picks a decoder
  (`OuroDecoder` / `HuginnDecoder`), and derives EOS turn-stop IDs from the
  tokenizer.
- `inference/checkpoint.py`: v2 metadata contract
  (`format_version=2`, `memory_prefix="position < anchor"`,
  `mask_embedding="frozen_target_lookup"`, `label_alignment="same_position"`),
  target/revision match, safetensors header validation before loading.
- `inference/ouro.py` / `huginn.py`: bank-based KV per loop stage, a parallel
  draft pass that reuses frozen target weights with copied attention
  projections, shallow verification + resume of saved states at deeper loops,
  and `stage_prefix()` to copy committed shallow-depth rows into full-depth
  banks. `OuroDecoder` runs one shallow pass (all physical layers once) then
  finishes loops 1..3; `HuginnDecoder` runs 8 core recurrences then finishes
  8..31 with separate shallow/final coda banks.
- `inference/sampling.py`: `sampling_probs` (temperature/top-p),
  `shallow_walk_ids` greedy longest prefix, `verify_sampled_draft` exact
  rejection sampling with residual correction.
- `training/objective.py`: per-position decayed weights, chunked CE + full-vocab
  probability L1 distillation against target hidden states.

## 2. SenseNova-Loop-9B execution plan and caches

### 2.1 Layer-execution plan

`config.json`:

```json
"loop_settings": {"counts": [2], "end": 28, "eval_count": 2, "start": 4}
"mhc": {"end": 28, "fixed_identity": false, "iterations": 20,
        "pre_scale": 1.0, "start": 4, "streams": 2}
"text_config": {
  "num_hidden_layers": 32,
  "layer_types": ["linear_attention", ..., "full_attention"]  // 3:1, full at 3,7,...,31
  "hidden_size": 4096, "vocab_size": 248320,
  "linear_num_key_heads": 16, "linear_num_value_heads": 32,
  "linear_key_head_dim": 128, "linear_value_head_dim": 128,
  "linear_conv_kernel_dim": 4, "head_dim": 256,
  "num_attention_heads": 16, "num_key_value_heads": 4,
  "max_position_embeddings": 524288, "model_type": "qwen3_5_text"
}
```

`execution_plan()` returns
`(0,1,2,3, 4..27, 4..27, 28..31)` → **56 virtual cache slots** per forward:
4 prelude + 24×2 loop + 4 postlude. `SenseNovaLoopTextModel.forward` creates a
`DynamicCache(config=self._loop_cache_config)` where
`_loop_cache_config.num_hidden_layers = len(plan) = 56` and
`_loop_cache_config.layer_types` is the expanded list; each visit is wrapped in
`_VisitCache(cache, physical_index, execution_index)` so the physical module's
`layer_idx` still maps to its **virtual** execution slot. Slot counts:

- 42 linear-attention (gated delta rule) slots
- 14 full-attention slots (physical layers 3, 7, 11, 15, 19, 23, 27, 31;
  layers 7..27 executed twice)

### 2.2 Dual-stream mHC residual carry-over

- mHC applies only to physical layers `4..27`: `MHCDecoderLayer.forward`
  calls `enter(hidden, physical, settings)` which, at `physical == start == 4`,
  expands `[..., 4096]` to `[..., 2, 4096]`; `leave(...)` at
  `physical == end - 1 == 27` averages the 2 streams back to 4096. Because the
  looped block executes twice, this expand/route/reduce happens on **both**
  visits (prelude → enter@4 → … → leave@27 → enter@4 → … → leave@27 → postlude).
- `MHCRouter` parameters (`mhc_attn`, `mhc_ffn` on physical layers 4..27) are
  FP32; `MHCRouter.forward` raises if `weight.dtype != torch.float32`. The
  loader (`_keep_in_fp32_modules`) preserves FP32, and our `load_model()`
  re-enforces FP32 on `MHCRouter.weight/bias` and `loop_gate.logits`.
- mHC is **token-local** (linear projections + Sinkhorn over streams per token)
  and has **no recurrent cache state**. Requirements for draft/verification
  handoff:
  1. Any pass that executes a layer inside `[4, 28)` must hand it the
     flattened 2-stream residual shape (`hidden_size * streams = 8192`) and
     apply `enter`/`leave` at the exact loop visit boundaries; never feed a
     4096 tensor directly to an mHC layer or vice versa.
  2. Draft heads conditioning on target hidden states must use post-`norm`
     hidden states (`lm.norm(hidden)` output of `SenseNovaLoopTextModel`),
     i.e. the same tensor the frozen `lm_head` consumes (4096, after `leave()`).
  3. mHC needs **no snapshot/rollback** across verification rounds. It only
     needs recomputation of the accepted prefix through the same 56-slot plan,
     which our rollback replay does.
- Vision tower (`model.visual` / 27 blocks) is unused for text and remains
  frozen; `lm_head` and embeddings are untied (`tie_word_embeddings=false`).

### 2.3 Linear-attention recurrent state + full-attention KV rollback

Cache slot shapes in transformers 5.18:

- Full attention (`DynamicLayer`): post-RoPE `keys`, `values`
  `[batch, 4, seq, 256]` (`num_key_value_heads=4`, `head_dim=256`), dynamic
  concat on every append. `get_seq_length()` resolves the first full-attention
  slot (slot 3) so all 14 KV layers share the same logical cursor.
- Linear attention (`LinearAttentionLayer`): per slot
  `conv_states[0]` `[batch, conv_dim=8192, 4]` (fp32/bf16 as computed) and
  `recurrent_states[0]` `[batch, 32, 128, 128]` **FP32**
  (`torch_chunk_gated_delta_rule` upcasts to fp32). A snapshot of all 42 slots
  is ≈ 42 × (32×128×128×4 B ≈ 2 MiB) ≈ 84 MiB plus ~5 MiB of conv states.

Transformers 5.18 `LinearAttentionCacheLayerMixin.crop()` only handles conv
states and refuses recurrent states (`is_croppable` is False once recurrent
state exists). Therefore `SenseNovaLoopDecoder.verify()` does:

1. Before the verification forward `[pending, d1..dγ]` (length `γ+1`), clone
   every linear slot's `conv_states` and `recurrent_states`
   (`snapshot_linear_states`, ~90 MiB per round, no CPU copy).
2. Run one full-depth (56-slot) forward with `use_cache=True`; target logits at
   positions `0..γ` predict tokens after pending, d1, …, dγ.
3. Greedy: accept the longest matching prefix `k` and take `bonus =
   argmax(logits[k])`. Sampling: standard rejection sampling with
   `min(1, p/q)` and residual `(p-q)+`, `bonus` from `p[k]` / `p[γ]`.
4. If `k < γ` (any rejection):
   - restore the linear snapshot (all 42 slots),
   - remove the **entire** verification window (`γ+1` rows) from every
     full-attention KV bank (`crop_full_kv`), not only the rejected suffix –
     restoring linear state rewinds it to the pre-window cursor, so full KV
     must also rewind to the same cursor,
   - replay the accepted prefix `[pending, d1..dk]` through the full-depth plan
     with `use_cache=True`, rebuilding both cache families in lockstep.
   - `last_hidden` is the replay hidden of the last accepted token (or pending
     when `k = 0`); `bonus` stays pending, uncached, for the next round.
5. If `k == γ` (full acceptance), no rollback/replay is needed: cache already
   holds `pending + d1..dγ` (length base+γ+1).
6. Invariant check: `cache.get_seq_length() == base_len + accepted + 1`.
   Mismatch raises `Cache/state desync after verification`.

Rollback cost: replay length `k+1 ≤ γ+1` only when at least one draft token is
rejected; with high acceptance (λ close to γ) rollback is rare. This is a
different (safer) trade-off from LoopMax's bank-row overwrite, chosen because
SenseNova's 42 recurrent linear states cannot be row-cropped.

### 2.4 Draft strategy adapted from LoopMax

LoopMax's Ouro/Huginn drafters copy target attention projections and run a
shallow loop pass over target weights using per-loop KV banks. SenseNova has
dual-stream mHC and 42 recurrent linear-attention slots with no KV banks, so a
faithful attention-copy shallow drafter would need per-token linear state
synchronisation and mHC stream plumbing. We instead implement a **lightweight
LoopMax-style draft head** (`loopmax/inference/drafter.py`) that:

- conditions on the frozen target's final normalised hidden state at the last
  cached token (the same state the target LM head reads),
- embeds the pending token with the frozen target embedding table,
- runs 2 tiny causal transformer blocks (default dim 1024, 8 heads, 2 layers,
  ~12M params) and projects through a trainable bottleneck to 4096 then the
  **frozen target LM head** (vocab 248320),
- is distilled with KL to the target distribution, optional CE, optional
  acceptance CE toward target argmax; target hidden states are precomputed
  once so training never runs the 9B backbone.

`SenseNovaLoopDecoder` is registered for `profile.architecture ==
"sensenova_loop"` in `loopmax/inference/api.py` (`DECODER_REGISTRY`), and the
profile is in `loopmax/models/profiles.py` (`PROFILES`).

## 3. Exact EOS / turn-stop token IDs

Verified from `config.json`, `tokenizer_config.json`, and the loaded tokenizer:

| token | id | role |
|---|---:|---|
| `<|im_end|>` | **248046** | top-level `eos_token_id`, `tokenizer.eos_token`, chat turn stop |
| `<|endoftext|>` | **248044** | `text_config.eos_token_id`, `pad_token_id` / `pad_token` |
| `<|im_start|>` | 248045 | chat role header start |
| `<think>` / `</think>` | 248068 / 248069 | reasoning markers |
| BOS | none | `bos_token_id` is `null` |

The chat template terminates assistant turns with `<|im_end|>\n`. Stop set used
by `SenseNovaLoopDecoder`: `{248046, 248044}`. Tokenizer vocab is 248077
tokens while model embeddings/lm_head are padded to 248320 rows.

## 4. Shape / cache assumptions to verify on first real run

1. `lm._loop_plan` length == 56 and exactly
   `(0,1,2,3, *range(4,28), *range(4,28), 28,29,30,31)`.
2. `lm._loop_cache_config.num_hidden_layers == 56` and
   `len(cache.layers) == 56`; 42 `LinearAttentionLayer`, 14 `DynamicLayer`.
3. `cache.get_seq_length()` returns full-attention cursor (slot 3), starts at
   0 and matches `len(input_ids)` after prefill.
4. `conv_states[0].shape[-1] == 4`, `recurrent_states[0].shape ==
   [1, 32, 128, 128]` and FP32.
5. Each full-attention cache layer has `keys.shape == [1, 4, seq, 256]`
   (GQA `num_key_value_heads=4`, `head_dim=256`).
6. `MHCRouter.weight/bias.dtype == torch.float32` for all 48 routers (24 layers
   × attn/ffn).
7. `block_type` / `layer_types` in `lm.config` is the 32-physical-layer list
   (the cache uses the 56-slot expanded list).
8. `lm_head.weight.shape == (248320, 4096)`, untied from embed tokens.
9. `fla` (`chunk_gated_delta_rule`) is importable; otherwise the pure-PyTorch
   reference is correct but far too slow (and memory-hungry) at realistic
   sequence lengths.
10. `transformers==5.18.0`: remote code imports
    `hf.Qwen3_5ModelOutputWithPast`, removed in newer 5.2x.

Our `load_model()` asserts (1) and (7)-like dimensions; the CPU parity test
exercises the same 56-analog slot wiring on a tiny 8-layer model, and
`eval_sensenova_loopmax.py` checks prefill KLD + greedy equivalence on the real
model.

## 5. Rollback / failure modes and mitigations

| failure mode | symptom | mitigation in this repo |
|---|---|---|
| Low alpha (drafter undertrained / out-of-domain) | `alpha < 0.2`, speedup ≤ 1× | More sanity steps/data, `--accept-weight 0.2`, lower gamma (2–4), check training loss/KL; benchmark flags warning |
| OOM during distillation | CUDA OOM in `draft_loss_terms` or precompute | Lower `--anchors-per-step`, `--max-seq-len`, `--loss-chunk-anchors 1`; target hidden cache is BF16 CPU; target precompute runs with `inference_mode` |
| OOM loading target (24 GB card) | loading 19 GB bf16 weights | Use 48 GB L40S/A100 for this pipeline; or quantize target separately (draft head loader expects bf16 lm_head) |
| KV / recurrent state desync | next-token logits diverge after rejection; `Cache/state desync` exception | Snapshot all linear states + rewind full KV + replay accepted prefix; exact-equivalence tests and cursor invariant raise immediately |
| Greedy output mismatch | eval FAIL | Do not ship; inspect rollback invariant, EOS IDs, mHC FP32 routers, transformers pin |
| Sampling RNG mismatch vs AR | seeded sampled tokens differ (expected) | Lossless rejection sampling is used; distribution parity checked via prefill KLD; exact token check is greedy-only |
| `fla` missing / slow fallback | very slow linear layers / kernel warnings | Install `fla-core`; `USE_HUB_KERNELS=0` avoids Hub kernel pulls |
| Stale/other revision snapshot | config/tokenizer hash error | `resolve_snapshot` pin-check; override only with `SNL_SKIP_HASH_CHECK=1` |
| `cuda_conv1d` missing | warning only, small conv fallback | acceptable (kernel size 4) |
| High rollback rate | many replays, speedup collapses | raise drafter quality or reduce gamma; decoder tracks `rollbacks`, `replayed_tokens`, `draft_overhead_ratio` |


## 7. Inference fast path on V100/sm_70 and measured performance

The V100 has no bf16 tensor cores (`torch.cuda.is_bf16_supported()` is
unreliable there; we gate on compute capability >= 8.0) and torch 2.11 wheels
drop sm_70, so the runbook pins `torch==2.10.0+cu126`, runs the target in FP16,
and installs `fla-core` 3.6 (its fused recurrent kernel compiles and runs on
sm_70).  Production
inference patches (all idempotent, applied by `load_model`; env toggles):

- `loopmax/models/fast_mhc.py` (`SNL_FAST_MHC=0` to disable): replaces the
  20-iteration Python Sinkhorn loop on 2x2 mHC routing matrices with the exact
  closed-form limit `a = sigmoid(0.5*(l00+l11-l01-l10))` and uses
  `F.rms_norm` for the router normalization. Measured single-token forward:
  439 ms -> 148 ms (before FLA/linear/norm patches).
- `loopmax/models/fast_linear.py`: routes short blocks (T <= 48, single
  sequence) to `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule`
  instead of the chunk kernel that pads every sequence to 64. L=9 GPU kernel
  time dropped 102 ms -> 62 ms.
- `loopmax/models/fast_norm.py` (`SNL_FAST_NORM=0`): fused `F.rms_norm` for
  Qwen3_5RMSNorm on CUDA only (MPS/CPU keep the original reference path).
- `loopmax/inference/sensenova.py` (`SNL_FAST_ROLLBACK=0` to disable): fast
  causal rollback. During verification it captures the input hidden states
  entering each linear-attention execution; on rejection it restores the
  per-slot conv/recurrent snapshot, crops only the rejected full-attention KV
  rows, and replays only the 42 linear-attention modules over the accepted
  prefix positions (causal activations are unchanged). The full-depth replay
  path is kept as the CPU/non-CUDA reference and is verified by
  `tests/test_sensenova_loopmax.py`.

Measured on Tesla V100-SXM3-32GB (fp16, torch 2.10+cu126, fla-core 3.6),
2 prompts from open-perfectblend, 16 new tokens, CUDA events:

| method | tok/s | TTFT ms | alpha | tau | speedup |
|---|---:|---:|---:|---:|---:|
| target-only | 7.09 | 168.3 | - | - | 1.00x |
| gamma=2 | 8.05 | 170.7 | 0.51 | 1.51 | 1.14x |
| gamma=4 | 7.35 | 169.7 | 0.51 | 1.51 | 1.04x |
| gamma=6 | 7.14 | 170.0 | 0.51 | 1.51 | 1.01x |
| gamma=8 | 6.96 | 167.9 | 0.51 | 1.51 | 0.99x |

Greedy equivalence PASS for all four gammas (2/2 prompts exact), prefill
KLD = 0.0. GPU-only kernel floor (profiler) is ~51 ms for L=1 and ~62 ms for
L=9; the rest of the ~170 ms round is Python/kernel-launch overhead (~13k
calls per forward), which is why a CUDA-graph/static-cache rewrite or an
sm80+ FLA stack is required to approach 150-300 tok/s.  Even at the GPU
floor, 9 tokens / 62 ms ≈ 145 tok/s would require alpha ≈ gamma = 8, which a
33M-param draft head cannot reach; a LoopMax-style shallow attention-copy
drafter (reusing frozen target weights) would be the next step.

Mac M5 24 GB: `run_mac_loopmax.sh` supports `--setup`, `--download`, `--bench`
and `--chat` on MPS in fp16; no FLA/Triton on macOS, so linear attention uses
the PyTorch fallback.

## 8. Files added by this implementation

```
loopmax/models/profiles.py        SenseNova-Loop-9B profile + loaders (56-slot plan guard)
loopmax/inference/api.py          LoopMax facade + DECODER_REGISTRY["sensenova_loop"]
loopmax/inference/drafter.py      lightweight draft head (frozen target embed + LM head)
loopmax/inference/sensenova.py    SenseNovaLoopDecoder: prefill/draft/verify/rollback/generate
loopmax/inference/generate.py     generate_ids compatibility entry point
loopmax/inference/checkpoint.py   v2 metadata + safetensors save/load/validation (bf16/fp16/fp32)
loopmax/models/fast_mhc.py        closed-form 2x2 Sinkhorn + fused router norm
loopmax/models/fast_linear.py     short-block fused recurrent gated-delta path
loopmax/models/fast_norm.py       CUDA fused RMSNorm
train_sensenova_drafter.py        frozen-backbone KL/CE/acceptance/hidden distillation
eval_sensenova_loopmax.py         greedy/KLD equivalence + event benchmark (CUDA/MPS/CPU)
train_and_eval.sh                 single-box CUDA runbook (auto bf16/fp16, V100-aware)
run_mac_loopmax.sh                Apple Silicon M5 24GB runner (MPS setup/bench/chat)
tests/test_sensenova_loopmax.py   CPU tiny parity/rollback/training/checkpoint test
data/sanity_slice.jsonl           compact code/chat/reasoning slice (24 samples)
```
