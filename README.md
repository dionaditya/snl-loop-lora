# snl-loop-lora — long-context LoRA for SenseNova-Loop-9B

QLoRA fine-tune of [`sensenova/SenseNova-Loop-9B`](https://huggingface.co/sensenova/SenseNova-Loop-9B)
on the same code / CoT / writing / long-form suite as the LFM3 Plateau run, rebuilt so
that **no sample is truncated**: conversations are kept whole up to a long window
(assistant-only loss), instead of being cut at 2k tokens.

- adapter: https://huggingface.co/dionaditya/sensenova-loop-9b-longctx-lora
- box: CloudRift RTX 4090 24 GB (sm_89), $0.39/h

## Results — run of 2026-12-22

| item | value |
|---|---|
| run | 180 steps × 32,768 tok/step, 16k window, no truncation, full-window samples only (≥2048 tok) |
| throughput | ~600 tok/s, ~57 s/step, peak 20.0 GiB VRAM |
| tokens seen | 6.45M in 177 min |
| eval loss | 0.3211 (s60) → 0.2970 (s120) → **0.2930 (s180)** |
| adapter | r=32 α=64, 4-bit NF4 base, segment checkpointing + CPU offload |
| uploaded | HF repo verified: adapter_model.safetensors 346 MB, tokenizer, card (7 files) |

Note: the first HF upload was rejected by the Hub secret scanner — the
`hf_token` argument had been persisted into `train_metrics.json`. It is now
redacted in the trainer and `train_metrics.json` is excluded from uploads.

## Run on Apple Silicon

`run_mac.sh` builds llama.cpp with the `sensenova_loop` PR (#32588), downloads the
prebuilt Q4_K_M GGUF of this LoRA, and chats/serves it over Metal:

```bash
./run_mac.sh --check          # env sanity check
./run_mac.sh                  # chat
./run_mac.sh --server         # OpenAI-compatible API on :8080
./run_mac.sh --from-lora      # local merge+convert instead of the prebuilt GGUF
```

Prebuilt GGUF: https://huggingface.co/dionaditya/sensenova-loop-9b-longctx-lora-gguf
(merge path: `scripts/merge_lora.py`, streaming and transformers-free).

## What the model is

9.41B params, custom code (`trust_remote_code`), Qwen3.5 hybrid text backbone:

| aspect | value |
|---|---|
| text layers | 32 (24 gated-delta "linear attention" + 8 full attention, 3:1) |
| looped block | physical layers 4..27 executed **twice** → 56 layer-executions per forward |
| mHC | two-stream residual routing, `MHCRouter` weights **must stay fp32** |
| context | 512k config (yarn), `max_position_embeddings` 524288 |
| vision | 27-block tower, unused for text training, frozen |
| lm_head / embed | untied, 248320 vocab (~1B params each) |

## Five things that make this model different to train

1. **Pin `transformers==5.18.0`.** The remote `modeling_sensenova_loop.py` uses
   `hf.Qwen3_5ModelOutputWithPast`, which 5.26+ removed
   (`AttributeError: ... has no attribute 'Qwen3_5ModelOutputWithPast'`). The model
   card's "verified" stack is transformers 5.18.0 + torch 2.11.0 + CUDA 13.x.
2. **No `torch 2.11` + Volta.** PyTorch 2.11's cu128/cu129 wheels dropped sm_70
   (V100). The 4090 (sm_89) is fine; on a V100 you would need torch 2.10 + cu126.
3. **Linear attention needs `fla-core`.** The 24 gated-delta layers call
   `chunk_gated_delta_rule`; without `fla` they fall back to a pure-PyTorch reference
   that is unusable. FLA/Triton needs sm_80+, so V100 can't use it.
   `USE_HUB_KERNELS=0` keeps transformers from trying to pull kernels from the Hub.
   `causal_conv1d_fn` still takes the reference path (kernel is tiny, fine).
4. **`MHCRouter` parameters are fp32-only.** Their `forward` raises if not fp32. Under
   4-bit the routers are not `nn.Linear` so they stay unquantized, but the loader
   can cast them to bf16; the trainer re-casts them (plus `loop_gate.logits`).
5. **VRAM at long sequence.** 16k tokens on a 24 GB card is only possible with
   *segment checkpointing + CPU offload of the saved segment inputs*
   (`snl_forward.py`): a 4-bit base is ~7.4 GiB, one 16k linear-attention layer's
   forward+backward peak is ~9.7 GiB, so per-layer checkpointing without offload
   OOMs (measured: 22.4 GiB allocated, tried 768 MiB more). Segment checkpointing
   with `--segment-layers 1 --ckpt-offload` peaks at ~20.1 GiB.

## Layout

```
datasets_snl.py      registry + schema-tolerant converters (same 19 sources as LFM3,
                     capped by rows/token budget, never by truncation)
prepare_data.py      streaming build -> train.jsonl/valid.jsonl (+ .idx.jsonl),
                     assistant-only masks, manifest with per-source stats
snl_forward.py       segment-checkpointed text forward (loop plan aware) + offload
train_snl_lora.py    LoRA trainer: 4-bit NF4 base, bf16 compute, chunked-head CE,
                     length-bucketed accumulation, eval/save/resume
setup_4090.sh        venv + pins (torch 2.11.0+cu130, transformers 5.18.0, fla-core, bnb)
run_chain.sh         on-box chain: data -> 6-step smoke -> train -> HF upload
upload_hf.sh         HF push + model card generated from real metrics
tests/               tiny-model parity tests (CPU) + GPU memory probes
```

## Local verification (no GPU needed)

```bash
# tiny config of the same architecture: LoRA targets, chunked CE == full CE,
# gradient parity, gradient checkpointing through the looped block
python tests/test_tiny_pipeline.py
python tests/test_segment_forward.py   # stock forward vs snl_forward, logits+grads
```

## Reproduce on a GPU box

```bash
W=~/snl-loop-lora bash setup_4090.sh
bash run_chain.sh      # reads env: MAX_SEQ_LEN TOKEN_BUDGET MAX_STEPS TOKENS_PER_STEP ...
```

Measured on RTX 4090 24 GB, 16k window, seq-packed 2 samples/step (32k tokens),
`--load-4bit --segment-layers 1 --ckpt-offload --lora-r 32 --lora-alpha 64`:
**~620 tok/s, peak 20.1 GiB** (batch 1, gradient checkpointing).

## Data rules

- rows are limited (token budget split evenly across sources); a sample that
  renders longer than the window is **dropped and counted** in the manifest,
  never cut mid-content.
- assistant-only loss via the real chat template: assistant blocks are located
  in the rendered text and mapped through the tokenizer offset mapping
  (prefix tokenisation is unstable because `\n`+`\n` merges across the header).
- separate CoT fields are folded into `` blocks so the template renders them
  as reasoning.

## Runtime notes

- `snl_forward.segments_from_plan(plan, max_layers)` splits the 56-entry loop
  plan into checkpoint segments; each segment stores only its own input.
  Saved inputs are offloaded to pinned host RAM (`torch.autograd.graph.save_on_cpu`)
  via `--ckpt-offload`.
- The chunked LM head computes CE on position chunks of 512 over a detached copy
  of the hidden state; only assistant-masked positions contribute, so the 248k
  vocab logits never materialise for the whole sequence.
- `train_snl_lora.py` logs every step with loss, tokens, tok/s, lr, peak VRAM,
  and evaluates on a held-out split every N steps.
