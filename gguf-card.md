---
base_model: sensenova/SenseNova-Loop-9B
library_name: gguf
license: apache-2.0
language:
  - en
  - zh
tags:
  - gguf
  - sensenova-loop
  - lora
  - long-context
---

# SenseNova-Loop-9B long-context LoRA — GGUF

GGUF builds of [dionaditya/sensenova-loop-9b-longctx-lora](https://huggingface.co/dionaditya/sensenova-loop-9b-longctx-lora)
(LoRA r=32, alpha=64, merged into the base weights with `scripts/merge_lora.py`
from [github.com/dionaditya/snl-loop-lora](https://github.com/dionaditya/snl-loop-lora)).

Fast direct mirror (Range-capable): <https://loop.qilion.web.id/gguf/>

## Files

| File | Format | Size | Notes |
|---|---|---:|---|
| `sensenova-loop-lora-Q4_K_M.gguf` | Q4_K_M | 5.82 GB | recommended for 24 GB Macs; mHC routing / conv / norms kept F32 |
| `sensenova-loop-lora-Q2_K.gguf` | Q2_K | 2.91 GB | phone build (4 GB RAM class, e.g. iPhone 12 via LM Studio); all weights forced to Q2_K; mHC routing / conv / norms kept F32 |

BF16 source was converted with llama.cpp PR [#32588](https://github.com/ggml-org/llama.cpp/pull/32588)
(`sensenova_loop` arch + MTP), commit `0c2287f9c`, then quantized with the stock
`llama-quantize` (no imatrix). Tokenizer + chat template embedded.

The Q2_K file is a requantization of the Q4_K_M file (double quantization) with the
same PR #32588 build — stock Q2_K rules keep the 248k-vocab output head at Q6_K and
bump ffn_down/attn_v/qkv_gate, which lands at 3.35 GB, too heavy for 4 GB phones, so
those are forced down as well:

```bash
llama-quantize --allow-requantize \
  --output-tensor-type Q2_K --token-embedding-type Q2_K \
  --tensor-type "ffn_down=Q2_K" --tensor-type "attn_qkv_gate=Q2_K" --tensor-type "attn_v=Q2_K" \
  sensenova-loop-lora-Q4_K_M.gguf sensenova-loop-lora-Q2_K.gguf Q2_K
```

Result: 2.91 GB (2.65 bpw). Verified loading + coherent generation with the PR-branch
`llama-cli`.

## Compatibility

Requires a llama.cpp build with `sensenova_loop` support — the PR is not merged
into master yet, so check out the PR branch:

```bash
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp
cd llama.cpp
git fetch origin refs/pull/32588/head:pr-32588 && git checkout pr-32588
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli llama-server
```

On Apple Silicon run with `-ngl 99 -fa on`; 8k context on a 24 GB M-series uses
~7 GB including KV cache.

## Usage

```bash
llama-cli -m sensenova-loop-lora-Q4_K_M.gguf \
  -ngl 99 -fa on -c 8192 -sm none --jinja \
  -n 1024 -p "Write a 120-line SVG animation of an orbiting satellite."
```

Server mode (OpenAI-compatible):

```bash
llama-server -m sensenova-loop-lora-Q4_K_M.gguf -ngl 99 -fa on -c 8192 --port 8080
```

On 4 GB-RAM phones (iPhone 12 class) use the Q2_K file instead and keep the context
small (1–2k tokens) so the KV cache fits alongside the 2.91 GB of weights:

```bash
llama-cli -m sensenova-loop-lora-Q2_K.gguf -c 2048 -ngl 99 -fa on --jinja -n 256
```

A ready-made Mac script (build + download + chat/server/one-shot) lives at
`run_mac.sh` in [github.com/dionaditya/snl-loop-lora](https://github.com/dionaditya/snl-loop-lora).

## Training summary

180 steps × 32,768 tok/step, 16k window with no sample truncation, 6.45M tokens,
eval loss 0.3211 → 0.2930. Base quantized 4-bit NF4 during training on an
RTX 4090 24 GB (~600 tok/s, peak 20 GiB). Full details in the adapter repo card.
