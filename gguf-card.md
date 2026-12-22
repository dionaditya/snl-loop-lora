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

## Files

| File | Format | Size | Notes |
|---|---|---:|---|
| `sensenova-loop-lora-Q4_K_M.gguf` | Q4_K_M | 5.82 GB | recommended for 24 GB Macs; mHC routing / conv / norms kept F32 |

BF16 source was converted with llama.cpp PR [#32588](https://github.com/ggml-org/llama.cpp/pull/32588)
(`sensenova_loop` arch + MTP), commit `0c2287f9c`, then quantized with the stock
`llama-quantize` (no imatrix). Tokenizer + chat template embedded.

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

A ready-made Mac script (build + download + chat/server/one-shot) lives at
`run_mac.sh` in [github.com/dionaditya/snl-loop-lora](https://github.com/dionaditya/snl-loop-lora).

## Training summary

180 steps × 32,768 tok/step, 16k window with no sample truncation, 6.45M tokens,
eval loss 0.3211 → 0.2930. Base quantized 4-bit NF4 during training on an
RTX 4090 24 GB (~600 tok/s, peak 20 GiB). Full details in the adapter repo card.
