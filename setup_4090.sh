#!/usr/bin/env bash
# setup_4090.sh — one-shot environment build on a CloudRift RTX 4090 (24 GB) box.
#
# Why these pins:
#   * The SenseNova-Loop-9B remote code subclasses Qwen3_5TextModel and needs
#     `Qwen3_5ModelOutputWithPast`; transformers 5.18.0 has it, 5.26/5.27 dropped
#     the alias.  5.18.0 is the version the model card was verified with.
#   * fla-core (flash-linear-attention) gives the Triton chunk_gated_delta_rule
#     kernel; without it the 24 linear-attention layers fall back to a pure
#     PyTorch reference that is unusable at 32k.  Triton needs sm_80+, i.e. Ada
#     works, Volta does not.
#   * torch 2.11.0+cu130 matches the image's CUDA 13.3 driver stack.
set -Eeuo pipefail
W="${W:-$HOME/snl-loop-lora}"
VENV="$W/.venv"
LOG="$W/logs/setup.log"
mkdir -p "$W/logs"
exec > >(tee -a "$LOG") 2>&1
echo "== setup $(date -u +%FT%TZ) =="

command -v python3 >/dev/null || { echo "FATAL: no python3"; exit 2; }
# Ubuntu images ship without ensurepip; the training venv needs it.
if ! python3 -m venv --help >/dev/null 2>&1 || [ ! -x "$VENV/bin/pip" ]; then
  if [ ! -d "$VENV" ] || [ ! -x "$VENV/bin/pip" ]; then
    sudo apt-get update -qq >/dev/null 2>&1 || true
    sudo apt-get install -y -qq python3-venv python3-pip >/dev/null 2>&1 || true
    python3 -m venv --clear "$VENV" || { echo "FATAL: venv creation failed"; exit 2; }
  fi
fi
source "$VENV/bin/activate"
python -m pip install -q --upgrade pip

python -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -q "transformers==5.18.0" "accelerate>=1.11,<2" "safetensors>=0.8,<1" \
  peft datasets zstandard "huggingface_hub[cli]" sentencepiece hf_transfer pillow psutil numpy
# Triton kernels + the lossless reference path
python -m pip install -q fla-core || echo "WARN: fla-core install failed"
# 4-bit base weights (needed on 24 GB: bf16 base alone is ~19 GB)
python -m pip install -q bitsandbytes || echo "WARN: bitsandbytes install failed"

export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH

python - <<'PY'
import torch, transformers, peft, importlib.util
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("cap", torch.cuda.get_device_capability() if torch.cuda.is_available() else "none")
print("arch", torch.cuda.get_arch_list() if torch.cuda.is_available() else "none")
print("transformers", transformers.__version__, "peft", peft.__version__)
print("fla", importlib.util.find_spec("fla") is not None,
      "bnb", importlib.util.find_spec("bitsandbytes") is not None)
PY
echo "== setup done $(date -u +%FT%TZ) =="
