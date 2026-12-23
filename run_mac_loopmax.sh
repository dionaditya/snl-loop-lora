#!/usr/bin/env bash
# run_mac_loopmax.sh — Apple Silicon (M5 24 GB) runner for SenseNova-Loop-9B LoopMax.
#
# Modes:
#   ./run_mac_loopmax.sh --setup       create .venv-mac and install PyTorch/MPS stack
#   ./run_mac_loopmax.sh --download    fetch pinned target snapshot + drafter from HF
#   ./run_mac_loopmax.sh --bench       greedy equivalence + CUDA-free benchmark (MPS)
#   ./run_mac_loopmax.sh --chat        interactive chat using the LoopMax decoder
#   ./run_mac_loopmax.sh               same as --bench (auto setup/download if missing)
#
# Memory note (24 GB unified): bf16/fp16 9B target is ~18 GB, so keep prompts
# short (default 64 tokens) and close heavy apps.  FLA/Triton is unavailable on
# macOS; linear attention runs the PyTorch fallback (correct, slower).
set -Eeuo pipefail

W="${W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$W"
VENV="${VENV:-$W/.venv-mac}"
MODEL_PATH="${MODEL_PATH:-$W/models/sensenova-loop}"
DRAFTER_PATH="${DRAFTER_PATH:-$W/models/sensenova-loopmax-drafter}"
MODEL_REPO="${MODEL_REPO:-sensenova/SenseNova-Loop-9B}"
MODEL_REV="${MODEL_REV:-ca05fa026b14e19a897afaa0c38d07809e84aabb}"
DRAFTER_REPO="${DRAFTER_REPO:-dionaditya/sensenova-loop-9b-loopmax}"
DATA_JSONL="${DATA_JSONL:-$W/data/sanity_slice.jsonl}"
PROMPT_TOKENS="${PROMPT_TOKENS:-32}"
NEW_TOKENS="${NEW_TOKENS:-4}"
GAMMAS="${GAMMAS:-2,4}"
MODE="${1:---bench}"

export HF_HOME="${HF_HOME:-$W/.hf}"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0  # allow 9B fp16 (~18 GB) on 24 GB unified memory
[ -s "${HOME}/.hf_token" ] && export HF_TOKEN="${HF_TOKEN:-$(cat "${HOME}/.hf_token")}"

say() { echo "$(date -u +%FT%TZ) $*"; }

setup_env() {
  if [ ! -x "$VENV/bin/python" ]; then
    say "creating macOS venv at $VENV"
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  say "installing PyTorch/MPS + transformers 5.18.0 (no fla/triton on macOS)"
  python -m pip install -q --upgrade pip wheel
  python -m pip install -q torch "transformers==5.18.0" "accelerate>=1.11,<2" \
    "safetensors>=0.8,<1" "huggingface_hub[cli]" sentencepiece numpy psutil pillow
  python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__)
print("mps available:", bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available())
if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
    raise SystemExit("FATAL: torch MPS backend is not available")
PY
}

download_assets() {
  source "$VENV/bin/activate"
  export MODEL_REPO MODEL_REV DRAFTER_REPO
  if [ ! -f "$MODEL_PATH/config.json" ]; then
    say "downloading $MODEL_REPO@$MODEL_REV -> $MODEL_PATH (~19 GB)"
    mkdir -p "$MODEL_PATH"
    python - "$MODEL_PATH" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(
    os.environ.get("MODEL_REPO", "sensenova/SenseNova-Loop-9B"),
    revision=os.environ.get("MODEL_REV", "ca05fa026b14e19a897afaa0c38d07809e84aabb"),
    allow_patterns=["*.json", "*.txt", "*.jinja", "*.py", "*.safetensors"],
    local_dir=sys.argv[1],
    token=os.environ.get("HF_TOKEN") or None,
)
PY
  else
    say "using existing target snapshot $MODEL_PATH"
  fi
  if [ ! -f "$DRAFTER_PATH/metadata.json" ]; then
    say "downloading drafter $DRAFTER_REPO -> $DRAFTER_PATH"
    mkdir -p "$DRAFTER_PATH"
    python - "$DRAFTER_PATH" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(
    os.environ.get("DRAFTER_REPO", "dionaditya/sensenova-loop-9b-loopmax"),
    local_dir=sys.argv[1],
    allow_patterns=["metadata.json", "drafter.safetensors", "draft_config.json", "*.json", "README.md"],
    token=os.environ.get("HF_TOKEN") or None,
)
PY
  fi
}

bench_mps() {
  source "$VENV/bin/activate"
  say "benchmark on MPS: prompt_tokens=$PROMPT_TOKENS new_tokens=$NEW_TOKENS gammas=$GAMMAS"
  mkdir -p out
  env MODEL_REPO="$MODEL_REPO" MODEL_REV="$MODEL_REV" \
    python -u eval_sensenova_loopmax.py \
    --model-path "$MODEL_PATH" --checkpoint "$DRAFTER_PATH" \
    --data-jsonl "$DATA_JSONL" --device mps \
    --num-prompts 1 --max-prompt-tokens "$PROMPT_TOKENS" \
    --max-new-tokens "$NEW_TOKENS" --gammas "$GAMMAS" \
    --warmup 0 --repeats 1 --equiv-prompts 1 --equiv-tokens 2 \
    --out "$W/out/mac_eval.json"
  python - "$W/out/mac_eval.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("verdict:", r.get("verdict"), "greedy_equiv:", r.get("greedy_exact_equiv_all"))
print(f"baseline: {r['baseline']['decode_tok_s_mean']:.2f} tok/s")
for g, b in sorted(r["benchmarks"].items(), key=lambda kv: int(kv[0])):
    print(f"gamma={g}: {b['decode_tok_s_mean']:.2f} tok/s speedup={b['speedup_mean']:.2f}x alpha={b['alpha_mean']:.2f}")
PY
}

chat_mps() {
  source "$VENV/bin/activate"
  export DRAFTER_PATH MODEL_PATH
  python - <<'PY'
import os, torch
from loopmax.inference import LoopMax
from loopmax.models.profiles import SENSENOVA_PROFILE
device = "mps"
ckpt = os.path.expanduser(os.environ.get("DRAFTER_PATH", "models/sensenova-loopmax-drafter"))
model_path = os.path.expanduser(os.environ.get("MODEL_PATH", "models/sensenova-loop"))
facade = LoopMax.from_pretrained(
    model=None, checkpoint=ckpt, model_path=model_path,
    device=device, gamma=4, dtype=torch.float16, require_cuda=False,
)
print("Loaded SenseNova-Loop-9B + LoopMax decoder on MPS. Type 'exit' to quit.")
while True:
    try:
        q = input("\nYou> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not q or q.lower() in ("exit", "quit"):
        break
    out = facade.generate(q, max_new_tokens=32, temperature=0.0,
                          max_prompt_tokens=256)
    print("\nSenseNova>", out)
PY
}

case "$MODE" in
  --setup) setup_env ;;
  --download) source "$VENV/bin/activate" 2>/dev/null || setup_env; download_assets ;;
  --bench)
    [ -x "$VENV/bin/python" ] || setup_env
    download_assets
    bench_mps
    ;;
  --chat)
    [ -x "$VENV/bin/python" ] || setup_env
    download_assets
    DRAFTER_PATH="$DRAFTER_PATH" MODEL_PATH="$MODEL_PATH" chat_mps
    ;;
  *) echo "Usage: $0 [--setup|--download|--bench|--chat]"; exit 2 ;;
esac
