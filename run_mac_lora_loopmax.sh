#!/usr/bin/env bash
# run_mac_lora_loopmax.sh — Apple Silicon (M5 24 GB) runner for the LoopMax
# draft head distilled against the longctx-LoRA MERGED target
# (HF: dionaditya/sensenova-loop-9b-loopmax-longctx-lora).
#
# Pipeline: base snapshot + adapter -> stream-merge (scripts/merge_lora.py,
# ~4-6 GB RAM, no PEFT) -> chat/bench on MPS with the merged target + drafter.
#
# Modes:
#   ./run_mac_lora_loopmax.sh --setup       create .venv-mac + PyTorch/MPS stack
#   ./run_mac_lora_loopmax.sh --download    fetch base snapshot + adapter + drafter
#   ./run_mac_lora_loopmax.sh --merge       stream-merge adapter into the base
#   ./run_mac_lora_loopmax.sh --bench       greedy equivalence + benchmark (MPS)
#   ./run_mac_lora_loopmax.sh --chat        interactive chat (gamma=2 default)
#   ./run_mac_lora_loopmax.sh               same as --bench (auto setup/download/merge)
#
# Memory note (24 GB unified): the fp16 9B target is ~18 GB, so keep prompts
# short (defaults 32 prompt / 4 new tokens) and close heavy apps.
# FLA/Triton is unavailable on macOS; linear attention runs the PyTorch
# fallback (correct, slower).
#
# gamma note: the HF card recommends gamma=2 for output exactness — on long
# prompts (>=384 tok) gamma>=4 showed a bf16/MPS verify/replay divergence.
# Override with CHAT_GAMMA=4 if you accept the risk.
#
# Env overrides:
#   MODEL_PATH      base HF snapshot dir        (default $W/models/sensenova-loop)
#   ADAPTER_PATH    longctx adapter dir         (default $W/models/longctx-lora-adapter)
#   MERGED_PATH     merged target dir           (default $W/models/sensenova-loop-merged;
#                   point this at an existing merge, e.g.
#                   ~/models/sensenova-loop-lora/merged from run_mac.sh --from-lora)
#   DRAFTER_PATH    drafter checkpoint dir      (default $W/models/sensenova-loopmax-longctx-drafter)
#   GAMMAS          bench gammas                (default 2,4)
#   CHAT_GAMMA      chat gamma                  (default 2)
#   PROMPT_TOKENS / NEW_TOKENS / DATA_JSONL     bench budget (32 / 4 / sanity slice)
set -Eeuo pipefail

W="${W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$W"
VENV="${VENV:-$W/.venv-mac}"
MODEL_PATH="${MODEL_PATH:-$W/models/sensenova-loop}"
ADAPTER_PATH="${ADAPTER_PATH:-$W/models/longctx-lora-adapter}"
MERGED_PATH="${MERGED_PATH:-$W/models/sensenova-loop-merged}"
DRAFTER_PATH="${DRAFTER_PATH:-$W/models/sensenova-loopmax-longctx-drafter}"
MODEL_REPO="${MODEL_REPO:-sensenova/SenseNova-Loop-9B}"
MODEL_REV="${MODEL_REV:-ca05fa026b14e19a897afaa0c38d07809e84aabb}"
ADAPTER_REPO="${ADAPTER_REPO:-dionaditya/sensenova-loop-9b-longctx-lora}"
DRAFTER_REPO="${DRAFTER_REPO:-dionaditya/sensenova-loop-9b-loopmax-longctx-lora}"
DATA_JSONL="${DATA_JSONL:-$W/data/sanity_slice.jsonl}"
PROMPT_TOKENS="${PROMPT_TOKENS:-32}"
NEW_TOKENS="${NEW_TOKENS:-4}"
GAMMAS="${GAMMAS:-2,4}"
CHAT_GAMMA="${CHAT_GAMMA:-2}"
MODE="${1:---bench}"

export HF_HOME="${HF_HOME:-$W/.hf}"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0  # allow 9B fp16 (~18 GB) on 24 GB unified memory
[ -s "${HOME}/.hf_token" ] && export HF_TOKEN="${HF_TOKEN:-$(cat "${HOME}/.hf_token")}"

say() { echo "$(date -u +%FT%TZ) $*"; }
die() { echo "error: $*" >&2; exit 2; }

[ "$(uname -s)" = "Darwin" ] || die "this script targets macOS on Apple Silicon"
[ "$(uname -m)" = "arm64" ] || die "needs arm64 (Rosetta python will be slow and RAM-starved)"
RAM_GB=$(/usr/sbin/sysctl -n hw.memsize | awk '{printf "%d", $1/1073741824}')
say "macOS arm64, ${RAM_GB} GB unified memory"
[ "$RAM_GB" -ge 24 ] || say "warning: ${RAM_GB} GB RAM — the fp16 9B target needs ~18-20 GB"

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
  # Guard on the merge-critical files, not just config.json: an interrupted
  # earlier run can leave config.json behind while shards/index are missing.
  # snapshot_download is idempotent — existing valid files are hash-skipped.
  if [ ! -f "$MODEL_PATH/model.safetensors.index.json" ] \
     || ! ls "$MODEL_PATH"/model-*.safetensors >/dev/null 2>&1; then
    say "downloading/completing $MODEL_REPO@$MODEL_REV -> $MODEL_PATH (~19 GB total)"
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
    say "using existing base snapshot $MODEL_PATH"
  fi
  if [ ! -f "$ADAPTER_PATH/adapter_model.safetensors" ]; then
    say "downloading adapter $ADAPTER_REPO -> $ADAPTER_PATH"
    mkdir -p "$ADAPTER_PATH"
    python - "$ADAPTER_PATH" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(
    os.environ.get("ADAPTER_REPO", "dionaditya/sensenova-loop-9b-longctx-lora"),
    allow_patterns=["*.json", "*.safetensors"],
    local_dir=sys.argv[1],
    token=os.environ.get("HF_TOKEN") or None,
)
PY
  else
    say "using existing adapter $ADAPTER_PATH"
  fi
  if [ ! -f "$DRAFTER_PATH/metadata.json" ]; then
    say "downloading drafter $DRAFTER_REPO -> $DRAFTER_PATH"
    mkdir -p "$DRAFTER_PATH"
    python - "$DRAFTER_PATH" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(
    os.environ.get("DRAFTER_REPO", "dionaditya/sensenova-loop-9b-loopmax-longctx-lora"),
    allow_patterns=["metadata.json", "drafter.safetensors", "draft_config.json", "*.json", "README.md"],
    local_dir=sys.argv[1],
    token=os.environ.get("HF_TOKEN") or None,
)
PY
  else
    say "using existing drafter $DRAFTER_PATH"
  fi
}

merge_lora() {
  source "$VENV/bin/activate"
  [ -f "$MODEL_PATH/config.json" ] || die "base snapshot missing — run --download first"
  [ -f "$ADAPTER_PATH/adapter_model.safetensors" ] || die "adapter missing — run --download first"
  if [ -f "$MERGED_PATH/model.safetensors.index.json" ]; then
    say "using existing merge at $MERGED_PATH"
    return
  fi
  say "stream-merging adapter into base -> $MERGED_PATH (~4-6 GB RAM, a few minutes)"
  mkdir -p "$MERGED_PATH"
  python -u scripts/merge_lora.py --base "$MODEL_PATH" --adapter "$ADAPTER_PATH" --out "$MERGED_PATH"
  [ -f "$MERGED_PATH/model.safetensors.index.json" ] || die "merge produced no index"
}

prepare() {
  [ -x "$VENV/bin/python" ] || setup_env
  download_assets
  merge_lora
}

bench_mps() {
  source "$VENV/bin/activate"
  [ -f "$DRAFTER_PATH/metadata.json" ] || die "drafter missing — run --download first"
  [ -f "$MERGED_PATH/model.safetensors.index.json" ] || die "merged target missing — run --merge first"
  say "benchmark on MPS: prompt_tokens=$PROMPT_TOKENS new_tokens=$NEW_TOKENS gammas=$GAMMAS"
  mkdir -p out
  env MODEL_REPO="$MODEL_REPO" MODEL_REV="$MODEL_REV" \
    python -u eval_sensenova_loopmax.py \
    --model-path "$MERGED_PATH" --checkpoint "$DRAFTER_PATH" \
    --data-jsonl "$DATA_JSONL" --device mps \
    --num-prompts 1 --max-prompt-tokens "$PROMPT_TOKENS" \
    --max-new-tokens "$NEW_TOKENS" --gammas "$GAMMAS" \
    --warmup 0 --repeats 1 --equiv-prompts 1 --equiv-tokens 2 \
    --out "$W/out/mac_eval_lora.json"
  python - "$W/out/mac_eval_lora.json" <<'PY'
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
  [ -f "$DRAFTER_PATH/metadata.json" ] || die "drafter missing — run --download first"
  [ -f "$MERGED_PATH/model.safetensors.index.json" ] || die "merged target missing — run --merge first"
  export DRAFTER_PATH MERGED_PATH CHAT_GAMMA
  python - <<'PY'
import os, torch
from loopmax.inference import LoopMax
device = "mps"
ckpt = os.path.expanduser(os.environ.get("DRAFTER_PATH", "models/sensenova-loopmax-longctx-drafter"))
model_path = os.path.expanduser(os.environ.get("MERGED_PATH", "models/sensenova-loop-merged"))
gamma = int(os.environ.get("CHAT_GAMMA", "2"))
facade = LoopMax.from_pretrained(
    model=None, checkpoint=ckpt, model_path=model_path,
    device=device, gamma=gamma, dtype=torch.float16, require_cuda=False,
)
print(f"Loaded merged longctx target + LoopMax drafter on MPS (gamma={gamma}). Type 'exit' to quit.")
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
  --download) [ -x "$VENV/bin/python" ] || setup_env; download_assets ;;
  --merge) prepare ;;
  --bench) prepare; bench_mps ;;
  --chat) prepare; chat_mps ;;
  *) echo "Usage: $0 [--setup|--download|--merge|--bench|--chat]"; exit 2 ;;
esac