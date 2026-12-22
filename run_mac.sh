#!/usr/bin/env bash
# run_mac.sh — run the SenseNova-Loop-9B long-context LoRA on Apple Silicon (24 GB M-series).
#
# The model is a looped hybrid (gated-delta linear attention + full attention,
# 56 layer-executions from 32 physical layers, two-stream mHC). Neither mlx-lm
# nor Ollama support that architecture yet, so this uses llama.cpp with the
# open PR #32588 (`sensenova-loop` branch, commit 2683845da) which ships both
# the runtime and a HF->GGUF converter. Metal is used for inference.
#
# Default path: download the prebuilt Q4_K_M GGUF (5.8 GB) of the LoRA-merged
# model, build llama.cpp once, then chat. --from-lora does the whole pipeline
# locally instead (download 19 GB base + adapter, stream-merge, convert,
# quantize).
#
#   ./run_mac.sh --check                 # environment sanity check
#   ./run_mac.sh                         # setup + download + interactive chat
#   ./run_mac.sh --prompt "..."          # one-shot prompt
#   ./run_mac.sh --server                # OpenAI-compatible API on 127.0.0.1:8080
#   ./run_mac.sh --from-lora             # merge+convert locally (no prebuilt GGUF)
#   ./run_mac.sh --reconvert             # force re-merge/re-convert (implies --from-lora)
#
# Layout: ${SNSL_DIR:-~/models/sensenova-loop-lora}/{llama.cpp, gguf, merged, lora, hf-base}
set -euo pipefail

GGUF_REPO="${GGUF_REPO:-dionaditya/sensenova-loop-9b-longctx-lora-gguf}"
ADAPTER_REPO="${ADAPTER_REPO:-dionaditya/sensenova-loop-9b-longctx-lora}"
BASE_REPO="${BASE_REPO:-sensenova/SenseNova-Loop-9B}"
QUANT="${SNSL_QUANT:-Q4_K_M}"
LLAMA_URL="${SNSL_LLAMA_URL:-https://github.com/ggml-org/llama.cpp}"
LLAMA_PR="${SNSL_LLAMA_PR:-32588}"
LLAMA_COMMIT="${SNSL_LLAMA_COMMIT:-2683845da}"
DIR="${SNSL_DIR:-$HOME/models/sensenova-loop-lora}"
PROMPT=""
MODE="chat"        # chat | server
FROM_LORA=0
RECONVERT=0
CHECK_ONLY=0
CTX="${SNSL_CTX:-8192}"

while [ $# -gt 0 ]; do
  case "$1" in
    --prompt) PROMPT="${2:?--prompt needs text}"; shift 2 ;;
    --server) MODE="server"; shift ;;
    --from-lora) FROM_LORA=1; shift ;;
    --reconvert) FROM_LORA=1; RECONVERT=1; shift ;;
    --ctx) CTX="${2:?--ctx needs a number}"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

info() { printf '==> %s\n' "$*"; }
die() { echo "error: $*" >&2; exit 2; }

[ "$(uname -s)" = "Darwin" ] || die "this script targets macOS on Apple Silicon"
[ "$(uname -m)" = "arm64" ] || die "needs arm64 (Rosetta python will be slow and RAM-starved)"
RAM_GB=$(/usr/sbin/sysctl -n hw.memsize | awk '{printf "%d", $1/1073741824}')
info "macOS arm64, ${RAM_GB} GB unified memory"

if [ "$CHECK_ONLY" = "1" ]; then
  python3 --version
  for t in git cmake; do
    if command -v "$t" >/dev/null; then info "$t: $(command -v "$t")"; else info "$t: MISSING (brew install $t)"; fi
  done
  df -h "$HOME" | tail -1 | awk '{print "disk free:", $4}'
  exit 0
fi

[ "$RAM_GB" -ge 24 ] || info "warning: ${RAM_GB} GB RAM — 4-bit GGUF needs ~7-9 GB at 8k context; lower --ctx if swapping"

mkdir -p "$DIR"
VENV="$DIR/.venv-mac"
if [ ! -x "$VENV/bin/python" ]; then
  info "creating venv $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q huggingface_hub
  if [ "$FROM_LORA" = "1" ]; then
    "$VENV/bin/python" -m pip install -q torch safetensors
  fi
fi
HF="$VENV/bin/python"

# ---------------------------------------------------------------- llama.cpp ---
LLAMA="$DIR/llama.cpp"
if [ ! -x "$LLAMA/build/bin/llama-cli" ]; then
  if [ ! -d "$LLAMA/.git" ]; then
    info "cloning llama.cpp"
    git clone -q --filter=blob:none "$LLAMA_URL" "$LLAMA"
  fi
  cd "$LLAMA"
  if ! git cat-file -e "$LLAMA_COMMIT^{commit}" 2>/dev/null; then
    info "fetching PR #$LLAMA_PR (sensenova_loop)"
    git fetch -q origin "refs/pull/$LLAMA_PR/head:pr-$LLAMA_PR"
  fi
  git checkout -q "$LLAMA_COMMIT" || git checkout -q "pr-$LLAMA_PR"
  command -v cmake >/dev/null || die "cmake missing — run: brew install cmake"
  info "building llama.cpp with Metal (this is the slow part, ~5-10 min)"
  cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build build -j"$(sysctl -n hw.ncpu)" --target llama-cli llama-server llama-quantize >/dev/null
  info "built: $LLAMA/build/bin/{llama-cli,llama-server,llama-quantize}"
fi
CLI="$LLAMA/build/bin/llama-cli"
SRV="$LLAMA/build/bin/llama-server"
QUANT_BIN="$LLAMA/build/bin/llama-quantize"

# ---------------------------------------------------------------------- GGUF ---
GGUF="$DIR/gguf/sensenova-loop-lora-$QUANT.gguf"
if [ "$FROM_LORA" = "1" ]; then
  # model weights: base HF (19 GB) + adapter, stream-merged, then converted
  MERGED="$DIR/merged"
  if [ "$RECONVERT" = "1" ]; then rm -rf "$MERGED"; fi
  if [ ! -f "$MERGED/model.safetensors.index.json" ]; then
    info "downloading base $BASE_REPO (~19 GB) and adapter $ADAPTER_REPO"
    "$HF" - "$BASE_REPO" "$ADAPTER_REPO" "$DIR" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
base, adapter, dir_ = sys.argv[1:4]
snapshot_download(base, local_dir=os.path.join(dir_, "hf-base"),
                  allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.py"])
snapshot_download(adapter, local_dir=os.path.join(dir_, "lora"),
                  allow_patterns=["adapter_model.safetensors", "adapter_config.json"])
PY
    info "merging LoRA (streaming, shard by shard)"
    "$HF" "$HERE/scripts/merge_lora.py" --base "$DIR/hf-base" --adapter "$DIR/lora" --out "$MERGED"
  fi
  if [ "$RECONVERT" = "1" ] || [ ! -f "$GGUF" ]; then
    CONV="$LLAMA/convert_hf_to_gguf.py"
    [ -f "$CONV" ] || CONV="$LLAMA/conversion/convert_hf_to_gguf.py"
    [ -f "$CONV" ] || die "converter not found in llama.cpp checkout (expected convert_hf_to_gguf.py)"
    info "converting merged HF -> BF16 GGUF (~10 min, CPU)"
    TMP="$DIR/gguf/sensenova-lora-bf16.gguf"
    "$VENV/bin/python" -m pip install -q -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt" 2>/dev/null || \
      "$VENV/bin/python" -m pip install -q numpy sentencepiece protobuf gguf 2>/dev/null || true
    ( cd "$LLAMA" && "$HF" "$CONV" "$MERGED" --outtype bf16 --outfile "$TMP" )
    info "quantizing to $QUANT"
    mkdir -p "$DIR/gguf"
    "$QUANT_BIN" "$TMP" "$GGUF" "$QUANT"
    rm -f "$TMP"
  fi
else
  if [ ! -f "$GGUF" ]; then
    info "downloading prebuilt $QUANT GGUF (5.8 GB) from $GGUF_REPO"
    mkdir -p "$DIR/gguf"
    "$HF" - "$GGUF_REPO" "$DIR/gguf" "$QUANT" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, dir_, q = sys.argv[1:4]
snapshot_download(repo, local_dir=dir_, allow_patterns=[f"*{q}.gguf"])
PY
  fi
fi
[ -f "$GGUF" ] || die "GGUF not found at $GGUF"

# ----------------------------------------------------------------------- run ---
COMMON=(-m "$GGUF" -ngl 99 -fa on -c "$CTX" --jinja)
if [ "$MODE" = "server" ]; then
  info "llama-server: http://127.0.0.1:8080 (OpenAI-compatible /v1)"
  "$SRV" "${COMMON[@]}" --host 127.0.0.1 --port 8080 -sm none
elif [ -n "$PROMPT" ]; then
  "$CLI" "${COMMON[@]}" -sm none -st --reasoning auto -n 1024 -p "$PROMPT"
else
  "$CLI" "${COMMON[@]}" -sm none --reasoning auto -n 1024
fi
