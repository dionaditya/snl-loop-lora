#!/usr/bin/env bash
# train_and_eval.sh — runbook for SenseNova-Loop-9B LoopMax draft head.
#
# Single CUDA-instance script:
#   0. environment sanity check (nvidia-smi, torch.cuda, bf16, fla)
#   1. pinned venv + HuggingFace snapshot (SenseNova-Loop-9B @ pinned revision)
#   2. small-scale sanity distillation (frozen 9B target, tiny draft head)
#   3. verification + speculative-decoding benchmark (target-only vs LoopMax)
#
# Env overrides:
#   MODEL_PATH=/path/to/snapshot   reuse a local snapshot instead of downloading
#   DATA_JSONL=data/foo.jsonl      compact code/chat/reasoning JSONL slice
#   STEPS=300 MAX_SEQ_LEN=512 GAMMA_TRAIN=4 ANCHORS_PER_STEP=4
#   GAMMAS=2,4,6,8 MAX_NEW_TOKENS=64 BENCH_PROMPTS=3 WARMUP=2
#   SKIP_SETUP=1 SKIP_DOWNLOAD=1 SKIP_TRAIN=1 SKIP_EVAL=1
set -Eeuo pipefail

W="${W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$W"
mkdir -p logs out

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$W/.hf}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
[ -s "${HOME}/.hf_token" ] && export HF_TOKEN="${HF_TOKEN:-$(cat "${HOME}/.hf_token")}"

MODEL_ID="${MODEL_ID:-sensenova/SenseNova-Loop-9B}"
MODEL_PATH="${MODEL_PATH:-$W/models/sensenova-loop}"
DATA_JSONL="${DATA_JSONL:-$W/data/sanity_slice.jsonl}"
OUT_DIR="${OUT_DIR:-$W/out/snl-loopmax}"
VENV="${VENV:-$W/.venv}"
STEPS="${STEPS:-300}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-512}"
GAMMA_TRAIN="${GAMMA_TRAIN:-4}"
ANCHORS_PER_STEP="${ANCHORS_PER_STEP:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
BENCH_PROMPTS="${BENCH_PROMPTS:-3}"
GAMMAS="${GAMMAS:-2,4,6,8}"
WARMUP="${WARMUP:-2}"
EVAL_EVERY="${EVAL_EVERY:-50}"
SAVE_EVERY="${SAVE_EVERY:-100}"

say() { echo "$(date -u +%FT%TZ) $*"; }

# ---------------------------------------------------------------- 0. sanity ---
say "=== 0. environment sanity ==="
command -v nvidia-smi >/dev/null || { echo "FATAL: nvidia-smi not found"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || nvidia-smi | head -20
df -h "$W" | tail -1

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 || true)"
say "GPU: ${GPU_NAME}"
if [ "${SKIP_SETUP:-0}" != "1" ]; then
  if [ ! -x "$VENV/bin/python" ]; then
    say "creating venv at $VENV"
    if ! python3 -m venv "$VENV" 2>/dev/null; then
      command -v apt-get >/dev/null && (sudo apt-get update -qq || apt-get update -qq || true)
      command -v apt-get >/dev/null && (sudo apt-get install -y -qq python3-venv python3-pip || apt-get install -y -qq python3-venv python3-pip || true)
      python3 -m venv --clear "$VENV"
    fi
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  # V100 (sm_70) has no bf16 tensor cores and torch 2.11 dropped sm_70.
  # 2.10.0+cu126 keeps sm_70; FLA/Triton kernels need sm_80+, so skip fla.
  if echo "$GPU_NAME" | grep -qi "V100"; then
    say "installing V100 stack (torch 2.10.0 cu126, transformers 5.18.0, fp16, fla-core)"
    python -m pip install -q --upgrade pip wheel
    python -m pip install -q torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
    python -m pip install -q "transformers==5.18.0" "accelerate>=1.11,<2" "safetensors>=0.8,<1" \
      "huggingface_hub[cli]" hf_transfer sentencepiece pillow psutil numpy
    python -m pip install -q fla-core || echo "WARN: fla-core install failed; linear attention will use slow torch fallback"
  else
    say "installing sm80+ stack (torch 2.11.0 cu130, transformers 5.18.0, bf16, fla-core)"
    python -m pip install -q --upgrade pip wheel
    python -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 \
      || python -m pip install -q torch==2.11.0
    python -m pip install -q "transformers==5.18.0" "accelerate>=1.11,<2" "safetensors>=0.8,<1" \
      "huggingface_hub[cli]" hf_transfer sentencepiece pillow psutil numpy
    python -m pip install -q fla-core || echo "WARN: fla-core install failed; linear attention will use slow torch fallback"
  fi
else
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi

python - <<'PY'
import importlib.util, sys, torch, transformers
print(f"torch={torch.__version__} transformers={transformers.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("FATAL: torch.cuda.is_available() is False"); sys.exit(1)
props = torch.cuda.get_device_properties(0)
bf16 = bool(props.major >= 8 and torch.cuda.is_bf16_supported())
print(f"device={torch.cuda.get_device_name(0)} vram={props.total_memory/2**30:.1f}GiB sm_{props.major}{props.minor}")
print(f"bf16_supported={bf16} -> compute dtype={'bfloat16' if bf16 else 'float16'}")
if props.major < 7:
    print("FATAL: GPU compute capability too old"); sys.exit(1)
print(f"fla={'fla' if importlib.util.find_spec('fla') is not None else 'missing (torch fallback)'}")
PY

# -------------------------------------------------------------- 1. download ---
if [ "${SKIP_DOWNLOAD:-0}" != "1" ] && [ ! -f "$MODEL_PATH/config.json" ]; then
  say "downloading $MODEL_ID -> $MODEL_PATH (pinned revision)"
  mkdir -p "$MODEL_PATH"
  python - "$MODEL_PATH" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
from loopmax.models.profiles import SENSENOVA_PROFILE
target = sys.argv[1]
path = snapshot_download(
    SENSENOVA_PROFILE.model_id,
    revision=SENSENOVA_PROFILE.revision,
    allow_patterns=["*.json", "*.txt", "*.jinja", "*.py", "*.safetensors"],
    local_dir=target,
    token=os.environ.get("HF_TOKEN") or None,
)
print("snapshot:", path)
PY
else
  say "using existing model snapshot at $MODEL_PATH"
fi

TRAIN_DIR="$OUT_DIR/drafter"
EVAL_JSON="$OUT_DIR/eval_results.json"

# ----------------------------------------------------------------- 2. train ---
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  say "=== 2. sanity distillation: $STEPS steps, seq $MAX_SEQ_LEN, gamma $GAMMA_TRAIN ==="
  python -u train_sensenova_drafter.py \
    --model-id "$MODEL_ID" --model-path "$MODEL_PATH" \
    --data-jsonl "$DATA_JSONL" --output-dir "$TRAIN_DIR" \
    --max-seq-len "$MAX_SEQ_LEN" --gamma "$GAMMA_TRAIN" \
    --anchors-per-step "$ANCHORS_PER_STEP" \
    --max-steps "$STEPS" --eval-every "$EVAL_EVERY" --save-every "$SAVE_EVERY" \
    --dtype auto --grad-checkpoint \
    2>&1 | tee logs/train_drafter.log
  [ -s "$TRAIN_DIR/metadata.json" ] || { echo "FATAL: no drafter checkpoint written"; exit 3; }
  grep -q "checkpoint reload parity" logs/train_drafter.log || { echo "FATAL: checkpoint reload check missing"; exit 3; }
else
  say "SKIP_TRAIN=1 -> reusing $TRAIN_DIR"
  [ -s "$TRAIN_DIR/metadata.json" ] || { echo "FATAL: $TRAIN_DIR has no checkpoint"; exit 3; }
fi

# ------------------------------------------------------------------ 3. eval ---
if [ "${SKIP_EVAL:-0}" != "1" ]; then
  say "=== 3. verification + benchmark: target-only vs SenseNovaLoopDecoder ==="
  python -u eval_sensenova_loopmax.py \
    --model-id "$MODEL_ID" --model-path "$MODEL_PATH" \
    --checkpoint "$TRAIN_DIR" --data-jsonl "$DATA_JSONL" \
    --num-prompts "$BENCH_PROMPTS" --max-new-tokens "$MAX_NEW_TOKENS" \
    --gammas "$GAMMAS" --warmup "$WARMUP" --repeats 1 \
    --out "$EVAL_JSON" \
    2>&1 | tee logs/eval_loopmax.log
else
  say "SKIP_EVAL=1 -> skipping benchmark"
fi

# ---------------------------------------------------------------- 4. summary ---
if [ -s "$EVAL_JSON" ]; then
  say "=== 4. summary ==="
  python - "$EVAL_JSON" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("verdict:", r.get("verdict"))
print("greedy_exact_equiv_all:", r.get("greedy_exact_equiv_all"))
base = r["baseline"]
print(f"baseline: {base['decode_tok_s_mean']:.2f} tok/s, TTFT {base['ttft_ms_mean']:.1f} ms")
best = None
for g, b in sorted(r["benchmarks"].items(), key=lambda kv: int(kv[0])):
    print(f"gamma={g}: {b['decode_tok_s_mean']:.2f} tok/s, speedup={b['speedup_mean']:.2f}x, "
          f"alpha={b['alpha_mean']:.2f}, tau={b['tau_mean']:.2f}, "
          f"draft_overhead={100*b['draft_overhead_ratio_mean']:.1f}%, "
          f"rollbacks_mean={b['rollbacks_mean']:.1f}")
    if best is None or b["speedup_mean"] > best[1]:
        best = (g, b["speedup_mean"])
if best:
    print(f"best gamma: {best[0]} ({best[1]:.2f}x)")
warnings = r.get("warnings") or []
if warnings:
    print("warnings:")
    for w in warnings:
        print("  -", w)
if r.get("verdict") != "PASS":
    sys.exit(1)
PY
fi

say "=== train_and_eval complete ==="
echo "Logs:     $W/logs/train_drafter.log , $W/logs/eval_loopmax.log"
echo "Drafter:  $TRAIN_DIR"
echo "Results:  $EVAL_JSON"
