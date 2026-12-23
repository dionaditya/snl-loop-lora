#!/usr/bin/env bash
# run_chain.sh — on-box pipeline: data -> smoke -> train -> upload -> report.
#
# Everything runs inside tmux so a dropped SSH session cannot kill it.  Each
# stage writes its own sentinel so progress is machine-checkable:
#     CHAIN_DATA_EXIT=..., CHAIN_SMOKE_EXIT=..., CHAIN_TRAIN_EXIT=...,
#     CHAIN_UPLOAD_EXIT=..., CHAIN_END
set -uo pipefail
W="${W:-$HOME/snl-loop-lora}"
LOG="$W/logs/chain.log"
mkdir -p "$W/logs" "$W/data" "$W/out"
cd "$W" || exit 2
exec > >(tee -a "$LOG") 2>&1

say() { echo "$(date -u +%FT%TZ) $*"; }
tg() { "$W/tg.sh" "$*" 2>/dev/null || true; }

source "$W/.venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$W/.hf"
export HF_HUB_ENABLE_HF_TRANSFER=1
export USE_HUB_KERNELS=0   # never pull kernels-community layers; fla/local path only
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"

MODEL_ID="${MODEL_ID:-sensenova/SenseNova-Loop-9B}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-16384}"
TOKEN_BUDGET="${TOKEN_BUDGET:-20000000}"
ROWS_PER_SOURCE="${ROWS_PER_SOURCE:-4000}"
VALID_ROWS="${VALID_ROWS:-200}"
TOKENS_PER_STEP="${TOKENS_PER_STEP:-65536}"
MAX_STEPS="${MAX_STEPS:-305}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LR="${LR:-1e-4}"
SEGMENT_LAYERS="${SEGMENT_LAYERS:-1}"
LOAD_4BIT="${LOAD_4BIT:-1}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SAVE_EVERY="${SAVE_EVERY:-100}"
OUT_DIR="$W/out/snl-loop-lora"
DATA_DIR="${DATA_DIR:-$W/data}"

say "=== chain start (host $(hostname)) ==="
tg "SenseNova-Loop-9B long-context LoRA started
seq ${MAX_SEQ_LEN} (no sample truncation) | budget ${TOKEN_BUDGET} tokens | ${MAX_STEPS} steps x ${TOKENS_PER_STEP} tok
box: RTX 4090 24GB (CloudRift, \$0.39/h)"

# ---------------------------------------------------------------- 1. data ---
say "stage data: max_seq_len=$MAX_SEQ_LEN budget=$TOKEN_BUDGET rows/source=$ROWS_PER_SOURCE"
if [ "${SKIP_DATA:-0}" = "1" ] && [ -s "$W/data/manifest.json" ]; then
  say "SKIP_DATA=1 and data/manifest.json present -> reusing existing data"
  DATA_RC=0
else
python -u prepare_data.py \
  --out-dir "$DATA_DIR" \
  --model-id "$MODEL_ID" \
  --max-seq-len "$MAX_SEQ_LEN" \
  --token-budget "$TOKEN_BUDGET" \
  --rows-per-source "$ROWS_PER_SOURCE" \
  --valid-rows "$VALID_ROWS" \
  > "$W/logs/prepare.log" 2>&1
DATA_RC=$?
fi
say "CHAIN_DATA_EXIT=$DATA_RC"
[ "$DATA_RC" = "0" ] || { tg "DATA STAGE FAILED rc=$DATA_RC"; say "CHAIN_END"; exit "$DATA_RC"; }
python - "$DATA_DIR/manifest.json" <<'PY'
import json, sys
m=json.load(open(sys.argv[1]))
print(f"data: train={m['train_rows']} valid={m['valid_rows_out']} "
      f"tokens={m['total_tokens']/1e6:.1f}M p50={m['length_p50']} p99={m['length_p99']} max={m['length_max']}")
PY

TRAIN_ARGS=(
  --model-id "$MODEL_ID" --data-dir "$DATA_DIR" --output-dir "$OUT_DIR"
  --max-seq-len "$MAX_SEQ_LEN" --tokens-per-step "$TOKENS_PER_STEP"
  --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR"
  --segment-layers "$SEGMENT_LAYERS" --eval-rows 8
  --save-every "$SAVE_EVERY"
)
[ "$LOAD_4BIT" = "1" ] && TRAIN_ARGS+=(--load-4bit)
[ "${CKPT_OFFLOAD:-1}" = "1" ] && TRAIN_ARGS+=(--ckpt-offload)

# --------------------------------------------------------------- 2. smoke ---
say "stage smoke: 6 steps to measure tok/s and peak VRAM"
if [ "${SKIP_SMOKE:-0}" = "1" ]; then
  say "SKIP_SMOKE=1 -> skipping smoke"
  SMOKE_RC=0
  SMOKE_LINE="skipped (previous run measured ~600 tok/s on the long-sample subset)"
  PEAK=""
else
python -u train_snl_lora.py "${TRAIN_ARGS[@]}" \
  --max-steps 6 --eval-every 0 --save-every 0 \
  --output-dir "$W/out/smoke" > "$W/logs/smoke.log" 2>&1
SMOKE_RC=$?
fi
say "CHAIN_SMOKE_EXIT=$SMOKE_RC"
if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  SMOKE_LINE=$(grep -oE "step 6/6 loss=[0-9.]+ tok=[0-9]+ [0-9]+ tok/s [0-9.]+s .*" "$W/logs/smoke.log" | tail -1)
  PEAK=$(grep -oE "peak=[0-9.]+GiB" "$W/logs/smoke.log" | tail -1)
fi
say "smoke: ${SMOKE_LINE:-no line} ${PEAK}"
tg "smoke done (rc=$SMOKE_RC)
${SMOKE_LINE:-no progress line}
${PEAK:-}"
if [ "$SMOKE_RC" != "0" ]; then
  tg "SMOKE FAILED — tail:
$(tail -20 "$W/logs/smoke.log")"
  say "CHAIN_END"
  exit "$SMOKE_RC"
fi

# --------------------------------------------------------------- 3. train ---
say "stage train: $MAX_STEPS steps x $TOKENS_PER_STEP tokens"
python -u train_snl_lora.py "${TRAIN_ARGS[@]}" \
  --max-steps "$MAX_STEPS" --eval-every "$EVAL_EVERY" \
  > "$W/logs/train.log" 2>&1
TRAIN_RC=$?
say "CHAIN_TRAIN_EXIT=$TRAIN_RC"
grep -E "eval step|trainable|segment checkpointing" "$W/logs/train.log" | tail -8
tail -2 "$W/logs/train.log"
tg "training finished (rc=$TRAIN_RC)
$(grep -oE 'eval step [0-9]+: loss=[0-9.]+' "$W/logs/train.log" | tail -3)
$(grep -oE 'done: .*' "$W/logs/train.log" | tail -1)"
[ "$TRAIN_RC" = "0" ] || { say "CHAIN_END"; exit "$TRAIN_RC"; }

# ------------------------------------------------------------- 4. upload ----
say "stage upload: HF + code"
HF_REPO="${HF_REPO:-dionaditya/sensenova-loop-9b-longctx-lora}" ADAPTER_DIR="$OUT_DIR" \
  bash "$W/upload_hf.sh" > "$W/logs/upload.log" 2>&1
UP_RC=$?
say "CHAIN_UPLOAD_EXIT=$UP_RC"
tail -5 "$W/logs/upload.log"
say "CHAIN_END"
tg "CHAIN END (upload rc=$UP_RC)
adapter: $OUT_DIR
repo: https://huggingface.co/${HF_REPO:-dionaditya/sensenova-loop-9b-longctx-lora}
$(tail -3 "$W/logs/upload.log")"
