#!/usr/bin/env bash
# retrain_v2.sh — filter the perfectblend slice to <=384 rendered tokens,
# retrain the drafter vs the merged longctx target, eval, and re-upload.
set -uo pipefail
W="$HOME/snl-loop-lora"
cd "$W" || exit 2
exec > >(tee -a "$W/logs/chain_v2.log") 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }

source "$W/.venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$W/.hf"
export USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"

MERGED="$W/models/sensenova-loop-merged"
TRAIN_DIR="$W/out/snl-loopmax-lora-drafter-v2"

say "stage filter: rendered <=384 tokens with the base tokenizer"
python - <<'PY'
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/sensenova-loop", trust_remote_code=True, local_files_only=True)
kept, dropped = [], 0
for line in open("data/perfectblend_slice.jsonl"):
    line = line.strip()
    if not line: continue
    obj = json.loads(line)
    ids = tok.apply_chat_template(obj["messages"], tokenize=True, add_generation_prompt=False, return_dict=False)
    if isinstance(ids, dict): ids = ids["input_ids"]
    if hasattr(ids, "tolist"): ids = ids.tolist()
    if 8 <= len(ids) <= 384:
        kept.append(obj)
    else:
        dropped += 1
with open("data/perfectblend_384.jsonl", "w") as f:
    for obj in kept:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
print(f"kept {len(kept)} rows <=384 tokens (dropped {dropped})")
PY
[ -s "$W/data/perfectblend_384.jsonl" ] || { say "FATAL: no rows kept"; exit 2; }

say "stage train v2: 1200 steps vs merged target"
python -u train_sensenova_drafter.py \
  --model-id sensenova/SenseNova-Loop-9B \
  --model-path "$MERGED" \
  --data-jsonl data/perfectblend_384.jsonl \
  --output-dir "$TRAIN_DIR" \
  --max-seq-len 384 --gamma 4 --anchors-per-step 4 \
  --max-steps 1200 --eval-every 100 --save-every 100 \
  --dtype auto --grad-checkpoint \
  > "$W/logs/train_drafter_v2.log" 2>&1
TRAIN_RC=$?
say "train rc=$TRAIN_RC"
grep -E "eval @|DONE|parity" "$W/logs/train_drafter_v2.log" | tail -8
[ "$TRAIN_RC" = "0" ] || exit "$TRAIN_RC"

say "stage eval v2"
python -u eval_sensenova_loopmax.py \
  --model-id sensenova/SenseNova-Loop-9B \
  --model-path "$MERGED" \
  --checkpoint "$TRAIN_DIR" \
  --data-jsonl data/perfectblend_384.jsonl \
  --num-prompts 3 --max-new-tokens 64 --gammas 2,4,6,8 --warmup 2 --repeats 1 \
  --out "$W/out/eval_lora_drafter_v2.json" > "$W/logs/eval_loopmax_v2.log" 2>&1
EVAL_RC=$?
say "eval rc=$EVAL_RC"
python - "$W/out/eval_lora_drafter_v2.json" <<'PY' || true
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    print("verdict:", r.get("verdict"))
    print("greedy_exact_equiv_all:", r.get("greedy_exact_equiv_all"))
    b = r["baseline"]
    print(f"baseline: {b['decode_tok_s_mean']:.2f} tok/s")
    for g, bb in sorted(r["benchmarks"].items(), key=lambda kv: int(kv[0])):
        print(f"gamma={g}: {bb['decode_tok_s_mean']:.2f} tok/s speedup={bb['speedup_mean']:.2f}x "
              f"alpha={bb['alpha_mean']:.2f} tau={bb.get('tau_mean', float('nan')):.2f}")
except Exception as e:
    print("eval summary failed:", e)
PY
say "CHAIN_V2 END"