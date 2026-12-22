#!/usr/bin/env bash
# upload_hf.sh — push the adapter + tokenizer + model card to the HF Hub.
# Runs in the box venv (hf CLI 2.x: `hf repos create`, not `hf repo create`).
set -uo pipefail
W="${W:-$HOME/snl-loop-lora}"
REPO="${HF_REPO:?set HF_REPO=<user>/<repo>}"
ADAPTER_DIR="${ADAPTER_DIR:?set ADAPTER_DIR}"
[ -s "$HOME/.hf_token" ] && export HF_TOKEN="$(cat "$HOME/.hf_token")"
PY="$W/.venv/bin/python"
export HF_HOME="${HF_HOME:-$W/.hf}"

"$PY" -m pip install -q -U "huggingface_hub[cli]" >/dev/null 2>&1 || true
HF="$W/.venv/bin/hf"
"$HF" auth whoami || { echo "NOT LOGGED IN (no HF_TOKEN)"; exit 2; }

echo "== repo $REPO =="
"$HF" repos create "$REPO" --type model --public --exist-ok 2>&1 | tail -2 || \
  "$PY" - "$REPO" <<'PY'
import sys
from huggingface_hub import HfApi
api=HfApi()
try: api.create_repo(sys.argv[1], repo_type="model", exist_ok=True, private=False)
except Exception as e: print("create_repo:", e)
PY

# ---- model card from real metrics ----------------------------------------
METRICS="$ADAPTER_DIR/train_metrics.json"
DATA_MANIFEST="$W/data/manifest.json"
"$PY" - "$REPO" "$ADAPTER_DIR" "$METRICS" "$DATA_MANIFEST" "$W" <<'PY'
import json, os, sys, subprocess
repo, adir, metrics_path, manifest_path, W = sys.argv[1:6]
m = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
d = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
hist = m.get("history", [])
evals = [h for h in hist if "eval_loss" in h]
tr = [h for h in hist if "loss" in h]
last_eval = evals[-1]["eval_loss"] if evals else m.get("last_eval_loss")
first_eval = evals[0]["eval_loss"] if evals else None
args = m.get("args", {})
lines = [
  "---",
  "base_model: sensenova/SenseNova-Loop-9B",
  "library_name: peft",
  "tags:",
  "  - lora",
  "  - qlora",
  "  - long-context",
  "  - sense-nova-loop",
  "license: apache-2.0",
  "---",
  "",
  f"# SenseNova-Loop-9B — {int((args.get('max_seq_len') or 0)/1024)}k long-context LoRA (QLoRA, RTX 4090 24GB)",
  "",
  "LoRA adapter trained on the same code/CoT/writing/long-form suite as the",
  "LFM3 Plateau run, but rebuilt for long context: **no sample is truncated** —",
  f"sequences are kept whole up to the {args.get('max_seq_len')}-token window (samples longer than the window",
  "are dropped and reported, never cut), with assistant-only loss.",
  "",
  "## Trained configuration",
  "",
  "| item | value |",
  "|---|---|",
  f"| base | `sensenova/SenseNova-Loop-9B` (9.4B, Qwen3.5 hybrid: 24 linear-attn + 8 full-attn, looped block 4..27 x2, two-stream mHC) |",
  f"| adapter | LoRA r={args.get('lora_r')} alpha={args.get('lora_alpha')} dropout={args.get('lora_dropout')}, text layers only (vision tower + lm_head + embed frozen) |",
  f"| quantisation | 4-bit NF4 base (double quant), bf16 compute; mHC routers kept fp32 |",
  f"| max sequence | {args.get('max_seq_len')} tokens (no truncation) |",
  f"| steps | {m.get('steps')} |",
  f"| tokens seen | {m.get('tokens_seen', 0)/1e6:.1f}M |",
  f"| optimizer | AdamW, lr={args.get('lr')}, cosine, warmup 3%, grad clip {args.get('max_grad_norm')} |",
  f"| checkpointing | segment checkpointing, {args.get('segment_layers')} layer-executions per segment |",
  f"| eval loss | first {first_eval} -> last {last_eval} (token-weighted assistant-only CE) |",
  f"| peak VRAM | {m.get('peak_vram_gib')} GiB |",
  "",
  "## Data",
  "",
  f"train rows {d.get('train_rows')} / valid rows {d.get('valid_rows_out')}; "
  f"total {d.get('total_tokens',0)/1e6:.1f}M tokens; length p50={d.get('length_p50')} "
  f"p90={d.get('length_p90')} p99={d.get('length_p99')} max={d.get('length_max')}.",
  "Per-source row caps were used (dataset-limited, never token-truncated).",
  "",
  "| source | kept | too_long(dropped) | tokens |",
  "|---|---|---|---|",
]
for k, st in d.get("sources", {}).items():
    lines.append(f"| {k} | {st.get('kept')} | {st.get('too_long')} | {st.get('tokens',0)/1e6:.2f}M |")
lines += ["", "## Usage", "", "```python",
  "from peft import PeftModel",
  "from transformers import AutoModelForCausalLM, AutoTokenizer",
  "tok = AutoTokenizer.from_pretrained('sensenova/SenseNova-Loop-9B', trust_remote_code=True)",
  "base = AutoModelForCausalLM.from_pretrained('sensenova/SenseNova-Loop-9B', trust_remote_code=True, dtype='bfloat16')",
  "model = PeftModel.from_pretrained(base, '" + repo + "')",
  "```",
  "",
  "Requires `transformers==5.18.0` — the remote modelling code uses",
  "`Qwen3_5ModelOutputWithPast`, removed in 5.26+.",
  "",
  "## Code",
  "",
  "https://github.com/dionaditya/snl-loop-lora",
]
open(os.path.join(adir, "README.md"), "w").write("\n".join(lines) + "\n")
print("card written", len(lines), "lines")
PY

echo "== upload adapter dir =="
"$HF" upload "$REPO" "$ADAPTER_DIR" . --repo-type model --exclude "checkpoint-*" --exclude "train_metrics.json" 2>&1 | tail -3

echo "== upload model card =="
"$HF" upload "$REPO" "$ADAPTER_DIR/README.md" README.md --repo-type model 2>&1 | tail -2

echo "== verify =="
"$PY" - "$REPO" <<'PY'
import sys, json
from huggingface_hub import HfApi
api = HfApi()
info = api.model_info(sys.argv[1], files_metadata=True)
names = {s.rfilename: (s.size or 0) for s in info.siblings}
print("files:", len(names), "total MB:", round(sum(names.values())/1e6, 1))
for n in sorted(names):
    print(f"  {n:50s} {names[n]:>12,d}")
need = ["adapter_model.safetensors", "adapter_config.json", "README.md"]
missing = [n for n in need if n not in names]
print("private:", info.private, "missing:", missing)
sys.exit(1 if missing else 0)
PY
echo "UPLOAD_VERIFY_EXIT=$?"
