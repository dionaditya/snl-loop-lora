#!/usr/bin/env python3
"""Sample ~300 rows from mlabonne/open-perfectblend into trainer-format JSONL.

Output rows: {"messages": [{"role": "user"|"assistant", "content": str}, ...]}
Sampled from spread offsets for diversity (streaming, no full download).
"""
import json, random, sys
from datasets import load_dataset

DS = "mlabonne/open-perfectblend"
OUT = sys.argv[1] if len(sys.argv) > 1 else "perfectblend_slice.jsonl"
N_OFFSETS = 14
PER_OFFSET = 25
SEED = 20261223

def to_messages(conv):
    msgs = []
    for turn in conv:
        if isinstance(turn, dict):
            role = turn.get("role") or turn.get("from")
            content = turn.get("content") or turn.get("value")
        else:
            continue
        if not isinstance(content, str) or not content.strip():
            return None
        if role in ("human", "user"):
            r = "user"
        elif role in ("gpt", "assistant", "chatglm", "model"):
            r = "assistant"
        else:
            return None
        if msgs and msgs[-1]["role"] == r:
            return None
        msgs.append({"role": r, "content": content})
    if not msgs or msgs[0]["role"] != "user":
        return None
    if not any(m["role"] == "assistant" for m in msgs):
        return None
    return msgs

def main():
    rng = random.Random(SEED)
    ds = load_dataset(DS, split="train", streaming=True)
    total = getattr(ds, "__len__", None)
    print("dataset len attr:", total, flush=True)
    rows, seen = [], 0
    offsets = sorted(rng.sample(range(0, 1_400_000), N_OFFSETS))
    fout = open(OUT, "w")
    for off in offsets:
        try:
            it = ds.skip(off).take(PER_OFFSET)
        except Exception as e:
            print(f"skip({off}) failed: {e}", flush=True)
            continue
        got = 0
        for r in it:
            seen += 1
            msgs = to_messages(r.get("conversations") or [])
            if msgs:
                fout.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                rows.append({"messages": msgs})
                got += 1
        fout.flush()
        print(f"offset {off}: +{got} (total {len(rows)})", flush=True)
    fout.close()
    print(f"wrote {len(rows)} rows -> {OUT} (scanned {seen})", flush=True)

if __name__ == "__main__":
    main()