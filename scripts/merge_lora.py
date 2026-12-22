#!/usr/bin/env python3
"""Stream-merge a PEFT LoRA adapter into the SenseNova-Loop-9B bf16 base.

Pure safetensors math — no transformers, no model instantiation, no fla.
Shard-by-shard: peak RAM ≈ one input shard + one output shard (~4-6 GB),
so it runs comfortably on a 24 GB Mac (or anywhere).

    python merge_lora.py \
        --base ~/models/sensenova-loop/base \
        --adapter ~/models/sensenova-loop/lora \
        --out ~/models/sensenova-loop/merged

Adapter keys look like
    base_model.model.model.layers.12.self_attn.o_proj.lora_A.weight
and map onto base tensor
    model.layers.12.self_attn.o_proj.weight
with delta = (B @ A) * (lora_alpha / r).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def load_adapter(adapter_dir: Path) -> tuple[dict, float]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    shard = adapter_dir / "adapter_model.safetensors"
    with safe_open(str(shard), framework="pt") as f:
        for key in f.keys():
            # base_model.model.model.layers.N.proj.lora_A.weight
            if ".lora_A." not in key and ".lora_B." not in key:
                continue
            stem, which = key.rsplit(".lora_", 1)
            which = which.split(".")[0]  # A | B
            pairs.setdefault(stem, {})[which] = f.get_tensor(key)
    out = {}
    for stem, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise SystemExit(f"adapter pair incomplete for {stem}: {sorted(ab)}")
        base_name = stem
        for prefix in ("base_model.model.",):
            if base_name.startswith(prefix):
                base_name = base_name[len(prefix):]
        base_name += ".weight"
        out[base_name] = (ab["A"], ab["B"])
    return out, scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir with base safetensors + index")
    ap.add_argument("--adapter", required=True, help="dir with adapter_model.safetensors")
    ap.add_argument("--out", required=True, help="output dir for merged HF checkpoint")
    args = ap.parse_args()

    base = Path(args.base).expanduser()
    adapter = Path(args.adapter).expanduser()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if (out / "model.safetensors.index.json").exists():
        print(f"{out} already merged — delete it to redo")
        return

    index = json.loads((base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    deltas, scale = load_adapter(adapter)
    targets = set(deltas)
    applied: set[str] = set()

    # copy the small non-tensor files (config, tokenizer, templates, generation cfg)
    # plus any safetensors not covered by the index (e.g. mtp.safetensors)
    indexed_files = set(weight_map.values())
    for p in base.glob("*"):
        if p.is_file() and p.name != "model.safetensors.index.json":
            if p.suffix == ".safetensors" and p.name in indexed_files:
                continue
            shutil.copy2(p, out / p.name)

    shards = sorted(set(weight_map.values()))
    print(f"merging {len(targets)} LoRA targets (scale={scale:g}) across {len(shards)} shards")
    for shard in shards:
        incoming = {k for k, v in weight_map.items() if v == shard}
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(base / shard), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                if key in targets:
                    a, b = deltas[key]
                    delta = (b.to(torch.float32) @ a.to(torch.float32)) * scale
                    if delta.shape != t.shape:
                        raise SystemExit(f"shape mismatch {key}: {tuple(t.shape)} vs {tuple(delta.shape)}")
                    t = (t.to(torch.float32) + delta).to(t.dtype)
                    applied.add(key)
                tensors[key] = t.contiguous()
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
        del tensors
        print(f"  wrote {shard} ({len(incoming)} tensors)")

    missing = targets - applied
    if missing:
        raise SystemExit(f"LoRA targets not found in base ({len(missing)}): {sorted(missing)[:5]}")
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"done: {len(applied)} tensors merged -> {out}")


if __name__ == "__main__":
    main()
