"""Per-layer VRAM probe at 32k: which submodule of the looped layer is heavy?"""
import os, sys, time, json
import torch
sys.path.insert(0, os.path.expanduser("~/snl-loop-lora"))
import train_snl_lora as T
import snl_forward as SF

args = type("A", (), dict(model_id="sensenova/SenseNova-Loop-9B", dtype="bf16",
                           attn_impl="sdpa", load_4bit=True, hf_token=None,
                           device="cuda", lora_r=32, lora_alpha=64,
                           lora_dropout=0.0))()
model, tok = T.load_model_and_tokenizer(args)
base = model
lm = base.model.language_model
lm.eval()
L = int(os.environ.get("PROBE_LEN", "32768"))

from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

pos = torch.arange(L, device="cuda")
text_pos = pos.unsqueeze(0)
position_ids = pos.view(1, 1, -1).expand(4, 1, -1)
text_pos = position_ids[0]
rope_pos = position_ids[1:]
emb = lm.embed_tokens(torch.zeros(1, L, dtype=torch.long, device="cuda"))
pe = lm.rotary_emb(emb, rope_pos)
masks = SF.build_masks(lm, emb, attention_mask=None)
for k, v in masks.items():
    print("mask", k, None if v is None else (tuple(v.shape), v.dtype), flush=True)
del emb

def run(phys, width, tag):
    lm.zero_grad(set_to_none=True)
    h = torch.randn(1, L, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer = lm.layers[phys]
    ltype = lm.config.layer_types[phys]
    torch.cuda.reset_peak_memory_stats()
    t0=time.time()
    try:
        out = layer(h, position_embeddings=pe, attention_mask=masks[ltype],
                    position_ids=text_pos, past_key_values=None, use_cache=False)
        if isinstance(out, tuple): out = out[0]
        out = out[0] if out.dim()==3 else out
        loss = out.float().square().mean()
        t1=time.time()
        loss.backward()
        torch.cuda.synchronize()
        print(f"{tag} phys={phys} type={ltype} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB "
              f"fwd={t1-t0:.1f}s bwd={time.time()-t1:.1f}s", flush=True)
    except torch.OutOfMemoryError as e:
        print(f"{tag} phys={phys} type={ltype} OOM peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    del h
    torch.cuda.empty_cache()

for phys, width, tag in [(3, 4096, "full-attn-3"), (4, 4096, "mhc-linear-4"), (5, 8192, "mhc-linear-5"), (7, 8192, "mhc-full-7"), (28, 4096, "post-layer-28")]:
    run(phys, width, tag)
print("mem after all", torch.cuda.memory_allocated()/2**30)
