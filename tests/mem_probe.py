"""Memory probe on the GPU box: where does the 32k VRAM go?"""
import os, sys, json, time
import torch
sys.path.insert(0, os.path.expanduser("~/snl-loop-lora"))
import train_snl_lora as T
import snl_forward as SF

def mem(tag):
    a = torch.cuda.memory_allocated() / 2**30
    r = torch.cuda.memory_reserved() / 2**30
    p = torch.cuda.max_memory_allocated() / 2**30
    print(f"[mem] {tag:36s} alloc={a:5.2f} res={r:5.2f} peak={p:5.2f} GiB", flush=True)

args = type("A", (), dict(model_id="sensenova/SenseNova-Loop-9B", dtype="bf16",
                           attn_impl="sdpa", load_4bit=True, hf_token=None,
                           device="cuda", lora_r=32, lora_alpha=64,
                           lora_dropout=0.05))()
t0 = time.time()
model, tok = T.load_model_and_tokenizer(args)
print(f"load {time.time()-t0:.1f}s", flush=True)
mem("after 4bit load")
model = T.apply_lora(model, args)
mem("after LoRA")
model.train()
base = model.get_base_model()
lm = base.model.language_model

rec = json.loads(open(os.path.expanduser("~/snl-loop-lora/data_long/train.jsonl")).readline())
L = len(rec["ids"]); print("L", L, "mask", rec["mask"][:1])
ids = torch.tensor(rec["ids"], dtype=torch.long, device="cuda").unsqueeze(0)
mask = torch.zeros(L, dtype=torch.bool, device="cuda")
for s, e in rec["mask"]:
    mask[s:e] = True

mode = sys.argv[1] if len(sys.argv) > 1 else "fwd"
if mode == "fwd":
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        h = lm(input_ids=ids, use_cache=False).last_hidden_state[0]
        torch.cuda.synchronize()
        print(f"no_grad stock fwd {time.time()-t0:.1f}s", flush=True)
        mem("after no_grad stock fwd")
elif mode == "seg":
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    h = SF.forward_hidden(lm, ids, segment_checkpoint=True, segment_layers=int(sys.argv[2]),
                          segment_offload=(sys.argv[3] == "1"))
    torch.cuda.synchronize()
    print(f"seg fwd {time.time()-t0:.1f}s", flush=True)
    mem("after seg fwd")
    loss, n = T.compute_loss_chunked(h[0], base.lm_head, ids[0], mask, 512, 1.0 / max(1, L))
    mem("after chunked loss bwd")
    print("loss", loss, "n", n, flush=True)
elif mode == "grad":
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    h = SF.forward_hidden(lm, ids, segment_checkpoint=True, segment_layers=int(sys.argv[2]),
                          segment_offload=(sys.argv[3] == "1"))
    mem("after fwd")
    loss, n = T.compute_loss_chunked(h[0], base.lm_head, ids[0], mask, 512, 1.0 / max(1, L))
    torch.cuda.synchronize()
    print(f"fwd+bwd {time.time()-t0:.1f}s", flush=True)
    mem("after fwd+bwd")
print("done", flush=True)
