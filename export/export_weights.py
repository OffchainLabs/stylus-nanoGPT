#!/usr/bin/env python3
"""Phase 1: export the trained 20K nanoGPT char model to int8 weights for Stylus.

Loads nanoGPT out-20k/ckpt.pt, symmetric per-tensor int8-quantizes the 10 weight
tensors, and writes:
  - stylus-nanogpt/weights.bin       (concatenated int8, fixed order; include_bytes! target)
  - stylus-nanogpt/export/weights_meta.json  (offsets, shapes, float scales, vocab, config)

The fixed-point activation format (FRAC bits, LUTs) is chosen later in Phase 2
(ref_fixedpoint.py); this script only emits int8 weights + their float scales.
"""
import json
import os
import pickle

import numpy as np
import torch

NANO = "/Users/jasonwan1/Work/code/nanoGPT"
OUT = "/Users/jasonwan1/Work/code/stylus-nanogpt"

ckpt = torch.load(f"{NANO}/out-20k/ckpt.pt", map_location="cpu", weights_only=False)
sd = ckpt["model"]
args = ckpt["model_args"]

# vocab (id -> char), from the dataset meta
with open(f"{NANO}/data/shakespeare_char/meta.pkl", "rb") as f:
    meta = pickle.load(f)
itos = [meta["itos"][i] for i in range(meta["vocab_size"])]

# Fixed serialization order. PyTorch Linear weight is [out, in], row-major.
# lm_head.weight is tied to transformer.wte.weight, so it is NOT serialized separately.
ORDER = [
    "transformer.wte.weight",            # (65, 36) token embedding (also output head, tied)
    "transformer.wpe.weight",            # (64, 36) position embedding
    "transformer.h.0.ln_1.weight",       # (36,)
    "transformer.h.0.attn.c_attn.weight",# (108, 36) qkv
    "transformer.h.0.attn.c_proj.weight",# (36, 36)
    "transformer.h.0.ln_2.weight",       # (36,)
    "transformer.h.0.mlp.c_fc.weight",   # (144, 36)
    "transformer.h.0.mlp.c_proj.weight", # (36, 144)
    "transformer.ln_f.weight",           # (36,)
]

blob = bytearray()
tensors = []
print(f"{'tensor':38} {'shape':12} {'scale':>12} {'max_abs_err':>12}")
print("-" * 76)
for name in ORDER:
    W = sd[name].float().numpy()
    amax = float(np.abs(W).max())
    scale = amax / 127.0 if amax > 0 else 1.0
    q = np.round(W / scale).clip(-127, 127).astype(np.int8)
    deq = q.astype(np.float32) * scale
    max_err = float(np.abs(deq - W).max())
    tensors.append(
        {"name": name, "offset": len(blob), "shape": list(W.shape), "scale": scale}
    )
    blob += q.tobytes()  # C order
    print(f"{name:38} {str(list(W.shape)):12} {scale:12.6g} {max_err:12.6f}")

os.makedirs(f"{OUT}/export", exist_ok=True)
with open(f"{OUT}/weights.bin", "wb") as f:
    f.write(blob)

meta_out = {
    "config": {k: args[k] for k in ["n_layer", "n_head", "n_embd", "block_size", "vocab_size"]},
    "tensors": tensors,
    "itos": itos,
    "total_bytes": len(blob),
}
with open(f"{OUT}/export/weights_meta.json", "w") as f:
    json.dump(meta_out, f, indent=2)

print("-" * 76)
print(f"total int8 bytes : {len(blob)}  ({len(blob)/1024:.2f} KiB)")
print(f"wrote            : {OUT}/weights.bin")
print(f"wrote            : {OUT}/export/weights_meta.json")
print(f"config           : {meta_out['config']}")
print(f"vocab ({len(itos)}) : {repr(''.join(itos))}")
