#!/usr/bin/env python3
"""Legacy/reference generator (the *embedded-weights* variant).

The deployed contract instead reads a shared blob (see export/pack_blob.py) and uses the
offsets/scales in src/layout.rs (kept in sync with benchmark-compare/evm/src/NanoGptEVM.sol).
This script is kept only to recompute those integer scales S=round(scale*2**SB) and the
precomputed EXP/GELU lookup tables when the model is retrained; it writes a reference file
(export/weights_ref.rs), NOT a compiled source file. Stay in lock-step with
export/ref_fixedpoint.py (same FRAC/SB/RS/EXP_N/GELU_N).
"""
import json
import math

OUT = "/Users/jasonwan1/Work/code/stylus-nanogpt"
meta = json.load(open(f"{OUT}/export/weights_meta.json"))
cfg = meta["config"]
itos = meta["itos"]
tm = {t["name"]: t for t in meta["tensors"]}

# --- locked fixed-point scheme (mirror ref_fixedpoint.py) ---
FRAC, SB, RS = 12, 16, 16
ONE = 1 << FRAC
EPS2 = max(1, round(1e-5 * (1 << (2 * FRAC))))
EXP_N, EXP_MAXD = 1024, 16 * ONE
GELU_N, GELU_LO, GELU_HI = 256, -8.0, 8.0
C, NH, V, BLK = cfg["n_embd"], cfg["n_head"], cfg["vocab_size"], cfg["block_size"]
HS = C // NH


def S(s):
    return round(s * (1 << SB))


exp_lut = [round(math.exp(-(i / EXP_N) * 16.0) * (1 << 16)) for i in range(EXP_N + 1)]
gelu = lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2)))
gelu_lut = [round(gelu(GELU_LO + (GELU_HI - GELU_LO) * i / GELU_N) * ONE) for i in range(GELU_N + 1)]

TENSORS = [
    ("WTE", "transformer.wte.weight"),
    ("WPE", "transformer.wpe.weight"),
    ("LN1", "transformer.h.0.ln_1.weight"),
    ("CATTN", "transformer.h.0.attn.c_attn.weight"),
    ("ACPROJ", "transformer.h.0.attn.c_proj.weight"),
    ("LN2", "transformer.h.0.ln_2.weight"),
    ("FC", "transformer.h.0.mlp.c_fc.weight"),
    ("MPROJ", "transformer.h.0.mlp.c_proj.weight"),
    ("LNF", "transformer.ln_f.weight"),
]

L = []
L.append("// REFERENCE ONLY (legacy embedded-weights variant) — not compiled.")
L.append("// The deployed contract reads the shared blob; offsets/scales live in src/layout.rs.")
L.append("#![allow(dead_code)]")
L.append('pub static WEIGHTS: &[u8] = include_bytes!("../weights.bin");')
L.append("")
for name, val in [("C", C), ("NH", NH), ("HS", HS), ("V", V), ("BLK", BLK)]:
    L.append(f"pub const {name}: usize = {val};")
L.append("")
L.append(f"pub const FRAC: u32 = {FRAC};")
L.append(f"pub const SB: u32 = {SB};")
L.append(f"pub const RS: u32 = {RS};")
L.append(f"pub const ONE: i64 = {ONE};")
L.append(f"pub const EPS2: i64 = {EPS2};")
L.append(f"pub const EXP_N: i64 = {EXP_N};")
L.append(f"pub const EXP_MAXD: i64 = {EXP_MAXD};")
L.append(f"pub const GELU_N: i64 = {GELU_N};")
L.append(f"pub const GELU_LO_FP: i64 = {round(GELU_LO * ONE)};")
L.append(f"pub const GELU_HI_FP: i64 = {round(GELU_HI * ONE)};")
L.append(f"pub const GELU_SPAN_FP: i64 = {round((GELU_HI - GELU_LO) * ONE)};")
L.append("")
for cname, tname in TENSORS:
    L.append(f"pub const {cname}_OFF: usize = {tm[tname]['offset']};")
    L.append(f"pub const {cname}_S: i64 = {S(tm[tname]['scale'])};")
L.append("")
L.append(f"pub static EXP_LUT: [i32; {EXP_N + 1}] = [{','.join(map(str, exp_lut))}];")
L.append(f"pub static GELU_LUT: [i32; {GELU_N + 1}] = [{','.join(map(str, gelu_lut))}];")
L.append("")
L.append(f"pub static VOCAB: [u8; {V}] = [{','.join(str(ord(c)) for c in itos)}];")
L.append("")

open(f"{OUT}/export/weights_ref.rs", "w").write("\n".join(L))
print(f"wrote {OUT}/export/weights_ref.rs (reference; EXP_LUT {EXP_N+1}, GELU_LUT {GELU_N+1}, vocab {V})")
