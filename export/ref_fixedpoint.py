#!/usr/bin/env python3
"""Phase 2: integer fixed-point reference forward, validated vs the float model.

This locks the exact integer scheme the Rust contract will implement, and proves
(numerically) that it tracks the float PyTorch model before we write any Rust.

Three forwards are compared by GREEDY generation from the same prompts:
  1. PyTorch float (ground truth)
  2. numpy float (dequantized int8 weights)  -> isolates architecture-replication bugs
  3. numpy INTEGER fixed-point               -> the scheme Rust will mirror exactly

Fixed-point conventions (mirror these in Rust):
  FRAC = 12   activations are i32/i64 with 12 fractional bits   (real = x_fp / 4096)
  SB   = 16   weight scales stored as S = round(scale * 2**16)
  matmul:  acc = Σ qW * x_fp  (i64);  y_fp = (S_w * acc) >> SB
  embed:   x_fp = (q * S) >> (SB - FRAC)
  LN:      integer mean/var; rinv = isqrt(2**(2*RS) // (var_int + eps2));  RS = 16
           norm_fp = (d * rinv) >> (RS - FRAC);  out_fp = (norm_fp * q_ln * S_ln) >> SB
  attn:    scores_fp = (Σ q_fp*k_fp) // (FRAC_ONE * 3)         # 1/sqrt(head=9)=1/3
           softmax via EXP_LUT on (score-rowmax); att_fp = (e<<FRAC)//Σe
  gelu:    GELU_LUT over real [-8, 8]
"""
import math
import sys
import json

import numpy as np
import torch

NANO = "/Users/jasonwan1/Work/code/nanoGPT"
OUT = "/Users/jasonwan1/Work/code/stylus-nanogpt"
sys.path.insert(0, NANO)
from model import GPT, GPTConfig  # noqa: E402

# ---------------- load meta + int8 weights ----------------
meta = json.load(open(f"{OUT}/export/weights_meta.json"))
cfg = meta["config"]
itos = meta["itos"]
stoi = {c: i for i, c in enumerate(itos)}
blob = np.fromfile(f"{OUT}/weights.bin", dtype=np.int8)
C, NH, V, BLK = cfg["n_embd"], cfg["n_head"], cfg["vocab_size"], cfg["block_size"]
HS = C // NH

_tmap = {t["name"]: t for t in meta["tensors"]}


def qtensor(name):
    t = _tmap[name]
    n = int(np.prod(t["shape"]))
    q = blob[t["offset"]:t["offset"] + n].reshape(t["shape"]).astype(np.int64)
    return q, t["scale"]


def ftensor(name):
    q, s = qtensor(name)
    return q.astype(np.float64) * s


# ---------------- fixed-point constants ----------------
FRAC = 12
ONE = 1 << FRAC          # 4096
SB = 16
RS = 16
EPS2 = max(1, round(1e-5 * (1 << (2 * FRAC))))   # eps in var_int units

# exp LUT: input is (score - rowmax) in fp (<= 0). table over real [-16, 0].
EXP_N = 1024             # embedded as const array in Rust -> keep small
EXP_MAXD = 16 * ONE      # clamp -d to this (exp(-16) ~ 1e-7)
EXP_OUT_FRAC = 1 << 16
_EXP_LUT = np.array(
    [round(math.exp(-(i / EXP_N) * 16.0) * EXP_OUT_FRAC) for i in range(EXP_N + 1)],
    dtype=np.int64,
)

# gelu LUT over real [-8, 8]
GELU_N = 256
GELU_LO, GELU_HI = -8.0, 8.0
def _gelu(x):
    return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
_GELU_LUT = np.array(
    [round(_gelu(GELU_LO + (GELU_HI - GELU_LO) * i / GELU_N) * ONE) for i in range(GELU_N + 1)],
    dtype=np.int64,
)

# scales as fixed-point integers
def S(scale):
    return round(scale * (1 << SB))


# ---------------- integer ops ----------------
def emb_fp(ids):
    qwte, swte = qtensor("transformer.wte.weight")
    qwpe, swpe = qtensor("transformer.wpe.weight")
    Swte, Swpe = S(swte), S(swpe)
    T = len(ids)
    x = np.zeros((T, C), dtype=np.int64)
    sh = SB - FRAC
    for t, idx in enumerate(ids):
        x[t] = (qwte[idx] * Swte >> sh) + (qwpe[t] * Swpe >> sh)
    return x


def matmul_fp(x, qW, scale):
    # x [T,IN] i64, qW [OUT,IN] i64 -> y [T,OUT] i64
    acc = x @ qW.T                      # i64
    return (S(scale) * acc) >> SB


def layernorm_fp(x, name):
    qw, sw = qtensor(name)
    Sln = S(sw)
    T = x.shape[0]
    out = np.zeros_like(x)
    for t in range(T):
        row = x[t]
        mean = int(row.sum()) // C
        d = row - mean
        var_int = int((d * d).sum()) // C
        rinv = math.isqrt((1 << (2 * RS)) // (var_int + EPS2))
        norm = (d * rinv) >> (RS - FRAC)
        out[t] = (norm * qw * Sln) >> SB
    return out


def softmax_row(scores):  # scores: i64 array (causal slice, length L), returns att_fp summing ~ONE
    m = int(scores.max())
    d = scores - m                       # <= 0
    idx = np.clip((-d) * EXP_N // EXP_MAXD, 0, EXP_N)
    e = _EXP_LUT[idx]
    ssum = int(e.sum())
    if ssum == 0:
        ssum = 1
    return (e << FRAC) // ssum


def attention_fp(x):
    qkv = matmul_fp(x, *qtensor("transformer.h.0.attn.c_attn.weight"))  # [T,3C]
    q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
    T = x.shape[0]
    y = np.zeros((T, C), dtype=np.int64)
    denom = ONE * 3                      # * 1/sqrt(9) = /3 in fp
    for h in range(NH):
        sl = slice(h * HS, (h + 1) * HS)
        qh, kh, vh = q[:, sl], k[:, sl], v[:, sl]
        for ti in range(T):
            scores = (qh[ti] @ kh[:ti + 1].T) // denom        # [ti+1] i64
            att = softmax_row(scores)                         # fp, sums ~ONE
            # weighted sum of v: (Σ att*v) / ONE
            yh = (att @ vh[:ti + 1]) >> FRAC
            y[ti, sl] = yh
    return matmul_fp(y, *qtensor("transformer.h.0.attn.c_proj.weight"))


def gelu_fp(h):
    idx = np.clip((h - round(GELU_LO * ONE)) * GELU_N // round((GELU_HI - GELU_LO) * ONE), 0, GELU_N)
    out = _GELU_LUT[idx]
    # outside table: gelu(x)->x for large +x, ->0 for large -x
    out = np.where(h > round(GELU_HI * ONE), h, out)
    out = np.where(h < round(GELU_LO * ONE), 0, out)
    return out


def mlp_fp(x):
    h = matmul_fp(x, *qtensor("transformer.h.0.mlp.c_fc.weight"))
    h = gelu_fp(h)
    return matmul_fp(h, *qtensor("transformer.h.0.mlp.c_proj.weight"))


def forward_fixed(ids):
    x = emb_fp(ids)
    x = x + attention_fp(layernorm_fp(x, "transformer.h.0.ln_1.weight"))
    x = x + mlp_fp(layernorm_fp(x, "transformer.h.0.ln_2.weight"))
    x = layernorm_fp(x, "transformer.ln_f.weight")
    logits = matmul_fp(x[-1:], *qtensor("transformer.wte.weight"))  # tied head [1,V]
    return logits[0]


# ---------------- seeded sampling (deterministic given seed) ----------------
MASK64 = (1 << 64) - 1


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return state, z


def sample_logits(logits, rstate, temp100=80):
    scaled = (logits * 100) // temp100               # divide logits by temperature
    d = scaled - int(scaled.max())                   # <= 0
    idx = np.clip((-d) * EXP_N // EXP_MAXD, 0, EXP_N)
    e = _EXP_LUT[idx].astype(np.int64)
    ssum = int(e.sum()) or 1
    rstate, z = splitmix64(rstate)
    u = z % ssum
    cum = 0
    for j in range(len(e)):
        cum += int(e[j])
        if u < cum:
            return rstate, j
    return rstate, len(e) - 1


# ---------------- numpy float forward (sanity) ----------------
def ln_f(x, w, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)       # population var (matches F.layer_norm)
    return (x - mu) / np.sqrt(var + eps) * w


def forward_npfloat(ids):
    T = len(ids)
    x = ftensor("transformer.wte.weight")[ids] + ftensor("transformer.wpe.weight")[:T]
    # attn
    h = ln_f(x, ftensor("transformer.h.0.ln_1.weight"))
    qkv = h @ ftensor("transformer.h.0.attn.c_attn.weight").T
    q, k, vv = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
    y = np.zeros((T, C))
    for hd in range(NH):
        sl = slice(hd * HS, (hd + 1) * HS)
        att = (q[:, sl] @ k[:, sl].T) / math.sqrt(HS)
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        att = np.where(mask, -1e30, att)
        att = att - att.max(-1, keepdims=True)
        att = np.exp(att); att /= att.sum(-1, keepdims=True)
        y[:, sl] = att @ vv[:, sl]
    x = x + y @ ftensor("transformer.h.0.attn.c_proj.weight").T
    # mlp
    h = ln_f(x, ftensor("transformer.h.0.ln_2.weight"))
    h = h @ ftensor("transformer.h.0.mlp.c_fc.weight").T
    h = 0.5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
    x = x + h @ ftensor("transformer.h.0.mlp.c_proj.weight").T
    x = ln_f(x, ftensor("transformer.ln_f.weight"))
    return x[-1] @ ftensor("transformer.wte.weight").T


# ---------------- PyTorch ground truth ----------------
ck = torch.load(f"{NANO}/out-20k/ckpt.pt", map_location="cpu", weights_only=False)
model = GPT(GPTConfig(**ck["model_args"]))
model.load_state_dict(ck["model"])
model.eval()


def forward_pt(ids):
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
    return logits[0, -1].numpy()


# ---------------- greedy generation + comparison ----------------
def gen(forward, prompt, n):
    ids = [stoi[c] for c in prompt]
    for _ in range(n):
        ids.append(int(np.argmax(forward(ids[-BLK:]))))
    return "".join(itos[i] for i in ids)


def main():
    print("== single-context logit check (prompt='ROMEO:\\n') ==")
    ids = [stoi[c] for c in "ROMEO:\n"]
    lp, lf, lq = forward_pt(ids), forward_npfloat(ids), forward_fixed(ids)
    print(f"  argmax  pt={int(np.argmax(lp))!r:>4}  npfloat={int(np.argmax(lf))!r:>4}  fixed={int(np.argmax(lq))!r:>4}")
    print(f"  pt vs npfloat  max|Δlogit| = {np.abs(lp - lf).max():.4f}")
    # rank correlation of fixed vs pt (top token agreement)
    print(f"  pt top5 ids   = {lp.argsort()[-5:][::-1].tolist()}")
    print(f"  fixed top5 ids= {lq.argsort()[-5:][::-1].tolist()}")

    print("\n== argmax agreement over many val contexts ==")
    val = np.fromfile(f"{NANO}/data/shakespeare_char/val.bin", dtype=np.uint16)
    agree_f = agree_q = total = 0
    for start in range(0, 64 * 40, 40):
        ctx = val[start:start + 48].astype(int).tolist()
        ap = int(np.argmax(forward_pt(ctx)))
        agree_f += (ap == int(np.argmax(forward_npfloat(ctx))))
        agree_q += (ap == int(np.argmax(forward_fixed(ctx))))
        total += 1
    print(f"  npfloat vs pt : {agree_f}/{total} ({100*agree_f/total:.1f}%)")
    print(f"  fixed   vs pt : {agree_q}/{total} ({100*agree_q/total:.1f}%)")

    print("\n== greedy generations (40 chars) -- collapses to 'the' (expected) ==")
    for p in ["ROMEO:\n", "To be, "]:
        print(f"  {p!r:12} pt    : {gen(forward_pt, p, 40)!r}")
        print(f"  {'':12} fixed : {gen(forward_fixed, p, 40)!r}")

    print("\n== fixed-point softmax vs float softmax (prompt='ROMEO:\\n', temp=1.0) ==")
    lp = forward_pt(ids)
    pf = np.exp(lp - lp.max()); pf /= pf.sum()
    d = (forward_fixed(ids) - forward_fixed(ids).max())
    eidx = np.clip((-d) * EXP_N // EXP_MAXD, 0, EXP_N)
    eq = _EXP_LUT[eidx].astype(np.float64); eq /= eq.sum()
    print(f"  max |Δprob| = {np.abs(pf - eq).max():.4f}   (top token prob: float={pf.max():.3f} fixed={eq.max():.3f})")

    print("\n== SEEDED sampled generations (fixed-point, temp=0.8) -- the real demo ==")
    def sample_gen(prompt, n, seed, temp100=80):
        ids2 = [stoi[c] for c in prompt]
        st = seed & MASK64
        for _ in range(n):
            st, nxt = sample_logits(forward_fixed(ids2[-BLK:]), st, temp100)
            ids2.append(nxt)
        return "".join(itos[i] for i in ids2)
    nl = "\n"
    for seed in (1, 7, 42):
        print(f"  seed={seed:>3}: {sample_gen(nl, 80, seed)!r}")


if __name__ == "__main__":
    main()
