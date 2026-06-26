//! Integer fixed-point inference (ported from the Stylus contract, bit-identical math).
//! Reads weights + LUTs + vocab from `b: &[u8]` = the weights account's raw data
//! (DATA_BASE = 0, no SSTORE2 prefix). Same scheme validated 93.8% vs float PyTorch.

// Index-based loops and `(x+1)/2` are kept verbatim from the Stylus port for bit-identical math
// (the SBF rustc, ~1.68, also lacks `div_ceil`).
#![allow(clippy::needless_range_loop, clippy::manual_div_ceil)]

const C: usize = 36;
const NH: usize = 4;
const HS: usize = 9;
const V: usize = 65;
const BLK: usize = 64;

const FRAC: u32 = 12;
const SB: u32 = 16;
const RS: u32 = 16;
const ONE: i64 = 4096;
const EPS2: i64 = 168;
const EXP_N: i64 = 1024;
const EXP_MAXD: i64 = 65536;
const GELU_N: i64 = 256;
const GELU_LO_FP: i64 = -32768;
const GELU_HI_FP: i64 = 32768;
const GELU_SPAN_FP: i64 = 65536;

const WTE_OFF: usize = 0;
const WTE_S: i64 = 383;
const WPE_OFF: usize = 2340;
const WPE_S: i64 = 182;
const LN1_OFF: usize = 4644;
const LN1_S: i64 = 785;
const CATTN_OFF: usize = 4680;
const CATTN_S: i64 = 453;
const ACPROJ_OFF: usize = 8568;
const ACPROJ_S: i64 = 107;
const LN2_OFF: usize = 9864;
const LN2_S: i64 = 754;
const FC_OFF: usize = 9900;
const FC_S: i64 = 159;
const MPROJ_OFF: usize = 15084;
const MPROJ_S: i64 = 101;
const LNF_OFF: usize = 20268;
const LNF_S: i64 = 1316;

const EXP_OFF: usize = 20304;
const GELU_OFF: usize = 23379;
const VOCAB_OFF: usize = 24150;
const DATA_BASE: usize = 0; // account data is raw bytes

#[inline]
fn w(b: &[u8], idx: usize) -> i64 {
    b[DATA_BASE + idx] as i8 as i64
}

#[inline]
fn u24(b: &[u8], off: usize) -> i64 {
    ((b[DATA_BASE + off] as i64) << 16)
        | ((b[DATA_BASE + off + 1] as i64) << 8)
        | (b[DATA_BASE + off + 2] as i64)
}

fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

#[inline]
fn exp_lut(b: &[u8], neg_d: i64) -> i64 {
    let mut idx = (neg_d * EXP_N / EXP_MAXD) as usize;
    if idx > EXP_N as usize {
        idx = EXP_N as usize;
    }
    u24(b, EXP_OFF + idx * 3)
}

#[inline]
fn gelu(b: &[u8], h: i64) -> i64 {
    if h > GELU_HI_FP {
        return h;
    }
    if h < GELU_LO_FP {
        return 0;
    }
    let mut idx = ((h - GELU_LO_FP) * GELU_N / GELU_SPAN_FP) as usize;
    if idx > GELU_N as usize {
        idx = GELU_N as usize;
    }
    let mut v = u24(b, GELU_OFF + idx * 3);
    if v >= 8388608 {
        v -= 16777216;
    }
    v
}

fn matmul(
    b: &[u8],
    x: &[i64],
    rows: usize,
    in_dim: usize,
    w_off: usize,
    out_dim: usize,
    s: i64,
) -> Vec<i64> {
    let mut y = vec![0i64; rows * out_dim];
    for t in 0..rows {
        let xbase = t * in_dim;
        for o in 0..out_dim {
            let wbase = w_off + o * in_dim;
            let mut acc: i64 = 0;
            for i in 0..in_dim {
                acc += w(b, wbase + i) * x[xbase + i];
            }
            y[t * out_dim + o] = (s * acc) >> SB;
        }
    }
    y
}

fn layernorm(b: &[u8], x: &[i64], rows: usize, w_off: usize, s_ln: i64) -> Vec<i64> {
    let mut out = vec![0i64; rows * C];
    for t in 0..rows {
        let base = t * C;
        let mut sum: i64 = 0;
        for i in 0..C {
            sum += x[base + i];
        }
        let mean = sum.div_euclid(C as i64);
        let mut var: i64 = 0;
        for i in 0..C {
            let d = x[base + i] - mean;
            var += d * d;
        }
        var /= C as i64;
        let ratio = (1u64 << (2 * RS)) / ((var as u64) + EPS2 as u64);
        let rinv = isqrt(ratio) as i64;
        for i in 0..C {
            let d = x[base + i] - mean;
            let norm = (d * rinv) >> (RS - FRAC);
            out[base + i] = (norm * w(b, w_off + i) * s_ln) >> SB;
        }
    }
    out
}

fn attention(b: &[u8], x: &[i64], rows: usize) -> Vec<i64> {
    let qkv = matmul(b, x, rows, C, CATTN_OFF, 3 * C, CATTN_S);
    let mut y = vec![0i64; rows * C];
    let denom = ONE * 3;
    for h in 0..NH {
        let hb = h * HS;
        for ti in 0..rows {
            let qbase = ti * 3 * C + hb;
            let mut scores = vec![0i64; ti + 1];
            for j in 0..=ti {
                let kbase = j * 3 * C + C + hb;
                let mut acc: i64 = 0;
                for d in 0..HS {
                    acc += qkv[qbase + d] * qkv[kbase + d];
                }
                scores[j] = acc.div_euclid(denom);
            }
            let mut m = scores[0];
            for &s in scores.iter() {
                if s > m {
                    m = s;
                }
            }
            let mut e = vec![0i64; ti + 1];
            let mut ssum: i64 = 0;
            for j in 0..=ti {
                e[j] = exp_lut(b, m - scores[j]);
                ssum += e[j];
            }
            if ssum == 0 {
                ssum = 1;
            }
            let mut att = vec![0i64; ti + 1];
            for j in 0..=ti {
                att[j] = (e[j] << FRAC) / ssum;
            }
            for d in 0..HS {
                let mut acc: i64 = 0;
                for j in 0..=ti {
                    acc += att[j] * qkv[j * 3 * C + 2 * C + hb + d];
                }
                y[ti * C + hb + d] = acc >> FRAC;
            }
        }
    }
    matmul(b, &y, rows, C, ACPROJ_OFF, C, ACPROJ_S)
}

fn mlp(b: &[u8], x: &[i64], rows: usize) -> Vec<i64> {
    let mut h = matmul(b, x, rows, C, FC_OFF, 4 * C, FC_S);
    for v in h.iter_mut() {
        *v = gelu(b, *v);
    }
    matmul(b, &h, rows, 4 * C, MPROJ_OFF, C, MPROJ_S)
}

fn forward_last(b: &[u8], ids: &[usize]) -> Vec<i64> {
    let t = ids.len();
    let mut x = vec![0i64; t * C];
    let sh = SB - FRAC;
    for (p, &id) in ids.iter().enumerate() {
        for i in 0..C {
            let e = (w(b, WTE_OFF + id * C + i) * WTE_S) >> sh;
            let pe = (w(b, WPE_OFF + p * C + i) * WPE_S) >> sh;
            x[p * C + i] = e + pe;
        }
    }
    let a = attention(b, &layernorm(b, &x, t, LN1_OFF, LN1_S), t);
    for i in 0..x.len() {
        x[i] += a[i];
    }
    let m = mlp(b, &layernorm(b, &x, t, LN2_OFF, LN2_S), t);
    for i in 0..x.len() {
        x[i] += m[i];
    }
    let xf = layernorm(b, &x, t, LNF_OFF, LNF_S);
    let last = &xf[(t - 1) * C..t * C];
    matmul(b, last, 1, C, WTE_OFF, V, WTE_S)
}

fn forward_one(b: &[u8], id: usize, pos: usize, kc: &mut Vec<i64>, vc: &mut Vec<i64>) -> Vec<i64> {
    let sh = SB - FRAC;
    let mut x = vec![0i64; C];
    for i in 0..C {
        let e = (w(b, WTE_OFF + id * C + i) * WTE_S) >> sh;
        let pe = (w(b, WPE_OFF + pos * C + i) * WPE_S) >> sh;
        x[i] = e + pe;
    }
    let h1 = layernorm(b, &x, 1, LN1_OFF, LN1_S);
    let qkv = matmul(b, &h1, 1, C, CATTN_OFF, 3 * C, CATTN_S);
    kc.extend_from_slice(&qkv[C..2 * C]);
    vc.extend_from_slice(&qkv[2 * C..3 * C]);
    let t = pos + 1;
    let denom = ONE * 3;
    let mut y = vec![0i64; C];
    for hh in 0..NH {
        let hb = hh * HS;
        let mut scores = vec![0i64; t];
        for j in 0..t {
            let mut acc: i64 = 0;
            for d in 0..HS {
                acc += qkv[hb + d] * kc[j * C + hb + d];
            }
            scores[j] = acc.div_euclid(denom);
        }
        let mut m = scores[0];
        for &s in scores.iter() {
            if s > m {
                m = s;
            }
        }
        let mut e = vec![0i64; t];
        let mut ssum: i64 = 0;
        for j in 0..t {
            e[j] = exp_lut(b, m - scores[j]);
            ssum += e[j];
        }
        if ssum == 0 {
            ssum = 1;
        }
        let mut att = vec![0i64; t];
        for j in 0..t {
            att[j] = (e[j] << FRAC) / ssum;
        }
        for d in 0..HS {
            let mut acc: i64 = 0;
            for j in 0..t {
                acc += att[j] * vc[j * C + hb + d];
            }
            y[hb + d] = acc >> FRAC;
        }
    }
    let a = matmul(b, &y, 1, C, ACPROJ_OFF, C, ACPROJ_S);
    for i in 0..C {
        x[i] += a[i];
    }
    let m2 = mlp(b, &layernorm(b, &x, 1, LN2_OFF, LN2_S), 1);
    for i in 0..C {
        x[i] += m2[i];
    }
    let xf = layernorm(b, &x, 1, LNF_OFF, LNF_S);
    matmul(b, &xf, 1, C, WTE_OFF, V, WTE_S)
}

fn splitmix64(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    (s, z)
}

fn argmax(logits: &[i64]) -> usize {
    let mut bi = 0;
    let mut bv = logits[0];
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi
}

fn sample(b: &[u8], logits: &[i64], state: u64, temp100: i64) -> (u64, usize) {
    let scaled: Vec<i64> = logits
        .iter()
        .map(|&l| (l * 100).div_euclid(temp100))
        .collect();
    let mut m = scaled[0];
    for &s in scaled.iter() {
        if s > m {
            m = s;
        }
    }
    let mut e = vec![0i64; scaled.len()];
    let mut ssum: i64 = 0;
    for j in 0..scaled.len() {
        e[j] = exp_lut(b, m - scaled[j]);
        ssum += e[j];
    }
    if ssum == 0 {
        ssum = 1;
    }
    let (ns, z) = splitmix64(state);
    let u = (z % (ssum as u64)) as i64;
    let mut cum: i64 = 0;
    for j in 0..e.len() {
        cum += e[j];
        if u < cum {
            return (ns, j);
        }
    }
    (ns, e.len() - 1)
}

pub fn encode(b: &[u8], bytes: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    for &ch in bytes {
        let mut id = 0usize;
        for i in 0..V {
            if b[DATA_BASE + VOCAB_OFF + i] == ch {
                id = i;
                break;
            }
        }
        out.push(id);
    }
    out
}

pub fn decode(b: &[u8], ids: &[usize]) -> Vec<u8> {
    ids.iter().map(|&i| b[DATA_BASE + VOCAB_OFF + i]).collect()
}

// --- heap frame reset (the Solana bump allocator never frees) -----------------------------
// Solana's BumpAllocator keeps its current downward position in the first word at
// HEAP_START_ADDRESS. Snapshotting it (mark) before a token's transient allocations and
// restoring it (reset) after we've copied out the only value we keep (the logits) reclaims all
// per-token scratch, so peak heap is ONE token's working set, not the whole sequence's. Values
// that must survive across tokens (ids, kc/vc, logits_buf) are allocated *before* the first
// mark, so they live above the reset point and are never clobbered. The arithmetic functions
// are untouched, so output stays bit-identical. Off-chain the system allocator frees normally,
// so these are no-ops there.
#[cfg(target_os = "solana")]
const HEAP_START: usize = 0x3_0000_0000;
#[cfg(target_os = "solana")]
#[inline(always)]
fn heap_mark() -> usize {
    unsafe { *(HEAP_START as *const usize) }
}
#[cfg(target_os = "solana")]
#[inline(always)]
fn heap_reset(mark: usize) {
    if mark != 0 {
        unsafe { *(HEAP_START as *mut usize) = mark };
    }
}
#[cfg(not(target_os = "solana"))]
#[inline(always)]
fn heap_mark() -> usize {
    0
}
#[cfg(not(target_os = "solana"))]
#[inline(always)]
fn heap_reset(_mark: usize) {}

pub fn generate(b: &[u8], prompt_ids: &[usize], n: usize, seed: u64, temp100: i64) -> Vec<usize> {
    let mut ids = Vec::with_capacity(prompt_ids.len() + n); // preallocated: push never reallocs
    ids.extend_from_slice(prompt_ids);
    let mut st = seed;
    let mut logits_buf = vec![0i64; V]; // persists across tokens (lives above every frame mark)
    for _ in 0..n {
        let start = if ids.len() > BLK { ids.len() - BLK } else { 0 };
        let mark = heap_mark();
        {
            let logits = forward_last(b, &ids[start..]);
            logits_buf.copy_from_slice(&logits);
        }
        heap_reset(mark);
        let nxt = if temp100 <= 0 {
            argmax(&logits_buf)
        } else {
            let mark2 = heap_mark();
            let (ns, id) = sample(b, &logits_buf, st, temp100);
            heap_reset(mark2);
            st = ns;
            id
        };
        ids.push(nxt);
    }
    ids
}

pub fn generate_with_cache(
    b: &[u8],
    prompt_ids: &[usize],
    n: usize,
    seed: u64,
    temp100: i64,
) -> Vec<usize> {
    let mut ids = Vec::with_capacity(prompt_ids.len() + n); // preallocated: push never reallocs
    ids.extend_from_slice(prompt_ids);
    // kc/vc are allocated once at full capacity (extend stays in-place, no realloc) and live
    // above every frame mark, so the per-token heap_reset never touches the KV-cache.
    let mut kc: Vec<i64> = Vec::with_capacity(BLK * C);
    let mut vc: Vec<i64> = Vec::with_capacity(BLK * C);
    let mut st = seed;
    let mut logits_buf = vec![0i64; V]; // persists across tokens (above every frame mark)
    let mut have = false;
    for (pos, &id) in prompt_ids.iter().enumerate() {
        if pos >= BLK {
            break;
        }
        let mark = heap_mark();
        {
            let logits = forward_one(b, id, pos, &mut kc, &mut vc);
            logits_buf.copy_from_slice(&logits);
        }
        heap_reset(mark);
        have = true;
    }
    let mut pos = prompt_ids.len();
    for _ in 0..n {
        if pos >= BLK || !have {
            break;
        }
        let nxt = if temp100 <= 0 {
            argmax(&logits_buf)
        } else {
            let mark2 = heap_mark();
            let (ns, id) = sample(b, &logits_buf, st, temp100);
            heap_reset(mark2);
            st = ns;
            id
        };
        ids.push(nxt);
        let mark = heap_mark();
        {
            let logits = forward_one(b, nxt, pos, &mut kc, &mut vc);
            logits_buf.copy_from_slice(&logits);
        }
        heap_reset(mark);
        pos += 1;
    }
    ids
}
