//! Integer fixed-point inference for the 20K char-level GPT.
//!
//! Reads weights + exp/gelu LUTs + vocab from a shared blob `b: &[u8]` (the data
//! contract's code, `0x00` prefix at b[0], hence DATA_BASE=1). This is the SAME blob
//! the Solidity port (evm/src/NanoGptEVM.sol) reads, so both produce identical output.
//!
//! Pure integer math (Stylus forbids floats); mirrors export/ref_fixedpoint.py (validated
//! 93.8% vs float PyTorch). `div_euclid` is used where Python `//` floors but Rust `/`
//! truncates; arithmetic `>>` already floors.

// Index-based loops and `(x+1)/2` mirror export/ref_fixedpoint.py and the Solana port (whose SBF
// rustc lacks `div_ceil`); kept verbatim so the math stays bit-identical across runtimes.
#![allow(clippy::needless_range_loop, clippy::manual_div_ceil)]

use crate::layout::*;
use alloc::vec;
use alloc::vec::Vec;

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
    let mut idx = (neg_d * EXP_N / EXP_MAXD) as usize; // neg_d >= 0; values unsigned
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
    let mut idx = ((h - GELU_LO_FP) * GELU_N / GELU_SPAN_FP) as usize; // numerator >= 0
    if idx > GELU_N as usize {
        idx = GELU_N as usize;
    }
    let mut v = u24(b, GELU_OFF + idx * 3);
    if v >= 8388608 {
        v -= 16777216; // sign-extend 24-bit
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

/// Single-token forward with a KV-cache. `kc`/`vc` hold C values per cached position;
/// this appends position `pos`'s k,v and returns logits [V] for that position. Reuses
/// the same ops as `forward_last` (rows=1) and is bit-identical to it while pos < block_size.
fn forward_one(b: &[u8], id: usize, pos: usize, kc: &mut Vec<i64>, vc: &mut Vec<i64>) -> Vec<i64> {
    let sh = SB - FRAC;
    let mut x = vec![0i64; C];
    for i in 0..C {
        let e = (w(b, WTE_OFF + id * C + i) * WTE_S) >> sh;
        let pe = (w(b, WPE_OFF + pos * C + i) * WPE_S) >> sh;
        x[i] = e + pe;
    }
    // attention: project just this token, append k/v, attend against the whole cache
    let h1 = layernorm(b, &x, 1, LN1_OFF, LN1_S);
    let qkv = matmul(b, &h1, 1, C, CATTN_OFF, 3 * C, CATTN_S); // [q(C)|k(C)|v(C)]
    kc.extend_from_slice(&qkv[C..2 * C]);
    vc.extend_from_slice(&qkv[2 * C..3 * C]);
    let t = pos + 1; // cached positions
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

pub fn generate(b: &[u8], prompt_ids: &[usize], n: usize, seed: u64, temp100: i64) -> Vec<usize> {
    let mut ids = prompt_ids.to_vec();
    let mut st = seed;
    for _ in 0..n {
        let start = if ids.len() > BLK { ids.len() - BLK } else { 0 };
        let logits = forward_last(b, &ids[start..]);
        let nxt = if temp100 <= 0 {
            argmax(&logits)
        } else {
            let (ns, id) = sample(b, &logits, st, temp100);
            st = ns;
            id
        };
        ids.push(nxt);
    }
    ids
}

/// KV-cached generation. Each token is one single-position `forward_one` instead of a full
/// recompute, so gas is ~linear (and memory stays bounded). Output is bit-identical to
/// `generate` while the absolute position stays < block_size; it stops at block_size, since
/// the model has no position embedding beyond it (learned absolute positions).
pub fn generate_with_cache(
    b: &[u8],
    prompt_ids: &[usize],
    n: usize,
    seed: u64,
    temp100: i64,
) -> Vec<usize> {
    let mut ids = prompt_ids.to_vec();
    let mut kc: Vec<i64> = Vec::with_capacity(BLK * C);
    let mut vc: Vec<i64> = Vec::with_capacity(BLK * C);
    let mut st = seed;
    // prime the cache with the prompt; keep the last position's logits
    let mut logits: Vec<i64> = Vec::new();
    for (pos, &id) in prompt_ids.iter().enumerate() {
        if pos >= BLK {
            break;
        }
        logits = forward_one(b, id, pos, &mut kc, &mut vc);
    }
    let mut pos = prompt_ids.len();
    for _ in 0..n {
        if pos >= BLK || logits.is_empty() {
            break; // no position embedding beyond block_size
        }
        let nxt = if temp100 <= 0 {
            argmax(&logits)
        } else {
            let (ns, id) = sample(b, &logits, st, temp100);
            st = ns;
            id
        };
        ids.push(nxt);
        logits = forward_one(b, nxt, pos, &mut kc, &mut vc);
        pos += 1;
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    // The on-chain blob is `0x00 ++ data`; mirror that here for tests.
    fn blob() -> Vec<u8> {
        let data: &[u8] = include_bytes!("../benchmark-compare/evm/blob.bin");
        let mut v = Vec::with_capacity(1 + data.len());
        v.push(0u8);
        v.extend_from_slice(data);
        v
    }

    fn run(prompt: &str, n: usize, seed: u64, temp: i64) -> String {
        let b = blob();
        let mut ids = encode(&b, prompt.as_bytes());
        if ids.is_empty() {
            ids.push(0);
        }
        String::from_utf8(decode(&b, &generate(&b, &ids, n, seed, temp))).unwrap()
    }

    #[test]
    fn greedy_matches_reference() {
        assert_eq!(run("ROMEO:\n", 20, 0, 0), "ROMEO:\nI the the the ther t");
    }

    #[test]
    fn sampled_matches_reference() {
        assert_eq!(
            run("\n", 40, 1, 80),
            "\nALLIXE:\nWew I thee, beek thee vil hassen"
        );
    }

    fn run_cached(prompt: &str, n: usize, seed: u64, temp: i64) -> String {
        let b = blob();
        let mut ids = encode(&b, prompt.as_bytes());
        if ids.is_empty() {
            ids.push(0);
        }
        String::from_utf8(decode(&b, &generate_with_cache(&b, &ids, n, seed, temp))).unwrap()
    }

    #[test]
    fn cache_equals_recompute_greedy() {
        assert_eq!(run_cached("ROMEO:\n", 20, 0, 0), run("ROMEO:\n", 20, 0, 0));
    }

    #[test]
    fn cache_equals_recompute_sampled() {
        assert_eq!(run_cached("\n", 40, 1, 80), run("\n", 40, 1, 80));
    }

    #[test]
    fn cache_to_be_n8() {
        // exact on-chain input that reverted
        assert_eq!(run_cached("To be", 8, 42, 80), run("To be", 8, 42, 80));
    }
}
