// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title NanoGptEVM — pure-EVM/Solidity port of the 20,304-param char-level GPT.
/// @notice Mirrors the validated fixed-point reference (export/ref_fixedpoint.py) and the
///         Stylus Rust engine (src/gpt.rs) bit-for-bit, in integer-only math.
///         Weights + exp/gelu LUTs + vocab are read from an external data contract
///         (SSTORE2-style: code = 0x00 ++ blob) via `blob.code` (EXTCODECOPY).
///
///         This is the EVM counterpart to the Stylus contract, used to compare gas.
///         `generate` is `view`; query it with eth_call / `cast call` (sending a tx is costly).
contract NanoGptEVM {
    // ---- model dims ----
    uint256 private constant C = 36;
    uint256 private constant NH = 4;
    uint256 private constant HS = 9;
    uint256 private constant V = 65;
    uint256 private constant BLK = 64;

    // ---- fixed-point scheme (must match gpt.rs / ref_fixedpoint.py) ----
    uint256 private constant FRAC = 12;
    uint256 private constant SB = 16;
    uint256 private constant RS = 16;
    int256 private constant ONE = 4096;
    int256 private constant EPS2 = 168;
    int256 private constant EXP_N = 1024;
    int256 private constant EXP_MAXD = 65536;
    int256 private constant GELU_N = 256;
    int256 private constant GELU_LO_FP = -32768;
    int256 private constant GELU_HI_FP = 32768;
    int256 private constant GELU_SPAN_FP = 65536;

    // ---- weight offsets (within the blob's data region) + int scales (round(scale*2^16)) ----
    uint256 private constant WTE_OFF = 0;       int256 private constant WTE_S = 383;
    uint256 private constant WPE_OFF = 2340;    int256 private constant WPE_S = 182;
    uint256 private constant LN1_OFF = 4644;    int256 private constant LN1_S = 785;
    uint256 private constant CATTN_OFF = 4680;  int256 private constant CATTN_S = 453;
    uint256 private constant ACPROJ_OFF = 8568; int256 private constant ACPROJ_S = 107;
    uint256 private constant LN2_OFF = 9864;    int256 private constant LN2_S = 754;
    uint256 private constant FC_OFF = 9900;     int256 private constant FC_S = 159;
    uint256 private constant MPROJ_OFF = 15084; int256 private constant MPROJ_S = 101;
    uint256 private constant LNF_OFF = 20268;   int256 private constant LNF_S = 1316;

    // ---- blob sections (after the 20,304-byte weights region) ----
    uint256 private constant EXP_OFF = 20304;   // 1025 entries x 3 bytes BE (unsigned)
    uint256 private constant GELU_OFF = 23379;  // 257 entries x 3 bytes BE (signed)
    uint256 private constant VOCAB_OFF = 24150; // 65 bytes
    uint256 private constant DATA_BASE = 1;     // skip SSTORE2 0x00 prefix

    address public immutable blob;

    constructor(address _blob) {
        blob = _blob;
    }

    // ----------------------------------------------------------------- helpers
    /// floor division (matches Python `//` / Rust div_euclid); divisor b > 0 at all call sites.
    function _fdiv(int256 a, int256 b) private pure returns (int256 q) {
        q = a / b;
        if (a % b != 0 && a < 0) q -= 1;
    }

    /// integer sqrt (Newton) — matches gpt.rs::isqrt.
    function _isqrt(uint256 n) private pure returns (uint256 x) {
        if (n < 2) return n;
        x = n;
        uint256 y = (x + 1) / 2;
        while (y < x) {
            x = y;
            y = (x + n / x) / 2;
        }
    }

    function _i8(bytes memory b, uint256 idx) private pure returns (int256) {
        return int256(int8(uint8(b[DATA_BASE + idx])));
    }

    function _u8(bytes memory b, uint256 idx) private pure returns (uint8) {
        return uint8(b[DATA_BASE + idx]);
    }

    function _u24(bytes memory b, uint256 off) private pure returns (int256) {
        return int256(
            (uint256(uint8(b[DATA_BASE + off])) << 16) |
            (uint256(uint8(b[DATA_BASE + off + 1])) << 8) |
            uint256(uint8(b[DATA_BASE + off + 2]))
        );
    }

    function _s24(bytes memory b, uint256 off) private pure returns (int256 v) {
        v = _u24(b, off);
        if (v >= 8388608) v -= 16777216; // sign-extend 24-bit
    }

    function _expLut(bytes memory b, int256 negd) private pure returns (int256) {
        int256 idx = (negd * EXP_N) / EXP_MAXD; // negd >= 0
        if (idx > EXP_N) idx = EXP_N;
        return _u24(b, EXP_OFF + uint256(idx) * 3);
    }

    function _gelu(bytes memory b, int256 h) private pure returns (int256) {
        if (h > GELU_HI_FP) return h;
        if (h < GELU_LO_FP) return 0;
        int256 idx = ((h - GELU_LO_FP) * GELU_N) / GELU_SPAN_FP; // numerator >= 0
        if (idx > GELU_N) idx = GELU_N;
        return _s24(b, GELU_OFF + uint256(idx) * 3);
    }

    // -------------------------------------------------------------------- ops
    /// y[t,o] = (s * Σ_i W[o,i] * x[t,i]) >> SB   (W int8 at wOff, row-major [out,in])
    function _matmul(
        bytes memory b, int256[] memory x,
        uint256 rows, uint256 inDim, uint256 wOff, uint256 outDim, int256 s
    ) private pure returns (int256[] memory y) {
        y = new int256[](rows * outDim);
        for (uint256 t = 0; t < rows; t++) {
            uint256 xb = t * inDim;
            for (uint256 o = 0; o < outDim; o++) {
                uint256 wb = wOff + o * inDim;
                int256 acc = 0;
                for (uint256 i = 0; i < inDim; i++) {
                    acc += _i8(b, wb + i) * x[xb + i];
                }
                y[t * outDim + o] = (s * acc) >> SB;
            }
        }
    }

    /// weight-only LayerNorm with integer reciprocal-sqrt.
    function _layernorm(
        bytes memory b, int256[] memory x, uint256 rows, uint256 wOff, int256 sLn
    ) private pure returns (int256[] memory out) {
        out = new int256[](rows * C);
        for (uint256 t = 0; t < rows; t++) {
            uint256 base = t * C;
            int256 sum = 0;
            for (uint256 i = 0; i < C; i++) sum += x[base + i];
            int256 mean = _fdiv(sum, int256(C));
            int256 varSum = 0;
            for (uint256 i = 0; i < C; i++) {
                int256 d = x[base + i] - mean;
                varSum += d * d;
            }
            int256 varInt = varSum / int256(C); // >= 0
            uint256 ratio = (uint256(1) << (2 * RS)) / uint256(varInt + EPS2);
            int256 rinv = int256(_isqrt(ratio));
            for (uint256 i = 0; i < C; i++) {
                int256 d = x[base + i] - mean;
                int256 norm = (d * rinv) >> (RS - FRAC);
                out[base + i] = (norm * _i8(b, wOff + i) * sLn) >> SB;
            }
        }
    }

    /// causal multi-head self-attention. qkv per row: [q(C) | k(C) | v(C)].
    function _attention(bytes memory b, int256[] memory x, uint256 rows)
        private pure returns (int256[] memory)
    {
        int256[] memory qkv = _matmul(b, x, rows, C, CATTN_OFF, 3 * C, CATTN_S);
        int256[] memory y = new int256[](rows * C);
        int256 denom = ONE * 3; // * 1/sqrt(head=9)
        for (uint256 h = 0; h < NH; h++) {
            uint256 hb = h * HS;
            for (uint256 ti = 0; ti < rows; ti++) {
                uint256 qbase = ti * 3 * C + hb;
                int256[] memory scores = new int256[](ti + 1);
                for (uint256 j = 0; j <= ti; j++) {
                    uint256 kbase = j * 3 * C + C + hb;
                    int256 acc = 0;
                    for (uint256 d = 0; d < HS; d++) acc += qkv[qbase + d] * qkv[kbase + d];
                    scores[j] = _fdiv(acc, denom);
                }
                int256 m = scores[0];
                for (uint256 j = 0; j <= ti; j++) if (scores[j] > m) m = scores[j];
                int256[] memory e = new int256[](ti + 1);
                int256 ssum = 0;
                for (uint256 j = 0; j <= ti; j++) {
                    e[j] = _expLut(b, m - scores[j]);
                    ssum += e[j];
                }
                if (ssum == 0) ssum = 1;
                int256[] memory att = new int256[](ti + 1);
                for (uint256 j = 0; j <= ti; j++) att[j] = (e[j] << FRAC) / ssum;
                for (uint256 d = 0; d < HS; d++) {
                    int256 acc = 0;
                    for (uint256 j = 0; j <= ti; j++) acc += att[j] * qkv[j * 3 * C + 2 * C + hb + d];
                    y[ti * C + hb + d] = acc >> FRAC;
                }
            }
        }
        return _matmul(b, y, rows, C, ACPROJ_OFF, C, ACPROJ_S);
    }

    function _mlp(bytes memory b, int256[] memory x, uint256 rows)
        private pure returns (int256[] memory)
    {
        int256[] memory h = _matmul(b, x, rows, C, FC_OFF, 4 * C, FC_S);
        for (uint256 i = 0; i < h.length; i++) h[i] = _gelu(b, h[i]);
        return _matmul(b, h, rows, 4 * C, MPROJ_OFF, C, MPROJ_S);
    }

    /// full forward over `ids`; returns logits [V] for the last position.
    function _forward(bytes memory b, uint256[] memory ids)
        private pure returns (int256[] memory)
    {
        uint256 t = ids.length;
        int256[] memory x = new int256[](t * C);
        uint256 sh = SB - FRAC;
        for (uint256 p = 0; p < t; p++) {
            uint256 id = ids[p];
            for (uint256 i = 0; i < C; i++) {
                int256 e = (_i8(b, WTE_OFF + id * C + i) * WTE_S) >> sh;
                int256 pe = (_i8(b, WPE_OFF + p * C + i) * WPE_S) >> sh;
                x[p * C + i] = e + pe;
            }
        }
        int256[] memory a = _attention(b, _layernorm(b, x, t, LN1_OFF, LN1_S), t);
        for (uint256 i = 0; i < x.length; i++) x[i] += a[i];
        int256[] memory mm = _mlp(b, _layernorm(b, x, t, LN2_OFF, LN2_S), t);
        for (uint256 i = 0; i < x.length; i++) x[i] += mm[i];
        int256[] memory xf = _layernorm(b, x, t, LNF_OFF, LNF_S);
        int256[] memory last = new int256[](C);
        for (uint256 i = 0; i < C; i++) last[i] = xf[(t - 1) * C + i];
        return _matmul(b, last, 1, C, WTE_OFF, V, WTE_S); // tied head
    }

    /// Single-position forward using a KV-cache (mirrors gpt.rs::forward_one). `kc`/`vc` are
    /// preallocated to BLK*C and written at [pos*C..]; reads cached K/V for positions 0..=pos.
    /// Returns logits [V]. Output is bit-identical to `_forward` for the same sequence.
    function _forwardOne(
        bytes memory b, uint256 id, uint256 pos, int256[] memory kc, int256[] memory vc
    ) private pure returns (int256[] memory) {
        uint256 sh = SB - FRAC;
        int256[] memory x = new int256[](C);
        for (uint256 i = 0; i < C; i++) {
            int256 e = (_i8(b, WTE_OFF + id * C + i) * WTE_S) >> sh;
            int256 pe = (_i8(b, WPE_OFF + pos * C + i) * WPE_S) >> sh;
            x[i] = e + pe;
        }
        int256[] memory h1 = _layernorm(b, x, 1, LN1_OFF, LN1_S);
        int256[] memory qkv = _matmul(b, h1, 1, C, CATTN_OFF, 3 * C, CATTN_S); // [q|k|v]
        for (uint256 i = 0; i < C; i++) {
            kc[pos * C + i] = qkv[C + i];
            vc[pos * C + i] = qkv[2 * C + i];
        }
        uint256 t = pos + 1;
        int256 denom = ONE * 3;
        int256[] memory y = new int256[](C);
        for (uint256 h = 0; h < NH; h++) {
            uint256 hb = h * HS;
            int256[] memory scores = new int256[](t);
            for (uint256 j = 0; j < t; j++) {
                int256 acc = 0;
                for (uint256 d = 0; d < HS; d++) acc += qkv[hb + d] * kc[j * C + hb + d];
                scores[j] = _fdiv(acc, denom);
            }
            int256 m = scores[0];
            for (uint256 j = 0; j < t; j++) if (scores[j] > m) m = scores[j];
            int256[] memory e = new int256[](t);
            int256 ssum = 0;
            for (uint256 j = 0; j < t; j++) { e[j] = _expLut(b, m - scores[j]); ssum += e[j]; }
            if (ssum == 0) ssum = 1;
            int256[] memory att = new int256[](t);
            for (uint256 j = 0; j < t; j++) att[j] = (e[j] << FRAC) / ssum;
            for (uint256 d = 0; d < HS; d++) {
                int256 acc = 0;
                for (uint256 j = 0; j < t; j++) acc += att[j] * vc[j * C + hb + d];
                y[hb + d] = acc >> FRAC;
            }
        }
        int256[] memory a = _matmul(b, y, 1, C, ACPROJ_OFF, C, ACPROJ_S);
        for (uint256 i = 0; i < C; i++) x[i] += a[i];
        int256[] memory m2 = _mlp(b, _layernorm(b, x, 1, LN2_OFF, LN2_S), 1);
        for (uint256 i = 0; i < C; i++) x[i] += m2[i];
        int256[] memory xf = _layernorm(b, x, 1, LNF_OFF, LNF_S);
        return _matmul(b, xf, 1, C, WTE_OFF, V, WTE_S);
    }

    // --------------------------------------------------------------- sampling
    function _splitmix64(uint64 st) private pure returns (uint64 ns, uint64 z) {
        unchecked {
            ns = st + 0x9E3779B97F4A7C15;
            z = ns;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
            z = z ^ (z >> 31);
        }
    }

    function _argmax(int256[] memory logits) private pure returns (uint256 bi) {
        int256 bv = logits[0];
        for (uint256 i = 0; i < logits.length; i++) {
            if (logits[i] > bv) { bv = logits[i]; bi = i; }
        }
    }

    /// temperature sampling over the full vocab. temp100 = temperature*100.
    function _sample(bytes memory b, int256[] memory logits, uint64 st, int256 temp100)
        private pure returns (uint64 ns, uint256 tok)
    {
        uint256 n = logits.length;
        int256[] memory scaled = new int256[](n);
        for (uint256 j = 0; j < n; j++) scaled[j] = _fdiv(logits[j] * 100, temp100);
        int256 m = scaled[0];
        for (uint256 j = 0; j < n; j++) if (scaled[j] > m) m = scaled[j];
        int256[] memory e = new int256[](n);
        int256 ssum = 0;
        for (uint256 j = 0; j < n; j++) {
            e[j] = _expLut(b, m - scaled[j]);
            ssum += e[j];
        }
        if (ssum == 0) ssum = 1;
        uint64 z;
        (ns, z) = _splitmix64(st);
        uint256 u = uint256(z) % uint256(ssum);
        uint256 cum = 0;
        for (uint256 j = 0; j < n; j++) {
            cum += uint256(e[j]);
            if (u < cum) return (ns, j);
        }
        return (ns, n - 1);
    }

    // -------------------------------------------------------------------- API
    function _vocabIndex(bytes memory b, uint8 ch) private pure returns (uint256) {
        for (uint256 i = 0; i < V; i++) if (_u8(b, VOCAB_OFF + i) == ch) return i;
        return 0; // unknown -> newline
    }

    /// Generate `n` characters continuing `prompt`.
    /// `seed` drives the (deterministic) sampler; `temp` = temperature*100 (80 => 0.8);
    /// `temp == 0` => greedy/argmax. Returns prompt + generated text.
    function generate(string memory prompt, uint8 n, uint64 seed, uint8 temp)
        external view returns (string memory)
    {
        bytes memory b = blob.code; // read weights+LUTs+vocab once (EXTCODECOPY)
        bytes memory pb = bytes(prompt);

        uint256[] memory ids = new uint256[](pb.length + uint256(n) + 1);
        uint256 len = 0;
        for (uint256 i = 0; i < pb.length; i++) ids[len++] = _vocabIndex(b, uint8(pb[i]));
        if (len == 0) ids[len++] = 0; // newline

        uint64 st = seed;
        for (uint256 k = 0; k < uint256(n); k++) {
            uint256 start = len > BLK ? len - BLK : 0;
            uint256[] memory window = new uint256[](len - start);
            for (uint256 i = 0; i < window.length; i++) window[i] = ids[start + i];
            int256[] memory logits = _forward(b, window);
            uint256 nxt;
            if (temp == 0) {
                nxt = _argmax(logits);
            } else {
                (st, nxt) = _sample(b, logits, st, int256(uint256(temp)));
            }
            ids[len++] = nxt;
        }

        bytes memory outb = new bytes(len);
        for (uint256 i = 0; i < len; i++) outb[i] = bytes1(_u8(b, VOCAB_OFF + ids[i]));
        return string(outb);
    }

    /// KV-cached generation — same output as `generate` within the model's block size (64),
    /// but each token is a single-position `_forwardOne` instead of recomputing the whole
    /// context. Mirrors the Stylus `generateCached`.
    function generateCached(string memory prompt, uint8 n, uint64 seed, uint8 temp)
        external view returns (string memory)
    {
        bytes memory b = blob.code;
        bytes memory pb = bytes(prompt);

        uint256[] memory ids = new uint256[](pb.length + uint256(n) + 1);
        uint256 len = 0;
        for (uint256 i = 0; i < pb.length; i++) ids[len++] = _vocabIndex(b, uint8(pb[i]));
        if (len == 0) ids[len++] = 0; // newline

        // KV-cache, preallocated to the full context (BLK positions x C); lives for this call.
        int256[] memory kc = new int256[](BLK * C);
        int256[] memory vc = new int256[](BLK * C);

        uint64 st = seed;
        int256[] memory logits;
        uint256 pos = 0;
        for (uint256 i = 0; i < len; i++) {        // ingest the prompt
            if (pos >= BLK) break;
            logits = _forwardOne(b, ids[i], pos, kc, vc);
            pos++;
        }
        for (uint256 k = 0; k < uint256(n); k++) { // generate
            if (pos >= BLK) break;
            uint256 nxt;
            if (temp == 0) nxt = _argmax(logits);
            else (st, nxt) = _sample(b, logits, st, int256(uint256(temp)));
            ids[len++] = nxt;
            logits = _forwardOne(b, nxt, pos, kc, vc);
            pos++;
        }

        bytes memory outb = new bytes(len);
        for (uint256 i = 0; i < len; i++) outb[i] = bytes1(_u8(b, VOCAB_OFF + ids[i]));
        return string(outb);
    }
}
