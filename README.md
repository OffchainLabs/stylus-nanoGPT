# stylus-nanogpt — an on-chain char-level GPT on Arbitrum Stylus

A **20,304-parameter, 1-layer character-level GPT** (nanoGPT architecture, trained on
tiny-Shakespeare) running entirely on-chain as an **Arbitrum Stylus** contract. The int8-quantized
weights live in a shared on-chain data contract (an SSTORE2-style blob); the logic contract reads
them at call time via `vm().code(BLOB)` and runs **pure integer fixed-point** inference (Stylus
forbids floating point). (The original build embedded the weights in a single contract; the
current/deployed build reads the shared blob — see [Architecture](#architecture-weights-in-a-shared-blob-contract) below.)

## Verified result

Verified with `cargo stylus` **0.10.2** against Arbitrum Sepolia (ArbOS 60+):

| Metric | Value | Limit |
|---|---|---|
| Compressed (brotli) size | **29.9 KB** (29,889 B, **2 of 4 fragments**) | 96 KB (ArbOS 60+) ✅ |
| Uncompressed WASM | 54.3 KB | 256 KB ✅ |
| Params | 20,304 (int8 ≈ 20 KB) | |
| `cargo stylus check` (Arb Sepolia) | passes activation | |
| Activation data fee | ~0.000108 ETH | |

The "2 fragments" is the on-chain storage mechanism: the compressed program is split across
contract-code fragments of ≤24 KB each, up to 4 (= 96 KB) on ArbOS 60+.

## Deployed on Arbitrum Sepolia

- **Contract (latest, KV-cache): `0x6b232ce37d4b790769c0f83f9e030f985b56dd0e`**
  — https://sepolia.arbiscan.io/address/0x6b232ce37d4b790769c0f83f9e030f985b56dd0e
- Shared weights blob: `0x9a5d7a51b52cc87933f2df7495a069d5fecea4d6`
- Methods: `generate(string,uint8,uint64,uint8)` (recompute) and
  `generateCached(string,uint8,uint64,uint8)` (KV-cache — identical output, ~linear gas).
- Activation tx: `0x466503f151ea601faf6a915c5650e35cdeccd15c2e3e008ee3f439214312be73`.
  Deployed with `cargo stylus` 0.10.2, `--max-fee-per-gas-gwei=1`.
- Supersedes the original embedded single-contract build
  `0xcb0b6bc921f7e5588cffd320f73850f326a26806` (weights baked in; this one reads the shared blob).

On-chain output matches the local reference bit-for-bit:

```
cast call 0x6b23…dd0e "generate(string,uint8,uint64,uint8)(string)"       "To be" 8  42 80  => "To be her bee"
cast call 0x6b23…dd0e "generateCached(string,uint8,uint64,uint8)(string)" "To be" 8  42 80  => "To be her bee"
cast call 0x6b23…dd0e "generateCached(string,uint8,uint64,uint8)(string)" "To be" 40 42 80  => "To be her beer,\nFor or and thiou by comme isi"
```

Note: Stylus maps snake_case Rust names to camelCase ABI selectors (call `generateCached`). A
prompt with a *trailing* newline can be stripped by the shell/`cast` (`$'ROMEO:\n'` → `"ROMEO:"`);
the model then regenerates the newline itself.

## Benchmarks: Stylus vs EVM vs Solana

The same model was ported to **pure Solidity** and to a **native Solana program** to show — with
byte-identical output — what Stylus's compute model buys you for a compute- and memory-heavy job:

- **vs EVM:** **~200× less gas** for the same (KV-cached) inference, and the Solidity version needs
  **>32M gas** (162M at n=8), so it **can't run in an Arbitrum transaction at all** (only as a free
  `eth_call`); Stylus runs as a normal tx.
- **vs Solana:** Stylus generates the **full 59-token context in one transaction** (**4.1M gas** —
  well under the 32M per-tx cap; 8 MB memory), while Solana's hard **1.4M-CU / 256 KB-heap** per-tx
  caps force the same work into **≥26–30 chained transactions** (a derived lower bound) with the
  KV-cache spilled into an account.

Across both, **Stylus's cost also scales the most smoothly with output length** — ~linear at
~66K gas/token, versus the EVM's super-linear growth and Solana's ~8×-higher, rising per-token compute.

Full tables, methodology, and the EVM + Solana ports:
**[benchmark-compare/](benchmark-compare/README.md)**. Reproduction steps + gotchas for all three
runtimes (toolchains, the dev-node gas artifact, the SBF dependency pins): **[AGENTS.md](AGENTS.md)**.

## Architecture: weights in a shared blob contract

The current contract is **two-contract**: the weights + LUTs + vocab live in one 24,215-byte
**data contract** (SSTORE2-style, code = `0x00 ++ blob`), and the **logic contract** reads them at
call time with `self.vm().code(BLOB)` (EXTCODECOPY) — see [src/lib.rs](src/lib.rs); the offsets and
scales into the blob are in [src/layout.rs](src/layout.rs). This is the **same blob** the EVM and
Solana ports read, which is what makes the cross-runtime
[benchmarks](benchmark-compare/README.md) byte-identical.

The **original** build instead embedded the 20 KB of weights inside a single contract via
`include_bytes!` (that's the 29.9 KB "Verified result" above, contract `0xcb0b…`); the shared-blob
form superseded it so all three runtimes read identical bytes and the logic contract stays small.
For a 20 KB model either form is fine — a separate blob earns its keep for shared/upgradable
weights or bigger models.

## How it works (no floats!)

- **int8 weights**, per-tensor symmetric scale; activations are i32/i64 fixed-point (12 frac bits).
- **matmul**: `y = (scale · Σ w·x) >> 16`.
- **LayerNorm**: integer mean/variance + integer reciprocal-sqrt (Newton).
- **softmax / GELU**: precomputed lookup tables (exp 1025 entries, gelu 257) — generated in
  Python, embedded as `const` arrays (can't compute `exp`/`erf` on-chain).
- **sampling**: `splitmix64(seed)` PRNG → deterministic given the seed (consensus-safe).
  `temp == 0` ⇒ greedy/argmax.

The integer scheme was validated in Python against the float PyTorch model
(`export/ref_fixedpoint.py`): **93.8% next-token agreement**, softmax probs within 0.02.
`cargo test` then checks the Rust engine reproduces that reference bit-for-bit.

## Files

```
export/export_weights.py   ckpt.pt -> int8 weights.bin + weights_meta.json
export/ref_fixedpoint.py   numpy integer reference, validated vs float PyTorch
export/pack_blob.py        weights.bin -> benchmark-compare/evm/blob.bin (the shared blob)
export/gen_rust.py         (legacy/reference) recomputes scales+LUTs for the embedded variant
src/lib.rs                 Stylus contract: reads the shared blob; generate(prompt,n,seed,temp)
src/gpt.rs                 integer fixed-point forward + sampling (the "compute code")
src/layout.rs              blob offsets + fixed-point consts (mirrors NanoGptEVM.sol)
weights.bin                20,304 int8 bytes (packed into the shared blob)
benchmark-compare/         EVM + Solana ports and the comparison data (see its README)
```

Regenerate weights from the trained model (needs the nanoGPT venv with torch):

```bash
VENV=/Users/jasonwan1/Work/code/nanoGPT/.venv/bin/python
$VENV export/export_weights.py     # -> weights.bin, export/weights_meta.json
$VENV export/ref_fixedpoint.py     # validation report (optional)
$VENV export/pack_blob.py          # -> benchmark-compare/evm/blob.bin (the shared blob)
# If the model changes, update the offsets/scales in src/layout.rs and
# benchmark-compare/evm/src/NanoGptEVM.sol (export/gen_rust.py prints them for reference).
```

## Build / test / check / deploy

```bash
cargo test --release                       # 5 tests: Rust == validated reference (incl. cache==recompute)
cargo build --release --target wasm32-unknown-unknown

# Size + on-chain activation check (needs an ArbOS-60+ RPC; `check` sends no tx):
cargo stylus check --endpoint=https://sepolia-rollup.arbitrum.io/rpc

# Deploy (needs a funded key on an ArbOS-60+ chain):
cargo stylus deploy --endpoint=<RPC> --private-key-path=./key.txt
#   local: nitro-testnode (./test-node.bash --init), RPC http://localhost:8547
```

## Contract interface

```solidity
function generate(string prompt, uint8 n, uint64 seed, uint8 temp) returns (string)
```
- `prompt`: seed text (chars outside the 65-char vocab map to newline)
- `n`: number of characters to generate
- `seed`: PRNG seed (deterministic output)
- `temp`: temperature × 100 (e.g. `80` = 0.8); `0` = greedy

## Quality caveat

This is a **tech demo**, not a useful generator. The model is tiny (val loss 1.98), so output
is Shakespeare-*shaped* but full of invented words. Greedy (`temp=0`) collapses to `"the the
the"`; use `temp≈80` for varied text, e.g. seed=1 → `"\nALLIXE:\nWew I thee, beek thee vil
hassen"`. Provenance: `nanoGPT/out-20k/ckpt.pt`.
