# solana-nanogpt — the same micro-GPT as a native Solana program

The identical **20,304-param char-level GPT** (same int8 weights, same integer fixed-point
math as the Stylus build) ported to a **native Solana program**, to benchmark on-chain
inference on Solana against Arbitrum Stylus.

Output is **byte-identical** to Stylus and the float reference:
`generate("To be", 8, seed=42, temp=80)` → `"To be her bee"` on both chains.

## Design: program = logic, account = weights (mirrors the Stylus two-contract split)

| Stylus | Solana | role |
|---|---|---|
| logic contract (`src/lib.rs`) | **program** (`src/lib.rs`) | the compute (immutable code) |
| weights data contract (SSTORE2) | **account** (`data = raw blob`, owned by the program) | the 24,215-byte params blob |
| `vm().code(BLOB)` (EXTCODECOPY) | `accounts[0].data.borrow()` | read weights at call time |
| return `String` | `set_return_data(bytes)` | return generated text |

The weights blob is the same `../evm/blob.bin` (24,215 B = weights + LUTs + 65-char vocab), but
with **`DATA_BASE = 0`** (a Solana account's data is raw bytes — no SSTORE2 `0x00` prefix).

Instruction data layout (first byte = tag):

```
tag 0  write_chunk : [0][offset:u32 LE][bytes...]            -> account.data[offset..] = bytes
tag 1  generate    : [1][n:u8][temp:u8][seed:u64 LE][prompt] -> KV-cache generation
tag 2  generate_rc : [2][n:u8][temp:u8][seed:u64 LE][prompt] -> full-recompute generation
```

`src/gpt.rs` is the Stylus `gpt.rs` with `DATA_BASE = 0` and the constants inlined —
the arithmetic is otherwise line-for-line identical, which is why the output matches bit-for-bit.

**Weights account is loaded, not immutable.** `write_chunk` (tag 0) is a setup-only loader: it
requires the weights account to *sign*, so an arbitrary caller can't overwrite the weights (and it
bounds-checks the offset). Unlike the EVM/Stylus SSTORE2 blob (immutable contract code), a Solana
account stays writable by its key-holder — for true immutability you'd freeze or close it after
loading. The benchmark bypasses `write_chunk` entirely (litesvm injects the account data directly).

## The 256 KB heap problem (a real Solana constraint)

`solana-program` 1.16's **default heap is a hardcoded 32 KB** (`entrypoint::HEAP_LENGTH`), and
`request_heap_frame` is ignored by that default allocator. 32 KB can't even hold the 36 KB
KV-cache. So the program enables its own crate feature **`custom-heap`** (which makes the
`entrypoint!` macro skip its 32 KB allocator) and installs a **256 KB `BumpAllocator`** — 256 KB
being Solana's hard per-tx maximum. Every call must pair this with
`ComputeBudgetInstruction::request_heap_frame(256 KB)`.

The bump allocator **never frees** (`dealloc` is a no-op — this is how Solana's allocator works),
so naive cumulative per-token allocation would exhaust the 256 KB and panic (OOM) after ~16–24
tokens. To reach the full context anyway, `gpt.rs` adds a **per-token heap-frame reset**: the
allocator keeps its position in the first heap word, so the program snapshots it before each
token's scratch allocations and restores it after copying out the logits. Everything that must
survive across tokens (the output ids, the KV-cache, the logits buffer) is allocated *before* the
first snapshot, so it lives above the reset point and is never clobbered. Peak heap then equals
**one token's working set** (~tens of KB) instead of the whole sequence's, so cached generation
reaches the full 64 tokens. The arithmetic is untouched, so output stays bit-identical (the
cross-check confirms it).

## How CU is measured: litesvm (in-process), not a validator

`solana-test-validator` 1.16.24 **won't start on this macOS** (Darwin 25.x) — it dies right after
genesis extraction with a generic "blockstore error" (a 2023 build vs. a 2026 OS native-lib
mismatch). So measurement uses **[litesvm](https://crates.io/crates/litesvm)**, an in-process SVM
that loads the prebuilt `.so`, lets us inject the weights account directly (`set_account`, no
chunk-writing), and reports `compute_units_consumed` + `return_data` straight from the tx metadata.
No validator, no network, no RocksDB. The harness (`measure/`) is a host binary (builds with the
normal toolchain), so it sidesteps the old SBF-toolchain edition issues entirely.

To measure the *true* CU even above the cap, the harness lifts litesvm's CU limit (the heap stays
at Solana's real 256 KB max — that limit is enforced even in the simulator).

## Results (litesvm, CU cap lifted to measure true cost; heap = 256 KB)

`generateCached("To be", n, seed=42, temp=80)` — byte-identical output to Stylus:

| n | Solana CU | txs @ 1.4M cap | output |
|---|---|---|---|
| 8 | 5,945,046 | 5 | `"To be her bee"` |
| 16 | 9,984,026 | 8 | `"To be her beer,\nFor o"` |
| 32 | 18,668,462 | 14 | `"To be her beer,\nFor or and thiou by c"` |
| 48 | 28,170,120 | 21 | `"…by comme ision lest,"` |
| 59 | 35,185,139 | 26 | `"…ision lest,\nWhecher, t"` |

- Reaches the **full 64-token context** (prompt 5 + 59). Marginal cost is **~0.5–0.6M CU/token**,
  rising slowly with position (attention is O(t) per token, so the total is mildly quadratic).
- `txs @ 1.4M cap = ceil(CU / 1,400,000)` — how many Solana transactions the work must be split
  across, since 1.4M CU is the hard per-tx ceiling.

## How this compares to Stylus

The head-to-head tables (Stylus gas vs Solana CU, and vs the EVM port) live in the benchmark
overview: **[../README.md](../README.md)**. In one line: Stylus runs the full 59-token context in
**one transaction** (4.1M gas, 8 MB memory), while Solana's hard **1.4M-CU / 256 KB-heap** per-tx
limits force the same work into **≥26–30 chained transactions** (a lower bound — `ceil(35.2M ÷ 1.4M)`;
a real implementation pays extra per-tx overhead, so never fewer) with the KV-cache persisted in an
account between them.

## Build & measure

```bash
# from benchmark-compare/solana/ :
# 1. Build the SBF program (.so) — needs the solana 1.16.24 build-sbf toolchain on PATH:
export PATH="$HOME/.local/share/solana/install/active_release/bin:$PATH"
cargo build-sbf                         # -> target/deploy/solana_nanogpt.so (~64 KB)

# 2. Measure CU in-process (host binary; uses the active stable rustc, e.g. 1.88):
cd measure && cargo run --release       # prints the CU tables above
```

Dependency notes (old SBF toolchain vs. modern crates.io) baked into `Cargo.lock`: `blake3`
pinned to 1.3.3, `ahash` to 0.8.6 (0.8.7+ uses `BuildHasher::hash_one`, unstable on the 1.16 SBF
rustc), `jobserver` to 0.1.32, and the lock kept at v3. The `measure/` crate is a separate
workspace so its modern solana-sdk 2.2 / litesvm 0.6 tree builds with the normal toolchain.
