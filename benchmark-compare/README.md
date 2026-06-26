# Benchmarks — the same on-chain GPT on Stylus vs EVM vs Solana

This folder ports the **identical 20,304-parameter char-level GPT** from the parent
[stylus-nanogpt](../README.md) project to **pure Solidity (EVM)** and to a **native Solana
program**, and measures the cost of running the *same* inference on each runtime. All three
produce **byte-identical** output (`generate("To be", 8, 42, 80)` → `"To be her bee"`), so the
numbers are a true like-for-like comparison of the execution environments, not of the model.

## TL;DR — Stylus is built for exactly this (compute- and memory-heavy) workload

| vs | Headline result | Why |
|---|---|---|
| **EVM (Solidity)** | **~200× less gas** — and can't even run in a tx | The EVM's 256-bit word + memory-expansion model makes the same integer DSP enormously expensive; the Solidity port needs **>32M gas** (162M at n=8), over Arbitrum's per-tx cap, so it's only callable as a free `eth_call`. Stylus runs as a normal transaction. |
| **Solana** | **1 transaction vs ~30** | Stylus does the full 59-token context in one call (**4.1M gas**, under the 32M per-tx cap; 8 MB memory). Solana's hard **1.4M-CU / 256 KB-heap** per-tx caps force the work to be split and the KV-cache spilled into an account. |

## Contents

```
benchmark-compare/
├── evm/      Solidity port (foundry): src/NanoGptEVM.sol, shared weights blob (SSTORE2)
└── solana/   native Solana program + in-process litesvm CU harness (see solana/README.md)
```

## One design, three runtimes

All three share **one architecture**: the weights + LUTs + 65-char vocab live in a single
**24,215-byte blob**, read at call time by the logic, which then runs the **same integer
fixed-point forward pass** (no floating point anywhere). Only the "where the blob lives + how
it's read" differs:

| | Stylus | EVM (Solidity) | Solana |
|---|---|---|---|
| logic | Rust → WASM contract | Solidity contract | Rust → SBF program |
| weights | data contract (SSTORE2) | data contract (SSTORE2) | account (`data` = raw blob) |
| read weights | `vm().code(blob)` | `blob.code` (EXTCODECOPY) | `accounts[0].data` |
| return text | `String` | `string` | `set_return_data` |

Deployed comparison contracts (Arbitrum Sepolia), Stylus and Solidity reading the **same** blob:

| contract | address |
|---|---|
| shared weights blob | `0x9a5d7a51b52cc87933f2df7495a069d5fecea4d6` |
| Stylus logic | `0x3204819276f1598d4822e5a26d19bd11fd4a5af1` |
| Solidity logic | `0x8a38d81dAFfe295A5895Bdb272B90fdA5011E671` |

---

## Stylus vs EVM — gas

Same model, same inputs, **byte-identical output**, both ports using the **KV-cache**
(`generateCached` — the path you'd actually deploy). Gas via `cast estimate`: **Stylus on Arbitrum
Sepolia** (a real chain → realistic per-call cost) and **EVM on local `anvil`** (uncapped, because
the EVM version exceeds Arbitrum's 32M per-tx limit and can't be sent on-chain). The EVM gas model is
identical on anvil and Arbitrum, so this is a fair gas comparison.

| n | Stylus gas | EVM gas | EVM / Stylus |
|---|---|---|---|
| 8 | 764,868 | 162,653,132 | **213×** |
| 16 | 1,236,031 | 268,074,516 | 217× |
| 32 | 2,244,181 | 490,786,881 | 219× |
| 48 | 3,340,994 | 729,782,005 | 218× |
| 59 | 4,144,504 | 903,873,082 | **218×** |

- **~200× cheaper on Stylus** at every n (**213–219×**). Stylus's per-token cost is ~linear
  (**~66K gas/token**); the EVM is super-linear in `n` (Solidity's 256-bit words + memory-expansion
  model), so the gap widens with output length.
- The EVM version blows past Arbitrum's **32M per-tx cap** (162M already at n=8, ~5×), so on Arbitrum
  it **can't be called in a transaction at all**, only as a free `eth_call`. The full 59-token Stylus
  run is **4.1M gas — one ordinary transaction**.

> **Why Sepolia, not a "same-chain" dev node?** An earlier nitro dev-node run showed much higher
> Stylus figures (~2.2M for n=1). That was an artifact of that dev chain's **init-gas configuration**,
> not caching: on Sepolia the program is *not* cached (`codehashIsCached = false`) yet still costs
> ~292K for n=1. So the Sepolia numbers are the realistic per-call cost on a real Arbitrum chain;
> `anvil`'s EVM gas is identical to Arbitrum's, so the gas model still matches across the two.

---

## Stylus vs Solana — compute + memory

The same model as a native Solana program (program = logic, account = weights, `set_return_data`
for output; details and the dependency/toolchain notes in [solana/README.md](solana/README.md)).
Compute-unit (CU) cost measured **in-process with [litesvm](https://crates.io/crates/litesvm)**
(loads the prebuilt `.so`, injects the weights account, reads `compute_units_consumed`), with
litesvm's CU cap lifted so the true cost is visible even above Solana's hard 1.4M-CU ceiling.

`generate("To be", n, 42, 80)`, **cached** path — byte-identical output to Stylus:

| n | Stylus gas (`generateCached`) | Solana CU (cached) | Solana txs needed (≥ CU ÷ 1.4M) |
|---|---|---|---|
| 8 | 764,868 | 5,945,046 | 5 |
| 16 | 1,236,031 | 9,984,026 | 8 |
| 32 | 2,244,181 | 18,668,462 | 14 |
| 48 | 3,340,994 | 28,170,120 | 21 |
| 59 | 4,144,504 | 35,185,139 | **26** |

> **What the "txs needed" column is — and isn't.** It's `ceil(CU ÷ 1.4M)`: a **lower bound**, not a
> measured workflow. The CU is obtained by lifting litesvm's CU cap so a single instruction that
> *would* blow Solana's real 1.4M-CU limit still runs, then dividing. A real multi-transaction
> implementation **is not built here** — it would persist the 36 KB KV-cache in an account and stream
> tokens across txs, paying per-tx (de)serialization, account rent, and failure-recovery overhead
> this single-instruction measurement omits, so the real count is **≥ this bound, never fewer**. What
> does *not* depend on it: Solana's **1.4M CU** and **256 KB heap** per-tx limits are hard, and even
> the first cached call (5-token prompt + 1) already costs **2.58M CU > 1.4M**, so the model provably cannot
> emit its first token in one Solana transaction. Stylus needs exactly one transaction for all 59.

CU and gas are different units; the decisive difference is the **per-transaction envelope**:

| limit (per tx) | Stylus | Solana |
|---|---|---|
| compute | 32M gas (Arbitrum One) | **1.4M CU (hard, unraisable)** |
| memory | **8 MB** linear memory | **256 KB** heap (default 32 KB) |
| 59-token job | **1 transaction** (4.1M gas) | **≥26–30 transactions** (35.2M CU ÷ 1.4M, lower bound) |

- **Compute ceiling.** A single Solana token already needs ~2M CU > 1.4M, so the model **cannot
  emit even one token in one transaction**. The 59-token completion must be **streamed across ≥26–30
  transactions** (a lower bound — see the note above), persisting the 36 KB KV-cache in an account
  between them (~12 s of added latency and a multi-tx state machine). Stylus does the whole thing in **one** call.
- **Memory ceiling.** Solana's 256 KB heap can't even hold the 36 KB KV-cache with the default
  allocator; the port needs a custom 256 KB allocator **plus a per-token heap-frame reset** just to
  reach the full context. Stylus's 8 MB linear memory is never the constraint — the KV-cache lives
  in memory for the single call and is discarded, as scratch data should be.
- **Lowest, near-constant marginal cost.** Stylus's KV-cache adds only **~66K gas/token** (~linear
  in `n`). The EVM port is **super-linear even with the same cache** (its per-token gas climbs from
  ~13M to ~16M as `n` grows), and Solana's per-token compute is **~0.5–0.64M CU/token** (≈8× Stylus's
  and *rising* with position). So per generated token, Stylus is both the cheapest and most predictable.

> Net: for compute- and memory-heavy on-chain workloads, **Stylus fits the whole job in one
> predictable transaction** and its cost **scales the most smoothly with output length** (~linear,
> ~66K gas/token), while Solana's fixed 1.4M-CU / 256 KB-heap envelope forces the same work to be
> fragmented across many transactions — with its per-token compute climbing far faster and the
> working set spilled into storage.

---

## Reproduce

```bash
# EVM — the Solidity port is evm/src/NanoGptEVM.sol (foundry project). Gas was measured on local
# anvil by deploying the blob + logic and calling generate() (>32M gas, so it can't run on Arbitrum).

# Solana — build the SBF program, then measure CU in-process (no validator/network):
export PATH="$HOME/.local/share/solana/install/active_release/bin:$PATH"
cd solana && cargo build-sbf       # -> solana/target/deploy/solana_nanogpt.so
cd measure && cargo run --release  # prints the Solana CU tables above
```

The shared weights blob (`evm/blob.bin`, 24,215 bytes) is regenerated by
[`../export/pack_blob.py`](../export/pack_blob.py); the Solana account is loaded with those exact
bytes (`DATA_BASE = 0`, no SSTORE2 prefix).

**Full reproduction steps and gotchas** (toolchains, the dev-node init-gas artifact, foundry arg-order
traps, the Solana SBF dependency pins): **[../AGENTS.md](../AGENTS.md)**.
