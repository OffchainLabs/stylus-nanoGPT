//! Measure Solana compute-unit (CU) cost of the on-chain micro-GPT, in-process via litesvm.
//!
//! No validator / network: litesvm loads the prebuilt SBF `.so`, we inject the weights
//! account directly (data = raw blob), and run the `generate` instruction, reading
//! `compute_units_consumed` + `return_data` from the transaction metadata.
//!
//! The program uses a custom 256 KB heap (Solana's per-tx max) + a per-token heap-frame reset,
//! so the cached path reaches the full 64-token context. litesvm's CU cap is lifted so we can
//! MEASURE the true CU at every n; Solana's real 1.4M-CU/tx cap is then applied analytically.

use litesvm::LiteSVM;
use solana_compute_budget::compute_budget::ComputeBudget;
use solana_sdk::{
    account::Account,
    instruction::{AccountMeta, Instruction},
    pubkey::Pubkey,
    signature::{Keypair, Signer},
    transaction::Transaction,
};

// Paths resolved relative to this crate (benchmark-compare/solana/measure) so the whole
// benchmark-compare/ tree can be moved without editing these.
const SO: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../target/deploy/solana_nanogpt.so"
);
const BLOB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../evm/blob.bin");

const SOLANA_TX_CU_CAP: u64 = 1_400_000; // hard per-tx cap on real Solana (unraisable)

fn gen_ix(
    program_id: Pubkey,
    weights: Pubkey,
    tag: u8,
    n: u8,
    temp: u8,
    seed: u64,
    prompt: &str,
) -> Instruction {
    let mut data = Vec::with_capacity(11 + prompt.len());
    data.push(tag); // 1 = cached, 2 = recompute
    data.push(n);
    data.push(temp);
    data.extend_from_slice(&seed.to_le_bytes());
    data.extend_from_slice(prompt.as_bytes());
    Instruction {
        program_id,
        accounts: vec![AccountMeta::new_readonly(weights, false)],
        data,
    }
}

fn make_svm(blob: &[u8], heap: u32) -> (LiteSVM, Pubkey, Pubkey, Keypair) {
    let cb = ComputeBudget {
        compute_unit_limit: 4_000_000_000,
        heap_size: heap,
        ..ComputeBudget::default()
    };
    let mut svm = LiteSVM::new().with_compute_budget(cb);
    let program_id = Pubkey::new_unique();
    svm.add_program_from_file(program_id, SO).expect("load .so");
    let payer = Keypair::new();
    svm.airdrop(&payer.pubkey(), 1_000_000_000).unwrap();
    let weights = Pubkey::new_unique();
    let rent = svm.minimum_balance_for_rent_exemption(blob.len());
    svm.set_account(
        weights,
        Account {
            lamports: rent.max(1),
            data: blob.to_vec(),
            owner: program_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .expect("set weights account");
    (svm, program_id, weights, payer)
}

enum Outcome {
    Ok { cu: u64, out: String },
    Err { cu: u64, msg: String },
}

#[allow(clippy::too_many_arguments)]
fn run(
    svm: &mut LiteSVM,
    program_id: Pubkey,
    weights: Pubkey,
    payer: &Keypair,
    tag: u8,
    n: u8,
    temp: u8,
    seed: u64,
    prompt: &str,
) -> Outcome {
    let bh = svm.latest_blockhash();
    let ix = gen_ix(program_id, weights, tag, n, temp, seed, prompt);
    let tx = Transaction::new_signed_with_payer(&[ix], Some(&payer.pubkey()), &[payer], bh);
    match svm.send_transaction(tx) {
        Ok(m) => Outcome::Ok {
            cu: m.compute_units_consumed,
            out: String::from_utf8_lossy(&m.return_data.data).into_owned(),
        },
        Err(f) => {
            let log = f
                .meta
                .logs
                .iter()
                .rev()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join(" || ");
            Outcome::Err {
                cu: f.meta.compute_units_consumed,
                msg: format!("{:?} | {}", f.err, log),
            }
        }
    }
}

/// Guard against the reproducibility trap: refuse to measure a `.so` older than the program
/// source. The harness loads a *prebuilt* artifact, so without this a failed `cargo build-sbf`
/// would silently leave you measuring a stale binary. Build first (see `reproduce.sh`).
fn assert_so_fresh() {
    let so = std::fs::metadata(SO)
        .and_then(|m| m.modified())
        .expect("missing target/deploy/solana_nanogpt.so — run `cargo build-sbf` in benchmark-compare/solana first");
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    for rel in ["src/lib.rs", "src/gpt.rs", "Cargo.toml", "Cargo.lock"] {
        if let Ok(t) = std::fs::metadata(format!("{src}/{rel}")).and_then(|m| m.modified()) {
            assert!(
                t <= so,
                "stale .so: {rel} is newer than the built program — run `cargo build-sbf` (or ./reproduce.sh) first"
            );
        }
    }
}

fn main() {
    assert_so_fresh();
    let blob = std::fs::read(BLOB).expect("read blob.bin");
    let so_len = std::fs::metadata(SO).expect("stat .so").len();
    eprintln!("# blob {} bytes | .so {} bytes", blob.len(), so_len);

    // Correctness cross-check vs the Stylus build: generate("To be", 8, seed=42, temp=80)
    // must reproduce the README's "To be her bee" on both paths (bit-identical math + blob).
    {
        let (mut svm, pid, w, payer) = make_svm(&blob, 256 * 1024);
        for (tag, label) in [(2u8, "recompute"), (1u8, "cached")] {
            match run(&mut svm, pid, w, &payer, tag, 8, 80, 42, "To be") {
                Outcome::Ok { cu, out } => eprintln!("# crosscheck {label:>9}: {out:?}  (CU {cu})"),
                Outcome::Err { cu, msg } => {
                    eprintln!("# crosscheck {label:>9}: ERR {msg} (CU {cu})")
                }
            }
        }
    }

    let prompt = "To be";
    let seed = 42u64;
    let temp = 80u8;
    let recompute_ns: &[u8] = &[1, 2, 4, 8, 16, 32];
    let cached_ns: &[u8] = &[1, 2, 4, 8, 16, 32, 48, 59];

    // heap_size is hard-capped at 256 KB by the BPF loader (request_heap_frame max). The program
    // uses a custom 256 KB bump allocator plus per-token heap-frame reset, so peak heap is one
    // token's working set: the cached path now reaches the full 64-token context. (Recompute is
    // still bounded by a single full forward over the whole context.) CU cap lifted to measure cost.
    for (heap_label, heap) in [(
        "heap = 256 KB (custom allocator + per-token frame reset); CU cap lifted",
        256u32 * 1024,
    )] {
        println!("\n## {heap_label}");
        println!(
            "{:<10} {:>3} {:>14} {:>8}  output / error",
            "path", "n", "compute_units", "txs@1.4M"
        );
        let (mut svm, pid, w, payer) = make_svm(&blob, heap);
        for &(tag, label, ns) in &[(2u8, "recompute", recompute_ns), (1u8, "cached", cached_ns)] {
            for &n in ns {
                match run(&mut svm, pid, w, &payer, tag, n, temp, seed, prompt) {
                    Outcome::Ok { cu, out } => {
                        let txs = cu.div_ceil(SOLANA_TX_CU_CAP);
                        println!("{label:<10} {n:>3} {cu:>14} {txs:>8}  {out:?}");
                    }
                    Outcome::Err { cu, msg } => {
                        println!("{:<10} {:>3} {:>14} {:>8}  ERR {}", label, n, cu, "-", msg);
                    }
                }
            }
        }
    }
}
