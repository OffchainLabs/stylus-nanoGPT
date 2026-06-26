// On-chain char-level micro-GPT (20,304 params) as an Arbitrum Stylus contract.
// Two-contract form: weights+LUTs+vocab live in a shared data contract (BLOB);
// this contract reads them via EXTCODECOPY (`vm().code`) and runs integer fixed-point
// inference (src/gpt.rs). Same architecture as evm/src/NanoGptEVM.sol, for gas comparison.
#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
extern crate alloc;

mod gpt;
mod layout;

use alloc::string::String;
use alloy_primitives::{address, Address};
use stylus_sdk::prelude::*;

/// Shared weights-blob data contract (SSTORE2-style). Address on the nitro dev node.
const BLOB: Address = address!("9a5d7a51b52cc87933f2df7495a069d5fecea4d6");

sol_storage! {
    #[entrypoint]
    pub struct NanoGpt {}
}

#[public]
impl NanoGpt {
    /// Generate `n` characters continuing `prompt`. `seed` drives the deterministic
    /// sampler; `temp` = temperature*100 (80 => 0.8); `temp == 0` => greedy/argmax.
    pub fn generate(&self, prompt: String, n: u8, seed: u64, temp: u8) -> String {
        let b = self.vm().code(BLOB); // read shared weights blob (EXTCODECOPY)
        let mut ids = gpt::encode(&b, prompt.as_bytes());
        if ids.is_empty() {
            ids.push(0); // newline
        }
        let out = gpt::generate(&b, &ids, n as usize, seed, temp as i64);
        String::from_utf8(gpt::decode(&b, &out)).unwrap_or_default()
    }

    /// KV-cached generation: same output as `generate` for prompt+n within the model's
    /// block size (64), but ~linear gas instead of super-quadratic. Stops at block_size.
    pub fn generate_cached(&self, prompt: String, n: u8, seed: u64, temp: u8) -> String {
        let b = self.vm().code(BLOB);
        let mut ids = gpt::encode(&b, prompt.as_bytes());
        if ids.is_empty() {
            ids.push(0);
        }
        let out = gpt::generate_with_cache(&b, &ids, n as usize, seed, temp as i64);
        String::from_utf8(gpt::decode(&b, &out)).unwrap_or_default()
    }
}
