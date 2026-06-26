//! On-chain char-level micro-GPT as a native Solana program.
//!
//! Mirrors the Stylus contract: weights live in a separate *account* (the params), this
//! *program* (the logic) reads them and runs the same integer fixed-point inference
//! (src/gpt.rs). Output is returned via `set_return_data`, readable from `simulateTransaction`.
//!
//! Instruction data layout (first byte = tag):
//!   tag 0 write_chunk : [0][offset:u32 LE][bytes...]            -> account.data[offset..] = bytes
//!   tag 1 generate    : [1][n:u8][temp:u8][seed:u64 LE][prompt] -> KV-cache generation
//!   tag 2 generate_rc : [2][n:u8][temp:u8][seed:u64 LE][prompt] -> full-recompute generation
//! Account 0 is the weights account; reads (tag 1/2) can take it read-only. Tag 0 (write_chunk)
//! is a setup-only loader and requires the weights account to *sign* — see its guard below.
#![allow(unknown_lints)] // the SBF rustc (~1.68) predates the `unexpected_cfgs` lint below
#![allow(unexpected_cfgs)] // target_os = "solana" and the entrypoint!'s custom-panic cfg are intentional

use solana_program::{
    account_info::AccountInfo, entrypoint, entrypoint::ProgramResult, program::set_return_data,
    program_error::ProgramError, pubkey::Pubkey,
};

mod gpt;

// The default solana-program heap is a hardcoded 32 KB (entrypoint::HEAP_LENGTH), which can't
// even hold the 36 KB KV-cache. With the `custom-heap` feature the entrypoint! macro skips its
// own allocator, so we install a 256 KB bump allocator (Solana's per-tx max). Every call must
// pair this with `ComputeBudgetInstruction::request_heap_frame(256 KB)`, or addresses above the
// mapped heap region fault. It still never frees (bump), so cumulative per-token allocation
// ultimately caps how many tokens one transaction can generate.
#[cfg(target_os = "solana")]
#[global_allocator]
static GLOBAL: solana_program::entrypoint::BumpAllocator =
    solana_program::entrypoint::BumpAllocator {
        start: solana_program::entrypoint::HEAP_START_ADDRESS as usize,
        len: 256 * 1024,
    };

entrypoint!(process_instruction);

// clippy suggests `is_none_or` for the tag-0 bounds check, but that needs Rust 1.82 and the SBF
// toolchain is ~1.68; the `map_or` form is kept deliberately.
#[allow(clippy::unnecessary_map_or)]
pub fn process_instruction(
    _program_id: &Pubkey,
    accounts: &[AccountInfo],
    data: &[u8],
) -> ProgramResult {
    if data.is_empty() || accounts.is_empty() {
        return Err(ProgramError::InvalidInstructionData);
    }
    let acc = &accounts[0]; // weights account
    match data[0] {
        0 => {
            // Setup-only weights loader. Require the weights account itself to sign, so an
            // arbitrary caller can't overwrite the weights — only the key-holder that created it.
            // Validate length + bounds instead of panicking. NOTE: this is not full immutability
            // like EVM SSTORE2 code (the key-holder could still rewrite; for true immutability you
            // would freeze/close the account after loading). The benchmark never calls this — it
            // injects the account data directly — but a real validator deploy would.
            if !acc.is_signer {
                return Err(ProgramError::MissingRequiredSignature);
            }
            if data.len() < 5 {
                return Err(ProgramError::InvalidInstructionData);
            }
            let off = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
            let chunk = &data[5..];
            let mut buf = acc.data.borrow_mut();
            if off
                .checked_add(chunk.len())
                .map_or(true, |end| end > buf.len())
            {
                return Err(ProgramError::AccountDataTooSmall);
            }
            buf[off..off + chunk.len()].copy_from_slice(chunk);
            Ok(())
        }
        tag @ (1 | 2) => {
            if data.len() < 11 {
                return Err(ProgramError::InvalidInstructionData);
            }
            let n = data[1] as usize;
            let temp = data[2] as i64;
            let seed = u64::from_le_bytes(data[3..11].try_into().unwrap());
            let prompt = &data[11..];
            let b = acc.data.borrow();
            let mut ids = gpt::encode(&b, prompt);
            if ids.is_empty() {
                ids.push(0);
            }
            let out_ids = if tag == 1 {
                gpt::generate_with_cache(&b, &ids, n, seed, temp)
            } else {
                gpt::generate(&b, &ids, n, seed, temp)
            };
            set_return_data(&gpt::decode(&b, &out_ids));
            Ok(())
        }
        _ => Err(ProgramError::InvalidInstructionData),
    }
}
