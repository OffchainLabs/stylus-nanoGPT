//! Layout + fixed-point constants for the shared weights blob.
//! Mirrors evm/src/NanoGptEVM.sol exactly so both contracts read identical data.
#![allow(dead_code)]

pub const C: usize = 36;
pub const NH: usize = 4;
pub const HS: usize = 9;
pub const V: usize = 65;
pub const BLK: usize = 64;

pub const FRAC: u32 = 12;
pub const SB: u32 = 16;
pub const RS: u32 = 16;
pub const ONE: i64 = 4096;
pub const EPS2: i64 = 168;
pub const EXP_N: i64 = 1024;
pub const EXP_MAXD: i64 = 65536;
pub const GELU_N: i64 = 256;
pub const GELU_LO_FP: i64 = -32768;
pub const GELU_HI_FP: i64 = 32768;
pub const GELU_SPAN_FP: i64 = 65536;

// weight offsets within the blob's data region, with int scales round(scale*2^16)
pub const WTE_OFF: usize = 0;
pub const WTE_S: i64 = 383;
pub const WPE_OFF: usize = 2340;
pub const WPE_S: i64 = 182;
pub const LN1_OFF: usize = 4644;
pub const LN1_S: i64 = 785;
pub const CATTN_OFF: usize = 4680;
pub const CATTN_S: i64 = 453;
pub const ACPROJ_OFF: usize = 8568;
pub const ACPROJ_S: i64 = 107;
pub const LN2_OFF: usize = 9864;
pub const LN2_S: i64 = 754;
pub const FC_OFF: usize = 9900;
pub const FC_S: i64 = 159;
pub const MPROJ_OFF: usize = 15084;
pub const MPROJ_S: i64 = 101;
pub const LNF_OFF: usize = 20268;
pub const LNF_S: i64 = 1316;

// blob sections (3-byte big-endian LUT entries)
pub const EXP_OFF: usize = 20304;
pub const GELU_OFF: usize = 23379;
pub const VOCAB_OFF: usize = 24150;
pub const DATA_BASE: usize = 1; // skip SSTORE2 0x00 prefix
