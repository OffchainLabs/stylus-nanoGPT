// Binary target. Required by `cargo stylus` (deploy/export-abi) which runs the
// crate to introspect the contract. Under `export-abi`, prints the Solidity ABI;
// otherwise it's an empty entrypoint (the real contract is the cdylib from lib.rs).
#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]

#[cfg(not(any(test, feature = "export-abi")))]
#[unsafe(no_mangle)]
pub extern "C" fn main() {}

#[cfg(feature = "export-abi")]
fn main() {
    stylus_nanogpt::print_abi("MIT-OR-APACHE-2.0", "pragma solidity ^0.8.23;");
}
