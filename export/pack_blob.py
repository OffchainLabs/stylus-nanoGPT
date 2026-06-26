#!/usr/bin/env python3
"""Pack the shared weights blob read by BOTH the Stylus and the Solidity contracts.

Layout (must match NanoGptEVM.sol offsets and the Stylus blob reader):
  [0          .. 20304) weights      int8
  [20304      .. 23379) exp_lut      1025 x 3-byte big-endian (unsigned, 0..65536)
  [23379      .. 24150) gelu_lut      257 x 3-byte big-endian (signed, two's complement)
  [24150      .. 24215) vocab          65 bytes
Total data = 24215 bytes. Deployed as an SSTORE2 data contract: code = 0x00 ++ data
(0x00 prefix avoids EIP-3541 and makes it non-executable; readers use DATA_BASE=1).

Also emits the raw SSTORE2 creation bytecode (benchmark-compare/evm/blob_initcode.hex) for `cast send --create`.
"""
import json
import math

OUT = "/Users/jasonwan1/Work/code/stylus-nanogpt"
meta = json.load(open(f"{OUT}/export/weights_meta.json"))
itos = meta["itos"]

FRAC = 12
ONE = 1 << FRAC
EXP_N = 1024
GELU_N = 256
GELU_LO, GELU_HI = -8.0, 8.0

weights = open(f"{OUT}/weights.bin", "rb").read()
assert len(weights) == 20304, len(weights)


def be3(v: int) -> bytes:
    v &= 0xFFFFFF  # 24-bit two's complement
    return bytes([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])


blob = bytearray()
blob += weights
exp_off = len(blob)
for i in range(EXP_N + 1):
    blob += be3(round(math.exp(-(i / EXP_N) * 16.0) * (1 << 16)))
gelu_off = len(blob)
for i in range(GELU_N + 1):
    x = GELU_LO + (GELU_HI - GELU_LO) * i / GELU_N
    blob += be3(round(0.5 * x * (1 + math.erf(x / math.sqrt(2))) * ONE))
vocab_off = len(blob)
for c in itos:
    blob.append(ord(c))

# offsets must match NanoGptEVM.sol constants exactly
assert exp_off == 20304 and gelu_off == 23379 and vocab_off == 24150, (exp_off, gelu_off, vocab_off)
assert len(blob) == 24215, len(blob)

open(f"{OUT}/benchmark-compare/evm/blob.bin", "wb").write(blob)

# SSTORE2 creation code: 10-byte prelude that returns (0x00 ++ blob) as runtime code.
data = b"\x00" + bytes(blob)
rlen = len(data)  # 24216
prelude = bytes([0x61, (rlen >> 8) & 0xFF, rlen & 0xFF, 0x80, 0x60, 0x0A, 0x3D, 0x39, 0x3D, 0xF3])
initcode = prelude + data
open(f"{OUT}/benchmark-compare/evm/blob_initcode.hex", "w").write("0x" + initcode.hex())

print(f"weights [0..{exp_off}) exp [{exp_off}..{gelu_off}) gelu [{gelu_off}..{vocab_off}) vocab [{vocab_off}..{len(blob)})")
print(f"blob data        : {len(blob)} bytes")
print(f"deployed runtime : {rlen} bytes (< 24576 EIP-170: {rlen < 24576})")
print(f"initcode         : {len(initcode)} bytes  -> {OUT}/benchmark-compare/evm/blob_initcode.hex")
