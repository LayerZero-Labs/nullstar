"""Build a self-checking RV64 chain of dependent, unpaired MUL instructions."""
import argparse
from pathlib import Path

from gen_review_elfs import Asm, R, RAM, elf

UNROLL = 128
ITERATIONS = 1 << 16
MULTIPLIES = ITERATIONS * UNROLL


def generate():
    a = Asm(RAM)
    # Odd seed and factor keep every low product odd. The factor is 5 mod 8,
    # so the chain has order 2^62 modulo 2^64.
    seed, factor = 0x243F6A8885A308D3, 0x5851F42D4C957F2D
    a.li("s0", seed)
    a.li("s1", factor)
    a.li("t0", ITERATIONS)
    a.label("loop")
    for _ in range(UNROLL):
        a.r(1, R["s1"], R["s0"], 0, R["s0"], 0x33)
    a.addi("t0", "t0", -1)
    a.b_label(1, "t0", "zero", "loop")
    a.li("t1", seed * pow(factor, MULTIPLIES, 1 << 64))
    a.b_label(1, "s0", "t1", "fail")
    a.w(0x305B)
    steps = a.size() // 4 + (ITERATIONS - 1) * (UNROLL + 2)
    a.label("fail")
    a.w(0x00100073)  # EBREAK
    return elf([(".text", "progbits", RAM, a.bytes(), 6)], RAM), steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image, steps = generate()
    args.output.write_bytes(image)
    print(f"{MULTIPLIES:,} MUL out of {steps:,} instructions")
