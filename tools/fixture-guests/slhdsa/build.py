"""Build the RV64 batch verifier for an exact prefix of the OpenSSL corpus."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from oracle import RECORD, power, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "asm"))
from gen_review_elfs import MC, layout

MAX_CALLS = 1 << 20


def max_per_record():
    # The first 32 WOTS+ chains consume c steps, exactly the checksum.
    # The three additional digits contribute 45 minus their digit sum.
    max_chain = max(c + 45 - (c >> 8) - ((c >> 4) & 15) - (c & 15)
                    for c in range(32 * 15 + 1))
    max_calls = 5 + 14 * 13 + 3 + 7 * (max_chain + 5 + 9)
    assert max_calls == 3858
    return max_calls


MAX_PER_RECORD = max_per_record()


def build(out, data, mldsa=None, shake_blocks=False, worst_case=False):
    count, extra = divmod(len(data), RECORD)
    if extra or not count:
        raise ValueError("expected nonempty, whole records")
    # Size only the public reservation. The guest derives the actual indices,
    # chain lengths and verdicts independently from the committed records.
    calls = sum(verify(data[i:i + RECORD])[1] for i in range(0, len(data), RECORD))
    assert calls <= count * MAX_PER_RECORD
    capacity = power(count * MAX_PER_RECORD if worst_case else calls)
    metadata = {}
    ml_records = verdicts = b""
    if mldsa is not None:
        lane = json.loads((mldsa / "program.json").read_text())["mldsa_lane"]
        if lane.get("message_bytes") != 512 or lane["set"] not in (44, 87):
            raise ValueError("mixed mode requires a fixed-message ML-DSA-44 or 87 fixture")
        ml_records = (mldsa / "fixture/trusted_advice.bin").read_bytes()
        verdicts = (mldsa / "fixture/untrusted_advice.bin").read_bytes()
        if len(ml_records) != 8192 << lane["b"] or len(verdicts) != 8 << lane["b"]:
            raise ValueError("unexpected ML-DSA record or verdict length")
        metadata["mldsa_lane"] = lane
    # U starts with ML-DSA verdicts when present. The Keccak table must
    # start at a multiple of its own byte size, so reserve the second half.
    limit = MAX_CALLS // 2 if verdicts else MAX_CALLS
    if capacity > limit or len(verdicts) > capacity * 512:
        raise ValueError(f"{capacity} reserved Keccak entries or verdicts exceed the {limit}-entry guest layout")
    conf = dict(MC, stack_size=65536, max_input_size=0, max_output_size=8 * count + len(verdicts),
                max_trusted_advice_size=power(len(ml_records) + len(data)),
                max_untrusted_advice_size=(1024 if verdicts else 512) * capacity)
    io = layout(conf, 0)
    out.mkdir(parents=True, exist_ok=True)
    script = out / "guest.ld"
    symbols = (f"ml_verdicts = {io['untrusted']}; ml_outputs = {io['output']};" if verdicts else "")
    start = io["trusted"] + len(ml_records)
    script.write_text(f"""
ENTRY({"_mixed" if verdicts else "_start"})
{symbols}
records = {start};
records_end = {start + len(data)};
outputs = {io['output'] + len(verdicts)};
stack_top = 0x80010000;
SECTIONS {{
    . = 0x80000000;
    .text : {{ KEEP(*(.text.mixed)) KEEP(*(.text.start)) *(.text .text.*) }}
    .rodata : {{ *(.rodata .rodata.* .srodata .srodata.*) }}
    ASSERT(. < 0x80008000, "guest leaves less than 32 KiB for the stack")
}}
""")
    subprocess.run(["rustc", "--edition=2021", "--target=riscv64imac-unknown-none-elf",
                    "-Copt-level=3", "-Cpanic=abort", "-Clto=fat", f"-Clink-arg=-T{script}",
                    *(["--cfg=shake_blocks"] if shake_blocks else []),
                    *(["--cfg=mixed"] if verdicts else []), str(HERE / "guest.rs"), "-o", str(out / "program.elf")], check=True)
    (out / "program.json").write_text(json.dumps(dict(metadata, mem_conf=conf)) + "\n")
    (out / "trusted_advice.bin").write_bytes(ml_records + data)
    (out / "untrusted_advice.bin").write_bytes(verdicts)
    return calls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--mldsa", type=Path, help="linked m512 fixture directory")
    parser.add_argument("--shake-blocks", action="store_true", help="use the --shake endpoint Shout profile")
    parser.add_argument("--worst-case", action="store_true", help="reserve by count alone for --shake or --gkr")
    args = parser.parse_args()
    records = args.records.read_bytes()
    if len(records) % RECORD or not 1 <= args.count <= len(records) // RECORD:
        parser.error("invalid corpus length or prefix count")
    build(args.out, records[:args.count * RECORD], args.mldsa, args.shake_blocks, args.worst_case)
