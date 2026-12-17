"""Benchmark V17 and V18 with a disjoint range of deterministic test keys for each batch."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "asm"))
from gen_review_elfs import layout

STRIDE = 8192
SIZES = {44: (1312, 2420), 87: (2592, 4627)}


def generate(out, scheme, n):
    """Use the existing RustCrypto generator. Demand distinct rho, even across batches."""
    cmd = ["cargo", "run", "--release", "--locked", "--quiet", "--manifest-path",
           HERE.parent / "mldsa/gen/Cargo.toml"]
    if scheme == 87:
        cmd.extend(["--features", "p87"])
    subprocess.run([*cmd, "--", out, str(n), "=512"], check=True)
    meta = json.loads((out / "expected.json").read_text())
    if meta["n"] != n or meta["valid_count"] != n:
        raise ValueError("expected all valid signatures, unset MLDSA_CASES")
    batch = (out / "batch.bin").read_bytes()
    messages = (out / "messages.bin").read_bytes()
    hashes = (out / "tr.bin").read_bytes()
    pk, sig = SIZES[scheme]
    width = pk + 64 + sig
    header = struct.pack("<I", n)
    if (batch[:4] != header or messages[:4] != header or len(batch) != 4 + n * width
            or len(messages) != 4 + n * 516 or len(hashes) != n * 64):
        raise ValueError("bad generator output")
    records, seeds = bytearray(), set()
    for i in range(n):
        r = batch[4 + i * width:4 + (i + 1) * width]
        msg = messages[4 + i * 516:4 + (i + 1) * 516]
        tr = hashes[64 * i:64 * (i + 1)]
        if r[:32] in seeds or msg[:4] != struct.pack("<I", 512):
            raise ValueError("reused matrix seed or wrong message length")
        seeds.add(r[:32])
        # Generator order is pk || mu || sig. V17 binds pk || sig || mu || tr || M.
        records.extend((r[:pk] + r[pk + 64:] + r[pk:pk + 64] + tr + msg[4:]).ljust(STRIDE, b"\0"))
    return records


def write_records(directory, scheme, live, records):
    if live <= 0 or len(records) != live * STRIDE:
        raise ValueError("expected exactly one record per live signature")
    slots = 1 << (live - 1).bit_length()
    conf = dict(stack_size=8192, heap_size=4096, max_input_size=8, max_output_size=64,
                max_trusted_advice_size=slots * STRIDE, max_untrusted_advice_size=8 * slots)
    lane = dict(b=slots.bit_length() - 1, message_bytes=512, set=scheme)
    (directory / "program.json").write_text(json.dumps(dict(mem_conf=conf, mldsa_lane=lane)))
    trusted = records.ljust(STRIDE * slots, b"\0")
    (directory / "trusted_advice.bin").write_bytes(trusted)
    return hashlib.sha256(trusted).hexdigest(), conf, slots


def build(directory, scheme, live, records):
    digest, conf, slots = write_records(directory, scheme, live, records)
    (directory / "untrusted_advice.bin").write_bytes(struct.pack("<Q", 1) * live + bytes(8 * (slots - live)))

    # OR the mismatches over all slots. An invalid live record cannot be offset by a
    # valid padding record. Output two little-endian words (success, live count).
    io = layout(conf, 0)
    src = directory / "guest.rs"
    src.write_text(f"""#![no_std]
#![no_main]
#[panic_handler] fn panic(_: &core::panic::PanicInfo)->! {{loop{{}}}}
core::arch::global_asm!(r#"
.section .text
.global _start
_start:
  li a0, {io['untrusted']}
  li a1, {io['output']}
  li t2, {live}
  li t3, {slots}
  li t0, 0
  li t4, 0
2:
  ld t1, 0(a0)
  sltu t5, t0, t2
  xor t1, t1, t5
  or t4, t4, t1
  addi t0,t0,1
  addi a0,a0,8
  bne t0,t3,2b
  seqz t4,t4
  sd t4,0(a1)
  sd t2,8(a1)
  .insn r 0x5b,3,0,zero,zero,zero
"#);
""")
    subprocess.run(["rustc", "--edition=2021", "--target=riscv64imac-unknown-none-elf",
                    "-Cpanic=abort", "-Copt-level=3", "-Clink-arg=-Ttext=0x80000000",
                    src, "-o", directory / "program.elf"], check=True)
    return digest


def partitions(n):
    """Aligned power-of-two prefixes. Each is a separate proof in the control."""
    start = 0
    while start < n:
        size = 1 << ((n - start).bit_length() - 1)
        yield start, size
        start += size


def run(args):
    end = args.first + sum(args.counts)
    if args.first < 0 or min(args.counts) <= 0 or end > 32_768:
        raise ValueError("use positive counts and a key range inside [0, 32768)")
    binaries = [("candidate", args.binary)]
    if args.baseline or args.layout_baseline:
        binaries.insert(0, ("baseline", args.baseline or args.layout_baseline))
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        records = generate(directory / "gen", args.set, end)
        first = args.first
        for n in args.counts:
            if args.aggregate_sample_joint:
                digest, _, _ = write_records(directory, 44, n, records[first * STRIDE:(first + n) * STRIDE])
                result = subprocess.check_output(
                    [args.binary.resolve(), "--aggregate-sample-joint", directory, str(n)])
                row = json.loads(result.splitlines()[-1])
                if (row["variant"] != "aggregate-sample-joint" or row["records_sha256"] != digest
                        or row["live"] != n or row["slots"] != 1 << (n - 1).bit_length()):
                    raise ValueError("driver proved the wrong aggregate")
                row.update(first=first, prover_per_second=n / row["prover_s"],
                           verified_per_second=n / row["end_to_end_s"])
                print(json.dumps(row, separators=(",", ":")), flush=True)
                first += n
                continue
            if args.public_work_only:
                path = directory / "live.bin"
                data = records[first * STRIDE:(first + n) * STRIDE]
                path.write_bytes(data)
                row = json.loads(subprocess.check_output(
                    [args.binary.resolve(), "--public-work-only", str(args.set), path]))
                if (row["records_sha256"] != hashlib.sha256(data).hexdigest()
                        or row["permutations"] != n * {44: 97, 87: 307}[args.set]):
                    raise ValueError("unexpected public input digest or permutation count")
                row.update(first=first)
                print(json.dumps(row, separators=(",", ":")), flush=True)
                first += n
                continue
            jobs = [(0, n)]
            if args.partition_control and n.bit_count() > 1:
                jobs.extend(partitions(n))
            for offset, live in jobs:
                i = first + offset
                expected = build(directory, args.set, live, records[i * STRIDE:(i + live) * STRIDE])
                path = directory / "program.json"
                program = json.loads(path.read_text())
                proof = None
                sizes = {}
                for version, binary in binaries:
                    shared = args.shared_trace or (args.layout_baseline is not None and version == "candidate")
                    if shared:
                        program["mldsa_lane"]["trace_layout"] = "shared-v1"
                    else:
                        program["mldsa_lane"].pop("trace_layout", None)
                    path.write_text(json.dumps(program))
                    backend = os.environ.get("MAGNETAR_PCS", "flock")
                    flags = ["--flock-fast"] if backend == "flock-fast" else []
                    command = [binary.resolve(), *flags, directory, str(live)]
                    start = time.monotonic()
                    run = subprocess.check_output(command)
                    wall = time.monotonic() - start
                    row = json.loads(run.splitlines()[-1])
                    if row.get("trace_layout", "legacy") != ("shared-v1" if shared else "legacy"):
                        raise ValueError("driver did not use the requested trace layout")
                    if row["backend"] != ("flock-slim" if backend == "flock" else backend):
                        raise ValueError("driver used the wrong backend")
                    if (row["records_sha256"] != expected or row["set"] != args.set
                            or row["message_bytes"] != 512 or row["live"] != live
                            or row["slots"] != 1 << (live - 1).bit_length()):
                        raise ValueError("driver proved the wrong batch")
                    row.update(wall_process=wall, process_per_second=live / wall,
                               prove_per_second=live / row["prove_s"],
                               verified_per_second=live / row["end_to_end_s"],
                               first=i, batch_first=first, batch_size=n,
                               kind="single" if n == live else "partition-control",
                               elf_sha256=hashlib.sha256((directory / "program.elf").read_bytes()).hexdigest())
                    if args.layout_baseline:
                        # A distinct program profile changes the transcript by design.
                        # Each driver must have verified the identical records and guest output.
                        row.update(version=version, trace_layout="shared-v1" if shared else "legacy")
                        sizes[version] = row["trace_bytes"]
                        if len(sizes) == 2 and 2 * sizes["candidate"] != sizes["baseline"]:
                            raise ValueError("expected a one-dimension reduction in the trace")
                    if args.baseline:
                        row.update(version=version)
                        if proof is not None and proof != row["proof_sha256"]:
                            raise ValueError("prover-only comparison changed the proof")
                        proof = row["proof_sha256"]
                    print(json.dumps(row, separators=(",", ":")), flush=True)
                binaries.reverse()
            first += n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--set", choices=SIZES, type=int, default=44)
    parser.add_argument("--first", type=int, default=0, help="first test key index")
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--shared-trace", action="store_true",
                        help="pin shared-v1 in the guest program (requires enough reserved space)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path,
                      help="alternate two provers on identical inputs and require matching proof digests")
    mode.add_argument("--layout-baseline", type=Path,
                      help="compare a legacy driver with shared-v1 on identical records and ELF")
    mode.add_argument("--partition-control", action="store_true",
                      help="also prove disjoint power-of-two slices of the same batch separately")
    mode.add_argument("--public-work-only", action="store_true",
                      help="time uncached public derivations only, without generating a proof")
    mode.add_argument("--aggregate-sample-joint", action="store_true",
                      help="prove the standalone ML-DSA-44 aggregate with Flock Fast and prime Akita")
    args = parser.parse_args()
    if args.aggregate_sample_joint and (args.set != 44 or args.shared_trace):
        parser.error("--aggregate-sample-joint requires set 44 and excludes --shared-trace")
    if args.shared_trace and (args.public_work_only or args.layout_baseline):
        parser.error("--shared-trace requires a proof and --layout-baseline selects it automatically")
    run(args)
