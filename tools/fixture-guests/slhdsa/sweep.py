"""Measure verified batches in fresh processes. Emit one JSON object per sample."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from bisect import bisect_right
from pathlib import Path

from build import MAX_CALLS, MAX_PER_RECORD, build
from oracle import RECORD, power, verify


def sweep(args):
    data = args.records.read_bytes()
    if not data or len(data) % RECORD:
        raise ValueError("expected nonempty, whole records")
    counts = [0]
    keys = set()
    for i in range(0, len(data), RECORD):
        record = data[i:i + RECORD]
        if record[:32] in keys:
            raise ValueError("benchmark corpus must use distinct keys")
        keys.add(record[:32])
        ok, calls = verify(record)
        if not ok:
            raise ValueError(f"invalid signature in record {i // RECORD}")
        counts.append(counts[-1] + calls)
    limit = MAX_CALLS // 2 if args.mldsa else MAX_CALLS
    sizes = [n * MAX_PER_RECORD for n in range(len(counts))] if args.worst_case else counts
    largest = bisect_right(sizes, limit) - 1
    if args.largest:
        batches = [largest]
    elif args.boundaries:
        batches = [n for n in range(1, largest + 1)
                   if n == largest or power(sizes[n]) < power(sizes[n + 1])]
    else:
        batches = args.counts
    if not batches or any(n < 1 or n > largest for n in batches):
        raise ValueError(f"choose a prefix of 1..{largest} records for this corpus and {limit}-call layout")
    for n in batches:
        prefix = data[:n * RECORD]
        with tempfile.TemporaryDirectory() as directory:
            guest = Path(directory)
            build(guest, prefix, args.mldsa, args.shake_blocks, args.worst_case)
            env = dict(os.environ, MAGNETAR_MEASURE="1")
            command = [args.binary.resolve(), guest]
            profile = "compact-v1"
            if args.shake_blocks:
                command.append("--shake")
                profile = "shake-v1"
            elif args.gkr:
                command.append("--gkr")
                profile = "endpoint-v1"
            if args.backend == "flock-fast":
                command.append("--flock-fast")
            else:
                env["MAGNETAR_PCS"] = args.backend
            if args.checked_stores:
                command.append("--checked-stores")
            digest = None
            for _ in range(args.reps):
                sample = json.loads(subprocess.check_output(command, env=env).splitlines()[-1])
                if (sample["count"] != n or sample["backend"] != args.backend
                        or sample["calls"] != counts[n] or sample["padded_calls"] != power(sizes[n])
                        or sample["keccak_profile"] != profile
                        or sample["records_sha256"] != hashlib.sha256(prefix).hexdigest()
                        or sample["binding"] != ("checked-stores" if args.checked_stores else "shout")
                        or not sample["keccak_proof_bytes"] or sample["prove_s"] <= 0):
                    raise ValueError(f"unexpected result at batch {n}")
                if args.mldsa:
                    metadata = json.loads((args.mldsa / "program.json").read_text())["mldsa_lane"]
                    trusted = (args.mldsa / "fixture/trusted_advice.bin").read_bytes()
                    if (sample["ml_dsa"]["count"] != 1 << metadata["b"]
                            or sample["ml_dsa"]["set"] != metadata["set"]
                            or sample["ml_dsa"]["records_sha256"] != hashlib.sha256(trusted).hexdigest()):
                        raise ValueError("wrong mixed batch")
                if digest is not None and sample["proof_sha256"] != digest:
                    raise ValueError(f"proof changed at batch {n}")
                digest = sample["proof_sha256"]
                print(json.dumps(sample, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("records", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--counts", nargs="+", type=int)
    group.add_argument("--largest", action="store_true",
                       help="prove just the largest prefix that fits this layout")
    group.add_argument("--boundaries", action="store_true",
                       help="largest prefix at each Keccak table size, up to 2^20 entries")
    parser.add_argument("--backend", choices=("whir", "flock", "flock-fast", "akita"), default="whir")
    parser.add_argument("--mldsa", type=Path, help="also prove this linked m512 fixture")
    parser.add_argument("--checked-stores", action="store_true")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--gkr", action="store_true")
    profile.add_argument("--shake-blocks", action="store_true")
    parser.add_argument("--worst-case", action="store_true")
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    if args.shake_blocks and args.checked_stores:
        parser.error("--shake-blocks requires Shout")
    if args.worst_case and not (args.shake_blocks or args.gkr):
        parser.error("--worst-case needs --shake-blocks or --gkr")
    if args.reps < 1:
        parser.error("reps must be positive")
    sweep(args)
