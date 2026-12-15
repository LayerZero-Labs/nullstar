"""Compare independent guest, Reth or linked ML-DSA proofs with PR 93's module_bench."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if args.reth:
        block = args.reth
        guest = block.parent
        meta = json.loads((block / "block.json").read_text())
        if (sha256(guest / "program.elf") != meta["elf_sha256"]
                or sha256(block / "input.bin") != meta["input_sha256"]):
            raise ValueError("Reth ELF or input does not match the block manifest")
        outputs = "".join(meta[k].removeprefix("0x") for k in ("block_hash", "state_root", "receipts_root"))
        command = [args.binary, guest, block, "--reth"]
        label = f"reth-{meta['block_number']}"
    elif args.guest:
        guest = args.guest
        # PR 93's --reth is also the plain ELF + fixture path.
        command = [args.binary, guest, guest / "fixture", "--reth"]
        label = guest.name
        outputs = None
    else:
        guest = args.linked
        meta = json.loads((guest / "fixture/expected.json").read_text())
        outputs = meta["outputs_hex"]
        command = [args.binary, guest, str(meta["n"]), "--linked"]
        label = guest.name
    expected = bytes.fromhex(outputs) if outputs is not None else None
    drivers = [("candidate", args.binary)]
    if args.baseline:
        drivers.insert(0, ("baseline", args.baseline))
    jobs = [(profile, version, driver) for profile in args.profiles for version, driver in drivers]
    digests = {}
    with tempfile.TemporaryDirectory() as tmp:
        proof = Path(tmp) / "proof"
        for rep in range(args.reps):
            # Reverse each second pass to reduce drift in paired comparisons.
            for profile, version, driver in (jobs[::-1] if rep % 2 else jobs):
                command[0] = driver
                backend, workers, lane = profile.split("/")
                names = {"whir": "BinaryWhir", "flock": "Ligerito", "akita": "Akita"}
                if backend not in names or min(int(workers), int(lane)) <= 0:
                    raise ValueError("use whir, flock or akita and positive thread counts")
                env = dict(os.environ, MAGNETAR_PCS=backend, RAYON_NUM_THREADS=workers,
                           MAGNETAR_M_LANE_THREADS=lane, MAGNETAR_BENCH_PROOF_OUT=str(proof),
                           MAGNETAR_TIMING="1")
                result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, check=True)
                row = dict(item.split("=", 1) for item in result.stdout.splitlines()[-1].split())
                if row["backend"] != names[backend]:
                    raise ValueError("driver used the wrong backend")
                actual = bytes.fromhex(row.pop("outputs"))
                if args.guest:
                    if expected is None:
                        expected = actual
                    if actual != expected:
                        raise ValueError("guest output changed")
                elif actual != expected.ljust(len(actual), b"\0") or not expected:
                    raise ValueError("incorrect guest output")
                if args.reth and (int(row["active_rows"]) != meta["cycles_to_halt"]
                                  or int(row["steps"]) != meta["guest_steps"]):
                    raise ValueError("unexpected Reth trace")
                if args.linked:
                    lane_info = json.loads((guest / "program.json").read_text())["mldsa_lane"]
                    if (int(row["set"]) != lane_info["set"] or int(row["count"]) != meta["n"]
                            or int(row["message_bytes"]) != lane_info.get("message_bytes", 0)):
                        raise ValueError("unexpected ML-DSA parameter set")
                digest = sha256(proof)
                if proof.stat().st_size != int(row["proof_bytes"]) or digests.setdefault(backend, digest) != digest:
                    raise ValueError("proof changed between runs of the same backend")
                proof.unlink()
                metrics = {k: float(v) if k.endswith("_s") else int(v)
                           for k, v in row.items() if k != "backend"}
                if args.baseline:
                    metrics["version"] = version
                if args.guest:
                    metrics["outputs_sha256"] = hashlib.sha256(actual).hexdigest()
                print(json.dumps(dict(metrics, workload=label, profile=profile, rep=rep + 1,
                                      proof_sha256=digest)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path, help="second driver for a same-proof comparison")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--guest", type=Path, help="ordinary guest with a fixture/ directory")
    group.add_argument("--reth", type=Path, help="PR 93 block directory under reth-mainnet")
    group.add_argument("--linked", type=Path, help="one linked ML-DSA fixture directory")
    parser.add_argument("--profiles", nargs="+", required=True, metavar="PCS/WORKERS/LANE")
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    run(args)
