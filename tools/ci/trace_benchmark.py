"""Compare verified guest proofs on one runner, alternating the two revisions."""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/fixture-guests/asm"))
sys.path.insert(0, str(ROOT / ".github/scripts"))
from benchmark_cases import APPLICATIONS, SYNTHETIC, DENSE_STEPS, DENSE_MULS, LINKED, LINKED_R1, V17, KECCAK_CALLS, PHASES, PROFILE
import gen_review_elfs as rv
from gen_mul_chain import MUL_INSTRUCTIONS
from gen_keccak_shout import generate as generate_keccak


CORPUS_BACKENDS = {"whir": "BinaryWhir", "flock": "Ligerito", "akita": "Akita"}
RSS = (("prove_peak_bytes", "Prover peak RSS (bytes)"), ("verify_peak_bytes", "Verifier peak RSS (bytes)"))
DENSE_SHA256 = "235bbb3124518535cf6622a3ad24afae7264c003acf0e6afaf97c3fd11598e62"
MUL_CHAIN_SHA256 = "70a508f83199235a8895e34403b8be36f8bd8fb1d4bfdaa4ec953a0f689686bb"


def guest(directory, revision, log, kind):
    directory.mkdir()
    (directory / "program.json").write_text(json.dumps({"mem_conf": rv.MC}))
    if kind == "dense-mul":
        shutil.copyfile(ROOT / "tests/fixtures/benchmarks/dense-mul.elf", directory / "program.elf")
        return DENSE_MULS
    if kind == "mul-chain":
        if log != 23:
            raise ValueError("the mul-chain ELF runs 2^23 - 8 instructions")
        shutil.copyfile(ROOT / "tests/fixtures/benchmarks/mul-chain.elf", directory / "program.elf")
        return MUL_INSTRUCTIONS

    multiply = kind == "mul"
    # Use the same halt convention as this revision's own small test ELFs.
    fixture = f"{revision}:crates/composition/src/zkvm/prover/testkit.rs"
    if subprocess.run(["git", "cat-file", "-e", fixture], cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
        fixture = f"{revision}:crates/magnetar/src/zkvm/prover/testkit.rs"
    gen = subprocess.check_output(
        ["git", "show", fixture],
        cwd=ROOT, text=True,
    )
    halt = next(line for line in gen.splitlines() if "pub const HALT: u32 =" in line)
    # Reserve space for setup and exit. Fill the last partial loop with ADDI.
    target = (1 << log) - 8
    iterations = (target - 20) // 64
    a = rv.Asm(rv.RAM)
    a.li("t0", iterations)
    a.li("t1", 3)
    a.li("t2", 5)
    setup = a.size() // 4
    a.label("loop")
    # One MUL or ADD in the same slot. Both produce live operands for the next iteration.
    a.r(int(multiply), rv.R["t2"], rv.R["t1"], 0, rv.R["t1"], 0x33)
    for _ in range(61):
        a.addi("t1", "t1", 1)
    a.addi("t0", "t0", -1)
    a.b_label(1, "t0", "zero", "loop")

    end = rv.Asm(rv.RAM)
    if "JOLT_SUCCESS_WORD" in halt:
        end.w(0x305B)
    elif "0x0000_006f" in halt:
        rv.finish(end, rv.layout(rv.MC, 0))
    else:
        raise ValueError(f"unsupported halt instruction: {halt}")
    for _ in range(target - setup - 64 * iterations - end.size() // 4):
        a.addi("t1", "t1", 1)
    code = a.bytes() + end.bytes()
    (directory / "program.elf").write_bytes(rv.elf([(".text", "progbits", rv.RAM, code, 6)], rv.RAM))
    return iterations if multiply else 0


def bitz_samples(stderr):
    if "bench_bitz ready" not in stderr.splitlines():
        raise ValueError("missing BitZ instrumentation")
    sites = []
    for line in stderr.splitlines():
        if not line.startswith("bench_bitz ") or line == "bench_bitz ready":
            continue
        fields = dict(item.split("=", 1) for item in line.split()[1:])
        bits, tag, nonce, ns = (int(fields[k]) for k in ("bits", "tag", "nonce", "ns"))
        if not (1 <= bits <= 57 and 0 <= tag < 2**64 and 0 <= nonce < 2**(bits + 7) and ns > 0):
            raise ValueError("invalid BitZ search")
        sites.append(dict(bits=bits, tag=tag, nonce=nonce, ns=ns))
    return sorted(sites, key=lambda x: (x["bits"], x["tag"], x["nonce"]))


def replay_key(sites):
    return ",".join(f"{s['bits']}:{s['tag']}:{s['nonce']}" for s in sites)


def benchmark_env(replay):
    env = os.environ.copy()
    env.pop("BENCH_BITZ_REPLAY", None)
    if replay:
        env["BENCH_BITZ_REPLAY"] = replay_key(replay)
    return env


def run(binary, directory, backend, log, kind, expected_m, replay=None):
    report = directory / "report.jsonl"
    report.unlink(missing_ok=True)
    env = dict(benchmark_env(replay), MAGNETAR_PCS=backend, CORPUS_BENCH_RSS="1", CORPUS_MANIFEST=str(directory / "manifest"),
               CORPUS_SCRATCH=str(directory / "scratch"), CORPUS_OUT=str(report), CORPUS_RELEASE_CPU="1")
    if backend == "akita":
        # Reuse the schedule across repetitions, keeping target and PR catalogs separate.
        env["BINARY_SOURCE_CATALOG_CACHE"] = str(directory)
    command = [binary, "--ignored", "--exact", "corpus", "--nocapture"]
    notes = []
    with subprocess.Popen(command, env=env, stderr=subprocess.PIPE, text=True) as proc:
        for line in proc.stderr:
            sys.stderr.write(line)
            if line.startswith("bench_bitz "):
                notes.append(line)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
    doc = json.loads(report.read_text())
    proof = doc["i1"]
    if proof["verdict"] != "proved":
        raise RuntimeError(proof)
    if not (proof["outputs_match_tracer"] and proof["steps_match_tracer"] and doc["tracer"]["halted"]
            and not doc["tracer"]["panic"] and proof["steps"] == (DENSE_STEPS if kind == "dense-mul" else (1 << log) - 8)
            and doc["backend"] == CORPUS_BACKENDS[backend]):
        raise ValueError(f"unexpected benchmark shape: {doc}")
    if kind == "dense-mul" and (doc["elf_sha256"] != DENSE_SHA256 or proof["lp"] != 0):
        raise ValueError("expected the unpaired dense MUL chain")
    if kind == "mul-chain":
        # Paired MUL/MULHU cycles do not appear in the single M table.
        if (doc["elf_sha256"] != MUL_CHAIN_SHA256 or proof["n"] != log
                or proof["lp"] != 1 + (expected_m // 2 - 1).bit_length()
                or proof["m_rows"] != proof["m_padding_rows"]):
            raise ValueError("unexpected mul-chain ELF")
    elif proof["n"] != log or proof["m_rows"] - proof["m_padding_rows"] != expected_m:
        raise ValueError(f"unexpected benchmark shape: {doc}")
    sample = {key: proof[key] for key in ("n", "steps", "prove_ms", "verify_ms", "proof_bytes", "prove_peak_bytes", "verify_peak_bytes", "narg_sha256")}
    sample["bitz"] = bitz_samples("".join(notes))
    return sample


KECCAK_DIGEST = "6ed92a5e3701e54426c58d4c47e8178da54b71ce9ca40b029c5f6efecb49300e"
KECCAK_INPUTS = "81c682b6c487f3b69d06daed4c4b8df8d31f63048dbdfd6bc37a5e52cfb00d06"


def v17_guest(directory):
    # Generate public test records before either timer starts. Pin the complete batch.
    sys.path.insert(0, str(ROOT / "tools/fixture-guests/mldsa-linked"))
    import fresh
    scheme, count = LINKED[V17]
    records = fresh.generate(directory / "gen", scheme, count)
    digest = fresh.build(directory, scheme, count, records)
    if digest != "dfc952cb58859d8818189724e3ecc45a8aea3b15c511d7102834744693b04928":
        raise ValueError("V17 benchmark records changed")
    fixture = directory / "fixture"
    fixture.mkdir()
    (fixture / "input.bin").touch()
    for name in ("trusted_advice.bin", "untrusted_advice.bin"):
        (directory / name).rename(fixture / name)
    # The guest checks each verdict and outputs success followed by the live count.
    expected = (1).to_bytes(8, "little") + count.to_bytes(8, "little")
    return [directory, str(count), "--linked"], expected.hex(), {
        "count": str(count), "set": str(scheme), "message_bytes": "512",
    }


def application(directory, kind):
    """Prepare the same inputs for each binary, including pinned expected outputs."""
    directory.mkdir()
    if kind == "keccak":
        generate_keccak(directory, KECCAK_CALLS)
        return [directory, str(KECCAK_CALLS), "--checked-stores"], KECCAK_DIGEST, {
            "calls": str(KECCAK_CALLS), "digest": KECCAK_DIGEST, "inputs_sha3_256": KECCAK_INPUTS,
        }
    if kind == V17:
        return v17_guest(directory)
    if kind in LINKED:
        scheme, count = LINKED[kind]
        prefix = "mldsa-linked" if scheme == 44 else "mldsa87-linked"
        guest = ROOT / f"tests/fixtures/{prefix}-guests/{prefix}-{count}"
        expected = json.loads((guest / "fixture/expected.json").read_text())
        metadata = json.loads((guest / "program.json").read_text())["mldsa_linked"]
        if expected["n"] != count or expected["valid_count"] != count:
            raise ValueError("expected an all-valid linked signature fixture")
        if kind in LINKED_R1:
            # Declare r1 in a copy; the checked-in fixture stays the shipped lane.
            copy = directory / "guest"
            shutil.copytree(guest, copy)
            program = json.loads((copy / "program.json").read_text())
            program["mldsa_lane"]["bitz_r1"] = LINKED_R1[kind]
            (copy / "program.json").write_text(json.dumps(program))
            guest = copy
        return [guest, str(count), "--linked"], expected["outputs_hex"], {
            "count": str(count), "set": str(scheme), "message_bytes": "0",
            "steps": str(metadata["riscv_instructions"]),
        }
    guest = ROOT / "tests/fixtures/reth-mainnet"
    block_dir = guest / kind.removeprefix("reth-")
    block = json.loads((block_dir / "block.json").read_text())
    if kind != f"reth-{block['block_number']}":
        raise ValueError("unexpected Reth block")
    for path, key in ((guest / "program.elf", "elf_sha256"), (block_dir / "input.bin", "input_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != block[key]:
            raise ValueError(f"changed Reth fixture: {path}")
    output = "".join(block[k].removeprefix("0x") for k in ("block_hash", "state_root", "receipts_root"))
    return [guest, block_dir, "--reth"], output, {
        "steps": str(block["guest_steps"]), "active_rows": str(block["cycles_to_halt"]),
    }


def phase_times(stderr):
    # A block can use both single and paired products. Sum repeated spans
    # with the exact name, excluding nested timers such as mul.bitz.fold.
    times = {}
    for phase, seconds in re.findall(r"^phase=(\S+) secs=([0-9.]+)\b", stderr, re.MULTILINE):
        if phase in PHASES:
            times[phase] = times.get(phase, 0) + 1000 * float(seconds)
    return times


def run_application(binary, directory, args, prepared, replay=None):
    command, expected, checks = prepared
    proof = directory / "guest.proof"
    proof.unlink(missing_ok=True)
    env = dict(benchmark_env(replay), MAGNETAR_BENCH_PROOF_OUT=str(proof), MAGNETAR_PCS=args.backend)
    if args.backend == "akita":
        env["BINARY_SOURCE_CATALOG_CACHE"] = str(directory)
    if args.kind.startswith("reth-"):
        env["MAGNETAR_TIMING"] = "1"
    if sys.platform == "linux":
        env["MAGNETAR_BENCH_RSS"] = "1"
    run = subprocess.run([binary, *command], env=env, capture_output=True, text=True)
    # The general PoW throughput note assumes a search stopped at the recorded nonce.
    if not replay or run.returncode:
        sys.stderr.write(run.stderr)
    run.check_returncode()
    fields = dict(item.split("=", 1) for item in run.stdout.strip().splitlines()[-1].split())
    if fields["backend"] != CORPUS_BACKENDS[args.backend] or any(fields[k] != v for k, v in checks.items()):
        raise ValueError(f"unexpected backend or workload: {fields}")
    actual = bytes.fromhex(fields["outputs"])
    # The guest output buffer can have trailing zero bytes after the encoded result.
    if actual != bytes.fromhex(expected).ljust(len(actual), b"\0"):
        raise ValueError(f"incorrect {args.kind} guest output")
    rows = int(fields["active_rows"])
    padded = int(fields["padded_rows"])
    # The linked verifier sets a minimum CPU log of 17 for this lane.
    cpu_log = (rows - 1).bit_length()
    if args.kind == V17:
        cpu_log = max(17, cpu_log)
    if not (0 < rows and padded == 1 << cpu_log == 1 << args.log and proof.stat().st_size == int(fields["proof_bytes"]) > 0):
        raise ValueError(f"unexpected proof geometry or length: {fields}")
    sample = dict(bitz=bitz_samples(run.stderr), steps=int(fields["steps"]), active_rows=rows, n=args.log,
                  prove_ms=1000 * float(fields["prove_s"]), verify_ms=1000 * float(fields["verify_s"]),
                  end_to_end_ms=1000 * float(fields["end_to_end_s"]), proof_bytes=proof.stat().st_size,
                  narg_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())
    if "MAGNETAR_BENCH_RSS" in env:
        for key, _ in RSS:
            value = int(fields.get(key, 0))
            if not 0 < value < 2**63:
                raise ValueError(f"missing or invalid {key}")
            sample[key] = value
    if args.kind.startswith("reth-"):
        sample.update({k: int(fields[k]) for k in PROFILE})
        sample["phases_ms"] = phase_times(run.stderr)
        if not all(sample[k] > 0 for k in ("loads", "stores", "branches", "mul", "div_rem")):
            raise ValueError("Reth block did not exercise the expected CPU, RAM, and M operations")
    if args.kind == "keccak":
        sample["calls"] = KECCAK_CALLS
    if args.kind in LINKED:
        sample["set"], sample["count"] = LINKED[args.kind]
        # The prime lane's BitZ r1 as the driver ran it. A driver from before V19 prints none and runs the shipped 17.
        sample["bitz_r1"] = int(fields.get("bitz_r1", 17))
    return sample


def compare(args, work):
    results = {}
    prepared = {}
    for label, revision in (("base", args.base), ("head", args.head)):
        directory = work / label
        item = dict(sha=revision, samples=[])
        results[label] = item
        if (args.log, args.kind) in APPLICATIONS:
            prepared[label] = application(directory, args.kind)
        else:
            item["mul_cycles"] = guest(directory, revision, args.log, args.kind)
            (directory / "manifest").write_text(f"bench\t{directory}\n")

    def measure(label, replay=None):
        binary = args.base_bin if label == "base" else args.head_bin
        if label in prepared:
            return run_application(binary, work / label, args, prepared[label], replay)
        return run(binary, work / label, args.backend, args.log, args.kind, results[label]["mul_cycles"], replay)

    # Keep the original measurements independent of the fixed-work runs.
    order = [(i, label) for i in range(args.repeats)
             for label in (("base", "head") if i % 2 == 0 else ("head", "base"))]
    for _, label in order:
        samples = results[label]["samples"]
        sample = measure(label)
        if samples and sample["narg_sha256"] != samples[0]["narg_sha256"]:
            raise ValueError(f"{label}: proof bytes changed between repetitions")
        samples.append(sample)
    for i, label in order:
        sample = results[label]["samples"][i]
        sites = sample["bitz"]
        fixed = measure(label, sites) if sites else sample
        if (fixed["narg_sha256"] != sample["narg_sha256"]
                or replay_key(fixed["bitz"]) != replay_key(sites)):
            raise ValueError(f"{label}: normalized run changed proof or BitZ nonces")
        sample.update(normalized_prove_ms=fixed["prove_ms"],
                      bitz_grind_ms=sum(s["ns"] for s in sites) / 1e6,
                      bitz_attempts=sum(s["nonce"] + 1 for s in sites),
                      bitz_expected_attempts=sum(1 << s["bits"] for s in sites),
                      bitz_expected_ms=sum(s["ns"] for s in fixed["bitz"]) / 1e6)
    if args.kind in LINKED_R1:
        # The head must run the declared r1; a base without V19 ignores the field and runs 17.
        ran = {s["bitz_r1"] for s in results["head"]["samples"]}
        if ran != {LINKED_R1[args.kind]}:
            raise ValueError(f"head ran BitZ r1 {sorted(ran)}, not the declared {LINKED_R1[args.kind]}")
    return dict(backend=args.backend, log=args.log, guest=args.kind, **results)


GRIND = (("normalized_prove_ms", "Normalized prove (ms)"), ("bitz_grind_ms", "BitZ grind (ms)"),
         ("bitz_attempts", "BitZ nonce attempts"), ("bitz_expected_attempts", "Expected attempts"),
         ("bitz_expected_ms", "Expected-work grind (ms)"))


def comparison(result, metrics):
    lines = ["| Metric | Target | PR | Change |", "|---|---:|---:|---:|"]
    for key, name in metrics:
        base, head = (statistics.median(s[key] for s in result[v]["samples"]) for v in ("base", "head"))
        delta = f"{(head / base - 1) * 100:+.1f}%" if base else "—"
        lines.append(f"| {name} | {base:,} | {head:,} | {delta} |")
    return lines


def summary(result):
    if (result["log"], result["guest"]) in APPLICATIONS:
        lines = [f"### {result['backend']} · {result['guest']} · 2^{result['log']}", "",
                 "| Revision | Active CPU rows | Prove (ms) | Verify (ms) | End to end (ms) | Proof bytes |",
                 "|---|---:|---:|---:|---:|---:|"]
        for side in ("base", "head"):
            def med(key):
                return statistics.median(x[key] for x in result[side]["samples"])
            lines.append(f"| {side} | {med('active_rows'):,} | {med('prove_ms'):,.1f} | "
                         f"{med('verify_ms'):,.2f} | {med('end_to_end_ms'):,.1f} | {med('proof_bytes'):,} |")
        lines.extend(("", *comparison(result, GRIND)))
        if "prove_peak_bytes" in result["head"]["samples"][0]:
            lines.extend(("", *comparison(result, RSS)))
        return "\n".join(lines) + "\n"
    lines = [f"### {result['backend']} · {result['guest']} · 2^{result['log']}",
             "", f"{result['head']['samples'][0]['steps']:,} guest steps, "
             f"{result['head']['mul_cycles']:,} multiplications. Median of "
             f"{len(result['head']['samples'])} verified proofs per revision.", ""]
    lines.extend(comparison(result, (("prove_ms", "Prove (ms)"), *GRIND, ("verify_ms", "Verify (ms)"),
                                     ("proof_bytes", "Proof (bytes)"), *RSS)))
    if result["guest"] == "mul-chain":
        base_n, head_n = (result[side]["samples"][0]["n"] for side in ("base", "head"))
        lines.extend(("", f"Padded proof rows were 2^{base_n} on the target and 2^{head_n} on the PR."))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "head", "base-bin", "head-bin"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--log", type=int, required=True)
    parser.add_argument("--backend", choices=CORPUS_BACKENDS, required=True)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 10), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.log, args.kind) not in SYNTHETIC + APPLICATIONS:
        parser.error("unsupported workload and padded CPU log")
    with tempfile.TemporaryDirectory() as tmp:
        result = compare(args, Path(tmp).resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(summary(result))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary(result))
