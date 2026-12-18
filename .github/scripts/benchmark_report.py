"""Publish numeric comparisons for the current PR and target commits."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess

from benchmark_cases import (APPLICATIONS, BACKENDS, DENSE_STEPS, KECCAK_CALLS,
                             LINKED, LINKED_R1, V17, PHASES, PROFILE, RETH, SYNTHETIC)

MARKER = "<!-- trace-benchmarks-v1 -->"
TIMES = (("prove_ms", "Prove ms", 1, 1), ("normalized_prove_ms", "Normalized prove ms", 1, 1),
         ("verify_ms", "Verify ms", 1, 2))
GRIND = (("bitz_grind_ms", "Grind ms", 1, 2), ("bitz_attempts", "Nonce attempts", 1, 0),
         ("bitz_expected_attempts", "Expected attempts", 1, 0), ("bitz_expected_ms", "Fixed-work grind ms", 1, 2))
PROOF = ("proof_bytes", "Proof bytes", 1, 0)
RSS = (("prove_peak_bytes", "Prover MiB", 2**20, 1), ("verify_peak_bytes", "Verifier MiB", 2**20, 1))
TOTAL = ("end_to_end_ms", "End to end ms", 1, 1)


def read_case(directory, base, head, log, backend, kind):
    # Fork artifacts are untrusted. Only render bounded numbers and names from our own case list.
    path = directory / f"trace-result-{log}-{backend}-{kind}" / "benchmark.json"
    data = json.loads(path.read_text())
    if (data["log"], data["backend"], data["guest"]) != (log, backend, kind):
        raise ValueError(f"{path}: wrong case")
    for side, sha in (("base", base), ("head", head)):
        samples = data[side]["samples"]
        if data[side]["sha"] != sha or len(samples) != 3:
            raise ValueError(f"{path}: wrong revision or sample count")
        for s in samples:
            if s["n"] != log or type(s["steps"]) is not int or not 0 < s["steps"] <= 1 << log:
                raise ValueError(f"{path}: invalid trace shape")
            if (log, kind) in SYNTHETIC:
                if s["steps"] != (DENSE_STEPS if kind == "dense-mul" else (1 << log) - 8):
                    raise ValueError(f"{path}: wrong synthetic workload")
                continue
            if (type(s["active_rows"]) is not int or not s["steps"] <= s["active_rows"]
                    or max(17 if kind == V17 else 0, (s["active_rows"] - 1).bit_length()) != log):
                raise ValueError(f"{path}: invalid active rows")
            if kind == "keccak" and s["calls"] != KECCAK_CALLS:
                raise ValueError(f"{path}: wrong Keccak chain length")
            if kind in LINKED and s.get("bitz_r1", 17) not in range(12, 21):
                raise ValueError(f"{path}: invalid BitZ r1")
            if kind in LINKED and (s["set"], s["count"]) != LINKED[kind]:
                raise ValueError(f"{path}: wrong ML-DSA batch")
            if kind.startswith("reth-"):
                if (any(type(s[k]) is not int or not 0 <= s[k] <= s["active_rows"] for k in PROFILE)
                        or not all(s[k] for k in ("loads", "stores", "branches", "mul", "div_rem"))
                        or s["paired_cycles"] > s["mul"] or s["paired_cycles"] % 2
                        or s["mul"] + s["div_rem"] > s["active_rows"]):
                    raise ValueError(f"{path}: invalid Reth profile")
    return data


def metric(data, key, divisor, precision):
    def median(side):
        if key == "per_signature_ms":
            nums = [s["prove_ms"] / s["count"] for s in data[side]["samples"]]
        elif key in PHASES:
            nums = [s["phases_ms"].get(key) for s in data[side]["samples"]]
            if None in nums:
                return None
        else:
            nums = [s[key] for s in data[side]["samples"]]
        types = (int, float) if key.endswith("_ms") or key in PHASES else (int,)
        allow_zero = key in {m[0] for m in GRIND}
        if any(type(n) not in types or not 0 <= n < 2**63 or (not allow_zero and n == 0) for n in nums):
            raise ValueError(f"invalid {key}")
        return statistics.median(nums) / divisor
    before, after = median("base"), median("head")
    if before is None or after is None:
        return "—"
    delta = f" ({100*(after/before-1):+.1f}%)" if before else ""
    return f"{before:,.{precision}f} → {after:,.{precision}f}{delta}"


def table(lines, results, cases, metrics):
    lines.extend(("", "| Workload | CPU rows | Backend | " + " | ".join(m[1] for m in metrics) + " |",
                  "|---|---:|---|" + "---:|" * len(metrics)))
    for log, kind in cases:
        label = kind.upper()
        if kind.startswith("reth-"):
            label = f"Block {int(kind.split('-')[1]):,}"
        elif kind in LINKED:
            scheme, count = LINKED[kind]
            label = f"ML-DSA-{scheme} × {count}" + (" (V17)" if kind == V17 else "")
        elif kind == "keccak":
            label = f"Keccak-256 × {KECCAK_CALLS:,}"
        for backend, name in BACKENDS.items():
            data = results[log, kind, backend]
            row = label
            if kind in LINKED_R1:
                # The r1 each side ran: a base without V19 ignores the declaration and runs the shipped 17.
                base_r1, head_r1 = (data[side]["samples"][0].get("bitz_r1", 17) for side in ("base", "head"))
                row += f", r₁ = {head_r1}" if base_r1 == head_r1 else f", r₁ = {base_r1} → {head_r1}"
            cells = [metric(data, key, divisor, precision) for key, _, divisor, precision in metrics]
            lines.append(f"| {row} | 2^{log} | {name} | " + " | ".join(cells) + " |")


def render(directory, base, head):
    results = {(log, kind, b): read_case(directory, base, head, log, b, kind)
               for log, kind in APPLICATIONS + SYNTHETIC for b in BACKENDS}
    lines = [MARKER, "### Trace benchmarks", "",
             f"Target `{base[:12]}` → PR `{head[:12]}`. Medians of three verified proofs per revision. "
             "Each case runs both revisions on one `GitHubRunner-Large-Public` machine, alternating order.",
             "CPU rows include padding. End to end includes guest assembly, key setup, proving and verification. "
             "Ligerito uses Flock Fast for Keccak and Slim elsewhere.",
             "", "**Normalized prove** measures a separate run with 2^b candidates per b-bit BitZ search. "
             "It reuses the verified nonce, preserves parallel execution and checks for identical proof bytes. "
             "Cases without a search use the raw time. Other metrics use the original runs.",
             "", "#### Ethereum mainnet · Reth", "",
             "The guest checks the block hash, state root and receipts root. Counts below are from active PR rows. "
             "Paired products each consume two multiply instructions.", "",
             "| Block | Active rows | Loads | Stores | Branches | Multiplies | Paired products | DIV / REM |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for log, number in RETH:
        profiles = [s for b in BACKENDS for s in results[log, f"reth-{number}", b]["head"]["samples"]]
        row = profiles[0]
        if any(s[k] != row[k] for s in profiles for k in ("active_rows", *PROFILE)):
            raise ValueError(f"inconsistent execution profiles for block {number}")
        lines.append(f"| {number:,} | {row['active_rows']:,} | {row['loads']:,} | {row['stores']:,} | "
                     f"{row['branches']:,} | {row['mul']:,} | {row['paired_cycles']//2:,} | {row['div_rem']:,} |")
    blocks = [(log, f"reth-{n}") for log, n in RETH]
    table(lines, results, blocks, (*TIMES, TOTAL, PROOF))
    lines.extend(("", "<details>", "<summary>Ethereum peak RSS in MiB</summary>", "",
                  "Each phase measures process memory separately. Before verification the driver releases the "
                  "prover key and witness and resets the peak. End-to-end timing excludes this cleanup."))
    table(lines, results, blocks, RSS)
    lines.extend(("", "</details>"))
    lines.extend(("", "<details>", "<summary>Ethereum prover phase timings in ms</summary>", "",
                  "Repeated spans are summed per proof before taking medians. Phases can overlap. "
                  "A dash means a timer was unavailable."))
    table(lines, results, blocks, [(name, title, 1, 1) for name, title in PHASES.items()])
    lines.extend(("", "</details>"))
    lines.extend(("", "#### Linked ML-DSA batches", "",
                  "V17 hashes 512-byte messages in the lane. The other guests hash them in the VM. Both revisions use Flock Fast for Ligerito application rows."))
    table(lines, results, [(log, k) for log, k in APPLICATIONS if k in LINKED],
          (*TIMES, ("per_signature_ms", "Prove ms / signature", 1, 2), TOTAL, PROOF, *RSS))
    lines.extend(("", "#### Keccak-256 chain", "", "Dependent calls with checked stores and full guest verification."))
    table(lines, results, [(log, k) for log, k in APPLICATIONS if k == "keccak"], (*TIMES, TOTAL, PROOF, *RSS))
    lines.extend(("", "<details>", "<summary>Arithmetic benchmarks and peak memory</summary>", "",
                  "DENSE-MUL executes 8,388,608 dependent MULs in 8,519,712 steps. MUL-CHAIN checks both halves "
                  "of each product. MUL uses one multiply per 64 loop instructions. "
                  "Peak RSS is measured separately for proving and verification, releasing the prover key and witness before verification."))
    table(lines, results, SYNTHETIC, (*TIMES, PROOF, *RSS))
    lines.extend(("", "</details>", "", "<details>", "<summary>BitZ grinding and nonce counts</summary>", "",
                  "Each proof sums the search times and logical attempts (least nonce + 1) across BitZ sites. "
                  "Speculative parallel work can exceed this count. Grind time can overlap other prover work. "
                  "Fixed-work grind time comes from the normalized run."))
    table(lines, results, APPLICATIONS + SYNTHETIC, GRIND)
    run = os.environ.get("BENCHMARK_RUN_ID", os.environ["GITHUB_RUN_ID"])
    lines.extend(("", "</details>", "", f"[Run and raw samples](https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run})"))
    return "\n".join(lines)


def api(endpoint, *opts, body=None):
    command = ["gh", "api", endpoint, *opts]
    if body is not None:
        command.extend(("--input", "-"))
    out = subprocess.check_output(command, input=json.dumps(body) if body is not None else None, text=True)
    return json.loads(out)


def post(number, directory):
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = api(f"repos/{repo}/pulls/{number}")
    revisions = (pr["base"]["sha"], pr["head"]["sha"])
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
        event_pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
        run_revisions = (event_pr["base"]["sha"], event_pr["head"]["sha"])
        if run_revisions != revisions:
            print(f"PR #{number} changed since this benchmark run. Skipping its superseded comparison.")
            return
    body = render(directory, *revisions)
    endpoint = f"repos/{repo}/issues/{number}/comments"
    pages = api(endpoint + "?per_page=100", "--paginate", "--slurp")
    existing = next((c for page in pages for c in page if c["user"]["login"] == "github-actions[bot]"
                     and c["body"].startswith(MARKER)), None)
    if existing:
        api(f"repos/{repo}/issues/comments/{existing['id']}", "-X", "PATCH", body={"body":body})
    else:
        api(endpoint, "-X", "POST", body={"body":body})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pr", type=int)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    post(args.pr, args.directory)
