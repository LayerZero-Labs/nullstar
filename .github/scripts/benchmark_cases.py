"""The PR benchmark matrix and the allowlist used when rendering fork artifacts."""
import argparse
import json

BACKENDS = {"whir": "WHIR", "flock": "Ligerito", "akita": "Akita / LaBinius"}
SYNTHETIC = [(log, kind) for log in (17, 20, 25) for kind in ("add", "mul")]
SYNTHETIC += [(23, "mul-chain"), (24, "dense-mul")]
DENSE_STEPS = 8_519_712
DENSE_MULS = 8_388_608
KECCAK_CALLS = 1 << 17
# Padded CPU log and mainnet block number. The witness and expected roots live with the ELF.
RETH = [(25, 26439257), (26, 26447715), (27, 26442479), (27, 26633558)]
# The linked guests hash 512-byte messages in the VM and verify the batch in the lane.
LINKED = {f"mldsa{scheme}-{count}": (scheme, count)
          for scheme in (44, 87) for count in (4, 128)}
# The same guests declaring BitZ's r1 in their lane (mldsa.md V19): r1 = 12 where V19 recommends it, and r1 = 15 at
# 128 records, where the gain depends on the host and V19 keeps the shipped profile.
# The harness adds "bitz_r1" to a copy of program.json; a target revision without V19 ignores it and runs r1 = 17.
LINKED_R1 = {"mldsa44-4-r12": 12, "mldsa44-128-r15": 15, "mldsa87-4-r12": 12}
LINKED.update({kind: LINKED[kind.rsplit("-r", 1)[0]] for kind in LINKED_R1})
APPLICATIONS = [(log, f"reth-{number}") for log, number in RETH]
APPLICATIONS += [(17 if count == 4 else 22, kind) for kind, (_, count) in LINKED.items()]
V17 = "mldsa87-m512-2048"
LINKED[V17] = (87, 2048)
APPLICATIONS += [(17, V17), (24, "keccak")]
PROFILE = ("loads", "stores", "branches", "mul", "div_rem", "paired_cycles")
PHASES = {"m.router": "M router", "mul.bitz": "MUL BitZ", "mul.fpcheck": "MUL fpcheck",
          "pcs.commit": "PCS commit", "pcs.open": "PCS open"}


def matrix():
    return {"include": [
        dict(log=log, kind=kind, backend=backend, driver=driver)
        for cases, driver in ((APPLICATIONS, "module_bench"), (SYNTHETIC, "corpus"))
        for log, kind in cases for backend in BACKENDS
    ]}


def by_driver(rows):
    """Assign every case to one of the two independent benchmark jobs."""
    groups = {"corpus": {"include": []}, "module_bench": {"include": []}}
    for row in rows:
        driver = row.get("driver")
        if driver not in groups:
            raise ValueError(f"unknown benchmark driver: {driver!r}")
        groups[driver]["include"].append(row)
    for driver, group in groups.items():
        if not group["include"]:
            raise ValueError(f"empty benchmark matrix for {driver}")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--by-driver", action="store_true")
    args = parser.parse_args()
    cases = matrix()
    print(json.dumps(by_driver(cases["include"]) if args.by_driver else cases, separators=(",", ":")))
