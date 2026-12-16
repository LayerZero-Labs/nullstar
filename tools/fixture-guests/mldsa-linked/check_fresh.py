"""Exercise the fresh-key benchmark with the checked-in 512-byte fixtures."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from fresh import HERE, SIZES, STRIDE, build, partitions


def check(binary, directory, scheme):
    stem = "mldsa-linked" if scheme == 44 else "mldsa87-linked"
    fixture = HERE.parents[2] / f"tests/fixtures/{stem}-guests/{stem}-m512-4/fixture"
    records = (fixture / "trusted_advice.bin").read_bytes()
    expected = build(directory, scheme, 3, records[:3 * STRIDE])
    cmd = [binary, directory, "3"]
    sample = json.loads(subprocess.check_output(cmd).splitlines()[-1])
    if (sample["live"], sample["slots"], sample["set"], sample["records_sha256"]) != (3, 4, scheme, expected):
        raise AssertionError("unexpected padded batch")

    data = directory / "live.bin"
    data.write_bytes(records[:3 * STRIDE])
    derive = [binary, "--public-work-only", str(scheme), data]
    work = json.loads(subprocess.check_output(derive).splitlines()[-1])
    if work["permutations"] != 3 * {44: 97, 87: 307}[scheme] or "proof_bytes" in work:
        raise AssertionError("incorrect public work")
    changed = bytearray(data.read_bytes())
    changed[sum(SIZES[scheme]) + 128] ^= 1  # message no longer agrees with mu
    data.write_bytes(changed)
    if subprocess.run(derive, capture_output=True).returncode == 0:
        raise AssertionError("public-input check accepted a changed message")

    def reject(message):
        result = subprocess.run(cmd, capture_output=True)
        if not result.returncode or message not in result.stderr:
            raise AssertionError((message, result.stderr))

    trusted = directory / "trusted_advice.bin"
    verdicts = directory / "untrusted_advice.bin"
    live = (1).to_bytes(8, "little")
    zero = bytes(8)
    # Move a valid signature into the reserved tail. The sum of verdicts is unchanged.
    trusted.write_bytes(records[:2 * STRIDE] + bytes(STRIDE) + records[3 * STRIDE:])
    verdicts.write_bytes(live * 2 + zero + live)
    reject(b"bad signature or nonzero padding verdict")
    verdicts.write_bytes(live * 3 + zero)
    reject(b"verdicts of trusted advice")
    # The circuit permits repeated keys. The workload intentionally excludes them.
    trusted.write_bytes(records[:STRIDE] * 3 + bytes(STRIDE))
    reject(b"repeated ML-DSA matrix seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    if list(partitions(1280)) != [(0, 1024), (1024, 256)]:
        raise AssertionError("wrong partition control")
    with tempfile.TemporaryDirectory() as tmp:
        for scheme in (44, 87):
            check(args.binary.resolve(), Path(tmp), scheme)
    print("Both sets passed fresh-key, padding, and forged verdict checks.")
