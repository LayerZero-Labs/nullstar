"""Differential and negative tests for the SLH guest and its proof."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from build import build
from oracle import RECORD, verify


def check(binary, records, shake_blocks=False):
    flags = ["--shake"] if shake_blocks else []
    first, second = records[:RECORD], records[RECORD:2 * RECORD]
    if len(second) != RECORD or first[:32] == second[:32]:
        raise ValueError("supply at least two distinct OpenSSL records")
    with tempfile.TemporaryDirectory() as scratch:
        guest = Path(scratch)
        build(guest, first + second, shake_blocks=shake_blocks)
        expected = [verify(r) for r in (first, second)]
        if not all(ok for ok, _ in expected):
            raise ValueError("bad OpenSSL fixture")
        proof = json.loads(subprocess.check_output([binary, guest, *flags, "--test-binding"]).splitlines()[-1])
        if (proof["count"] != 2 or proof["calls"] != sum(n for _, n in expected)
                or proof["m_table_log"] != 0 or not proof["keccak_proof_bytes"]):
            raise AssertionError("wrong batch shape or unused accelerator")

        # PK.seed, PK.root, first/last message byte, R, FORS secret/path, first
        # WOTS+ element, first XMSS path, and the last node of the top layer.
        cases = [first]
        for i in (0, 16, 32, 543, 544, 560, 576, 3472, 4032, RECORD - 1):
            bad = bytearray(second)
            bad[i] ^= 1
            cases.append(bytes(bad))
        cases += [first[:544] + second[544:], second]
        expected = [verify(r) for r in cases]
        verdicts = [int(ok) for ok, _ in expected]
        if verdicts != [1] + [0] * (len(cases) - 2) + [1]:
            raise AssertionError("mutation not detected by oracle")
        build(guest, b"".join(cases), shake_blocks=shake_blocks)
        trace = json.loads(subprocess.check_output([binary, guest, *flags, "--trace-only"]).splitlines()[-1])
        if trace["verdicts"] != verdicts or trace["calls"] != sum(n for _, n in expected):
            raise AssertionError("guest and oracle disagree")
        bad = subprocess.run([binary, guest, *flags], capture_output=True)
        if not bad.returncode or b"failed guest verification" not in bad.stderr:
            raise AssertionError("the benchmark must reject a batch containing a bad signature")

        advice = guest / "trusted_advice.bin"
        advice.write_bytes(advice.read_bytes()[:-1])
        bad = subprocess.run([binary, guest, *flags], capture_output=True)
        if not bad.returncode or b"8400-byte record" not in bad.stderr:
            raise AssertionError("the benchmark must reject partial records")

        fixtures = Path(__file__).resolve().parents[3] / "tests/fixtures"
        for stem, expected_set in (("mldsa-linked", 44), ("mldsa87-linked", 87)):
            build(guest, first, fixtures / f"{stem}-guests/{stem}-m512-1", shake_blocks)
            proof = json.loads(subprocess.check_output([binary, guest, *flags, "--test-binding"]).splitlines()[-1])
            if (proof["ml_dsa"]["set"] != expected_set or proof["ml_dsa"]["count"] != 1
                    or proof["count"] != 1 or proof["calls"] != verify(first)[1]):
                raise AssertionError("incorrect mixed proof")
            (guest / "untrusted_advice.bin").write_bytes(bytes(8))
            bad = subprocess.run([binary, guest, *flags, "--trace-only"], capture_output=True)
            if not bad.returncode or b"verdicts of trusted advice" not in bad.stderr:
                raise AssertionError("accepted an incorrect ML-DSA verdict")
    print("SLH-DSA and mixed proofs, commitment, verdict, corruption and length checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--shake-blocks", action="store_true")
    args = parser.parse_args()
    check(args.binary.resolve(), args.records.read_bytes(), args.shake_blocks)
