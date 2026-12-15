"""Fast checks for the matrix, offline guest preparation, and PR renderer."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import trace_benchmark as bench
import benchmark_cases as cases
import benchmark_report as report
import gen_dense_mul


class BenchmarkTests(unittest.TestCase):
    def test_pinned_guests(self):
        image, steps = gen_dense_mul.generate()
        self.assertEqual((steps, gen_dense_mul.MULTIPLIES), (cases.DENSE_STEPS, cases.DENSE_MULS))
        self.assertEqual(image, (bench.ROOT / "tests/fixtures/benchmarks/dense-mul.elf").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            for log, kind in cases.APPLICATIONS:
                _, expected, fields = bench.application(Path(tmp) / kind, kind)
                self.assertTrue(bytes.fromhex(expected))
                if kind.startswith("reth-"):
                    self.assertEqual(len(bytes.fromhex(expected)), 96)
                    self.assertEqual((int(fields["active_rows"]) - 1).bit_length(), log)

    def test_phase_times(self):
        timings = bench.phase_times("phase=mul.bitz secs=0.125 cpu=1\n"
                                    "phase=mul.bitz.fold secs=0.100\n"
                                    "phase=mul.bitz secs=0.250 cpu=2\n")
        self.assertEqual(timings, {"mul.bitz": 375})

    @patch.dict(os.environ, GITHUB_REPOSITORY="org/repo", GITHUB_RUN_ID="123")
    def test_matrix_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for job in cases.matrix()["include"]:
                log, kind, backend = job["log"], job["kind"], job["backend"]
                application = (log, kind) in cases.APPLICATIONS
                self.assertEqual(job["driver"], "module_bench" if application else "corpus")
                directory = root / f"trace-result-{log}-{backend}-{kind}"
                directory.mkdir()
                steps = cases.DENSE_STEPS if kind == "dense-mul" else (1 << log) - 8
                sample = dict(n=log, steps=steps, active_rows=steps, prove_ms=12, verify_ms=1,
                              end_to_end_ms=15, proof_bytes=23, prove_peak_bytes=100, verify_peak_bytes=50)
                if kind == "keccak":
                    sample["calls"] = cases.KECCAK_CALLS
                if kind in cases.LINKED:
                    sample["set"], sample["count"] = cases.LINKED[kind]
                if kind.startswith("reth-"):
                    sample.update(dict.fromkeys(cases.PROFILE, 2), mul=4, phases_ms={"mul.bitz": 1.5})
                data = dict(log=log, backend=backend, guest=kind,
                            base=dict(sha="old", samples=[sample] * 3),
                            head=dict(sha="new", samples=[sample] * 3))
                (directory / "benchmark.json").write_text(json.dumps(data))
            body = report.render(root, "old", "new")
            for backend in cases.BACKENDS.values():
                self.assertIn(f"Keccak-256 × 100,000 | 2^23 | {backend}", body)
            self.assertLess(len(body), 65536)
            self.assertIn("1.5 → 1.5", body)
            with self.assertRaises(ValueError):
                report.render(root, "old", "superseded")
            log, number = cases.RETH[0]
            path = root / f"trace-result-{log}-akita-reth-{number}" / "benchmark.json"
            data = json.loads(path.read_text())
            data["head"]["samples"][0]["div_rem"] = 0
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid Reth profile"):
                report.render(root, "old", "new")


if __name__ == "__main__":
    unittest.main()
