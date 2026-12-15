"""Fast checks for the matrix, offline guest preparation, and PR renderer."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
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

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(bench.sys, "platform", "linux")
    def test_reth_peak_samples(self):
        log, number = cases.RETH[0]
        args = SimpleNamespace(kind=f"reth-{number}", backend="whir", log=log)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "base"
            prepared = bench.application(directory, args.kind)
            _, expected, checks = prepared
            fields = dict(checks, backend="BinaryWhir", outputs=expected, padded_rows=1 << log,
                          prove_s=2, verify_s=0.02, end_to_end_s=3, proof_bytes=3,
                          prove_peak_bytes=4 << 20, verify_peak_bytes=1 << 20,
                          **dict.fromkeys(cases.PROFILE, 2))

            def run(command, env, **kwargs):
                self.assertEqual(env.get("MAGNETAR_BENCH_RSS"), "1" if bench.sys.platform == "linux" else None)
                Path(env["MAGNETAR_BENCH_PROOF_OUT"]).write_bytes(b"abc")
                line = " ".join(f"{k}={v}" for k, v in fields.items())
                return subprocess.CompletedProcess(command, 0, line, "")

            with patch.object(bench.subprocess, "run", side_effect=run):
                sample = bench.run_application("driver", directory, args, prepared)
                self.assertEqual((sample["prove_peak_bytes"], sample["verify_peak_bytes"]), (4 << 20, 1 << 20))
                result = dict(backend=args.backend, guest=args.kind, log=log,
                              base=dict(samples=[sample]), head=dict(samples=[dict(sample, verify_peak_bytes=2 << 20)]))
                self.assertIn("Verifier peak RSS (bytes) | 1,048,576 | 2,097,152 | +100.0%", bench.summary(result))
                del fields["verify_peak_bytes"]
                with self.assertRaisesRegex(ValueError, "verify_peak_bytes"):
                    bench.run_application("driver", directory, args, prepared)
                del fields["prove_peak_bytes"]
                with patch.object(bench.sys, "platform", "darwin"):
                    local = bench.run_application("driver", directory, args, prepared)
                    self.assertNotIn("prove_peak_bytes", local)
                    self.assertNotIn("verify_peak_bytes", local)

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
                    sample.update(dict.fromkeys(cases.PROFILE, 2), mul=4, phases_ms={"mul.bitz": 1.5},
                                  prove_peak_bytes=4096 << 20, verify_peak_bytes=256 << 20)
                data = dict(log=log, backend=backend, guest=kind,
                            base=dict(sha="old", samples=[sample] * 3),
                            head=dict(sha="new", samples=[sample] * 3))
                if kind.startswith("reth-"):
                    data["head"]["samples"] = [dict(sample, prove_peak_bytes=mib << 20, verify_peak_bytes=384 << 20)
                                               for mib in (3072, 8192, 2048)]
                (directory / "benchmark.json").write_text(json.dumps(data))
            body = report.render(root, "old", "new")
            for backend in cases.BACKENDS.values():
                self.assertIn(f"Keccak-256 × 100,000 | 2^23 | {backend}", body)
            self.assertLess(len(body), 65536)
            self.assertIn("1.5 → 1.5", body)
            self.assertEqual(body.count("4,096.0 → 3,072.0 (-25.0%) | 256.0 → 384.0 (+50.0%)"),
                             len(cases.RETH) * len(cases.BACKENDS))
            with self.assertRaises(ValueError):
                report.render(root, "old", "superseded")
            log, number = cases.RETH[0]
            path = root / f"trace-result-{log}-akita-reth-{number}" / "benchmark.json"
            data = json.loads(path.read_text())
            original = data["base"]["samples"][0]["prove_peak_bytes"]
            for invalid in (True, 0, 2**63, "untrusted"):
                data["base"]["samples"][0]["prove_peak_bytes"] = invalid
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "invalid prove_peak_bytes"):
                    report.render(root, "old", "new")
            data["base"]["samples"][0]["prove_peak_bytes"] = original
            data["head"]["samples"][0]["div_rem"] = 0
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid Reth profile"):
                report.render(root, "old", "new")


if __name__ == "__main__":
    unittest.main()
