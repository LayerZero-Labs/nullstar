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
    def test_driver_matrices(self):
        rows = cases.matrix()["include"]
        groups = cases.by_driver(rows)
        workloads = {"corpus": cases.SYNTHETIC, "module_bench": cases.APPLICATIONS}
        self.assertEqual(set(groups), set(workloads))
        combined = []
        for driver, group in groups.items():
            self.assertEqual(len(group["include"]), len(workloads[driver]) * len(cases.BACKENDS))
            for row in group["include"]:
                self.assertEqual(row["driver"], driver)
                combined.append(row)
        self.assertCountEqual(combined, rows)

    def test_invalid_driver_matrices(self):
        rows = cases.matrix()["include"]
        with self.assertRaisesRegex(ValueError, "unknown benchmark driver"):
            cases.by_driver(rows + [dict(rows[0], driver="new")])
        for driver in ("module_bench", "corpus"):
            with self.assertRaisesRegex(ValueError, f"empty benchmark matrix for {driver}"):
                cases.by_driver([row for row in rows if row["driver"] != driver])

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

    def test_bitz(self):
        ready = "bench_bitz ready\n"
        self.assertEqual(bench.bitz_samples(ready + "note=pow bits=25"), [])
        with self.assertRaises(ValueError):
            bench.bitz_samples("")
        with self.assertRaises(ValueError):
            bench.bitz_samples(ready + "bench_bitz bits=25 tag=1 nonce=-1 ns=5")
        sites = bench.bitz_samples(ready + "bench_bitz bits=25 tag=8 nonce=7 ns=2000000\n"
                                    "bench_bitz bits=24 tag=9 nonce=0 ns=1000000\n")
        self.assertEqual(bench.replay_key(sites), "24:9:0,25:8:7")
        args = SimpleNamespace(base="old", head="new", base_bin="a", head_bin="b", log=17,
                               kind="mldsa44-4", backend="whir", repeats=1)

        def run(binary, directory, args, prepared, replay):
            if binary == "a":
                self.assertIsNone(replay)
                return dict(narg_sha256="a", bitz=[], prove_ms=50)
            if replay:
                self.assertEqual(replay, sites)
                return dict(narg_sha256="b", bitz=[dict(s, ns=4000000) for s in replay], prove_ms=53)
            return dict(narg_sha256="b", bitz=sites, prove_ms=51)

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "run_application", side_effect=run):
            result = bench.compare(args, Path(tmp))
        self.assertEqual(result["base"]["samples"][0]["normalized_prove_ms"], 50)
        row = result["head"]["samples"][0]
        self.assertEqual([row[k] for k, _ in bench.GRIND], [53, 3, 9, 3 << 24, 8])

        def changed(*a):
            return dict(run(*a), narg_sha256="changed") if a[-1] else run(*a)

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "run_application", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed proof"):
                bench.compare(args, Path(tmp))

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
                return subprocess.CompletedProcess(command, 0, line, "bench_bitz ready\n")

            with patch.object(bench.subprocess, "run", side_effect=run):
                sample = bench.run_application("driver", directory, args, prepared)
                self.assertEqual((sample["prove_peak_bytes"], sample["verify_peak_bytes"]), (4 << 20, 1 << 20))
                sample.update(dict.fromkeys((k for k, _ in bench.GRIND), 0), normalized_prove_ms=2000)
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

    def test_linked_r1_declares_bitz_r1_in_a_copy(self):
        for kind, r1 in cases.LINKED_R1.items():
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                command, _, checks = bench.application(Path(tmp) / "app", kind)
                guest = Path(command[0])
                self.assertEqual(guest, Path(tmp) / "app" / "guest")
                self.assertEqual(json.loads((guest / "program.json").read_text())["mldsa_lane"]["bitz_r1"], r1)
                scheme, count = cases.LINKED[kind]
                self.assertEqual((checks["set"], checks["count"]), (str(scheme), str(count)))
                prefix = "mldsa-linked" if scheme == 44 else "mldsa87-linked"
                fixture = bench.ROOT / f"tests/fixtures/{prefix}-guests/{prefix}-{count}/program.json"
                self.assertNotIn("bitz_r1", json.loads(fixture.read_text())["mldsa_lane"], "the fixture stays shipped")
        with tempfile.TemporaryDirectory() as tmp:
            command, _, _ = bench.application(Path(tmp) / "app", "mldsa44-4")
            self.assertNotIn("bitz_r1", json.loads((Path(command[0]) / "program.json").read_text())["mldsa_lane"])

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
                sample.update(normalized_prove_ms=11, bitz_grind_ms=0, bitz_attempts=0,
                              bitz_expected_attempts=0, bitz_expected_ms=0)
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
                if kind in cases.LINKED_R1:
                    # A base without V19 reports no r1 (the shipped 17); the head reports the declared one.
                    data["head"]["samples"] = [dict(sample, bitz_r1=cases.LINKED_R1[kind])] * 3
                (directory / "benchmark.json").write_text(json.dumps(data))
            body = report.render(root, "old", "new")
            for backend in cases.BACKENDS.values():
                self.assertIn(f"ML-DSA-87 × 2048 (V17) | 2^17 | {backend}", body)
                self.assertIn(f"Keccak-256 × 131,072 | 2^24 | {backend}", body)
                self.assertIn(f"ML-DSA-44 × 4, r₁ = 17 → 12 | 2^17 | {backend}", body)
                self.assertIn(f"ML-DSA-44 × 128, r₁ = 17 → 15 | 2^22 | {backend}", body)
                self.assertIn(f"ML-DSA-44 × 4 | 2^17 | {backend}", body)
            self.assertLess(len(body), 65536)
            self.assertIn("Normalized prove ms", body)
            self.assertIn("Nonce attempts", body)
            self.assertIn("0.00 → 0.00 | 0 → 0", body)
            self.assertIn("1.5 → 1.5", body)
            self.assertEqual(body.count("4,096.0 → 3,072.0 (-25.0%) | 256.0 → 384.0 (+50.0%)"),
                             len(cases.RETH) * len(cases.BACKENDS))
            with self.assertRaises(ValueError):
                report.render(root, "old", "superseded")
            log, number = cases.RETH[0]
            path = root / f"trace-result-{log}-akita-reth-{number}" / "benchmark.json"
            data = json.loads(path.read_text())
            for key, invalid in (("bitz_attempts", 1.5), ("bitz_attempts", -1), ("bitz_grind_ms", True),
                                 ("normalized_prove_ms", 0), ("bitz_expected_ms", float("nan"))):
                sample = data["base"]["samples"][0]
                original = sample[key]
                sample[key] = invalid
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, f"invalid {key}"):
                    report.render(root, "old", "new")
                sample[key] = original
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
