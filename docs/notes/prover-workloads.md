# Standalone ML-DSA and Ethereum prover measurements

[SLH-DSA-SHAKE-128s](slh-dsa-128s.md) uses a different guest. The three benchmarks use the same
Nullstar prover at [bb0be46c](https://github.com/LayerZero-Labs/nullstar/commit/bb0be46c6f84e775473678f3abe8e33fe9b084e9)
on a 64 GiB Apple M4 Max, Rust 1.95, Cargo profile `build-fast`. All proofs use the research verifier.
The workloads have separate inputs, outputs and performance targets.

[Raw samples with phase times and proof digests](prover-workloads.csv) ·
[Follow-up with shared prover changes and ordinary guest controls](prover-optimizations.md)

## ML-DSA aggregation

The [fresh-key study](mldsa-fresh-keys.md) measures a single 1,280-signature proof,
compares two smaller proofs of the same records and budgets the work for a 10× increase.
It includes a [comparison with other provers and license record](mldsa-related-work.md).

I built [PR 93's driver](https://github.com/LayerZero-Labs/nullstar/blob/651c818c8019d8aba70a0374dcfc6bff3fafdec0/crates/magnetar/src/bin/module_bench.rs)
against the same prover. The first pass used 16 Rayon workers, eight lane workers and
`MAGNETAR_TIMING=1`. Each ML-DSA row is one verified proof. The
[PR's three-run medians](https://github.com/LayerZero-Labs/nullstar/pull/93#issuecomment-7729422183)
use different machines. For ML-DSA I compared both checked-in `*-linked-128` and `*-linked-m512-128`
fixtures using `GUEST 128 --linked` with Flock Slim. Each pair has byte-identical public keys,
signatures, messages, μ and tr. All four proofs returned the expected count and index digest.

| 128 signatures | Hash location | Active CPU rows | Prove s | Verify ms | End to end s | Proof bytes |
|---|---|---:|---:|---:|---:|---:|
| ML-DSA-44 | Guest, PR 93 | 2,310,323 | 4.58 | 41.57 | 6.30 | 621,497 |
| ML-DSA-44 | Fixed-message lane | 1,810 | 2.50 | 42.56 | 3.98 | 530,524 |
| ML-DSA-87 | Guest, PR 93 | 2,310,323 | 7.34 | 64.10 | 10.76 | 678,438 |
| ML-DSA-87 | Fixed-message lane | 1,810 | 5.89 | 66.70 | 9.39 | 641,315 |

For a fixed 512-byte application, use [V17](../../specs/nullstar/mldsa.md) and keep the PR 93
variable-length cases as controls. The fixed-message circuit spends five more SHAKE blocks inside
the existing [GKR partitions](../../crates/magnetar/src/mldsa/keccak_gkr.rs). ML-DSA-44 uses
104 of 128 covered slots and ML-DSA-87 uses 316 of 320. Neither increases the per-call W width
(256 KiB and 512 KiB respectively). Padded CPU rows drop from 2^22 to the 2^17 minimum. This
explains why the same CPU reduction produces different total speedups across the two sets. In these
runs, prover throughput rose from 28 to 51 signatures/s for ML-DSA-44 and 17 to 22 for ML-DSA-87.

The fixed-message runs still spent 1.48 and 3.50 s outside proving, including witness generation,
setup and verification. Cache the program preprocessing and backend keys by program and parameter
identity for repeat jobs. Measure cold and warm runs separately. The trusted commitment changes
with the signatures. [TrustedCommitment](../../crates/magnetar/src/zkvm/prover/assemble.rs) currently
constructs it once to obtain the encoding and again to produce a consumable precommitment. Time a
single-use path that keeps that first handle before adding a cache. The in-circuit message check is
valid for exactly 512 bytes. Zero-padding a shorter signed message changes the statement.

## Ethereum block proving

These measurements use the unchanged [PR 93 Reth guest and block 26,439,257](https://github.com/LayerZero-Labs/nullstar/tree/651c818c8019d8aba70a0374dcfc6bff3fafdec0/tests/fixtures/reth-mainnet/26439257).
Each run checks the ELF and input hashes, steps, active rows, block hash, state root and receipts
root. This block has 32,932,781 active rows, 2,976,758 multiplies and 101 DIV/REM instructions.
2,868,624 M cycles are paired. The [comparison driver](../../tools/fixture-guests/compare_workloads.py)
reverses the configuration order on the second pass and checks proof identity within each backend.

| Backend | Rayon / lane workers | Prove s, first / second | Mean end to end s | Mean verify ms | Proof bytes |
|---|---:|---:|---:|---:|---:|
| WHIR | 16 / 8 | 29.67 / 31.10 | 33.67 | 46.20 | 672,971 |
| WHIR | 12 / 4 | 30.77 / 31.33 | 34.52 | 46.91 | 672,971 |
| Flock Slim | 16 / 8 | 27.78 / 28.59 | 31.60 | 28.03 | 713,112 |

For this block, **Flock Slim with 16 / 8 workers** had the shortest prove time in both passes.
The mean fell from 30.39 to 28.19 s (7.2%) at the cost of 40,141 extra proof bytes (6.0%).
PCS commitment and opening together averaged 4.68 s versus 6.00 s with WHIR. Changing PCS also
changes the transcript. BitZ grinding averaged 2.33 versus 3.55 s for these particular statements.
Repeating an identical deterministic proof samples host noise but always solves the same grind.
An earlier WHIR run under variable load took 53.66 s with the exact same proof digest. The CSV
labels that run `initial` and the paired experiment uses fresh processes in both directions.

Cutting the worker counts on WHIR increased mean time in BitZ from 8.11 to 11.54 s while total
proving grew by only 0.66 s. The M lane overlaps CPU work. The two settings also changed the
main worker count, so this comparison cannot isolate the effect of lane workers alone.

The second [block, 26,447,715](https://github.com/LayerZero-Labs/nullstar/tree/651c818c8019d8aba70a0374dcfc6bff3fafdec0/tests/fixtures/reth-mainnet/26447715),
has 57,574,646 active rows and doubles the padded CPU domain to 2^26. It has almost the same
number of multiplies (3,001,333). One run per backend at 16 / 8 workers gave the following results.

| Backend | Prove s | End to end s | Verify ms | Proof bytes | PCS commit + open s |
|---|---:|---:|---:|---:|---:|
| Flock Slim | 69.25 | 73.92 | 28.53 | 739,101 | 11.72 |
| WHIR | 77.50 | 85.06 | 51.92 | 683,403 | 20.02 |

Flock Slim again proved faster with a larger proof. Here the PCS difference alone was similar
to the wall-clock difference in proving. BitZ went in the opposite direction (10.35 s for Flock,
9.13 s for WHIR). One pair on a shared host is insufficient to change a default. For the next
latency-focused block run, try Slim first and retain WHIR for the smaller proof.

### Where to optimize Reth

1. **Measure the time waiting for multiplication.** The [M lane](../../crates/magnetar/src/zkvm/prover/frontend.rs)
   forks before Spartan and rejoins after DL-A. Trees M has a later fork and joins before Mosaic.
   Measure both joins alongside the M router, BitZ, fpcheck, RAM and PCS. A faster BitZ matters to
   wall time when the main chain waits for it or competes for its cores and memory. Keep the two
   2^27 blocks from [PR 93's results](https://github.com/LayerZero-Labs/nullstar/pull/93#issuecomment-7729422183)
   paired in the benchmark. On that runner, block 26,633,558 took longer in MUL BitZ than
   26,442,479 (4.39 vs 3.46 s) even though its overall WHIR proving time was shorter.
2. **Target the nearest padding boundary.** From the [PR's trace counts](https://github.com/LayerZero-Labs/nullstar/blob/651c818c8019d8aba70a0374dcfc6bff3fafdec0/tools/fixture-guests/reth-block/README.md),
   block 26,442,479 is 2,158,634 active rows above 2^26 (3.1%). Block 26,633,558 is 7,071,369
   above it (9.5%). Saving that many rows plus any required stall padding would halve the CPU domain.
   Other domains have independent sizes. Trace the instructions in sender recovery, trie reads and
   root updates before choosing a new accelerator.
3. **Reduce repeated trie work.** [WitnessDb::get_storage](https://github.com/LayerZero-Labs/nullstar/blob/651c818c8019d8aba70a0374dcfc6bff3fafdec0/tools/fixture-guests/reth-block/src/main.rs)
   fetches the parent account on every storage read. [Trie::get](https://github.com/LayerZero-Labs/nullstar/blob/651c818c8019d8aba70a0374dcfc6bff3fafdec0/tools/fixture-guests/reth-block/src/trie.rs)
   decodes nodes along the path and counts earlier child bits to select a branch. Measure hits and
   removed rows from caching verified accounts under the immutable parent root, then a bounded cache
   of decoded nodes by authenticated hash. Distinguish proven absence from missing witnesses. Keep
   updates under the changing root separate. Test withdrawals, storage deletion, missing siblings
   and malformed nodes alongside the pinned outputs. These are proposed optimizations.

## Reproduction

Use a checkout of [PR 93 at 651c818c](https://github.com/LayerZero-Labs/nullstar/commit/651c818c8019d8aba70a0374dcfc6bff3fafdec0)
for its `module_bench` CLI and Reth fixtures. The only change under `crates/magnetar` from the
baseline to this PR revision is the benchmark driver. Run from this branch's root with `pr` set
to that checkout's absolute path. The script runs one workload at a time. The profile syntax
is PCS, Rayon worker count and lane worker count separated by slashes.

```sh
(cd "$pr/crates/magnetar" && cargo build --locked --profile build-fast --bin module_bench)
bin="$pr/crates/magnetar/target/build-fast/module_bench"
compare=tools/fixture-guests/compare_workloads.py
python3 "$compare" "$bin" --reth "$pr/tests/fixtures/reth-mainnet/26439257" \
    --profiles whir/16/8 whir/12/4 flock/16/8 --reps 2
python3 "$compare" "$bin" --reth "$pr/tests/fixtures/reth-mainnet/26447715" \
    --profiles flock/16/8 whir/16/8
for stem in mldsa-linked mldsa87-linked; do
    for suffix in 128 m512-128; do
        python3 "$compare" "$bin" --linked "tests/fixtures/$stem-guests/$stem-$suffix" \
            --profiles flock/16/8
    done
done
```

Each stdout line is one verified sample. The phase log goes to stderr. Phase spans can overlap.
The end-to-end timer follows PR 93 and excludes the extra instruction census. The local host was
shared. Compare the same workload and machine before using these timings for capacity planning.
