# Shared prover work and signature aggregation

For the subsequent shared kernels, updated fresh-key throughput and reruns of
both Reth controls, see [Optional circuits on a common trace](optional-circuits.md).

Ethereum block execution, SLH-DSA-SHAKE-128s verification and linked ML-DSA verification
are three independent statements. Ordinary RV64 guests serve as controls. None of the
changes below select a program, ELF, signer, block height or PCS backend. The existing
ML-DSA lane is the first caller of a new packed sumcheck kernel. Only the lane has the
fixed Boolean wiring needed by its witness replay.

The strongest result is the 1,280-signature ML-DSA-44 batch. Mean end-to-end time
fell from 28.25 to 12.72 seconds. The full 486-record SLH proof was essentially flat.
The address-product phase improved on both Ethereum blocks but full proving took
1–5% longer in the per-block and per-backend means. Review the tree change at `dce68a3c`
separately from the packed kernel and witness replay at `45fa2c1d`. The measurements
support the ML-DSA changes. Treat the tree patch as experimental pending more
full-proof runs on a dedicated machine.

## What changes in the prover

* **Address trees.** [Histogram construction](../../crates/magnetar/src/subprotocols/tree/hist.rs)
  assigns disjoint ranges of address groups to workers. A one-cycle group needs just a
  weight lookup. Long groups split again by cycle. The previous implementation built
  temporary lists and merged them serially. As before, the weight of the omitted group
  follows from the equality weights summing to one, including implicit address zero.
  Every output entry is written before use.
* **Address products.** In [the gate-index rounds](../../crates/magnetar/src/subprotocols/tree/values.rs)
  each remaining term occupies an aligned power-of-two range of bits. When it fits
  inside a byte, precompute both product evaluations per byte value. When it spans
  bytes, add the contributions to each operand before multiplying. Multiplying each
  byte separately in that case would lose the cross terms. The weighted sum uses two
  unreduced carryless accumulators per parallel chunk. The small-table fallback avoids
  setup below 4,096 histogram entries. The specialized x86 ZMM implementation stays
  separate. These changes affect portable paths shared by the backends.
* **Binary sumcheck.** In [the packed kernel](../../crates/magnetar/src/subprotocols/sumcheck/packed.rs),
  a 64-bit word holds six low Boolean coordinates. In rounds 0 through 2 a byte holds
  whole pairs after binding the prefix. Byte tables fold the prefix and sum the remaining
  low coordinates against their equality weights. Higher coordinates use the existing
  split equality sum. For the polynomial A·B + C, the constant is its value at zero,
  the quadratic coefficient is (A₀ + A₁)(B₀ + B₁), and the linear coefficient is the
  sum of those two terms and its value at one. This works in characteristic two with
  arbitrary A, B and C, including a nonzero initial claim. The algorithm keeps both
  linear terms and makes no assumption about a valid witness. The F2 row check and
  ML-DSA's Keccak GKR layer checks use it starting at 2¹⁷ entries.
* **Witness generation.** [The ML-DSA builder](../../crates/magnetar/src/mldsa/circuit.rs)
  records its assignments once per parameter set and message mode. The
  [replay program](../../crates/magnetar/src/mldsa/circuit/replay.rs) stores wire
  indices, forms and constants. It retains no public keys, matrices, messages,
  signatures, challenges or witness bits. Each call has fresh private storage. The
  replay checks every Keccak input against the reference trace, evaluates every
  permutation and fills unused covered slots with Keccak-f(0). A cold process pays
  initialization and retains the plan for the life of that instance. A one-record
  proof may gain little or regress.

## Statement and review boundary

The verifier still constructs the canonical rows. No byte encoding, transcript label,
grinding target, challenge order, commitment, opening or guest output changes. The new
operations compute existing witness bits and round coefficients. No auxiliary lookup
table or witness program enters the verifier. The tests compare them with the previous
calculation and check both successful and rejecting cases. Matching proofs are regression
evidence for those instances. They do not constitute a soundness proof or security review
of the existing protocol. All benchmarks use `verify_unadmitted`.

The relying verifier must pin the guest, parameters, ordered-record commitment, live
count and expected output. The [ML-DSA V17 benchmark](mldsa-fresh-keys.md) checks individual
verdicts against the live prefix and still proves ExpandA, public-key hashing, message
hashing, SampleInBall and the final challenge hash. The [SLH benchmark](slh-dsa-128s.md)
uses the compact Keccak table with its existing input and output binding. Hashes remain
inside both proofs. The [paper comparison](mldsa-related-work.md) explains why timings
with a linear public-input verifier do not predict performance for this statement.
No external implementation code was copied for these optimizations.

## Paired measurements

The [sample data](prover-optimizations.csv) compare the baseline at `35de4bd1` with the
candidate at `45fa2c1d`. Both include the earlier tiled Keccak fold.
Each entry below gives mean seconds, baseline → candidate. Each pair uses separate fresh
processes, the same input bytes and the same backend. The second pass reverses execution
order. Flock and WHIR use 128 live ML records starting at key index 4,992 on pass one
and 5,120 on pass two. The large runs start at 3,712 and 5,248 with 1,280 live records in
2,048 slots. Akita uses four independent keys starting at zero. The established SLH corpus
uses the same ordered prefix on each run. Both schemes use 512-byte messages.

The host is a shared 64 GiB M4 Max. The paired runs started after our builds finished,
with 16 Rayon workers and eight lane workers. Proving excludes assembly and setup.
End to end includes assembly, setup, proving and verification. Neither includes generating
the test keys, signing, guest compilation or processing benchmark logs. The block benchmark
also excludes its diagnostic instruction census. Time spans can overlap, and CPU counters
include concurrent work in the same process. The CSV leaves unavailable counters blank.
The number of measurements is small and load varied considerably. Treat the figures as
observations on these inputs, with no inference about sustained latency or throughput.

| Workload | PCS | Pairs | Prove s | End to end s |
|---|---|---:|---:|---:|
| ML-DSA-44 × 128 | Flock Slim | 2 | 1.497 → 1.207 | 2.408 → 1.436 |
| ML-DSA-44 × 128 | WHIR | 2 | 1.962 → 1.703 | 2.993 → 1.908 |
| ML-DSA-44 × 1,280 | Flock Slim | 2 | 15.713 → 11.699 | 28.246 → 12.717 |
| ML-DSA-44 × 4 | Akita | 2 | 1.919 → 1.855 | 3.580 → 3.335 |
| SLH-DSA × 30 | Flock Slim | 2 | 3.536 → 3.137 | 4.084 → 3.590 |
| SLH-DSA × 30 | WHIR | 2 | 5.000 → 5.332 | 5.443 → 5.787 |
| SLH-DSA × 486 | Flock Fast | 1 | 34.910 → 34.697 | 42.057 → 42.282 |
| SLH-DSA × 1 | Akita | 2 | 2.034 → 1.952 | 3.511 → 3.363 |
| Block 26,439,257 | Flock Slim | 2 | 14.628 → 14.810 | 17.169 → 17.626 |
| Block 26,439,257 | WHIR | 2 | 14.892 → 15.105 | 17.571 → 17.733 |
| Block 26,447,715 | Flock Slim | 1 | 19.078 → 19.646 | 22.656 → 23.327 |
| Block 26,447,715 | WHIR | 1 | 21.143 → 22.270 | 24.714 → 25.861 |
| memory-ops | Flock Slim | 2 | 0.083 → 0.088 | 0.108 → 0.112 |
| memory-ops | WHIR | 2 | 0.110 → 0.111 | 0.142 → 0.143 |
| memory-ops | Akita | 2 | 1.337 → 1.381 | 2.077 → 2.120 |
| muldiv | Flock Slim | 2 | 0.125 → 0.118 | 0.177 → 0.147 |
| muldiv | WHIR | 2 | 0.187 → 0.189 | 0.219 → 0.223 |
| muldiv | Akita | 2 | 1.658 → 1.784 | 2.328 → 2.557 |
| collatz-range | Flock Slim | 1 | 0.377 → 0.364 | 0.448 → 0.436 |
| collatz-range | WHIR | 1 | 0.411 → 0.420 | 0.488 → 0.498 |
| secp256k1-ecdsa-verify | Flock Slim | 1 | 0.324 → 0.318 | 0.382 → 0.375 |
| secp256k1-ecdsa-verify | WHIR | 1 | 0.743 → 0.727 | 0.809 → 0.794 |

Proof length and SHA-256 matched within each of the 37 pairs. For ordinary
guests the harness also compared the output bytes. These are regression checks against
a baseline, with no independent expected-output oracle for these guests. For both blocks
the benchmark checked the ELF, input, step and row counts, block hash, state root and
receipts root against PR 93's fixture. Akita runs here cover small guests and both signature
schemes. No full Ethereum block was timed on Akita.

### What to pursue next

* **ML-DSA.** In the first 1,280-signature pair, assembly of the linked lane fell from 12.325 to
  0.798 s. Keccak GKR used 125.54 → 54.33 CPU-s, and the whole proof used 207.46 →
  130.43 CPU-s. The new 814,051-byte proof verified in 44.33 ms. The identical proof
  digest also appears in the [earlier experiment](mldsa-fresh-keys.csv), which had very
  different wall times. Across two disjoint ranges, lane assembly
  averaged 12.34 → 0.82 s. Proving averaged 15.71 → 11.70 s, with the two candidate
  measurements at 13.45 and 9.95 s. Across the two batches, end-to-end throughput rose by a factor of 2.22.
  The 10× target remains open. The 1,280-record proof still took 7.8 times the
  baseline prove time for 128 records. Even a zero-cost GKR
  would leave substantial prime-lane, filtering, folding, commitment and opening work.
  A generic next experiment is to support multiple aligned power-of-two ranges inside
  one committed vector. For a batch like 1,280, this would let 1,024 and 256 records share
  a statement without 768 padded calls. It needs authenticated offsets, a proof that
  the ranges cover the whole ordered input once, transcript binding, an analysis of
  the additional claims and a new security ledger. It is outside this change.
* **SLH-DSA.** The 486-record prefix consumes 1,046,913 of 1,048,576 available
  permutations. The conservative bound for arbitrary inputs remains 271 under the
  current reservation. The 486-record pair used 447.76 → 444.18 prover CPU-s.
  Peak RSS increased from 33.59 to 35.67 GiB. One pair cannot establish a memory
  regression. At 30 records the mean WHIR latency increased even though gate-index
  products used less CPU. Most of the total cost sits outside this phase.
  A separate candidate run on the same records took 35.00 s to
  prove and 42.52 s end to end. Its peak RSS was 33.24 GiB. The CPU front end took
  25.27 s alongside 13.94 s of compact Keccak work. Address and ROM linkage took
  3.22 s and register merging 2.74 s. Improve generic lookup and RAM proving before
  adding a dedicated signature instruction. Keep every call bound to the ordered input
  snapshot and the guest's consumed output.
* **Ethereum and ordinary guests.** On block 26,439,257 mean gate-index product
  time fell from 7.76 to 3.35 CPU-s on Flock and from 6.43 to 2.68 CPU-s on WHIR.
  The following cycle rounds still used roughly 16–20 CPU-s. Full proving took
  1–2% longer on average on this block. On 26,447,715, gate-index products used 5.89 →
  1.35 CPU-s with Flock and 7.70 → 1.78 CPU-s with WHIR. Yet full proofs took
  3–5% longer in the single pair per backend. The small controls also include slowdowns, especially
  Akita muldiv. These timings do not support a general latency claim. Measure
  memory traffic in the cycle folds and time spent waiting for the multiplication
  lane before changing scheduling. Reuse the same controls and include x86 with
  and without ZMM in the next comparison.

## Validation

The 98 selected library tests passed on Apple silicon under `build-fast`, including
the direct histogram oracle, cross-byte products, dense random sumcheck comparisons,
witness replay against the interpreter on all four parameter/message variants,
forged witnesses, changed messages and the compact Keccak snapshot checks.
The slow Akita test exercised both fixed-message parameter sets. The fresh-key
and SLH guest checks covered padding, verdicts, changed records and commitments.
No x86 tests ran on this host.

## Reproduction

Run these checks from the repository root on the benchmark branch. Build the two revisions in disposable worktrees with Rust
1.95, default features, Cargo profile `build-fast` and identical CPU flags. The default build
includes compact Keccak support. Its compile-time `pcs-flock` feature is distinct from the
PCS selected at runtime. Use [PR 93 at 651c818c](https://github.com/LayerZero-Labs/nullstar/tree/651c818c8019d8aba70a0374dcfc6bff3fafdec0)
for the Reth ELF, block fixture and control driver. The benchmark used that driver's
`--reth` path with the unrelated `--reth-products` mode omitted. The commands below retain
both modes by bringing the driver's companion module into each disposable worktree.

```sh
# Set pr, base and final to absolute paths of those three worktrees.
for tree in "$base" "$final"; do
    src="$tree/crates/magnetar/src/bin"
    cp "$pr/crates/magnetar/src/bin/module_bench.rs" "$src/pr93_control.rs"
    mkdir -p "$src/module_bench"
    cp "$pr/crates/magnetar/src/bin/module_bench/reth_products.rs" "$src/module_bench/"
    (cd "$tree/crates/magnetar" && cargo build --locked --profile build-fast \
        --bin mldsa_fresh_bench --bin slhdsa_bench --bin pr93_control)
done
b="$base/crates/magnetar/target/build-fast"
c="$final/crates/magnetar/target/build-fast"
tool=tools/fixture-guests
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
export MAGNETAR_MEASURE=1 MAGNETAR_TIMING=1
python3 "$tool/compare_workloads.py" "$c/pr93_control" --baseline "$b/pr93_control" \
    --reth "$pr/tests/fixtures/reth-mainnet/26439257" --profiles flock/16/8 whir/16/8
for name in memory-ops muldiv; do
    python3 "$tool/compare_workloads.py" "$c/pr93_control" --baseline "$b/pr93_control" \
        --guest "tests/fixtures/jolt-guests/$name" --profiles flock/16/8 whir/16/8 akita/16/8
done
for pcs in flock whir; do
    MAGNETAR_PCS="$pcs" python3 "$tool/mldsa-linked/fresh.py" "$c/mldsa_fresh_bench" \
        --baseline "$b/mldsa_fresh_bench" --counts 128 --first 4992
    for bin in "$b" "$c"; do
        python3 "$tool/slhdsa/sweep.py" "$bin/slhdsa_bench" "$records" --backend "$pcs" --counts 30
    done
done
MAGNETAR_PCS=flock python3 "$tool/mldsa-linked/fresh.py" "$c/mldsa_fresh_bench" \
    --baseline "$b/mldsa_fresh_bench" --counts 1280 --first 3712
```

Run the same Reth command with `26447715` for the second block. Replace the guest
name with `collatz-range` and `secp256k1-ecdsa-verify` for the additional guest controls
under WHIR and Flock. For another pair, reverse driver order or use `--reps 2` where
available. The second fresh-key runs used `--first 5120` and `--first 5248`.

Set `records` to the [OpenSSL corpus](../../tools/fixture-guests/slhdsa/README.md).
The records are random. Use the same file for both binaries. A new corpus changes the
digests, WOTS+ lengths and largest fitting batch. For Akita, set
`BINARY_SOURCE_CATALOG_CACHE` to a scratch copy of `tests/fixtures/catalog-cache-wide`.
Use `--backend akita --counts 1` for SLH and `MAGNETAR_PCS=akita` with `--counts 4 --first 0`
for ML. Use `--backend flock-fast --largest` for the SLH capacity check.

Follow [the report maintenance guide](../report/MAINTAINING.md) after merge to main.
Pin the merged implementation in the subsequent report update.
