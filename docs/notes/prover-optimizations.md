# Prover optimizations and measurements

[Signature aggregation](signature-aggregation.md) covers fresh keys, capacity and timing limits.
[Related work](related-work.md) records design sources and licenses.
For the protocol and remaining assumptions see the [technical supplement](../report/sections/optional-circuits.tex)
and [security review](../security/optional-circuits-review.md). Full-program proofs use
`verify_unadmitted`. Public admission remains closed.

## Shared prover work

Ordinary RV64 execution, Ethereum blocks and signature verification use the same prover.
The program key and public parameters determine the optional circuits and their layout.
The verifier reconstructs the obligations independently of the prover's schedule.

* [Binary sumcheck](../../crates/magnetar/src/subprotocols/sumcheck) operates on packed
  words for early rounds and folds repeated states using their combined equality weights.
  The cyclic kernel retains one 25-word state and at most 13 folded triples.
* [Address trees](../../crates/magnetar/src/subprotocols/tree) accumulate group weights
  in parallel. Lookup tables precompute products within a byte and retain cross-byte terms
  when factors span bytes. The [RAM prover](../../crates/magnetar/src/subprotocols/twist/guest_ram.rs)
  defers untouched 1,024-word pages and restores their folded values before pages interact.
* [Keccak GKR](../../crates/magnetar/src/subprotocols/keccak_gkr.rs) checks 24 rounds
  and returns input and output claims. The ML-DSA adapter binds both to W and covers
  unused slots. The [guest adapter](../../specs/nullstar/jolt/keccak-endpoints.md) binds
  both to committed advice, checks padding and links loads through Shout or protected
  stores. Short SHAKE calls also require Shout suffix checks.

Within a fixed profile the prover can reorder independent work while preserving
the checks and transcript. Selecting a different module, trace layout or PCS
profile changes the proof identity. Compare proof hashes only within a profile.

## Measurement boundaries

The [endpoint measurements](measurements/keccak-endpoints.csv) compare two stages of
the branch, `0d0017502c9bb43da02de86d7bc908f78687e51e` and
`ccf70b8ff992bf4ccd3aac71d06bb3d003b8cd78`. Both ran on a 64 GiB M4 Max.
These comparisons isolate the last optimization step. They cannot establish the
cumulative change from `main`.

Except for worker experiments, the drivers run in fresh processes with
16 Rayon workers and 8 lane workers. Native rows use a CPU-specific release build with Flock only.
The three-backend controls use the default features and build-fast.
The Keccak guest support currently needs the `pcs-flock` build feature,
including when the selected PCS is WHIR or Akita. Generic library
builds still work with each backend alone.

**Prove** covers the prover call. **Total** extends through proof
verification and includes witness construction, commitment setup and
key setup. The SLH timer starts just before discovery. It excludes file
loading, corpus checks, signing and the optional negative tests. The ML
timer includes guest loading. Process wall time also covers driver
checks and startup. Rates divide the sum of live counts by the sum of
times. The compact and endpoint Keccak control uses the same new binary
with different flags. Its internal timer excludes the host reference
hash and fixture loading. For Reth and the small memory guest, process
wall time includes the Python comparison tool. ML-DSA and SLH use
identical records in the same order on each side of a pair.
For ML-DSA the timed 8,192-record batches use disjoint key ranges
starting at 8,192, 16,384 and 24,576. No signer-specific precomputation
is reused across proofs.

## Native measurements

Means below cover three pairs in baseline-first, candidate-first,
baseline-first order. Each cell runs from baseline to candidate.
Rates include setup, assembly, proving and verification. The last
column also includes whole-process overhead.

| Workload | Flock profile | Prove (s) | Total (s) | Verified/s | Records or hashes/s over process lifetime |
|---|---|---:|---:|---:|---:|
| 32,768 chained hashes | Fast | 0.705 → 0.633 | 0.855 → 0.761 | 38,317 → 43,075 | 16,842 → 41,801 |
| 30 SLH-DSA-SHAKE-128s | Slim | 1.649 → 0.960 | 1.994 → 1.202 | 15.05 → 24.95 | 14.94 → 24.64 |
| 8,192 ML-DSA-44 | Fast | 7.150 → 7.082 | 7.807 → 7.729 | 1,049 → 1,060 | 1,036 → 1,046 |

On the raw chain both profiles produced identical input checksums and
the same final digest. The trace fell from 256 to 128 MiB. The proof
grew from 604,247 to 607,933 bytes. The first compact process took
4.099 seconds despite a total of 0.871 seconds inside the driver. The
other two compact processes took under 0.88 seconds each. The outlier
is included. Use the **1.12×** ratio through verification for the
comparison. The much larger process ratio reflects startup variation.

The [signature results](signature-aggregation.md) give capacity, input and variance
details. A faster build and a different PCS profile account for part of the
absolute rate. The table below holds those choices fixed within each pair.

## Backend and Ethereum controls

The controls use two pairs in opposite orders except the memory guest,
which has four alternating pairs. Changes are computed on unrounded
means. Positive changes indicate a slowdown. Slim is Flock Slim.
Only the rows marked native use the host-specific release build here.
The remaining rows use build-fast. These sample sizes do not support
a claim of stable gains at the percent level.

| Workload | Backend | Prove (s) | Total (s) | Change in total time |
|---|---|---:|---:|---:|
| 30 SLH | Slim | 2.430 → 1.708 | 2.865 → 2.012 | -29.8% |
| 30 SLH | WHIR | 2.688 → 1.770 | 3.129 → 2.093 | -33.1% |
| 3 SLH | Akita | 1.791 → 1.509 | 2.925 → 2.606 | -10.9% |
| 1,024 ML-DSA | Slim | 2.588 → 2.516 | 2.798 → 2.730 | -2.4% |
| 1,024 ML-DSA | WHIR | 2.565 → 2.563 | 2.818 → 2.803 | -0.5% |
| 128 ML-DSA | Akita | 2.091 → 2.127 | 3.325 → 3.342 | +0.5% |
| Memory | Slim | 0.082 → 0.081 | 0.107 → 0.112 | +4.9% |
| Memory | WHIR | 0.104 → 0.104 | 0.136 → 0.136 | +0.2% |
| Memory | Akita | 1.118 → 1.139 | 1.708 → 1.734 | +1.5% |
| Reth 26,439,257 | Slim | 10.934 → 11.200 | 13.349 → 13.603 | +1.9% |
| Reth 26,439,257 | WHIR | 11.251 → 11.357 | 13.657 → 13.767 | +0.8% |
| Reth 26,439,257 | Slim native | 6.297 → 6.379 | 8.290 → 8.368 | +0.9% |
| Reth 26,447,715 | Slim | 18.394 → 18.703 | 21.918 → 22.209 | +1.3% |
| Reth 26,447,715 | WHIR | 18.389 → 18.553 | 21.897 → 22.069 | +0.8% |
| Reth 26,447,715 | Slim native | 11.085 → 11.183 | 13.953 → 14.073 | +0.9% |

Reth runs independently with [PR 93](https://github.com/LayerZero-Labs/nullstar/pull/93)'s
committed program. The two blocks reproduced their proof digests. The 0.8–1.9%
increase in total time remains an open regression. Trials with six auxiliary
workers gave mixed results. The generic worker defaults remain unchanged.
The memory and ML-DSA pairs also preserved proof digests. The SLH guest, module
and proof changed, with identical ordered records and permutation counts per pair.
The Akita compact guest was rebuilt after an older incompatible ELF was refused.
Reported means retain startup and scheduling outliers from successful runs.

## Measurement index

Each dataset has its own baseline. Use matching inputs, build settings and timers
within a comparison. The historical series vary in host load, layout and profile,
so their ratios cannot be multiplied. The [original experiment notes](https://github.com/LayerZero-Labs/nullstar/tree/67709d1f260692e5aa1978e3318fa1b86d66fba5/docs/notes)
preserve the per-run setup and interpretation.

| Stage | Revisions or conditions | Raw data |
|---|---|---|
| Independent guest controls | `bb0be46c`, compact SLH and the PR 93 driver | [ML-DSA and Reth](measurements/prover-workloads.csv), [SLH](measurements/slh-dsa-128s.csv) |
| Fresh keys | Tiled Keccak fold at `0fff8cb9` and a separate estimate of verifier-side work | [Batches](measurements/mldsa-fresh-keys.csv), [public work only](measurements/mldsa-public-work.csv) |
| Packed rounds and witness replay | `35de4bd1` to `45fa2c1d` | [Prover pairs](measurements/prover-optimizations.csv) |
| Optional circuits | `e2875498` to `88a5c8fa`, plus `11fdbb0b` for WHIR | [43 pairs](measurements/optional-circuits.csv), [capacity](measurements/optional-circuits-capacity.csv) |
| Shared trace | Legacy layout versus `add98062` with `shared-v1` | [Layout and guest controls](measurements/shared-trace.csv) |
| Native prover | `add98062` to `0d001750`, including separate build and PCS comparisons | [Guest pairs](measurements/native-controls.csv), [profiles](measurements/native-profiles.csv), [fresh runs](measurements/native-prover.csv) |
| Keccak endpoints | `0d001750` to `ccf70b8f`, compact and endpoint modes of the same binary for the raw chain | [Per-process rows](measurements/keccak-endpoints.csv) |

In the last CSV, `k` denotes the raw chain, `slh` the compact versus short SHAKE
comparison, `gkr` the original SLH guest with endpoints, `worst` a key-independent
reservation and `ml` the linked ML-DSA lane. The block height identifies Reth.
The `tune` and `interleaved` rows are separate worker experiments.
Blank cells indicate unavailable or inapplicable values.

## Reproduction

The PR 93 integration keeps its multi-workload `module_bench` driver
unchanged so CI can build it against both revisions. The Flock Fast
Keccak driver measured at the implementation pin now builds as
`keccak_bench`. At the pin itself the binary was called `module_bench`.

Build from `crates/magnetar`. Keep a separate output directory or copy
the binaries before changing revisions.

```sh
RUSTFLAGS='-C target-cpu=native' CARGO_PROFILE_RELEASE_DEBUG=0 \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --locked --release \
  --no-default-features --features pcs-flock --bin keccak_bench \
  --bin slhdsa_bench --bin mldsa_fresh_bench
cargo build --locked --profile build-fast --bin module_bench --bin slhdsa_bench --bin mldsa_fresh_bench
```

From the repository root, set `baseline` to the other build's `module_bench`.
The [comparison tool](../../tools/fixture-guests/compare_workloads.py) checks
the block hash, state root, receipts root, step count and active rows.
Each profile gives the backend and the Rayon and M-lane worker counts.

```sh
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
chain=benchmark-runs/chain32768
python3 tools/fixture-guests/asm/gen_keccak_shout.py "$chain" --hashes 32768
bin=crates/magnetar/target/release/keccak_bench
"$bin" "$chain" 32768 --shout
"$bin" "$chain" 32768 --shout --gkr

bin=crates/magnetar/target/build-fast/module_bench
for block in 26439257 26447715
do
    python3 tools/fixture-guests/compare_workloads.py "$bin" --baseline "$baseline" \
        --reth "tests/fixtures/reth-mainnet/$block" --profiles flock/16/8 whir/16/8 --reps 2
done
```

The current checkout includes the Reth fixtures. Earlier comparisons use
[the pinned PR 93 driver and fixtures](https://github.com/LayerZero-Labs/nullstar/tree/651c818c8019d8aba70a0374dcfc6bff3fafdec0).
Use the [signature instructions](signature-aggregation.md#reproduction) for the two other workloads.
