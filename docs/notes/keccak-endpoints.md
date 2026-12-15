# Keccak endpoints and short SHAKE256 blocks

The experiment compares `0d0017502c9bb43da02de86d7bc908f78687e51e`
with `ccf70b8ff992bf4ccd3aac71d06bb3d003b8cd78` on the same 64 GiB M4 Max. The
[specification](../../specs/nullstar/jolt/keccak-endpoints.md) describes
the new public profiles. The [security review](../security/optional-circuits-review.md)
explains the remaining assumptions. All full-program measurements use
`verify_unadmitted`. Admission stays closed.

## What the verifier checks

* The raw Keccak guest can keep the compact profile or use a GKR proof
  with just the input and output banks in committed advice. The latter
  checks all 24 rounds and separately opens zero padding. The CPU must
  still bind each input using Shout or protected stores. A smaller trace
  can cost a larger permutation proof.
* SLH-DSA-SHAKE-128s is still an RV64 guest. Short instructions
  authenticate the 64- and 80-byte SHAKE blocks and their padded tails.
  A WOTS step can consume the previous result by pointer, including when
  the destination register aliases that pointer. The guest proves
  signing-address construction, WOTS digits and checksum, path directions,
  sponge chaining and the final root comparison. No list of chain lengths
  or signing keys is passed to the verifier.
* Linked ML-DSA-44 uses the V18 shared layout. Its own adapter proves
  the same hash, filter, Boolean, prime and opening claims as before.
  The shared Keccak implementation combines the three shifted wires
  before transposing the linear layer and maintains only live triples
  in the active prefix of each tile after a fold. The ML-DSA and
  SLH guests can also share one trace in the mixed proof test.
* Reth runs separately. Its PR 93 fixtures use a committed program.
  Neither optional signature statement is inside the block proof.

No recursive wrapper is included. It would have to pay for the child
proofs and the aggregation proof. A higher one-machine signature rate
would need a measured saving from batching or scheduling that more
than covers that cost.

## Design provenance

The comparison used [sig-agg at 942f356](https://github.com/LayerZero-Labs/sig-agg/tree/942f356db64a1db1a85504f5efaec057e1697f7f),
especially the [wired GKR implementation](https://github.com/LayerZero-Labs/sig-agg/blob/942f356db64a1db1a85504f5efaec057e1697f7f/src/slh/gkr_wired.rs).
The useful ideas were to open only the endpoints, fold live copies
together and route a previous digest directly to its consumer. This
implementation factors Nullstar's own ML-DSA Keccak reduction into a
shared module. It keeps the original low-degree rounds and authenticates
the variable wiring in the CPU and lookup proof. The message digest is
computed inside the proved execution. Timings with different message
lengths, verifier-side hashes or chain hints are not comparable.

The SLH implementation follows the
[FIPS 205](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf)
pure SHAKE-128s profile with 512-byte messages and empty context.

No sig-agg code or assets were copied. At that revision the
[manifest](https://github.com/LayerZero-Labs/sig-agg/blob/942f356db64a1db1a85504f5efaec057e1697f7f/Cargo.toml)
lists MIT OR Apache-2.0 under `workspace.package`. The root package
does not inherit that field or declare a license, and the tree has
no root license file. This review made no assumption of reuse rights
for the root package. Existing third-party sources remain unchanged.

## Measurement boundaries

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

For SLH the profiles used the same 63,375 permutations. Endpoint GKR
alone took 1.689 seconds in one additional run on the original guest.
With short blocks and direct WOTS pointers, active rows dropped from
3,279,248 to 1,959,612, halving the padded CPU domain. The trace fell
from 512 to 128 MiB. The permutation proof grew from 2,932 to 42,051
bytes and the full proof from 570,607 to 574,276 bytes. The combined
throughput ratio was **1.66×**. Reserving for any chain lengths at 30
records doubled the table to 131,072 entries and took 1.395 seconds
in one run, giving 21.51/s on this same corpus.

The three new ML-DSA proofs took 21.246 seconds in the prover, 87.64 ms
in verification, 23.186 seconds through verification and 23.504 seconds
across processes. The individual verified rates were 1,076, 1,027 and
1,079/s. Each proof digest matched its predecessor. Both revisions
exceeded 1,000/s on these runs. The **1.01×** ratio is small relative
to the run-to-run variation seen on this host in the
[previous trials](native-prover.md). The target applies to ML-DSA-44
in this configuration. It is neither a sustained lower bound nor a
rate for SLH or for every PCS.

## SLH capacity on native Flock Fast

Each row is one proof. The reservation contains the next power of two
at or above the observed permutation count, except in the explicitly
fixed row. These are the new native pairs. The
[earlier SLH run](slh-dsa-128s.md) used a different build.

| Records | Profile | Calls | Prove (s) | Verify (ms) | Total (s) | Verified/s | Peak RSS (GiB) | Proof bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 61 | Compact | 129,933 | 2.955 | 9.51 | 3.673 | 16.61 | 5.13 | 990,388 |
| 61 | Short SHAKE | 129,933 | 1.802 | 8.82 | 2.303 | 26.48 | 3.26 | 990,052 |
| 271 | Short SHAKE, fixed | 582,783 | 9.039 | 10.44 | 12.565 | 21.57 | 16.71 | 1,138,697 |
| 486 | Compact | 1,046,913 | 21.979 | 10.94 | 28.384 | 17.12 | 33.12 | 1,137,959 |
| 486 | Short SHAKE | 1,046,913 | 12.439 | 10.50 | 17.031 | 28.54 | 20.85 | 1,138,695 |

At 486 records the active rows fell from 53,910,859 to 32,086,611.
This crossed a power-of-two boundary from 2^26 to 2^25 padded rows.
The committed trace shrank from 8 to 2 GiB. The matched **1.67×**
improvement includes assembly and verification. The new whole process
took 17.075 seconds, or 28.46/s. A different batch can miss this
boundary, so that ratio need not carry over.

Each record needs at most 3,858 permutations. The bound follows from
the WOTS+ checksum, which couples the three final digits to the first
32, as derived in the [technical supplement](../report/sections/optional-circuits.tex).
With 2^20 slots, 271 records fit at that bound and 272 exceed it. The
builder accepted 271 and refused 272 under `--worst-case`. The timed
271 inputs have ordinary chain lengths. The reservation covers the
worst case, while the time includes only the actual execution and
its padding. Even this reservation leaves CPU dimensions public. The
486 result is the largest ordered prefix in the measured corpus.
It is unsuitable as a capacity guarantee for arbitrary keys.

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

SLH improved on all three backends, with 14.91/s on Slim, 14.33/s on
WHIR and 1.15/s on Akita at the sizes above. For ML-DSA, the comparable
rates were 375.12/s, 365.26/s and 38.30/s. The backend samples use
different batch sizes and the native figures use a different profile.
The Akita three-record control required rebuilding the compact guest.
An older local ELF expecting different instruction support was refused
by the baseline driver. Both guests used the same 6,114 calls and
8,192 table slots. That failed launch contributes no timing.

All ML-DSA, ordinary memory and Reth pairs preserved proof digests. The
SLH pairs used the same ordered records and call counts. The guest ELF,
module and proof changed. Whole-process outliers include the first WHIR
ML-DSA candidate launch at 6.773 s for a 2.801 s internal total. The
first Slim memory launch on the candidate used 0.142 s internally and
the other three used 0.101–0.103 s. All are included.

On both PR 93 blocks, build-fast mean total time rose by 0.8–1.9%.
The changes were small but consistent in sign. The program mode is
committed. The new full-mode image check and optional signature modules
do not run for these blocks. The measured phase times overlap, and the
data do not identify a single cause of the difference.

The additional native Slim pairs reproduced the build-fast Slim proof
hashes. They reduced absolute times on both revisions. Comparing like
builds, the new means were 0.9% higher on both blocks. The paired
runs leave a small regression open at the original worker counts.

### Reth with six auxiliary workers

I held Rayon at 16, set `MAGNETAR_M_LANE_THREADS=6` and timed the
candidate twice on each block and backend. The two passes reversed
the order. The comparison columns reproduce the earlier paired means
with eight lane workers. These runs check the same block inputs and
outputs and preserve every proof digest.

| Block | Backend | Prove, six (s) | Total, six (s) | Total, eight (s) | Total, prior version at eight (s) |
|---|---|---:|---:|---:|---:|
| 26,439,257 | Slim | 10.953 | 13.352 | 13.603 | 13.349 |
| 26,439,257 | WHIR | 11.229 | 13.636 | 13.767 | 13.657 |
| 26,439,257 | Slim native | 6.424 | 8.385 | 8.368 | 8.290 |
| 26,447,715 | Slim | 18.665 | 22.125 | 22.209 | 21.918 |
| 26,447,715 | WHIR | 18.339 | 21.801 | 22.069 | 21.897 |
| 26,447,715 | Slim native | 10.488 | 13.324 | 14.073 | 13.953 |

At six workers the two WHIR means were within 0.5% of the prior
eight-worker version. The larger native Slim block improved most.
The smaller native block did not benefit. This is a scheduling
experiment on this host. Its staggered timing can confound small
differences.

The final native Slim comparison alternated the prior version at
16/8 with the candidate at 16/6 in both orders on each block.

| Block | Prove (s) | Total (s) | Change in total time |
|---|---:|---:|---:|
| 26,439,257 | 6.560 → 6.681 | 8.537 → 8.642 | +1.2% |
| 26,447,715 | 11.055 → 10.981 | 13.913 → 13.842 | −0.5% |

The gain on the larger block shrank in this comparison. The samples
do not establish a regression-free setting. Keep generic worker
defaults unchanged. The SLH and ML-DSA timing improvements do not
imply faster Ethereum proofs.

### Worker allocation

I ran one additional instrumented proof per setting. All produced the
same SHA-256 proof digest as their respective default run. These reuse
the 30-record SLH corpus or first 8,192-record ML-DSA batch. They do
not increase the fresh-key count.

| Workload | Rayon workers | Lane workers | Schedule | Prove (s) | Total (s) |
|---|---:|---:|---|---:|---:|
| SLH | 16 | 8 | Default | 0.981 | 1.227 |
| SLH | 16 | 8 | Shared Rayon pool | 0.999 | 1.245 |
| SLH | 16 | 4 | Default | 0.947 | 1.190 |
| SLH | 12 | 8 | Default | 0.935 | 1.177 |
| SLH | 14 | 6 | Default | 0.944 | 1.184 |
| ML-DSA | 16 | 8 | Default | 7.005 | 7.711 |
| ML-DSA | 14 | 8 | Default | 7.128 | 7.831 |
| ML-DSA | 18 | 8 | Default | 7.056 | 7.740 |
| ML-DSA | 12 | 8 | Default | 7.416 | 8.110 |
| ML-DSA | 16 | 8 | Inline ML-DSA | 7.039 | 7.741 |

At 16/8, the SLH CPU branch took 0.778 s before Mosaic, including
0.282 s for RAM and 0.214 s for Keccak lookups. Its concurrent Keccak
reduction finished in 0.464 s. The phases overlap. A faster standalone
permutation argument alone cannot remove that CPU cost. Authenticating
several consecutive short calls together could reduce guest rows if the
address changes, exact step counts and links all remain proved.

For ML-DSA, Keccak took 2.385 s and prime-field work took 1.802 s in
the default trial. Both were substantial even on the fastest schedule.
The 12/8 setting improved the small SLH trial and slowed ML-DSA. These
samples do not justify changing generic prover defaults.

### How to read the raw measurements

The [per-process results](keccak-endpoints.csv) use consecutive sample
numbers starting at zero. The prefix identifies the workload. `k` is
the raw Keccak chain, `slh` compares compact to short SHAKE, `gkr` keeps
the original SLH guest with the endpoint reduction and `worst` uses
the key-independent reservation. `ml` is linked ML-DSA-44. The Reth
number is the block height. The suffix `interleaved` denotes the final schedule comparison.
Rows marked `tune` name the individual schedule above or the block
worker experiment. The native name selects Flock and its
profile. Other names select the corresponding build-fast backend,
with `flock` selecting Slim. Blank fields were unavailable or did not
apply. For Keccak the checksums cover the ordered inputs and the
final digest. The driver does not export a proof checksum by default.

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
cargo build --locked --profile build-fast --bin slhdsa_bench --bin mldsa_fresh_bench
```

At the repository root, use the [SLH corpus instructions](../../tools/fixture-guests/slhdsa/README.md)
and the [fresh ML-DSA instructions](../../tools/fixture-guests/mldsa-linked/README.md).
The examples assume a corpus at `$records` and identical prefixes on
each branch. A different corpus can change the number of calls.

```sh
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8 MAGNETAR_PCS=flock
chain=benchmark-runs/chain32768
bin=crates/magnetar/target/release
slh=tools/fixture-guests/slhdsa
python3 "$slh/check.py" "$bin/slhdsa_bench" "$records" --shake-blocks
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 30 --backend flock --gkr
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 30 --backend flock --shake-blocks
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 271 --backend flock-fast --shake-blocks --worst-case
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --largest --backend flock-fast --shake-blocks
python3 tools/fixture-guests/asm/gen_keccak_shout.py "$chain" --hashes 32768
"$bin/keccak_bench" "$chain" 32768 --shout
"$bin/keccak_bench" "$chain" 32768 --shout --gkr
"$bin/mldsa_fresh_bench" --flock-fast "$shared_guest" 8192
```

The sweep enables phase accounting. Direct timings invoke the binaries
without that instrumentation. To reproduce the Reth controls use the
[prior driver instructions](native-prover.md) and
[comparison tool](../../tools/fixture-guests/compare_workloads.py)
with the same PR 93 fixture and worker counts. Use `--profiles flock/16/8`
for the Slim baseline and `--profiles flock/16/6` for the schedule
experiment, or replace `flock` with `whir` for WHIR. The comparison checks
the block hash, state root, receipts root, row and step counts.
