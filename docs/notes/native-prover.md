# Native proving with fresh signing keys

For the subsequent [Keccak endpoint measurements](keccak-endpoints.md),
see the separate review of program binding and SHAKE input checks.

The implementation under review is `0d0017502c9bb43da02de86d7bc908f78687e51e` (2026-12-15).
The comparison starts at `add98062f171834765ed1afb1d9d05270a2cf468`.
This is experimental full-program verification through `verify_unadmitted`.
The [review](../security/optional-circuits-review.md) explains the remaining
security assumptions. Public admission is still closed.

## What counts as a signature

One proof covers 8,192 distinct ML-DSA-44 public keys and their 512-byte
messages in the V18 shared layout. Every counted record has a valid signature.
The guest checks each verdict against its index and reports success and the
live count. The driver checks the expected output, shape and distinct matrix
seeds. Across the three timed batches the deterministic test-key ranges begin
at 8,192, 16,384 and 24,576. All 24,576 matrix seeds differ. Nothing learned
about a signer carries into the next proof. These are ordinary valid test
records with changing keys. They do not establish a worst-case latency bound
for all rejection patterns, signature inputs or proof-of-work searches.

The statement binds the trusted advice commitment. The relying application
must pin that commitment and the guest. All public-key, message, challenge
and matrix-expansion hashes stay in the relation. There is no split hash
mode. No time for public recomputation has been moved to an uncounted
verifier. The test corpus generator, signing, guest compilation and build
are outside the timers. Each proof starts in its own process. The driver
timer includes guest input loading, witness assembly, trusted commitment,
key setup, proving and verification. The process timer also includes
startup, checking the benchmark corpus, computing the proof digest and
exit. Rates use total live records divided by total seconds.

## What changed

* The generic packed sumcheck computes the constant and leading coefficients
  used by interpolation. In the linear term, complementary positions from
  two half-words share one lookup. The cyclic specialization keeps a single
  25-word state and at most 13 folded triples. It preweights one input,
  accumulates products before reduction and reuses per-proof storage.
* Identical trailing Keccak inputs share saved states and copy weights
  through the eleven state coordinates. The prover compares all 1,600 input
  bits and checks every required output slot, including its padding. It
  reconstructs the complete copy domain for the copy sumcheck. It uses
  the same equality identity for the linear wiring fold.
* Eight-position ExpandA samples with identical acceptance and rank masks
  can share their first three messages. Uncommon masks take the literal
  path. The full rows at the sampled point still include all padding.
* The prime lane reuses public NTT constants, packs bounded words directly,
  precomputes subset sums for 64-copy transposes and alternates fold buffers.
  Signs, divisibility, quotient bounds and record-derived data are unchanged.
* The generic guest RAM prover postpones untouched, aligned 1,024-word pages
  of a large initial memory image. Their read-address polynomial vanishes
  throughout those local rounds. It reinserts each page at its actual folded
  value before pages can interact. Small images and dense traces take the
  previous path.

The verifier has no dispatch on trace contents. These choices leave the
proof bytes invariant within a fixed profile. Flock Fast is an existing,
separately identified PCS profile. Switching from Slim to Fast changes
the proof, its size and the work of the verifier.

The [related work and licenses](mldsa-related-work.md#source-and-license-record)
and [design comparison](shared-trace.md#what-the-implementation-takes-from-other-provers)
describe the background. The cyclic gate treatment uses the same general
idea of repeated Keccak layers as [leanVM](https://github.com/leanEthereum/leanVM/tree/bc52cb9742ab423a57ce3322114b0e38b413270f/crates/experimental_prover/keccak_gkr).
The prime conversion retains [BitZ](https://eprint.iacr.org/2026/2141).
This patch was written independently. No third-party code or assets were
copied and no dependency was added. For differences in statement and cost
from [ePrint 2026/2936](https://eprint.iacr.org/2026/2936), see the
[comparison](mldsa-related-work.md).

## End-to-end measurements

The test machine was a 64 GiB M4 Max running macOS on AArch64, using Rust
1.95.0 with LLVM 22.1.2, native instruction selection, thin LTO, one codegen
unit and release optimization. The executable enabled Flock only. Rayon used
16 threads with the M lane setting at 8. The trace has 2,147,483,648 bytes.
The command in the [benchmark guide](../../tools/fixture-guests/mldsa-linked/README.md#measuring-the-native-prover)
regenerated the corpus. These are its individual observations, labeled
`fresh-run` in the [per-proof records](native-prover.csv).

| First key | Prove (s) | Verify (ms) | Through verification (s) | Verified/s | Whole process (s) | Proof bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 7.180 | 31.45 | 7.856 | 1,043 | 7.963 | 1,252,187 |
| 16,384 | 7.709 | 31.54 | 8.403 | 975 | 8.506 | 1,252,189 |
| 24,576 | 7.567 | 31.67 | 8.249 | 993 | 8.353 | 1,252,186 |

Across 24,576 records the command took 22.456 s in the proving call,
24.508 s through verification and 24.821 s across whole processes.
This gives 1,094 signatures/s inside the prover call,
**1,003 verified signatures/s** and **990 signatures/s** over process
lifetimes. The margin over the requested driver-timer target is about
68 ms across the three proofs. Two individual batches fall short of
1,000/s. Inter-run noise, processor scheduling and the nonce search all
matter at this margin. There is no guarantee of sustained throughput.

On identical inputs the first isolated sequence (`compact-default`) took
24.470 s through verification and 24.780 s over the processes. An alternate
BitZ lookup schedule (`compact-l22`, `BITZ_LOOKUPS=2,2`) took 25.155 s
and 25.478 s. We retained the default. The proof SHA-256 for each record
range was identical across these runs. The repetitions reuse the corpus
and are not additional unique signatures. A separate 16,384-record
development run on keys starting at zero took 18.636 s through
verification with phase timing enabled (879/s).

In development, a profile-guided build using training keys 0 through 1,023
improved isolated proving on an intermediate revision but increased time in
assembly. It delivered 898/s versus 955/s through verification in the native
build on the same three batches before compacting the saved states. The
native measurements above do not use profile-guided optimization.

The same release recipe from a clean target directory produced the same
SHA-256 for the Mach-O `__TEXT,__text` section. Its first sequence
(`clean-build`) took 25.592 s through verification (960/s). Repeating after
the controls (`clean-warm`) took 26.880 s (914/s). All proof digests still
matched. Across **all four default sequences**, throughput was **1,056/s**
in the prover, **969/s** through verification and **952/s** over whole
processes. The sequence names distinguish the observation order and
binaries. They give no evidence of a specific cause for the variability.
The first two reached the target. The pooled verified rate fell short by
about 3.1%. Use that distinction when budgeting a service.

## Separating the changes

[Same-input profile comparisons](native-profiles.csv) use a separate batch
of 8,192 records at index zero. The two builds use the candidate code.
The portable development profile includes all three backends. The native
release binary enables only Flock. Each row is one observation.

| Candidate build | Flock profile | Prove (s) | Through verification (s) | Proof bytes |
|---|---|---:|---:|---:|
| build-fast | Slim | 19.299 | 20.156 | 825,284 |
| build-fast | Fast | 18.353 | 19.172 | 1,252,190 |
| native release | Slim | 9.058 | 9.775 | 825,284 |
| native release | Fast | 8.255 | 8.943 | 1,252,190 |

The earlier implementation under the same build-fast Slim settings took
23.553 s for this batch. The matched source change therefore measured
1.17× end to end and 1.07× within the proving call. Much of the remaining
difference came from the build. Changing from Slim to Fast in the native
build saved 0.832 s on this input and increased proof bytes by 51.7%.
Only compare proof hashes within each profile. The per-profile hashes
match across builds.

## Separate workload controls

The [paired measurements](native-controls.csv) use build-fast with all
three backends and the same 16/8 worker settings for both revisions.
The comparison holds the program, records, guest mode and backend fixed
per pair. Reth uses the independent PR 93 driver and fixtures, with block
hash, state root, receipts root and step checks. The ordinary memory guest
uses the same driver. SLH-DSA-SHAKE-128s runs its own guest with binding
tests. Neither signature circuit is inside Reth.

Each arrow goes from the previous revision to this implementation. The
ratio divides the previous time through verification by the candidate time.
Reth and SLH use the means of two observations per revision, reversing the
order on the second pair. ML-DSA and the memory guest have one pair each,
previous first. These are small samples. All 20 pairs have identical proof
lengths and SHA-256 digests within a pair.

| Guest | Backend | Prove (s) | Through verification (s) | Ratio |
|---|---|---:|---:|---:|
| ML-DSA-44 × 128 | Akita | 2.324 → 2.207 | 3.724 → 3.491 | 1.067× |
| ML-DSA-44 × 1024 | WHIR | 2.920 → 2.843 | 3.385 → 3.072 | 1.102× |
| ML-DSA-44 × 8192 | Flock Slim | 20.739 → 19.299 | 23.553 → 20.156 | 1.169× |
| SLH-128s × 30 | Flock Slim | 2.591 → 2.575 | 3.036 → 3.024 | 1.004× |
| SLH-128s × 30 | WHIR | 2.796 → 2.805 | 3.227 → 3.239 | 0.996× |
| SLH-128s × 1 | Akita | 1.593 → 1.592 | 2.775 → 2.753 | 1.008× |
| Memory operations | Akita | 1.174 → 1.162 | 1.870 → 1.827 | 1.024× |
| Memory operations | WHIR | 0.102 → 0.098 | 0.134 → 0.130 | 1.030× |
| Memory operations | Flock Slim | 0.079 → 0.077 | 0.106 → 0.102 | 1.037× |
| Reth 26439257 | Flock Slim | 11.314 → 11.486 | 13.746 → 13.912 | 0.988× |
| Reth 26439257 | WHIR | 11.613 → 11.825 | 14.049 → 14.280 | 0.984× |
| Reth 26447715 | Flock Slim | 19.613 → 20.078 | 23.127 → 23.626 | 0.979× |
| Reth 26447715 | WHIR | 19.491 → 19.793 | 23.023 → 23.331 | 0.987× |

The ML-DSA observations improved across all three backends. SLH moved
by less than 1% in either direction and its per-signature permutation
cost still dominates. Both Reth blocks were consistently slower, even
when executed first. The paired mean increased by 1.2% to 2.2%.
The ordinary memory guest improved slightly. Treat the block regression
as outstanding. These timings cannot determine which code change or
build effect caused it. The specialized ML-DSA code does not run for Reth.

### Native settings on the other guests

On the candidate code, the same CPU-specific release settings also
reduced time for the larger Flock Slim controls. Each native observation
is a single separate run. The first two time columns include verification.
All four proof digests matched build-fast. These measurements change the
build and enabled backend set. They cannot establish an improvement from
the source changes alone.

| Guest | build-fast (s) | Native release (s) | Native prover (s) |
|---|---:|---:|---:|
| SLH-128s × 30 | 3.024 | 2.109 | 1.684 |
| Memory operations | 0.102 | 0.115 | 0.072 |
| Reth 26439257 | 13.912 | 8.931 | 6.951 |
| Reth 26447715 | 23.626 | 15.345 | 12.473 |

For SLH, build in `crates/magnetar` using the flags below. The Reth
measurement applied those settings to the same separate PR 93 control
driver used for the paired controls. It is not part of the signature guest.
The small memory guest was slower end to end under this build.

```sh
RUSTFLAGS="-C target-cpu=native" CARGO_PROFILE_RELEASE_DEBUG=0 \
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --release --locked \
  --no-default-features --features pcs-flock --bin slhdsa_bench
```

Use the [workload instructions](optional-circuits.md) for the PR 93
driver, fixture provenance and SLH batch selection. This build is for the
host CPU. Keep portable settings when redistributing binaries to other
machines.
