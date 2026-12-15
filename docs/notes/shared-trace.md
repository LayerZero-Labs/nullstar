# Sharing reserved trace space across binary circuits

See [native proving](native-prover.md) for the subsequent prover changes,
matched controls and timing on the shared layout.

## What the implementation takes from other provers

The comparison criterion is verified time on the same guest, keys, messages,
hash coverage, proof profile and hardware. A smaller local table or a faster
kernel alone does not establish a faster prover.

| Work | Useful mechanism | Decision in Nullstar |
|---|---|---|
| [Jagged polynomial commitments](https://eprint.iacr.org/2025/917) and [SP1's Jagged implementation](https://github.com/succinctlabs/sp1/tree/3cc8f220389d542349660f6d69a8893ba71a8f38/slop/crates/jagged) | Avoid paying the full rounded height of every logical table | Use a fixed permutation to make unused space contiguous across rows. This restricted case needs no new PCS, jagged opening protocol or secret length. |
| [Binius64](https://github.com/binius-zk/binius64/blob/main/ARCHITECTURE.md) and [Flock](https://eprint.iacr.org/2026/1329) | Keep binary values packed and make repeated linear operations cheap | Preserve the bit tables through six low rounds. Add high equality weights of exactly identical blocks, then lift the unmodified arrays. Scale one byte table of each wider address lookup once. |
| [leanVM](https://github.com/leanEthereum/leanVM/tree/bc52cb9742ab423a57ce3322114b0e38b413270f/crates/experimental_prover) and [RISC Zero](https://dev.risczero.com/api/3.0/zkvm/precompiles) | Group expensive repeated operations behind a checked execution interface | Keep one ordered set of records, authenticated endpoint claims and a fixed program-selected relation. Retain the separate compact Keccak guest path for SLH and ordinary execution for Reth. |
| [Hotwire](https://eprint.iacr.org/2026/3226), sections 4 and 5 | Mirror checks for one-hot selectors and aligned pointers to consecutive cells | A possible future primitive for variable-length chains or a vector memory operation. Present W and U locations are public and deterministic. Adding committed one-hot pointers here would duplicate the existing index binding. |
| [BitZ](https://eprint.iacr.org/2026/2141) and [ML-DSA aggregation](https://eprint.iacr.org/2026/2936) | Share one binary commitment with arithmetic subarguments | Keep the prime reshape and BitZ. Prove key hashing, message hashing, matrix expansion, challenge derivation and every permutation. Public recomputation and a fixed signer set are outside this comparison. |

These are design comparisons. The patch is independently implemented in
Nullstar. It copies no third-party code, test vectors or figures and adds no
dependency. The [source and license record](mldsa-related-work.md#source-and-license-record)
covers the pinned SP1, leanVM and RISC Zero revisions. The
[Binius64 README](https://github.com/binius-zk/binius64/blob/main/README.md#license)
declares Apache-2.0 OR MIT. No upstream license grants are assumed for
unreviewed crates, paper implementations or a future source import.

## Placement

Suppose a committed component W consists of 2^b rows of 2^c bits. An
allowlisted circuit has a block of 2^a aligned bits at the same index k*
of each row that is free in **every** instance. Write x for a position in
a block, k for its index and j for the invocation. Positions are little-endian.

```text
logical index      x + (k << a) + (j << c)
physical index     x + (j << a) + (k << (a+b))
reserved interval  [k* << (a+b), (k* + 1) << (a+b))
```

The ordinary columns keep their relative offsets. The reserved interval
starts at a multiple of its size, so the old power-of-two alignment still
holds for every column that fits. The layout constructor checks capacity.
For the two set 44 variants (c,a,k*) = (21,18,6). For the two set 87
variants they are (22,16,60). A test enumerates the canonical Boolean rows
of each variant and checks the allocation bounds, statement, prime,
Keccak and filter regions. A new circuit must establish its own interval.

The verifier selects this profile from `mldsa_lane.trace_layout = "shared-v1"`
in the pinned program. Omission preserves legacy placement and digest
bytes. Unknown values or insufficient capacity cause a refusal. The suffix
`/shared-v1` enters the program digest, proof parameter identity and lane
fork. A verifier must pin these inputs independently of the proof. Any
change to the selectors or their interpretation needs a new version.

For every physical assignment G, define W by the permutation above.
Define the ordinary columns by their fixed restrictions of G. The same
identities hold on multilinear extensions by uniqueness. Mosaic moves
the block coordinates behind the call coordinates on **every** W claim.
In particular, the Boolean reshape is at a general field point and includes
the shared positions. The honest prover copies the ordinary bits back into
the per-call witnesses before proving. Substituting zeros there would give
the wrong polynomial. Ordinary columns never alias each other. Their only
overlap with W is in positions outside every local constraint. This
projection works even when the prover chooses all the unused bits maliciously.

The reusable placement and [Mosaic lift](../../crates/magnetar/src/subprotocols/mosaic.rs)
deal with components and coordinates. Application constants live in
[the lane](../../crates/magnetar/src/mldsa/lane.rs). The verifier never
loads a circuit or chooses an opening plan from prover data. The number
of calls and the public dimensions remain visible. Trace-dependent prover
work can affect timing. There is no constant-time or zero-knowledge claim.

## Work avoided without changing the proof within a profile

* Build the reference execution once per record, using it for the verdict
  and witness. Preserve explicit claimed verdicts in standalone batch tests.
  Copy packed pairs directly from the rows to G.
* For the first six rounds in a packed binary quadratic, a block of 128
  words has the same high equality factor throughout. Compare all three
  input slices with the corresponding block among the first 32. If equal,
  sum their high factors and compute the common low contribution once.
  An unequal bit in any slice keeps the block separate. All later folds
  read the original data. No hashing, probabilistic equality or zero
  residual assumption enters this optimization.
* For 16-bit tree children, absorb the scale in the first byte factor
  before the address pass. Build gate products by expanding the live
  equality coordinates, then duplicating for padded bits whose factors
  are one on both branches. This works for arbitrary guest addresses.

## Measurements

The [raw observations](shared-trace.csv) use the 64 GiB M4 Max, the
`build-fast` profile, 16 Rayon threads and 8 M-lane threads. The candidate
is `add98062f171834765ed1afb1d9d05270a2cf468` (2026-12-15).
The references are the pre-change signature binaries and the earlier
WHIR-optimized PR 93 driver used in the [preceding comparison](optional-circuits.md).
ML timings start before guest preparation and end after verification.
They exclude fixture generation, key generation for signers, signing and
the post-timing uniqueness checks. In the CSV, `prove_s` and
`end_to_end_s` use elapsed wall time. `prove_cpu_s` records processor
time across threads in the ML-DSA prove phase. A blank is unmeasured.
Every measurement uses the experimental
full verifier. Production admission stays disabled.

### Fresh ML-DSA-44 keys

All messages have 512 bytes. The reference uses the original layout,
and the candidate uses shared-v1. Each row below is one observation
with the same records and guest ELF on both sides. The single runs start at test
index zero and reuse prefixes across sizes. The signatures within each
proof have distinct matrix seeds. No derived data are cached across
processes. The profile change intentionally changes the proof digest.

| Backend | Live | Reference prove s | Candidate prove s | Reference total s | Candidate total s | Total speedup |
|---|---:|---:|---:|---:|---:|---:|
| Flock Slim | 128 | 0.753 | 0.736 | 0.925 | 0.898 | 1.03× |
| Flock Slim | 1,280 | 6.391 | 4.865 | 7.174 | 5.581 | 1.29× |
| Flock Slim | 8,192 | 24.741 | 18.916 | 27.683 | 21.497 | 1.29× |
| WHIR | 1,024 | 3.405 | 2.625 | 3.932 | 3.054 | 1.29× |
| Akita | 128 | 1.996 | 2.118 | 3.270 | 3.332 | 0.98× |

The 1,280-record proof uses 2,048 slots, including 768 padding records.
Its permutation argument took 2.354 s of the 4.865 s prove time. Even
eliminating that entire interval with all other costs fixed would leave
2.511 s against the [historical 2.50 s goal](mldsa-fresh-keys.md).
The 2,048-live proof below took only 0.187 s more to prove. Packing the
physical trace saves a dimension but still pays for the padded calls.
Peak resident memory also depends on scratch space and scheduling.
It grew from 4.68 to 6.06 GiB at 1,280 and fell from 18.30 to 15.80 GiB
at 8,192 in these runs.

At 8,192 records the prover reaches **433.1/s** and the entire operation
reaches **381.1/s**. The legacy-layout control at 1,024 records reproduces
the reference proof length and SHA-256 digest on the candidate. Its older
reference run is included for equivalence only. The 16,384-row sample in
the CSV predates the final tree and checkpoint changes. Its timing is
shown only to document the intermediate capacity check.

| Shared Flock Slim | Prove s | Verify ms | Total s | Live/s total | Proof bytes |
|---|---:|---:|---:|---:|---:|
| ML-DSA-44 × 2,048 | 5.052 | 33.3 | 5.776 | 354.6 | 803,777 |
| ML-DSA-44 × 4,096 | 9.697 | 35.0 | 11.040 | 371.0 | 766,572 |
| ML-DSA-44 × 8,192 | 18.916 | 37.2 | 21.497 | 381.1 | 825,284 |
| ML-DSA-44 × 32,768 | 89.387 | 54.2 | 99.291 | 330.0 | 939,767 |
| ML-DSA-87 × 512 | 3.333 | 48.1 | 3.814 | 134.3 | 749,914 |

The largest completed proof reached the new test generator limit.
At 32,768 calls the physical trace occupies 8 GiB, the same size as the
16,384-call legacy layout. The reported peak was 33.41 GiB. In the large
GKR the prover keeps five checkpoints and at most five replayed layers
per permutation instead of storing all 25. Two rounds of the largest
binary lift are streamed. Both choices depend only on public dimensions.
No test establishes the maximum possible batch.

The 8,192-record permutation argument took 9.154 s. Trace commitment
and opening took 1.574 and 1.556 s. Prime work took 3.717 s. A target
of 1,000/s permits 8.192 s for **everything**. The 32,768-record run
spent 35.291 s in the permutation argument and 12.690 s in the filter,
and has a larger grinding charge. These phases include parallel work.
Do not sum nested timings. The next experiment should compare a
batched round argument with the same endpoint, padding, lookup and
challenge checks, together with a lower-cost prime bridge. Each change
needs its own cost and loss accounting. The public-work split in the
paper answers a different question.

### Disjoint test keys across successive proofs

A second Flock Slim series used consecutive ranges from index 8,192
through 15,231. Each proof had fresh keys within the series. Both drivers
received the same inputs in a pair. The first driver alternated and the
sizes followed the order in the reproduction command. These inputs overlap
the separate 32,768-record capacity test. All 20 proofs verified. The table
reports medians with the observed minimum and maximum in parentheses.

| Live | Version | Prove s | Total s | Prove CPU-s | Peak GiB | Verify ms | Proof bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| 128 | Reference | 0.804 (0.751–1.265) | 0.975 (0.943–1.433) | 10.46 | 0.81 | 29.6 | 529,266 |
| 128 | Shared | 0.690 (0.640–1.589) | 0.896 (0.808–1.750) | 8.73 | 0.65 | 30.0 | 498,450 |
| 1,280 | Reference | 6.426 (6.296–6.798) | 7.234 (7.098–7.596) | 91.43 | 4.68 | 34.7 | 814,053 |
| 1,280 | Shared | 4.890 (4.783–5.103) | 5.604 (5.484–5.810) | 69.16 | 6.06 | 35.3 | 803,780 |

All five 1,280-record pairs improved. The ratios of reference to candidate
medians are **1.31× proving** and **1.29× end to end**. The smaller case
improved in four of five pairs. The last 128-record trial took 1.750 s
in total against 0.975 s for the reference. No samples were discarded.
At 1,280 the new prover still needs 1.96 times the historical 2.50 s
proving budget and 6.08 times the current reference median for 128.
These timings cover all hashes and keep the same public input convention.

### Independent Reth, SLH and ordinary RV64 controls

All 22 pairs had identical proof lengths and SHA-256 digests. The
Reth driver is the separate PR 93 control. SLH uses the same fixed
SHAKE-128s guest and compact Keccak table with authenticated CPU reads.
The shared layout applies only to the linked lane. Address-tree changes
apply to all guests. These are wall times in seconds. For three pairs
the columns give separate medians. Single pairs do not establish
statistical significance.

| Workload | Backend | Pairs | Prove, before → after | Total, before → after |
|---|---|---:|---:|---:|
| Reth 26439257 | Flock Slim | 1 | 10.582 → 10.221 | 12.958 → 12.577 |
| Reth 26439257 | WHIR | 1 | 10.757 → 10.490 | 13.114 → 12.840 |
| Reth 26447715 | Flock Slim | 1 | 17.936 → 17.495 | 21.373 → 20.890 |
| Reth 26447715 | WHIR | 1 | 17.847 → 17.621 | 21.262 → 21.035 |
| SLH × 486 | Flock Fast | 1 | 33.293 → 33.465 | 40.448 → 40.532 |
| SLH × 30 | Flock Slim | 1 | 2.436 → 2.347 | 2.886 → 2.783 |
| SLH × 30 | WHIR | 1 | 2.631 → 2.553 | 3.047 → 2.967 |
| SLH × 1 | Akita | 3 | 1.489 → 1.508 | 2.585 → 2.621 |
| Memory operations | Flock Slim | 3 | 0.078 → 0.078 | 0.103 → 0.103 |
| Memory operations | Akita | 3 | 1.100 → 1.087 | 1.678 → 1.679 |
| Multiply and divide | Flock Slim | 3 | 0.101 → 0.102 | 0.127 → 0.128 |
| Multiply and divide | WHIR | 3 | 0.169 → 0.169 | 0.201 → 0.200 |

Both block controls were 1–3% faster end to end. There is no full
Akita block result. At 486 signatures the SLH result was essentially
flat. Smaller batches were mixed. The ordinary guest medians moved
by at most about 1.2% end to end. An earlier attempt to unroll every
byte lookup slowed the tree stage. It was removed before the final
comparisons. Preliminary timings during compilation are excluded.
A compact checked chain relation remains a separate design project.
Any change must authenticate address construction, chain length,
padding, message digest and root equality for each invocation.

### Reproduction

Build the two signature drivers from `crates/magnetar`, then run from the
repository root. Use the exact same command with the same counts and first
index on the comparison branch. To compare layouts in one invocation, set
`old` to the path of the original driver. For a within-revision comparison
use the new binary for both paths. With the same layout, `--baseline`
still checks proof equality.

```sh
(cd crates/magnetar && cargo build --locked --profile build-fast --bin mldsa_fresh_bench --bin slhdsa_bench)
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
driver=crates/magnetar/target/build-fast/mldsa_fresh_bench
fresh=tools/fixture-guests/mldsa-linked/fresh.py
MAGNETAR_PCS=flock python3 "$fresh" "$driver" --layout-baseline "$old" --counts 8192
MAGNETAR_PCS=flock MAGNETAR_TIMING=1 MAGNETAR_MEASURE=1 python3 "$fresh" "$driver" \
  --layout-baseline "$old" --first 8192 --counts 128 1280 1280 128 128 1280 1280 128 128 1280
MAGNETAR_PCS=flock python3 "$fresh" "$driver" --shared-trace --counts 32768
MAGNETAR_PCS=flock python3 "$fresh" "$driver" --shared-trace --set 87 --counts 512
MAGNETAR_PCS=whir python3 "$fresh" "$driver" --layout-baseline "$old" --counts 1024
MAGNETAR_PCS=akita python3 "$fresh" "$driver" --layout-baseline "$old" --counts 128
```

The minimum ordinary CPU shape means the current guest needs at least
128 padded slots for set 44 or 512 for set 87 to use this profile.
For smaller batches omit the flag. The capacity rule is checked against
the actual layout, independent of those examples. The test generator's
raised cap concerns the linked guest. The original bitmap guest still
has 256 result bits. The [control procedure](optional-circuits.md) and
[ledger instructions](../report/MAINTAINING.md#check-the-optional-circuit-ledgers)
describe the independent Reth and SLH fixtures and security checks.

See the [security review](../security/optional-circuits-review.md) for the
remaining assumptions. No production soundness claim follows from these
measurements or from matching honest proofs.
