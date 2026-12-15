# Optional circuits on a common trace

The [shared trace follow-up](shared-trace.md) measures the next revision,
including a distinct layout identity. The results below remain the
predecessor measurements.

On a 64 GiB M4 Max, one proof verified 16,384 ML-DSA-44 signatures.
The best measured end-to-end rate was 306 signatures/s at 8,192 live
records. All keys may change. The 486-record SLH-SHAKE-128s proof
took 41.70 s end to end. The two Ethereum blocks improved about 6%
on WHIR and 1% on Flock. These are independent workloads.
See the [capacity measurements](#capacity-and-throughput), [paired results](#paired-results) and [review boundary](#changes-and-equivalence-argument).

## Design decision

Keep RV64 execution and its verifier independent of application names. An optional circuit
has a fixed mathematical relation and a public shape. A computation can have many private
invocations of that relation. The *program* determines the permitted operations. The
verifier must reconstruct their public shape from the pinned program, parameters and
statement. It never asks the prover which constraints to verify. Public dimensions, caps
and the selected backend remain visible. The goal is verification independent of private
control flow and row contents at fixed public shape.

There are three possible places to introduce concurrency.

| Boundary | What gets parallelized | Cost and obligations |
|---|---|---|
| Preparation from committed values | Matrix application, permutation states, arithmetic tables | No new transcript. Limit the lifetime of temporary storage. |
| Existing proof lanes | CPU, multiplication, compact Keccak and linked signatures | Use existing domain-separated seeds, digests, joins and openings. |
| Additional proof forks | Independent proofs of arithmetic, bits and lookups | Changes challenge derivation, binding, proof grammar and the soundness ledger. Needs a new version and analysis. |

Use the first two in the current protocol. The third is an option for a future version.
The common bit witness W already connects the binary and prime arguments through BitZ
and openings. Splitting the witness across two independent commitments would add a
consistency proof, more openings and another failure term. Keep a single commitment
to each value and make the *evaluation* of constraints cheaper first.

## Contract for an additional circuit

1. Reconstruct the program identity and layout before trusting any lane bytes. The RV64
   program table fixes enabled compact operations. [Module validation](../../crates/magnetar/src/zkvm/prover/modules.rs)
   checks the placement and capacity of the protected advice region. For linked ML-DSA,
   the public lane fixes the parameter set, message mode and log batch size. Pin the
   expected records commitment independently of the prover. The live prefix is checked
   by the guest and the expected public output.
2. Bind trace, program and advice commitments before deriving challenges. A module
   proves its local relation and contributes claims on named components at fixed
   coordinates. Every claim must be consumed exactly once by the existing reductions
   and authenticated openings. A side proof of a permutation without its CPU reads,
   consumed output and memory ordering would leave a gap. The [Keccak lane](../../crates/magnetar/src/zkvm/prover/keccak_shout/lane.rs)
   and CPU lookup jointly provide those checks. The [ML-DSA link](../../crates/magnetar/src/mldsa/link.rs)
   binds the ordered trusted records, committed witness and guest-visible verdicts.
3. Require precisely the prescribed sections, consume each transcript fully, and
   join in canonical order before drawing the batching randomness. A worker can
   compute deterministic arrays early. It cannot sample a challenge on behalf of a
   later stage. A local decision to run serially must produce identical proof bytes.
4. A verifier for a new relation would need an allowlisted version, canonical
   constraint generator, committed component offsets and a fixed opening plan.
   Reject mismatched program/shape, missing or extra proofs, aliasing, bad padding,
   duplicate invocation indices, stale reads, changed outputs and unused claims.
   Do not infer the operation list from the private witness or accept executable
   constraints from proof bytes. Keep the current closed set of operations until
   an extension has a complete specification.

## How the existing verifier specializes

There are two integration points. They serve different memory models.

* A guest that needs a permutation invokes the existing compact Keccak module.
  [Module validation](../../crates/magnetar/src/zkvm/prover/modules.rs) matches the
  descriptor list against the program table and validates placement, alignment,
  ordering and bounds. The [lane](../../crates/magnetar/src/zkvm/prover/keccak_shout/lane.rs)
  and [lookup](../../crates/magnetar/src/zkvm/prover/keccak_shout/lookup.rs) connect
  the permutation checks to CPU accesses. SLH stays an RV64 program using this
  primitive. The compact code needs the `pcs-flock` build feature even when the
  selected commitment backend is WHIR or Akita.
* A guest consuming a table of signature verdicts uses the existing
  [linked lane](../../crates/magnetar/src/mldsa/link.rs). Its Boolean,
  arithmetic, filter and permutation claims address one W. The link also checks
  the ordered trusted advice and guest-visible verdicts. The [frontend schedule](../../crates/magnetar/src/zkvm/prover/frontend.rs)
  handles the transcript forks and join, then Mosaic reduces the claims for PCS
  verification. The verifier derives weights from the canonical circuit. Its
  fixed circuit work can be substantial even for one signature.

For an ordinary guest neither integration point needs a new witness, proof section
or verifier key. A relying application still pins the program, public parameters,
input commitment and required output. In the signature benchmarks the live count
and the guest's check of each verdict matter. A proof of correct verification that
returns false would not by itself establish that a signature is valid. Verification
can depend on public shape, including a padded length, and the verifier learns the
public outputs. There is no claim of trace privacy, constant verification cost or
constant-time execution.

An important composition test is the [prime-lane census](../../crates/magnetar/src/mldsa/prime/attacks.rs).
The arithmetic relation by itself admits some noncanonical representatives.
The [Boolean comparisons](../../crates/magnetar/src/mldsa/circuit/tests.rs)
supply the range checks. A split into independently committed circuits would
require a proof that both use identical coefficient bits in the same order.
Matching just the residues, roots of unrelated trees or claimed verdicts would
lose this property. Keeping W shared also binds the filter to the exact sampled
bytes and the mapped arithmetic rows.

## Changes and equivalence argument

At fixed parameters the accepting relation depends only on the unmodified verifier.
For any bytes an adversarial prover can emit after this patch, it could have emitted
those same bytes before the patch. Thus a new prover cannot enlarge the set of
statements accepted by that verifier. This argument requires the same application
checks, statement encoding, parameters, challenges and verifier implementation.
It preserves any existing limitations too. It gives no independent assurance about
the soundness or admission of that verifier. These benchmarks use
`verify_unadmitted`. Tests check completeness and the absence of unintended
changes to shared code on sampled inputs.

1. **Independent wiring.** [Binary tiles](../../crates/magnetar/src/subprotocols/binary.rs)
   transpose 64 calls into bit masks. XOR, complement and AND act independently
   on each bit. A second transpose restores copy order, including the zero
   padding of sparse rows. [Replay](../../crates/magnetar/src/mldsa/circuit/replay.rs)
   never reuses keys or derived values. It checks every permutation input against
   that call's reference trace, runs Keccak-f, and fills covered unused slots with
   Keccak-f of zero. The scalar implementation covers small batches. Circuit
   construction for verification stays independent of replay.
2. **Packed quadratics.** [Binary sumcheck](../../crates/magnetar/src/subprotocols/sumcheck/packed.rs)
   computes the constant and quadratic coefficients of the suffix sum of
   A·B + C. At each adjacent pair the latter is (A₀ + A₁)(B₀ + B₁). In
   characteristic two, equality weighting gives a cubic. The running claim
   and the two coefficients determine the missing coefficient when the
   leading equality prefix and the current challenge coordinate are nonzero.
   A zero coordinate takes the direct path. A zero prefix annihilates the
   polynomial and requires a zero claim. The prover still checks the terminal
   equation. The first six rounds read packed bits, then the existing product
   prover consumes the bound values. The small and reference paths serve as
   independent message oracles.
3. **Prime-field and lookup work.** The [prime kernel](../../crates/magnetar/src/subprotocols/fpcheck/quadratic.rs)
   sums Q(0), Q(1) and the quadratic coefficient a before multiplying by the
   common affine equality factor. Q(t+2) − 2Q(t+1) + Q(t) = 2a recovers Q(2)
   and Q(3) without division. BitZ still receives every bit of the committed
   region. Its [low layers](../../crates/magnetar/src/subprotocols/bitz/passes.rs)
   can accumulate products directly from a word when a pair fits. The [filter](../../crates/magnetar/src/mldsa/expand_filter.rs)
   reads its first rows from W. It drops a line product only when a factor
   vanishes at **both** endpoints. Every padded rank and acceptance bit still
   enters the folds and final openings.
4. **Scheduling.** The F2 prover owns the only mutable channel during
   [overlapping preparation](../../crates/magnetar/src/mldsa/batch.rs). A second
   task prepares the first Keccak instance from immutable W for at most 2¹⁷
   permutation copies. It receives no channel. The state buffer borrows its
   source by construction. Every output and every unused word is checked.
   Prime reshape and matrix construction also share an immutable witness.
   The separate [compact Keccak sumcheck](../../crates/magnetar/src/keccak/outer.rs)
   factors equality over low and high copy bits, extending the final partial
   tile with zeros. It binds low bits first in the original order. The check,
   challenge and proof-of-work target of every round are unchanged.

This is a partial transfer of the [research ideas](mldsa-related-work.md).
Independent Fiat–Shamir transcripts for the internal ML-DSA proofs, a replacement
cross-field argument, and outsourcing any hash to the verifier would change
the protocol. This branch implements none of those changes. No external prover was
imported. The WHIR optimization modifies the
existing vendored [Plonky3 code](../../third-party/plonky3-0d803737/binary-dft/src/butterfly/poly64/neon.rs)
at upstream commit `0d803737b681774186cd283b1fd2d8e493655c82`. It is dual
licensed under [MIT](../../third-party/plonky3-0d803737/LICENSE-MIT) or
[Apache-2.0](../../third-party/plonky3-0d803737/LICENSE-APACHE).
See the [modification notice](../../third-party/plonky3-0d803737/MODIFICATIONS.md)
and [prover patch](../../third-party/plonky3-0d803737/local-prover.diff).
The protocol-bound `local.diff` is unchanged.

## Performance tests

The target is 1,024 fresh ML-DSA-44 signatures in at most 1.024 seconds, including
the linked proof. Track assembly and verification separately and also report the
full wall time. Require the same ordered inputs and verified proof digest for
each prover-only change. Keep the full hashes including ExpandA, tr, message,
challenge expansion and final SHAKE. Treat the SLH-SHAKE-128s guest, Reth blocks
and unmodified RISC-V fixtures as independent workloads. Compare different
backends only within the same statement and configuration. Report capacity,
verification time and any regressions. A speedup of a kernel alone cannot meet
the throughput target.

### Measurements on fresh keys

The pre-change branch is `e2875498`. The Flock and Akita comparisons use
`88a5c8fad77f06719615dada2f889766c6eac399`. WHIR pairs use the subsequent
transform fix at `11fdbb0bdf17899ac5e14565bcb02d6526f0c4e1`.
All builds use the same default build features, `build-fast` profile, 16 Rayon
threads and eight lane workers on a shared 64 GiB M4 Max. Each run starts
a new prover process. The [raw pairs](optional-circuits.csv) record the
proof digest, byte count, verification time and available phase counters.
Within a pair we check identical statements and proofs. The order reverses
between repetitions and between Flock and WHIR. Times are arithmetic means
in seconds, with the baseline on the left. Ratios divide the two means.
The host was shared, so small differences and single runs are inconclusive.

The interval for proving starts at `e2e::prove`. The end-to-end interval
includes assembly, setup, proving and verification. It excludes generating
signatures, building guests, fixture preparation, benchmark postprocessing
and the block driver's diagnostic instruction census. Reported rates divide
the number of **live** signatures by the measured interval. These per-proof
rates do not establish steady-state service throughput.

For the primary comparison the [fresh-key driver](../../tools/fixture-guests/mldsa-linked/fresh.py)
uses 512-byte messages, ML-DSA-44, and successive ranges starting at 0,
1,024 and 2,048. All matrix seeds within each batch are distinct. The 2,048
record pair starts at 6,144. Adjacent sizes, backends and capacity tests
can reuse fixture indices. The implementation does no preprocessing of
those keys. For a single pair, substitute the paths to the two binaries
built at the above commits.

```sh
RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8 MAGNETAR_PCS=flock \
  python3 tools/fixture-guests/mldsa-linked/fresh.py "$candidate" \
  --baseline "$baseline" --counts 1024 --first 0
```

For SLH and ordinary RV64 guests use the [SLH guide](../../tools/fixture-guests/slhdsa/README.md)
and [workload comparison driver](../../tools/fixture-guests/compare_workloads.py)
as in the [previous controls](prover-optimizations.md). The Reth control
uses the guest, block fixture and driver from [PR 93](https://github.com/LayerZero-Labs/nullstar/tree/651c818c8019d8aba70a0374dcfc6bff3fafdec0). The local
driver excludes the unrelated products variant. Block hash, state root, receipts root, instruction
and row counts are checked against the fixture. Neither signature workload
runs inside a Reth proof.

### Where 1,024 signatures spend the time

| Flock Slim, mean seconds over three pairs | Baseline | Candidate |
|---|---:|---:|
| Linked lane assembly, before proving | 0.450 | 0.344 |
| Main slot commitment | 0.347 | 0.351 |
| F2, including any overlapping Keccak preparation | 0.932 | 0.222 |
| Keccak GKR after the F2 phase | 2.239 | 1.304 |
| ExpandA filter | 0.363 | 0.097 |
| Prime lane including BitZ | 0.996 | 0.892 |
| Main slot opening | 0.297 | 0.300 |
| **Whole proving interval** | **5.461** | **3.455** |
| Verification | 0.032 | 0.032 |
| **End to end** | **6.017** | **3.904** |

Phase spans can overlap and the table omits some phases. In particular,
compare F2 plus Keccak together because state preparation moved between
their timers. The two spans together fell from 3.171 to 1.526 seconds.
BitZ used 0.806 of the new 0.892 seconds in the prime lane. For scale,
the entire proving interval used 48.6 CPU-seconds, down from 77.8.
Finishing it in 1.024 seconds on 16 cores would allow at most 16.4
CPU-seconds for the same work. That budget is optimistic about thread
utilization, core asymmetry and memory traffic. Removing the entire
1.304-second Keccak span would still leave 2.151 seconds of proving in
this schedule. The bottleneck extends across the proof.

At the same count the live relation contains 106,496 Keccak-f applications.
The power-of-two layout covers 131,072, including the mandatory unused-slot
checks. The measured 1.304-second phase works out to about 100,500 covered
permutations/s, excluding preparation, commitments and openings. This
cannot be compared as a stand-alone hash proof or as signatures/s.

### Capacity and throughput

These additional [capacity runs](optional-circuits-capacity.csv) each used
one linked proof and the distinct-key prefix starting at index zero. The
Flock Slim prover binary is from `88a5c8fa`. The larger fixture generator at
`ba243d9c` permits 16,384 records. This changes a test limit only.

| ML-DSA-44 records | Prove s | Verify ms | End to end s | Prove sig/s | End to end sig/s | Proof bytes | Sampled peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 12.076 | 36.1 | 13.574 | 339.2 | 301.7 | 791,368 | 9.30 |
| 8,192 | 24.043 | 38.9 | 26.761 | 340.7 | 306.1 | 836,010 | 18.29 |
| 16,384 | 51.550 | 46.7 | 56.856 | 317.8 | 288.2 | 911,671 | 36.26 |

The largest proof is one sample at the fixture limit. The best observed
end-to-end rate of 306.1/s needs a further 3.27× speedup to reach 1,000/s. Doubling the largest
run's sampled memory would exceed the host's physical RAM. This estimates
the next size's risk and does not establish a protocol maximum. To reproduce,
invoke the fresh-key command once per count, without `--baseline` and with
`--first 0`.

A 1,280-record batch in 2,048 slots took 6.807 seconds end to end. Filling
all slots took 7.112 seconds for 60% more live records. The [range proposal](mldsa-fresh-keys.md#one-proof-with-exact-live-ranges)
would require a separately reviewed change to the statement and openings.
The primary power-of-two tests already have no call padding.

The 486-record SLH-SHAKE-128s prefix consumed 1,046,913 permutation slots
out of 1,048,576. It used Flock Fast. Its proof contained 1,137,959 bytes.
This run averaged 14.1 signatures/s during proving and 11.7/s over the
complete measurement. Compact Keccak folding fell from 8.419 to 6.712 seconds.
The reservation still guarantees space for 271 arbitrary records under
the existing [worst-case count](slh-dsa-128s.md). A larger fixed guarantee
would need a different reservation or a different way to bind the table.

### WHIR regression and fix

In the first build the two WHIR block tests were 10% and 13% slower end
to end. Reversing the order reproduced the regression. On block 26439257
the main codeword and Merkle step took about 2.3 seconds versus 1.2 on the
baseline. Profiling during that step found substantial work in out-of-line
array helpers in the AArch64 Poly64 transform. The binary kernel now
uses explicit loops over pairs for the two-row and eight-row cases. For
each pair (x,y) and twiddle t the forward output is (x+ty,y+x+ty). The
inverse first recovers y by XORing the two outputs, then recovers x with
the same product. No twiddle, radix, domain or field representation changes.
The branch keeps the portable and x86 implementations. The new comparison
uses newly measured baselines alongside the rebuilt WHIR binaries.
Across the new pairs the mean WHIR commitment encoding and tree spans
summed to 1.292 → 0.707 seconds on block 26439257 and 2.503 → 1.429
on 26447715. The measurements support a change on this ARM host.
They provide no speed estimate for non-ARM implementations.

### Paired results

| Workload | PCS | Pairs | Prove s | End to end s | End-to-end speedup |
|---|---|---:|---:|---:|---:|
| Ethereum 26439257 | Flock Slim | 2 | 10.646 → 10.507 | 13.067 → 12.878 | 1.01× |
| Ethereum 26439257 | WHIR | 2 | 11.934 → 11.136 | 14.358 → 13.516 | 1.06× |
| Ethereum 26447715 | Flock Slim | 2 | 18.285 → 18.174 | 21.797 → 21.596 | 1.01× |
| Ethereum 26447715 | WHIR | 2 | 19.612 → 18.278 | 23.118 → 21.743 | 1.06× |
| collatz-range | Flock Slim | 1 | 0.352 → 0.322 | 0.425 → 0.391 | 1.09× |
| collatz-range | WHIR | 1 | 0.391 → 0.360 | 0.507 → 0.463 | 1.09× |
| memory-ops | Akita | 2 | 1.128 → 1.104 | 1.739 → 1.686 | 1.03× |
| memory-ops | Flock Slim | 2 | 0.084 → 0.078 | 0.109 → 0.104 | 1.05× |
| memory-ops | WHIR | 2 | 0.108 → 0.105 | 0.140 → 0.136 | 1.02× |
| ML-DSA-44 × 1,024 | Flock Slim | 3 | 5.461 → 3.455 | 6.017 → 3.904 | 1.54× |
| ML-DSA-44 × 1,024 | WHIR | 1 | 6.837 → 3.441 | 7.475 → 3.958 | 1.89× |
| ML-DSA-44 × 128 | Flock Slim | 2 | 0.952 → 0.684 | 1.123 → 0.852 | 1.32× |
| ML-DSA-44 × 128 | WHIR | 2 | 1.305 → 0.912 | 1.485 → 1.094 | 1.36× |
| ML-DSA-44 × 1,280 | Flock Slim | 1 | 9.495 → 6.065 | 10.449 → 6.807 | 1.54× |
| ML-DSA-44 × 2,048 | Flock Slim | 1 | 10.119 → 6.361 | 11.093 → 7.112 | 1.56× |
| ML-DSA-44 × 4 | Akita | 2 | 1.467 → 1.415 | 2.765 → 2.688 | 1.03× |
| muldiv | Akita | 2 | 1.349 → 1.402 | 1.963 → 1.984 | 0.99× |
| muldiv | Flock Slim | 2 | 0.104 → 0.106 | 0.130 → 0.132 | 0.99× |
| muldiv | WHIR | 2 | 0.175 → 0.173 | 0.207 → 0.205 | 1.01× |
| secp256k1-ecdsa-verify | Flock Slim | 1 | 0.308 → 0.308 | 0.363 → 0.363 | 1.00× |
| secp256k1-ecdsa-verify | WHIR | 1 | 0.711 → 0.706 | 0.775 → 0.768 | 1.01× |
| SLH-DSA × 1 | Akita | 2 | 1.547 → 1.549 | 2.657 → 2.620 | 1.01× |
| SLH-DSA × 30 | Flock Slim | 2 | 2.443 → 2.403 | 2.862 → 2.811 | 1.02× |
| SLH-DSA × 30 | WHIR | 2 | 3.786 → 2.642 | 4.238 → 3.091 | 1.37× |
| SLH-DSA × 486 | Flock Fast | 1 | 37.003 → 34.489 | 44.212 → 41.697 | 1.06× |

All 43 pairs had matching proof lengths and SHA-256 digests. The small
controls also produced the same outputs. Both Ethereum blocks improved
about 6% end to end with WHIR and about 1% with Flock. Treat Flock as
essentially flat on blocks. The slowest relative change in ordinary guest
proving time was Akita muldiv, up about 4% and about 1% end to end. The
Akita evidence covers small guests and signature batches. There is no
full Akita block measurement here.

Six additional reruns with the final binaries matched the baseline digests
for Flock Slim (1,024 ML signatures, 30 SLH signatures) and Akita (four ML,
one SLH, memory-ops and muldiv). The table keeps the original pairs separate
from these post-build checks.

### Security and performance checks

The [subsequent review](../security/optional-circuits-review.md) checks
the live transcripts, prices the four guest layouts and records the
remaining conditions for admission. The tests below describe the timing revisions.

* The initial optimized library run selected 312 tests. 293 passed and 19
  were ignored by default. The separate Akita linked-guest and 2³¹-bit
  BitZ shape runs both passed. Tests include altered or replayed records,
  cross-copy attacks, noncanonical encodings, stale tables, padding and
  missing or forged openings. Random binary tables include false claims
  and zero challenges. The compact Keccak test compares every message
  with a scalar, zero-padded calculation.
* `check_fresh.py` passed on both sets, including wrong verdicts. The
  SLH `check.py` passed commitment, verdict, corruption, length and mixed
  guest checks. A separate ML-DSA-87 run matched the baseline proof for
  256 fresh records.
* After the WHIR change, 55 selected tests passed with two ignored.
  They cover the per-role conformance suite, known-answer transcripts,
  false-statement attacks and the linked and compact Keccak guest proofs.
  Some tests also ran in the first selection.
* A local differential test compared the Poly64 NEON kernels with scalar
  field products on lengths 0 through 65 and six larger lengths through
  2,049. It included zero twiddles, inverse round trips and odd tails.
  Reversing and reapplying the vendored prover patch without the manual
  notice lines reproduced every affected source byte.

### What the timing rules out

For the 8,192-record case a 1,000/s end-to-end target allows 8.192 s.
The Keccak GKR phase alone took 9.912 s. Main-slot commitment and opening
took 3.574 and 3.195 s, and the prime phase took 3.537 s. That is
10.306 s for those three phases alone, even if hashing were free.
These observed costs can change with a different implementation.
Even perfect concurrency between existing lanes cannot remove their CPU
cost. A different proof for the full hash relation needs comparison at
equal message and key semantics. A credible replacement would also have
to reduce the prime-to-binary link and the size or cost of the committed
witness. Keep all candidate changes behind the same statement boundary.

For SLH, removing the guest-to-permutation interface is a separate
[design problem](slh-dsa-128s.md#which-slh-circuit-to-build-next).
The current optimization accelerates the reusable primitive. It leaves
the guest's FORS and WOTS+ paths intact. For a new relation the verifier
would need to enforce every path direction, address, chain length,
checksum, padding rule and root comparison, then link the results to the
same ordered records as the guest. Native verification of a hash omitted
from the proof would change the verifier's work and public data model.

Follow the [report maintenance guide](../report/MAINTAINING.md) after
merge to main. The report pin should identify the merged implementation.
