# Proving 1,280 ML-DSA signatures with fresh keys

**Goal** — One verified aggregate of 1,280 ML-DSA-44 signatures in the time previously needed
for 128, with every public key and message free to change on every proof. No key registry,
amortized matrix expansion, shared message or repeated signer is assumed. The [earlier V17
sample](prover-workloads.md#ml-dsa-aggregation) took 2.50 s to prove on an M4 Max. That is a
target of 512 signatures/s. The corresponding set 87 reference is 5.89 s per 128. We have not
reached either target.

**Shared trace experiment** — The [V18 comparison](shared-trace.md#fresh-ml-dsa-44-keys)
measured 4.865 s proving and 5.581 s end to end for one 1,280-record set 44
aggregate. This is still 1.95 times the historical proving budget. At 8,192
records we measured 433/s proving and 381/s including preparation and verification.

**Follow-up** — With packed rounds and witness replay, [two paired runs](prover-optimizations.md)
of 1,280 fresh signatures averaged 15.71 → 11.70 s to prove and 28.25 → 12.72 s end to
end against the tiled prover. Compare within each experiment because host load varied.

**Original tile experiment** — One 1,280-signature set 44 proof verified in 44.65 ms after 31.92 s of
proving and 56.25 s end to end on the repeat run. Its baseline took 39.55 s to prove.
The initial pair had much longer wall times and the opposite wall-time ordering.
Proving used 18–20% fewer CPU-seconds across the two large pairs. Every before/after
pair had the same proof digest.

**Decision** — Preserve the committed-record statement. Prove every hash and keep the
verifier input fixed. The [shared prover work](prover-optimizations.md) uses generic
arithmetic kernels and replays data-independent assignments. Design B below remains a
research comparison only. It would require extra public inputs and linear verifier work.

[Measurements](mldsa-fresh-keys.csv) · [Run the benchmark](../../tools/fixture-guests/mldsa-linked/README.md) ·
[Prior art and license record](mldsa-related-work.md) · [Current relation](../../specs/nullstar/mldsa.md)

Later [native measurements](native-prover.md) use V18 and include separate
proof, through-verification and process timers.

## What was actually proved

The [driver](../../crates/magnetar/src/bin/mldsa_fresh_bench.rs) runs the linked V17 lane,
pure ML-DSA, empty context, exactly 512 message bytes. It proves the verdict of every record,
including padding, against the supplied trusted commitment. A minimal guest compares each
word with `index < live` and outputs success and the live count. Substituting a valid padding
record for an invalid live record must fail even though the sum is unchanged. For deployment
the verifier must fix the program, parameters, live count, outputs and the expected commitment
to the exact ordered records from an independent source. The measurements use
`verify_unadmitted` and make no security or admission claim.

The deterministic generator checked distinct 32-byte matrix seeds ρ across the primary
batches. Set 44 uses indices [0,128) then [128,1408). Set 87 starts at 1408. Replays use the
same bytes for A/B testing. Uniqueness is a workload check only. Any policy requiring unique
voters needs its own check. This is the worst case for key reuse. It does not test every
adversarial rejection-sampling stream. The current [reference](../../crates/magnetar/src/mldsa/reference.rs)
can run out of its fixed five blocks per ExpandA entry or two for SampleInBall. The linked
witness builder then returns an error. Keep that explicit until a separately checked overflow
path exists. Variable message lengths still need the other lane or a new relation.

### First run and partition controls

Each cell is **baseline → tiled**. Each side ran once in a new process on the same shared
64 GiB Apple M4 Max with Rust 1.95, `build-fast`, Flock Slim, 16 Rayon workers and eight lane
workers. Elapsed prove time excludes setup, assembly and verification. End to end includes all
three, excluding key generation, signing, guest compilation and diagnostic digests. The
[CSV](mldsa-fresh-keys.csv) includes verification times, phase spans and hashes. Proof bytes
exclude public inputs and the trusted commitment.

| Set | Live / slots | Prove s | End to end s | Prove CPU-s | Keccak GKR CPU-s | Proof bytes |
|---|---:|---:|---:|---:|---:|---:|
| 44 | 128 / 128 | 3.14 → 6.04 | 5.02 → 9.20 | 32.68 → 28.08 | 17.89 → 14.49 | 529,267 |
| 44 | 1,280 / 2,048 | 62.76 → 66.16 | 87.56 → 106.82 | 432.81 → 344.46 | 292.48 → 209.83 | 814,052 |
| 44 control | 1,024 / 1,024 | 37.46 → 51.97 | 54.69 → 78.73 | 210.10 → 176.25 | 137.25 → 106.71 | 727,246 |
| 44 control | 256 / 256 | 10.72 → 16.87 | 16.96 → 26.38 | 51.57 → 45.35 | 32.73 → 27.00 | 608,964 |
| 87 | 128 / 128 | 16.64 → 20.94 | 27.33 → 30.68 | 64.51 → 57.36 | 41.22 → 35.37 | 640,053 |

The baseline is `185c2ce` and the tiled prover is `0fff8cb` on `bench/slh-dsa-128s`.
All five pairs matched on record, ELF and proof SHA-256, sizes and verdicts. At 1,280,
the prover used **20.4% less CPU time** and the GKR interval used **28.3% less**. Wall
time increased in every pair. Process CPU seconds per wall second fell from 6.90 to 5.21
in the large run. These observations do not establish a latency win. Timings are noisy and
the process-wide CPU counters include concurrent work during a phase. Never sum overlapping
spans. Rerun on an idle machine before using the change to predict capacity.

The two controls prove the exact same 1,280 records in order in **two separate proofs**.
Together they used 261.67 → 221.60 CPU-s, 48.18 → 68.84 elapsed prove seconds in sequence
and 1,336,210 proof bytes. This isolates the scale of padding with extra setup, transcript,
opening and verification costs. It is not a single-proof result.

### Alternating order on disjoint keys

With the driver at `dcb50b2`, I ran six additional pairs on set 44, each on a fresh
group of 128 keys from [2816,3584). Each proof ran in a separate process. The baseline
went first for pairs 1, 3 and 5, and second for pairs 2, 4 and 6. These are the
`alternating` rows in the CSV. Medians are across six runs per implementation.

| Metric | Baseline | Tiled |
|---|---:|---:|
| Prove s, median (range) | 2.57 (2.49–2.92) | 2.41 (2.31–2.73) |
| Keccak GKR s | 1.43 | 1.25 |
| Prove CPU-s | 31.31 | 28.76 |
| End to end s | 4.08 | 4.00 |

The tiled prover reduced median prove time by 6.3% and won all six prove-time pairs.
End-to-end time fell by 1.9% at the median. With a new batch on each pair, transcript
grinding can differ between pairs. Each pair has identical challenges.

Finally I reran the target sizes together on keys [3584,3712) and [3712,4992), in
the CSV as `paired-counts`. At 128 the baseline went first. At 1,280 the tiled
prover went first. Both runs used the same machine and worker counts as before.

| Live | Prove s | End to end s | Prove CPU-s | Keccak GKR s | Verify ms | Proof bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2.51 → 2.59 | 4.03 → 4.23 | 31.07 → 28.52 | 1.37 → 1.25 | 42.04 → 47.13 | 529,267 |
| 1,280 | 39.55 → 31.92 | 62.24 → 56.25 | 431.87 → 354.98 | 24.64 → 17.36 | 45.40 → 44.65 | 814,051 |

The large proof saved 19.3% elapsed time in this pair. The 128 proof took slightly
longer. At 1,280 the optimized prover still took **12.8×** the historical 2.50 s goal.
Witness assembly alone took 24.12 s outside proving. Across all 13 pairs the record,
ELF and proof digests matched within every pair.

### The implemented prover change

The [Keccak GKR](../../crates/magnetar/src/mldsa/keccak_gkr.rs) evaluates a state at a point
with 11 state coordinates followed by the copy coordinates. The equality polynomial factors.
Fold the copies for each bit using the copy weights, then take the dot product with the state
weights. The top evaluation previously constructed 2,048 × 262,144 field elements at 16 bytes
each, **8 GiB**, plus a 64 MiB output bit table. The new equality tables are 4 MiB and 32 KiB.
These are allocation sizes. Total peak RSS also includes worker scratch, reductions, round
states, the sumcheck and the rest of the prover.

At each of the 24 wiring reductions and at the output, transpose 64 independent states one
lane at a time. Each column is a mask selecting copy weights. Nullstar’s `BitSums` adds
the selected weights over the binary field. Positions 1600 through 2047 contribute zero.
This changes no verifier code, transcript draw, commitment, relation or parameter identity.
The unit test compares against direct per-bit summation for 8, 64 and 256 copies at three
rounds. The old and new full proofs provide an independent compatibility check.

## Budget and bottlenecks

At 16 busy cores, 2.50 s allows **at most 40 CPU-s**, even with perfect scheduling. The
128-signature baseline in this harness used 32.68 CPU-s. For set 87 the historical goal
allows 94.24 CPU-s. The following estimates use the first set 44 run and its partition controls.

| Work during the 1,280 proof | Tiled CPU-s | Implication |
|---|---:|---|
| Keccak GKR | 209.83 | Needs an algorithmic improvement even after removing both kinds of padding. |
| Binary constraints | 44.68 | This interval alone exceeds the ideal budget. Measure comparator, hint and sponge wiring separately. |
| ExpandA filter | 13.76 | Keep exact rejection order when compacting accepted coefficients. |
| Prime lane including BitZ | 27.53 | Eliminating BitZ alone cannot meet the goal. |
| Trace commitment and opening | 38.72 | Shrink the committed layout alongside the circuit. |
| Mosaic | 8.99 | Charge extra range claims against this cost. |
| Lane witness assembly, outside proving | 314.47 | Optimizing proving alone leaves an end-to-end bottleneck. |

The two tiled controls used 133.71 CPU-s during GKR and about 87.9 CPU-s in the remainder
of proving. Even free Keccak leaves more than twice the ideal budget there. A useful
**engineering budget** is 16 CPU-s for Keccak, 12 for binary, filtering and prime work
together, eight for PCS and four for all remaining work. These are proposed limits, with
no slack for stalls. At the observed 0.80 CPU-ms per covered permutation, 133,120 active
permutations would cost about 107 CPU-s. The 16 CPU-s allocation requires roughly 6.7×
faster hash proving **after** removing padding. Actual small-block overhead must be measured.

## Design A — preserve committed records

The statement continues to bind each ordered `pk || signature || μ || tr || message || zeros`
and the corresponding verdict. The circuit recomputes tr and μ. No derived value supplied
by a host can replace a verification constraint. Reuse program preprocessing and parameter
tables only. Recompute all key-dependent work for every proof.

### One proof with exact live ranges

1. Introduce a new shape in [lane.rs](../../crates/magnetar/src/mldsa/lane.rs) and the program
   key. Bind the version, parameter set, message mode, live count and canonical descending
   decomposition into aligned powers of two before any challenges. For 1,280 use [0,1024)
   and [1024,1280). The verifier derives this list. No caller-chosen schedule.
2. Pack the W witness, T records and U verdict words in the same order. Bind W in one main
   trace commitment and T in its own expected commitment as today. For each aligned
   2^b block starting at record s, append the low-first binary digits of s >> b after
   its local evaluation coordinates, then the enclosing component selectors. The 256-call
   block has three high call bits (0,0,1). [Claim::lifted](../../crates/magnetar/src/mldsa/lane.rs)
   always appends zeros and would point at the wrong records. Constrain unused component
   tails and reserved bytes to zero. Define the semantics of every padded verdict.
3. Fork from the bound transcript with the lane version, block index, start and log length.
   Run the per-block proofs against those same commitments. Rejoin in canonical order with
   all block digests and tagged claims. Discharge each W, T and U claim through the
   appropriate Mosaic and PCS openings. No unverified partial receipts. Recalculate grinding
   and the total loss across all blocks. Account for proof bytes and verifier costs.
4. W alone would fall from 512 to 320 MiB at 256 KiB per record. Today the packed trace G
   is 1 GiB. Test whether the remaining components and alignment allow a 512 MiB G. If G
   stays at 1 GiB, report that and prioritize layout changes. Test the exact-block path
   against a single padded proof at 1,023, 1,024, 1,025, 1,280 and 2,047. Numerous small
   blocks may make a partially padded tail or a jagged layout preferable.

### Hash layout and parallel work

| V17 work per live record | ExpandA | tr | μ | SampleInBall | Final hash | Used / covered |
|---|---:|---:|---:|---:|---:|---:|
| ML-DSA-44 | 80 | 10 | 5 | 2 | 7 | 104 / 128 |
| ML-DSA-87 | 280 | 20 | 5 | 2 | 9 | 316 / 320 |

* **Try the existing V16 decomposition on 44.** Cover 104 with 64 + 32 + 8 and prove
  [104,112) and [112,128) zero in both banks. This changes the current
  [unused-slot rule](../../crates/magnetar/src/mldsa/circuit.rs), which fills covered
  unused outputs with Keccak-f(0). Change the canonical circuit, labels and ledger together.
  Count extra grinding and openings before accepting the split. Keep 320 for 87 initially.
  The combined 44 changes take 262,144 covered permutations to 133,120 active ones.
* **Target the layer sumcheck next.** Measure bit-table construction, early packed rounds,
  extension-field folding, wiring and memory traffic separately. First compare 24 rounds
  with two 12-round segments and one additional committed midpoint state per permutation.
  At 2,048 bits per state the midpoint adds 32.5 MiB before PCS rounding. Bind the first
  segment’s output and second segment’s input to the very same midpoint. Test leanVM-style
  packing of independent χ products and batched early rounds against a scalar oracle.
  Check degree and field size afresh for Nullstar’s 128-bit field. Time 65,536, 32,768,
  8,192, 16,384, 8,192 and 2,048 copies, including every link and opening, against the
  [one-second hash target](mldsa-related-work.md#keccak-targets-on-comparable-hardware).
  Compare against a circuit committing only nonlinear outputs and proving linear wiring in bulk. Include the
  extra PCS cost of 38,400 AND bits per permutation, about 609 MiB at 133,120 permutations,
  before choosing a protocol. Keep GPU transfer and memory costs in any accelerator result.
* **Shrink non-hash work.** [link.rs](../../crates/magnetar/src/mldsa/link.rs) derives
  verdicts, then [batch.rs](../../crates/magnetar/src/mldsa/batch.rs) computes the same
  reference trace again. Produce the verdict, prime words and packed bits together per
  record, releasing the trace immediately. Precompute the fixed circuit layout and compare
  specialized witness writers against `call_bits`. Measure these changes outside prove time.
  Inside the proof, retain the shared BitZ reduction. Benchmark separate transcript forks
  for hashing and prime work only after both bind the same W and after measuring core and
  bandwidth contention. The current lane runs these stages in sequence.

## Design B — verifier sees every public input (excluded from this implementation)

This optional aggregate follows the [public-input split in ePrint 2026/2936](mldsa-related-work.md#the-most-relevant-ml-dsa-result).
It targets applications whose verifier already knows the keys and messages. It cannot
replace V17 when the verifier knows only an opaque commitment, or when the exact original
signature bytes and invalid verdicts are part of the contract.

1. Give the new mode its own protocol identity. Bind the set, context convention, ordered
   list length and unambiguously encoded tuples (index, pk, M, c̃) before any challenge.
   The consumer checks the order and data against the application request. The prover
   supplies c̃ from each signature. At 1,280 signatures these hashes cost 40,960 bytes
   for set 44 or 81,920 for set 87. With fresh keys and 512-byte messages, the full
   tuples excluding indices and framing cost 2,375,680 or 4,055,040 bytes respectively,
   plus the proof. Do not hide this data availability cost.
2. Both sides independently derive tr, μ, A and c for each tuple. Parse t1 and compute
   the NTT-domain product of c and 2^d t1. The verifier folds these public tables at
   the actual sumcheck challenges for that row and call. In particular, **do not**
   substitute a product of two multilinear evaluations for the evaluation of the
   pointwise product. Stream one matrix at a time or charge 20 MiB for the 44 matrices
   at four bytes per coefficient (70 MiB for 87). Recompute integer quotient bounds
   if using the reduced product in the prime identities.
3. Prove knowledge of canonical z and h meeting the strict norm and hint limits.
   Prove the full lattice equation, reduction, decomposition, UseHint, encoding of w′₁,
   and c̃ = SHAKE256(μ || Encode(w′₁), |c̃|). Enforce the same encoding bits on the
   binary and prime sides. Start with one W and the existing BitZ bridge. Keep public
   tables in the zerocheck and verify their final evaluations directly so that key-specific
   coefficients do not silently invalidate the rank-one witness reduction. Reject failed
   streams and malformed records. This design proves all-valid existence. Binding a
   pre-existing commitment to exact z and h additionally needs a proof of that link.
4. Build a compact, dedicated witness for this mode. Remove public expansion and filtering
   columns, hash slots and their openings, then recompute PCS sizing. Leaving the V17 layout
   allocated would preserve much of its cost. At 1,280 live records the irreducible hash
   calls in this design are 8,960 for 44 and 11,520 for 87. At the measured tiled rate
   the 44 hash work alone would cost roughly 7.2 CPU-s before small-domain overhead.
   That leaves about 33 CPU-s to implement everything else in the ideal budget. This
   is a sizing calculation, not a measured aggregate.

### Uncached public work

I timed [public input derivation](../../crates/magnetar/src/bin/mldsa_fresh_bench/public_work.rs)
using the V17 reference routines and 16 Rayon workers. Each pass recomputes tr, μ, c, the
shifted public-key product in NTT form and every coefficient of A. The driver checks the
expected hashes and permutation counts. It retains no per-key cache between passes.

| Set | Live | Public permutations | First pass ms | Median of five ms |
|---|---:|---:|---:|---:|
| 44 | 128 | 12,416 | 5.72 | 2.08 |
| 44 | 1,280 | 124,160 | 20.38 | 15.95 |
| 87 | 128 | 39,296 | 8.23 | 4.83 |
| 87 | 1,280 | 392,960 | 47.96 | 47.96 |

These [samples](mldsa-public-work.csv) use the same live set 44 inputs as the first
proofs and set 87 indices [1408,1536) and [1536,2816). The median includes the first
pass. Input bytes are already in memory. This microbenchmark does not prove signatures.
It excludes I/O, hashing the statement, evaluating public polynomials at challenges and
verifying a proof. The reference routines allocate intermediate traces. These results
measure the proposed split’s public arithmetic only. In particular, **no 1,280-record
set 87 proof** was timed.

## Validation and rollout

* **No protocol change.** Compare complete records, ELF, proof hashes and verified output
  against the previous prover. Run the scalar fold test and end-to-end tests on ARM and
  x86, including the GFNI path when available. The measurements here cover the M4 only.
* **New relations.** Cross-check each accepted signature against the independent generator.
  Test swapped blocks, missing or repeated indices, reordered commitments, nonzero tail
  bytes, changed keys, messages, c̃, μ, tr, hints and verdicts. Mutate both copies of a
  bridged high bit separately. Test both parameter sets and wrong-version rejection.
  Include crafted fixed-stream failures. Review all labels, challenges, field bounds,
  grinding and PCS parameters, then regenerate the ledger before considering admission.
* **Success criterion.** Alternate baseline and candidate on an idle host, at least five
  independent batches per size with disjoint key ranges. Repeat exact inputs for compatibility
  separately. Report median, spread, end-to-end, CPU, peak memory, proof plus public bytes,
  and verification including public derivation. Claim 10× only for one verified 1,280 proof
  within the matched 128 latency, with the same statement and verification obligations.
  Keep the [SLH](slh-dsa-128s.md) and
  [Reth](prover-workloads.md#ethereum-block-proving) regression runs independent.
* **After merge.** The tile calculation changes prover implementation only. Follow
  [report maintenance](../report/MAINTAINING.md) in a subsequent documentation commit
  pinned to the merged implementation, including the technical and security reports.
