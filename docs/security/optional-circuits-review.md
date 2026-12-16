# Pre-merge review of optional circuits

The [endpoint review](#keccak-endpoints-and-short-shake-blocks) targets
`ccf70b8ff992bf4ccd3aac71d06bb3d003b8cd78` (2026-12-15).
The native prover review targets `0d0017502c9bb43da02de86d7bc908f78687e51e` (2026-12-15).
The reserved trace experiment targets add98062f171834765ed1afb1d9d05270a2cf468 (2026-12-15).
The predecessor review below targets dfd06b92cdaff8675edb8d6c94ac5e08f44cf0d2 on the same date.
The comparison begins at the 0.10 implementation pin
`bddf773bca51e7ff7127eec17571a0d15d86ec8a`. The linked ML-DSA implementation
merged between that pin and the branch point. PR 93 supplies the independent
Reth controls. Its benchmark driver and subsequent CI changes are on main.
Repeat the comparison against the final merged tree before publication.

**Keep full-program admission closed.** The evidence supports continued
experimental work with a frozen reference verifier. It does not establish
a deployment security level. The [public verifier](../../crates/composition/src/zkvm/prover/e2e.rs)
checks the [admission switch](../../crates/composition/src/zkvm/prover/mod.rs).
The measurement harness calls the experimental entry point.

The [security supplement](sections/optional-circuits.tex) derives the
Keccak and link losses and gives a conditional binding argument for
overlapping forks. The [technical supplement](../report/sections/optional-circuits.tex)
describes computation and statement boundaries. The
[maintenance guide](../report/MAINTAINING.md#pre-merge-review-of-optional-circuits)
reproduces the evidence and preview builds. The published pins stay on
the merged implementation until the publication step.

## Keccak endpoints and short SHAKE blocks

The [amendment](../../specs/nullstar/jolt/keccak-endpoints.md) covers bytes
6 through 8. Legacy bytes 4 and 5 stay available. All profiles still
require a trusted program and a pinned commitment to the correct ordered
records. No external hash check, prover-supplied wiring or signer-set cache
enters the protocol. The verifier follows the public dimensions. CPU size,
public outputs and the selected table geometry are visible. Use the
worst-case reservation to make the table exponent independent of WOTS+
digits. This alone gives no trace-length privacy.

### Review findings

* Previously the low-level full-mode verifier compared table headers
  and the aligned image shape. Its documented caller contract required
  the matching ROM and image. A caller assembling inconsistent public
  inputs could violate this contract without an immediate error. The
  checked ELF builder now retains the original digest, module selection,
  configuration, text bounds and image words alongside its private ROM.
  The prover and verifier check these before replay, including alignment
  padding. Full-mode storage adds at most 8,192 words plus metadata.
  Committed programs still authenticate their program slot. This change
  guards the interface. It supplies no evidence of a forgery against a
  verifier that already enforced the old caller contract.
* The short instruction could lose the padding or capacity-word checks
  if its template simply stopped after the payload. The chosen construction
  binds the common pointer, exact payload addresses, SHAKE domain byte,
  final rate bit and every required zero. Two virtual lookup cells depend
  on the separate zero claims covering lanes 25 through 31. Dropping
  those claims would invalidate the suffix argument. The final histogram
  evaluation opens four subcubes and the raw bank with fresh Mosaic
  coefficients. All three new opcodes are disjoint from the 27 templates
  in the pinned Jolt inline catalog.
* A repeated input can share deterministic round work only if all
  1,600 bits agree. The terminal proof still refers to every logical row.
  Tests compare the transposed linear layer with the literal eleven-source
  expansion, the compressed sumcheck with dense bit tables and terminal
  claims with direct multilinear evaluations at nonzero advice offsets.
  Attacks include stale calls, changed payload and capacity bits with
  recomputed valid permutations, altered profiles, section truncation,
  trailing bytes, protected writes and changes to both banks' padding.
* The verifier replays the Keccak and ML-DSA lanes separately. Both
  sections must be consumed and their digests joined before the shared
  Mosaic. Mixed tests cover fixed-message ML-DSA-44 and ML-DSA-87,
  changed trusted records and false verdicts. The RV64 guest retains
  FORS, address and checksum logic, chain iteration, authentication
  paths and the comparison against the root. No recursion is used.

### Accounting and scope

The live small-case checks in `keccak_shout::census` use the separate
[Keccak ledger](artifacts/ledger_keccak.py). The 486-record guest
exports trace log 34 and trusted log 25 in bits. The endpoint child
and lookup numerators are 2,923 and 1,045 respectively. Including both
Flock Fast PCS roles the conditional single-copy interactive union
sum has log base two −110.068747 before grinding. All seven existing
workload entries and all seven backend profiles reproduced unchanged
when the eighth layout was added. The comparison reuses the prior PCS
exports and adds a fresh endpoint layout. No new lattice estimates or
adaptive extraction theorem are implied.

The build-fast library suite passed 534 tests with 33 ignored. The
`fs_census_jolt` suite passed 45 with the ignored tests enabled.
The library also compiled independently with each PCS. The SHAKE
fixture checks covered a 13-record differential test, partial input,
false verdicts, changed commitments and mixed proofs with each ML-DSA
parameter set. The full-mode checks rejected a changed initial word,
ELF digest or ROM digest even when the dimensions were unchanged.
Both ML-DSA sets also passed fresh-key, padding and forged-verdict
tests. The matched ML-DSA, memory and Reth pairs reproduced their
proof digests, including both PR 93 blocks. The SLH guest and public
profile changed. For SLH the equality checks compare the records
and permutation counts, and each proof verifies against its own key.

The low-level tests and this review do not replace independent review
of the guest, module provider, commitment extraction or concurrent forks.
Admission remains closed. See the [measurements](../notes/prover-optimizations.md)
for exact timing boundaries and proof identity comparisons.

## Native prover follow-up

The [measurements](../notes/signature-aggregation.md) use the already defined Flock
Fast profile with V18. The public statement, fixed input length, sampler
limits, opening obligations, grinding rules and admission status stay in
force. There is no signer-set cache or split hashing. An application still
has to authenticate the input commitment and require the correct success
and count outputs. The benchmark checks unique seeds outside the relation.

The seven-layout inventory adds the 8,192-record geometry exported by the
guest example. All six earlier entries and the seven backend inventories
were identical after regenerating the ledger. For the new Fast row the
trace and trusted advice logs are 27 and 22. The conditional single-copy
interactive sum has log base two of −101.774378 before grinding. The
seed loss 78,209,807 requires 27 bits. The checker refused changes to
the selector, trace dimension and trace carrier count. The source checks
now cover both the transform cache initializer and the challenge count.

The security supplement derives the conditions under which repeated
states, filter blocks and untouched pages can be combined. Differential
tests compare full messages to literal evaluations, exercise copy ordering,
tamper with padding and reject false claims. The proof contains every
original verifier check. These tests do not prove the underlying fork
and extraction assumptions or replace independent review.

At this pin 533 library tests passed, with 33 ignored. All 45
`fs_census_jolt` tests passed with the ignored cases enabled. Each
backend compiled as the only enabled PCS. Both ML-DSA parameter sets
passed the padded fresh-key and forged-verdict checks. The default
test suite also exercises replay and a one-bit mutation at the last
repeated slot for all four variants.

All 20 [matched pairs](../notes/measurements/native-controls.csv) covering ML-DSA,
SLH, the ordinary memory guest and Reth produced identical SHA-256
proof digests within each pair. Four further Flock Slim controls
reproduced their digests under native release settings. Switching
between Flock Fast and Slim deliberately changes the PCS identity.
The [profile comparison](../notes/measurements/native-profiles.csv) checks the two
identities separately.

## Shared trace follow-up

[V18](../../specs/nullstar/mldsa.md#v18-shared-trace-layout-experimental)
selects the placement through the pinned program key and proof parameters.
The [new measurements](../notes/signature-aggregation.md#shared-trace-layout) have a separate proof
identity. The direct link between the trusted input, Boolean, prime,
permutation and verdict checks is unchanged. The security supplement
gives the projection from an extracted assignment and the argument for
permuting the opening points. The Boolean reshape includes all shared bits.

The earlier inventory covered six layouts and seven profiles, including shared
16,384 and 32,768 record shapes. The latter uses 29 trace carrier variables
and 24 trusted carrier variables. The fresh-stream seed loss integer is
307,598,771 with 29 bits of grinding. At 16,384 those values are
155,007,811 and 28. The single-copy interactive bound before grinding
is approximately 2^(-99.80) at the larger size. This quantity and the per-query
gate answer different questions. Neither supplies a deployment theorem.

The checks reuse the previously exported backend schedules and four old
layout records. Both new layouts came from running the example. Mutations
to the selector, trace dimension and trace carrier count were rejected for
both. The tests also check that no canonical matrix reads the reserved
region and reject a forged physical placement or replay under the legacy
program. These controls do not discharge the extractability or fork
assumptions. This follow-up has no independent audit.

At the V18 pin the default library run passed 519 tests with 33 ignored.
The separate `fs_census_jolt` run passed all 45 with ignored cases
enabled. Library checks passed with each of `pcs-akita`, `pcs-whir`
and `pcs-flock` enabled alone. The guest tests exercised both ML-DSA
sets, padding, input corruption and false verdicts. The layout comparison
verified 128 and 129 live records in opposite execution orders. The
separate SLH and mixed guest checks also passed. These checks used
the experimental verifier. Admission stays closed.

## Predecessor evidence and limits

| Question | Evidence on this branch | Limit |
|---|---|---|
| Are the previous guest ledgers reproducible? | The standard grid covers 330,801 configurations, 533,217,263 squeeze runs and 533,372,309 physical addresses. The worst modeled rate is 2⁻¹²⁸. | The public grid predates the optional signature and Keccak compositions. |
| Do the new Keccak site formulas describe the verifier? | The [live test](../../crates/composition/src/zkvm/prover/keccak_shout/census.rs) checks a table of eight entries, the input lookup and their boundary messages. Binary elimination verifies rank 128 for the fixed equality weights. The formula checks 3,200 lookup shapes and 25 compact sizes. | The grid checks arithmetic. One recorded fixture cannot certify every layout, every program key or the correctness of the underlying reduction. |
| Does ML-DSA use the modeled transcript? | All [four live lane tests](../../crates/arguments/mldsa/src/mldsa/link/tests.rs) at b = 0, 1, 2 and the four-way main transcript comparison passed. The [ledger](mldsa-ledger.md) checks 82 linked shapes and reproduces all 20 stored cases. | Larger b values use the source-anchored model. Some exceed backend limits. |
| What was measured? | The [layout example](../../crates/magnetar/examples/security/guest_layout.rs) assembled the two Reth workloads, the 16,384-record set 44 fixed-message guest and the 486-record SLH guest. The largest ML-DSA corpus reproduced the recorded SHA-256. | Slot sizes are public input to a projection. Proving these sizes with every backend was outside this review. |
| Do live PCS schedules match? | The [workload checker](artifacts/ledger_workloads.py) compares 15 Akita rows, 162 WHIR rows and recomputes 102 flock rows. All 28 workload/profile projections reproduced the [inventory](artifacts/ledger-workloads.json). | Akita uses the catalog and existing SIS evidence. WHIR uses the saved reference schedules. Flock uses fresh combined runs. These checks assume each backend's extraction conditions. |
| Did the optimized prover change the examples? | All 43 [paired comparisons](../notes/measurements/optional-circuits.csv) have identical proof lengths and SHA-256 digests. The branch passed 510 default library tests, with 33 ignored by default, and seven additional selected tests. | The pairs compare the revisions named in the CSV. Identical honest proofs cannot rule out a dishonest proof. |

The separate generic [Jolt census](../../crates/magnetar/tests/fs_census_jolt.rs)
passed all 45 checks, including the eight normally ignored cases at 2²²
and 2²⁴ padded cycles. The seven additional library tests exercised four
Akita linked guests, the full circuit generator
comparison, the large BitZ shape and the per-role WHIR export. The ML-DSA and
SLH guest checks passed, including mutation, verdict, padding, trusted-commitment
and mixed-mode controls. Separate negative controls rejected changed Akita loss,
WHIR grinding, a mismatched workload layout and insufficient lookup grinding.
The original Jolt grid was evaluated in parallel over disjoint trace dimensions
and slot cases. The combined counts, extrema and regenerated Jolt JSON, census
and generated tables matched the stored evidence. The regenerated RV64IMAC
ledger and its TeX tables also matched after including the CPU artifacts in
the clean export.

## How to read the numbers

For the largest ML-DSA batch the fresh-stream seed event alone is about
`2^(-100.79)` before grinding. Its charge is 155,007,811 in units of 2⁻¹²⁸. A
28-bit grinding check covers that charge, including the 9/8 adjustment
conditional on a fixed good stream. This explains how the local check
can pass while the single-copy sum exceeds 2⁻¹²⁸. There is no priced
end-to-end theorem here and the exponent is not a measured attack cost.

| Guest | Trace and other slot log carriers | Interactive log₂ sum with measured profile |
|---|---|---:|
| Reth 26439257 | 26 and 21, program | −102.7462 on flock Slim |
| Reth 26447715 | 27 and 21, program | −102.7451 on flock Slim |
| ML-DSA-44 × 16,384 | 29 and 23, trusted advice | −100.7902 on flock Slim |
| SLH-SHAKE-128s × 486 | 29 and 18, trusted advice | −110.0835 on flock Fast |

## Conditions for a release decision

1. **Statement and application.** Independent review must establish who supplies
   the expected record commitment, program key, backend identity, live range,
   count and success outputs. Pin the exact ordered bytes. Account separately
   for authorization, duplicate signers and replay policy. Require every live
   signature. A guest that returns a negative verdict can still have a valid
   execution proof.
2. **Semantics.** Validate the compiled guest, encoding checks, SHAKE domains
   and complete hash chains against [FIPS 204](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf)
   and [FIPS 205](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf).
   The fresh workloads use 512-byte messages and empty contexts. Retain an
   explicit error for exhaustion of the bounded ML-DSA samplers or prove
   an overflow path. The SLH workload of 486 fits its sampled chains. The
   same table has a conservative capacity of 271 independent of chain lengths.
3. **Composition.** Review the overlapping-fork argument, canonical transcript
   addressing, binding to the original fork, exact consumption, claim routing,
   extraction at shared commitments and post-join batching. Include public
   shape validation and all permitted lane combinations. Prove that the
   Keccak wiring transpose, padding, table lookup and CPU instruction
   semantics imply the intended permutation on each invocation.
4. **Concrete security.** Price the intended adversary and lifetime query
   budget, including setup, digest collisions, Fiat–Shamir, the BitZ stream
   assumptions and PCS extraction. Obtain independent review of the large
   Akita rows. The [interactive sums](artifacts/ledger-workloads.json)
   and the per-query gate have different denominators and quantifiers.
5. **Publication.** Integrate the final merged changes into both reports,
   rebuild the PDFs, check references and obtain independent technical
   review. This branch review was performed by the implementing assistant.
   No independent reviewer has signed off.

## Successor design

Keep the current verifier available for comparative tests. The throughput
budget in [the measurements](../notes/signature-aggregation.md#throughput-budget)
motivates the structural work even if every review item above closes.

Start with the [committed-record design](../notes/signature-aggregation.md#committed-records).
An optional module should declare its public dimensions, column locations,
session labels, input/output relation and complete list of claims in a
versioned program description. The verifier derives these from the program
and public parameters. It must consume every declared obligation exactly
once and reject an incompatible shape. The prover may partition execution
or prepare tables in parallel. Those decisions must never select a weaker
relation or a different set of checks.

Compare a batched permutation relation, a smaller committed arithmetic
witness and a cheaper shared binary-to-prime conversion under this contract.
For SLH, keep the complete address and chain constraints if moving work out
of RV64. For ML-DSA, preserve the canonical comparisons across the same
witness bits. The [prime-only tests](../../crates/arguments/mldsa/src/mldsa/prime/attacks.rs)
show why residue agreement alone is insufficient. For Reth, keep block
proving independent of signature workloads and test reusable changes on both
blocks and unrelated guests. Report prover time, total time, verification,
public bytes, proof size and peak memory for each backend. A candidate that
changes the relation or transcript needs its own security case before adoption.
