# What transfers to Nullstar from other provers

Design review for [fresh-key ML-DSA aggregation](signature-aggregation.md#committed-records), December 2026.
I compared the statements, data layouts and work assigned to each party. I did not run the
other provers. Their timings below come from the cited authors. The comparisons use RISC Zero
for “RISC”. The SLH and Ethereum benchmarks remain independent workloads.

## The most relevant ML-DSA result

Zhang and Zhang, [Aggregating ML-DSA Signatures Without Recursion](https://eprint.iacr.org/2026/2936)
([paper](https://opencryptology.org/2026/2936.pdf), ``3, 7, Tables 6–8), use independent keys and
empty contexts. At 32,768 signatures on 16 Zen 5 cores with SMT and AVX2, they report the following
medians. Their verifier timing explicitly separates uncached keys from cached ones.

| Set | Prove s | Uncached verify ms | Cached verify ms | Aggregate B/signature |
|---|---:|---:|---:|---:|
| 44 | 2.68 | 75 | 57 | 49.2 |
| 87 | 4.13 | 177 | 110 | 82.7 |

At 1,024 signatures the paper reports 0.35 s to prove ML-DSA-44 and 24 ms to verify uncached.
The authors use five in-process samples after warm-up. They also report that uncached verification
takes 2.4–2.5 times native verification on that machine. This is evidence for bandwidth reduction
with fresh keys. It does **not** establish Nullstar latency, a small verifier over an opaque
commitment, or the cost of carrying keys and messages.

* **A different public statement.** Consider exposing the commitment hash c̃ per signature.
  Given the ordered keys, formatted messages and c̃, the verifier can compute the matrix A,
  key hash tr, message representative μ and challenge c on every batch. The witness contains
  the response z and hint h. The SHAKE hash of μ and the reconstructed high bits still has to
  be proved. This leaves seven Keccak permutations for set 44 and nine for set 87.
  The [current implementation](prover-optimizations.md) keeps all hashes inside the proof.
* **Schedule around the shared bits.** The paper uses a prime-field polynomial IOP and Akita
  for lattice arithmetic, a binary Flock proof for hashing, and a sparse parity check between
  committed copies of the encoded high bits. Serializing the hash proof after the prime proof
  costs 0.41 s in their 44 ablation. Nullstar can test overlap while retaining one W and BitZ.
  Using Flock Slim as a PCS in our current benchmark does not implement their hash argument.
* **Measure the cost of the boundary.** Their ablation that sends the entire encoded high bits
  reduces prover time by 30% and multiplies aggregate size by 16. Keep those bits inside
  the proof. If changing the statement is unacceptable, keep all 104 or 316 hash calls in
  scope and borrow only their scheduling and binary circuit ideas.

## Keccak targets on comparable hardware

Two published results make a faster full-statement proof worth pursuing before moving
verification work out of the circuit.

* The [leanVM benchmark](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/README.md#proving-keccak)
  reports 700,527 permutations/s on a 48 GB M4 Max CPU for 1,048,576 permutations with a
  state committed every 12 rounds. Its 1.497 s includes witness, commitment and opening.
  This is a large standalone proof with different field, commitment and security parameters.
* Bünz, Rothblum and Wang report 30,000 Keccak permutations/s on **one** M4 Max core with
  [Flock](https://eprint.iacr.org/2026/1329). Their approach batches Boolean circuits and
  optimizes the linear checks and zerochecks. Do not multiply a single-core rate by the
  number of cores without testing memory bandwidth.

For 133,120 active permutations, the proposed 16 CPU-s budget needs 8,320 permutations
per CPU-second and about 133,120/s if the hash stage gets one wall second. Test both
designs on the actual six blocks from the record and slot splits. Measure the prover
including openings and state links. Using either published rate as a direct prediction
would ignore the smaller batches and the cost of linking the rest of ML-DSA.

## Prover implementations

| Implementation and primary evidence | Technique | Experiment for Nullstar |
|---|---|---|
| SP1 Hypercube [Keccak chip](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/crates/core/machine/src/syscall/precompiles/keccak256/trace.rs) and [SLOP jagged adapter](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/slop/crates/jagged/README.md), [Jagged Polynomial Commitments](https://eprint.iacr.org/2025/917) | The chip derives round rows from events and has its own padding rules. The adapter reduces openings on variable-height tables to claims on dense commitments. | Separate active lane rows from PCS padding. Start with two aligned ranges and Nullstar’s existing Mosaic. Only test a general jagged reduction if many small ranges make repeated openings or transcripts too expensive. Count prover work in the reductions too. |
| leanVM [experimental Keccak GKR](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/crates/experimental_prover/keccak_gkr/src/lib.rs) and [prover](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/crates/experimental_prover/keccak_gkr/src/prover.rs) | Commits at segment boundaries, packs 16 instances algebraically, and batches early sumcheck rounds using binary polynomials. Has specialized GFNI and carry-less multiplication paths. | Benchmark packed χ and the first four sumcheck rounds on ARM and x86. Vary segment depth and measure extra commitments and openings. Our transpose tiles only batch memory accesses. Algebraic packing would change the argument and needs new soundness analysis. |
| RISC Zero [Keccak syscall](https://github.com/risc0/risc0/blob/6b4b78dca096e7689b38faebec56f19c48afdf29/risc0/zkvm/src/host/server/exec/syscall/keccak.rs) and [prover](https://github.com/risc0/risc0/blob/6b4b78dca096e7689b38faebec56f19c48afdf29/risc0/zkvm/src/host/server/prove/keccak.rs) | Builds bounded batches, checks their claim digest against the circuit output and verifies the seal before recursion. | Bound live scratch space with streaming tiles. For a split lane, bind each range and its claims to the same top-level proof. Independent receipts would require a measured composition step. |
| Hekate [ML-DSA chiplet](https://oumuamua.dev/primitives/signatures/mldsa) | Separates control, sampling, hashing, codec, NTT and high bits into binary-field tables. Uses carry chains for modular arithmetic. | Put phase counters on these operations before attempting a new arithmetic representation. The current prime lane already amortizes its bridge. A new bus also needs to bind the same inputs and outputs. |

The [leanVM benchmarks](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/README.md) cover leanXMSS and leanSPHINCS. They cannot be used as
FIPS 205 SHAKE-128s throughput numbers. A separate [Ethereum Research EIP-8288 experiment](https://ethresear.ch/t/exploring-post-quantum-signature-aggregation-for-eip-8288/26261)
used an experimental RISC-V branch at `06e5c9c` for ML-DSA-44 and saw a witness jump from three
to four signatures. Test both sides of a size boundary even when aggregate throughput at a
power of two looks good.

## Which bridges to keep

[BitZ](https://eprint.iacr.org/2026/2141) proves linear relations over other rings against bits
committed in a binary field. Nullstar’s [prime lane](../../crates/arguments/mldsa/src/mldsa/prime.rs)
shares call challenges across linear constraints and the zerocheck to give one rank-one claim.
[Reshape](../../crates/arguments/mldsa/src/mldsa/reshape.rs) reduces that claim before BitZ. Keep this
path in the first design. Record the cost of BitZ separately from the other prime computations
before considering a second commitment and a new equality argument. A sparse parity bridge
would need its own encoding, randomness order and soundness accounting.

[Hotwire](https://eprint.iacr.org/2026/3226) replaces tuple fingerprints between unordered tables
with one-hot pointers. Our [linked ML-DSA lane](../../crates/arguments/mldsa/src/mldsa/link.rs) already
knows the exact record index of every verdict. Keep the direct evaluation link. Hotwire is more
relevant if a future [SLH](signature-aggregation.md#slh-dsa-shake-128s) circuit compacts variable-length WOTS+ chains into
an unordered pool. Compare it with a deterministic prefix layout that proves chain lengths,
continuity and endpoint coverage. For [Reth](prover-optimizations.md#backend-and-ethereum-controls), measure
the existing router and join stalls on block fixtures independently. No signature aggregation
runs inside the block guest.

## Implemented follow-up

The [shared trace experiment](signature-aggregation.md#shared-trace-layout) uses a permutation of the
opening coordinates to pack a fixed free block of each invocation together.
This handles a restricted stacking case from the Jagged design space on the
existing PCS seam. The same experiment measures exact equality reuse on
packed words and scale absorption in byte lookups.

For a future variable-length operation table, the mirror test in
[Hotwire, `4](https://eprint.iacr.org/2026/3226) checks a chunk polynomial
at r and its coordinate-wise complement. In characteristic two a one-hot
chunk gives product ∏ᵢ rᵢ(1+rᵢ). To use this in Nullstar, bind both point
evaluations to the same committed chunk and account for the random identity
test, row gate, live-set coverage, uniqueness of writes and ordering. A
successful one-hot check alone cannot authenticate a read or its previous
write. This branch keeps the ordered memory proof and all input loads.

## Keccak endpoints and sig-agg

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
for the root package.

## Source and license record

The harness, measurements and tile calculation are original work in this repository.
No third-party implementation, test vectors, figures or snippets were copied or adapted from the
reviewed projects or papers. No dependencies were added. The tile calculation uses Nullstar’s
existing [transpose](../../crates/vm/witness/src/witness.rs) and
[weighted bit sums](../../crates/primitives/polynomial/src/bit_sums.rs). The input generator already
uses RustCrypto. The vendored WHIR change is recorded below.

| Reviewed source revision | License evidence at that revision |
|---|---|
| SP1 `3cc8f220` | The [workspace](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/Cargo.toml) declares MIT OR Apache-2.0. The [machine](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/crates/core/machine/Cargo.toml) and [jagged](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/slop/crates/jagged/Cargo.toml) crates inherit it. See [MIT](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/LICENSE-MIT) and [Apache-2.0](https://github.com/succinctlabs/sp1/blob/3cc8f220389d542349660f6d69a8893ba71a8f38/LICENSE-APACHE). |
| leanVM `bc52cb97` | The repository ships [MIT](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/LICENSE-MIT) and [Apache-2.0](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/LICENSE-APACHE). The [experimental crate](https://github.com/leanEthereum/leanVM/blob/bc52cb9742ab423a57ce3322114b0e38b413270f/crates/experimental_prover/keccak_gkr/Cargo.toml) has no explicit license field and its source credits Hashcaster 2. Treat it as reference only. |
| RISC Zero `6b4b78dc` | The [workspace](https://github.com/risc0/risc0/blob/6b4b78dca096e7689b38faebec56f19c48afdf29/Cargo.toml) declares [Apache-2.0](https://github.com/risc0/risc0/blob/6b4b78dca096e7689b38faebec56f19c48afdf29/LICENSE). The [circuit](https://github.com/risc0/risc0/blob/6b4b78dca096e7689b38faebec56f19c48afdf29/risc0/circuit/keccak/Cargo.toml) inherits it. |
| Hekate, Ethereum Research and papers | Publications only. No code taken or license inferred from public access. |

For future imports, check the exact file and any upstream credits at a pinned revision first.
Record the source, selected license, copyright and modifications, carry required license and
NOTICE text, and check compatibility before landing a port. The links above document the
reviewed revisions only.

[Binius64](https://github.com/binius-zk/binius64/blob/main/ARCHITECTURE.md) and
[Flock](https://eprint.iacr.org/2026/1329) informed the comparison of packed
binary computation and repeated linear operations. The
[Binius64 README](https://github.com/binius-zk/binius64/blob/main/README.md#license)
declares Apache-2.0 OR MIT. This was a design reference.

The WHIR optimization modifies the
existing vendored [Plonky3 code](../../third-party/plonky3-0d803737/binary-dft/src/butterfly/poly64/neon.rs)
at upstream commit `0d803737b681774186cd283b1fd2d8e493655c82`. It is dual
licensed under [MIT](../../third-party/plonky3-0d803737/LICENSE-MIT) or
[Apache-2.0](../../third-party/plonky3-0d803737/LICENSE-APACHE).
See the [modification notice](../../third-party/plonky3-0d803737/MODIFICATIONS.md)
and [prover patch](../../third-party/plonky3-0d803737/local-prover.diff).
The protocol-bound `local.diff` is unchanged.
