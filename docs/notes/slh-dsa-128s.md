# SLH-DSA-SHAKE-128s aggregation on Nullstar

The [endpoint experiments](keccak-endpoints.md) extend this baseline with a
shared Keccak reduction, short SHAKE blocks and direct WOTS result pointers.
The original compact measurements below retain their original profile.

One proof verified **486 distinct SLH-DSA signatures** on a 64 GiB Apple M4 Max. It took 81.17 s to
prove, 18.08 ms to verify and 91.40 s end to end. That is 5.99 signatures/s in the prover and 5.32/s
including assembly.

The result is specific to the ordered corpus, the current guest memory layout and this machine. A verifier
needs a pinned guest, the expected batch commitment and the public verdicts in addition to the proof.
Aggregation here means proving a list of verifications. The original signatures retain their standard format.
All runs used the research verifier `verify_unadmitted`. This benchmark makes no security or admission claim.

[Reproduction guide](../../tools/fixture-guests/slhdsa/README.md) · [Measurements](slh-dsa-128s.csv) · [Separate ML-DSA and Reth benchmarks](prover-workloads.md)

## What fits

The [guest](../../tools/fixture-guests/slhdsa/guest.rs) implements pure [FIPS 205](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf)
SHAKE-128s with empty context. Each committed record contains a 32-byte public key, a 512-byte message
and a 7,856-byte signature. OpenSSL generated distinct keys and signatures from public test seeds.
An independent byte-oriented [verifier](../../tools/fixture-guests/slhdsa/oracle.py) checks each record
and counts SHAKE256 blocks before compilation. Only the batch size and memory layout affect the ELF.
The guest derives every path, address and chain length itself and compares all 128 bits of each root.
The benchmark requires all public output words to equal one.

| Work per SLH record | Keccak-f[1600] permutations |
|---|---:|
| Message digest over R, PK, two domain bytes and the message | 5 |
| 14 FORS leaves and 12 levels per tree | 182 |
| Compress 14 roots, including the extra padding block at exactly 272 bytes | 3 |
| Compress 35 WOTS+ endpoints per layer | 35 |
| Seven XMSS paths of height nine | 63 |
| WOTS+ chains, including checksum digits | Sum of 15 minus each digit over 245 chains |

The fixed part costs 288 permutations. WOTS+ accounted for 906,945 of 1,046,913 permutations (86.6%)
at 486 signatures. The 512-record corpus ranged from 1,893 to 2,373 permutations per signature.
A fixed 15-step layout for all chains would reserve 3,963 permutations per record, or 1,926,018 for
486, and cross the next power-of-two boundary.

The [Keccak table](../../crates/magnetar/src/zkvm/prover/keccak_shout.rs) takes 512 bytes of untrusted
advice per permutation, rounded to a power of two entries. The [I/O window](../../crates/magnetar/src/zkvm/prover/ram/window.rs)
must start above address zero and ends at 2^31. Its largest padded size is 1 GiB. Trusted records and
outputs also need space, so the largest power-of-two table is 512 MiB or **1,048,576 entries**.
The first 486 records leave 1,663 slots. The first 487 need 1,049,016 slots and the builder refuses them.
The first 512 need 1,102,851. Different valid messages or keys change the answer. The harness takes
prefixes in generation order and does no selection by chain length.

**Without knowing the inputs, 271 records always fit the permutation reservation.** The WOTS+
checksum gives a tighter bound than allocating 15 steps for every chain. Let C be the sum of
`15 - digit` over the 32 message digits in one layer, between 0 and 480. Its three checksum
digits contribute another `45 - digit_sum_base16(C)` steps. Incrementing C leaves the total
unchanged until a carry, then adds 15 per carry. Thus one layer uses at most
`480 + 45 - (1 + 14 + 0) = 510` steps. The seven layers plus fixed work use at most 3,858
permutations per record. 271 × 3,858 fits, while the same bound at 272 exceeds capacity by
800. This is a conservative sizing rule, independent of proving time and physical RAM. For
known inputs, the exact prefix count permits much larger batches.

## Measurements

See the [shared prover follow-up](prover-optimizations.md) for paired runs on the same records.

The prover is from [main at bb0be46c](https://github.com/LayerZero-Labs/nullstar/commit/bb0be46c6f84e775473678f3abe8e33fe9b084e9).
The bench used the Cargo `build-fast` profile, Rust 1.95, OpenSSL 3.5.10, 16 Rayon threads and eight lane
workers. It measured fresh processes with phase recording enabled. Prove time excludes assembly and key
setup. End to end includes the discovery pass, commitment of trusted records, assembly, setup, proving
and verification. Proof bytes exclude the records, commitment encoding and public statement.

The first pass used Flock Fast with Shout input binding. Each row is one verified proof.
The trace column measures the packed trace slot before PCS encoding.

| SLH | Calls | Padded calls | Padded CPU rows | Trace MiB | Prove s | Verify ms | End to end s | Proof bytes | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8,322 | 16,384 | 2^19 | 128 | 0.60 | 14.11 | 0.71 | 909,857 | 1.39 |
| 30 | 63,375 | 65,536 | 2^22 | 512 | 4.35 | 17.50 | 4.90 | 968,910 | 5.06 |
| 31 | 65,658 | 131,072 | 2^22 | 1,024 | 7.27 | 18.23 | 8.04 | 988,695 | 4.39 |
| 128 | 274,029 | 524,288 | 2^24 | 4,096 | 27.91 | 17.11 | 31.31 | 1,079,417 | 13.43 |
| 243 | 522,129 | 524,288 | 2^25 | 4,096 | 43.66 | 17.26 | 48.50 | 1,081,092 | 17.23 |
| 486 | 1,046,913 | 1,048,576 | 2^26 | 8,192 | 81.17 | 18.08 | 91.40 | 1,137,959 | 33.50 |

The 31st signature puts the table **122 calls over** 2^16. The CPU domain stays the same but the
packed trace doubles. The 128 and 243 cases show the reverse, with the same Keccak capacity and
different CPU domains. At 30, switching to checked stores adds exactly 25 rows per call, removes
the separate input lookup and takes active rows from 3,279,248 to 4,863,623. The CPU domain and
trace size both double. Proving took 6.01 s with checked stores in the first pass.

The [sample file](slh-dsa-128s.csv) includes two later repetitions each at 4, 30 and 31,
two more checked-store runs at 30 and additional backend and mixed checks. Every repeat of the
same statement and backend had the same proof digest. Host load varied substantially. The later
30-signature Shout runs took 10.56 and 10.82 s, versus 12.93 and 13.85 s with checked stores.
The earlier capacity runs are observations on a shared machine. Use the exact counts and padding
thresholds for sizing, and repeat timings on an isolated host before selecting a backend.

## Where the time went

At 486 signatures the [30-row Shout template](../../crates/magnetar/src/zkvm/prover/keccak_shout.rs)
consumed **31,407,390 of 53,910,859 active rows**. Each call computes a bounded pointer, reads all
25 words of a Keccak state and returns a result pointer. Even a one-block F hash pays for the 17
lanes beyond its 64-byte payload. The guest reuses the seed, address prefix and SHAKE padding in
the WOTS+ loop. Separating record traversal, walking SHAKE blocks directly and using a zero fill
without multiplication kept the entire run out of the M table.

| Phase at 486 | Seconds | Interpretation |
|---|---:|---|
| Discovery | 2.32 | First execution populates the immutable table |
| Trace commitment | 8.42 | Before the transcript forks |
| CPU before Mosaic | 57.74 | Longer parallel branch |
| Keccak proof | 27.79 | Runs alongside CPU, 25.52 s in the outer sumcheck |
| CPU Keccak input lookup | 16.43 | Inside CPU, including 10.33 s for address and ROM checks and 4.26 s for register merging |
| RAM | 8.99 | Inside CPU, 2^28-word window |
| Mosaic | 3.58 | Combines claims while the backend prepares openings |
| Trace opening | 11.41 | After Mosaic |

These spans overlap. Adding CPU, Keccak and lookup would count work multiple times. With the observed
schedule, shortening just the Keccak rounds leaves the longer CPU branch. Cutting lookup alone would
still leave over 41 s of CPU work if other costs held fixed. The full 486 proof used 33.50 GiB peak
RSS and an 8 GiB trace. The compact Keccak transcript section was only 3,129 bytes. That section
excludes the CPU linkage, commitment and opening.

[Compact packing](../../crates/magnetar/src/keccak/module.rs) stores 512 bytes of input and output
banks plus 4,608 bytes of round words per padded entry. At 2^20 entries that is 5 GiB before CPU
columns and alignment. The [layout](../../crates/magnetar/src/zkvm/prover/modules.rs) appends the
64-word tail and 512-word field at aligned offsets, then rounds the trace to a power of two.
Even eliminating all CPU columns would leave an 8 GiB commitment at this table size under that layout.

## Which SLH circuit to build next

**First remove the per-permutation guest boundary.** A useful first experiment is a linked SLH
lane that keeps the existing compact Keccak proof as a control. Follow the
[ML-DSA link](../../crates/magnetar/src/mldsa/link.rs) for records in trusted advice (T) and
verdict words in untrusted advice (U). Put the permutation witness in private columns, outside the
guest I/O window. Have the guest consume one verdict per request. This removes the source of the
current 2^20 ceiling and the 30 CPU rows per call. The new lane still has to prove the work now
done in the other 22.5 million rows. It needs only binary operations for SHAKE, indexing, checksum
arithmetic and tree traversal. ML-DSA's polynomial arithmetic and prime-field checks stay separate.

1. Build an explicit reference schedule. Constrain the FIPS mode and context, message framing,
   136-byte absorption including the separate exact-rate padding block, digest slices, big-endian
   addresses and zeroed address fields on type changes. Check the FORS tree offsets, path direction,
   WOTS+ order, checksum with carries, tree and leaf updates and the full final root. Enforce the
   verdict in both directions, including on invalid inputs. Compare intermediate states with the guest
   and byte oracle before optimizing.
2. Start with 15 slots per chain, bypassing the steps before the derived digit. For the packed
   version, authenticate the multiset of chain transitions. A start token carries the record, layer,
   chain, digit and signature element. Each live transition consumes the token at step `j < 15`,
   proves F at the matching address and produces the token at `j + 1`. The ordered compression
   inputs must consume exactly the step-15 tokens. A digit of 15 connects the start directly to
   the endpoint. Range-check steps, bind the exact multiplicities and live count, and constrain
   unused slots. The increasing step rules out disconnected cycles. Test dropped, duplicated,
   reordered and cross-record transitions, checksum changes, zero-length chains and capacity overflow.
3. Compare two round proofs over the same schedule. The existing compact implementation commits
   round words. The [ML-DSA GKR implementation](../../crates/magnetar/src/mldsa/keccak_gkr.rs)
   reduces 24 layers to claims on the input and output banks. Its 2,048-bit padded states imply
   512 MiB of endpoints at 2^20 slots versus 5 GiB with round words. This is a column-size calculation.
   GKR incurs additional sumchecks and intermediate memory. At 486, the entire proof budget to match
   is 77.4 microseconds per padded slot, including linkage and PCS. Benchmark both round engines in
   isolation and in the linked proof before choosing. A later specialization could expose just 128
   output bits for F. Multi-block SHAKE needs all 1,600 bits between permutations.
4. Measure power-of-two chunks with an explicit live suffix and authenticated offsets, following
   ML-DSA-87's partitioning. Check that the final PCS layout actually preserves the savings after
   alignment. Report the extra openings, verifier work, memory high-water mark and cost of the last
   partial chunk. Bind the lane version, parameter set, mode, record count, capacities, ranges and
   order to the key or public statement before drawing challenges. Domain-separate each fork and
   join, and include every endpoint, link and padding claim in Mosaic. A new lane would need its
   own specification, negative proof tests and accounting in the security ledger.

Compare the resulting SLH prover at the same prefix sizes against the guest, then try the full
512-record corpus and double the batch until the limiting resource is known. Report maximum verified
batch, signatures per second, total memory and proof bytes separately. Check 128, 243 and 486 first
to isolate padding effects. For ML-DSA, retain both 128-signature parameter sets as independent
regression tests for changes to the binary circuit or Keccak code. Measure worker allocation and
join time within each workload. The short ML-DSA join in the optional mixed test does not imply
that increasing concurrency speeds up either standalone prover.

## Optional signature-only stress test

One Flock Fast proof verified **243 SLH-DSA and 128 ML-DSA-44 signatures** in 41.56 s proving
and 45.48 ms verification. The 1,187,514-byte proof took 48.56 s end to end. This test exercises
the advice layout and scheduling of two existing accelerators. The standalone results above
exclude this test.

ML-DSA's [linked mode](../../specs/nullstar/mldsa.md) reserves the beginnings of both advice regions.
In mixed mode, trusted advice holds the ML-DSA records first and the SLH records second. The ML-DSA
lane checks its own 512-byte messages and binds its verdicts to the start of untrusted advice. The guest
copies those words to public output before writing the SLH results. The aligned Keccak table starts in
the second half of untrusted advice. This cuts the limit to 524,288 entries. Record 243 fits with 522,129
calls and record 244 exceeds the limit by 49. This is an alignment cost even for a single ML-DSA verdict.

For the mixed 243 + 128 run the ML-DSA-44 lane spent 9.98 s in Keccak GKR, 2.82 s in prime
checks and 1.82 s in F2 checks. The CPU branch took 30.17 s and waited under 1 ms at the ML-DSA
join. The 128 verdicts added 647 active rows. The trace stayed at 4 GiB. One pair of wall times
cannot establish a speedup from adding signatures. The mixed layout doubles the RAM window and
the workers compete for memory bandwidth.
