# Signature aggregation on the M4 Max

The [measurements and build settings](prover-optimizations.md#measurement-boundaries)
cover three independent workloads. ML-DSA uses a lane linked to the zkVM. SLH-DSA
uses an RV64 guest with optional Keccak instructions. Reth proves Ethereum blocks
separately. The mixed test combines the two signature workloads in one trace.
There is no recursive wrapper. All full-program runs use `verify_unadmitted`.
See the [security review](../security/optional-circuits-review.md) before interpreting
any rate as a deployment target.

## Committed records

Both signature tests use 512-byte messages and empty contexts. The relying
application must pin the program, profile, record commitment, count and success
outputs. All key-dependent hashes stay in the proof. The separate
[public-work experiment](measurements/mldsa-public-work.csv) estimates verifier
work for an alternative statement that exposes keys and messages. Those timings
are excluded from the verified rates.

In [linked ML-DSA](../../specs/nullstar/mldsa.md), the prover recomputes the key hash,
message representative, matrix expansion and challenge. The Boolean, prime and
Keccak arguments bind to the same committed records. The benchmark guest checks
each verdict against its index, so exchanging an invalid live record with valid
padding cannot preserve success. It returns the success flag and live count.
The benchmark checks seed uniqueness outside the relation. Applications remain
responsible for signer authorization, duplicates and replay policy.

## ML-DSA with fresh keys

The [endpoint comparison](measurements/keccak-endpoints.csv) uses three disjoint
8,192-record ML-DSA-44 batches on native Flock Fast. Test key indices start at
8,192, 16,384 and 24,576. No signer-specific state carries between proofs.

The three new ML-DSA proofs took 21.246 seconds in the prover, 87.64 ms
in verification, 23.186 seconds through verification and 23.504 seconds
across processes. The individual verified rates were 1,076, 1,027 and
1,079/s. Each proof digest matched its predecessor. Both revisions
exceeded 1,000/s on these runs. The **1.01×** ratio is small relative
to the run-to-run variation seen on this host in the
[previous trials](measurements/native-prover.csv). The target applies to ML-DSA-44 in this configuration.

Across those earlier four default sequences at `0d001750`, the pooled rates
were 1,056/s in the prover, 969/s through verification and 952/s over whole
processes. The later three runs reached 1,060/s through verification and
1,046/s over whole processes. These samples allow changing keys in every batch.
They give no worst-case latency bound for rejection patterns or proof-of-work searches.

### Build and profile effects

The [same-input controls](measurements/native-profiles.csv) at `0d001750` use
the first 8,192 test keys. Each row is one observation. The paired
[guest controls](measurements/native-controls.csv) cover separate builds.

| Candidate build | Flock profile | Prove (s) | Through verification (s) | Proof bytes |
|---|---|---:|---:|---:|
| build-fast | Slim | 19.299 | 20.156 | 825,284 |
| build-fast | Fast | 18.353 | 19.172 | 1,252,190 |
| native release | Slim | 9.058 | 9.775 | 825,284 |
| native release | Fast | 8.255 | 8.943 | 1,252,190 |

The earlier implementation at `add98062` under the same build-fast Slim settings took
23.553 s for this batch. The matched source change therefore measured
1.17× end to end and 1.07× within the proving call. Much of the remaining
difference came from the build. Changing from Slim to Fast in the native
build saved 0.832 s on this input and increased proof bytes by 51.7%.
Only compare proof hashes within each profile. The per-profile hashes
match across builds.

### Shared trace layout

The [layout comparison](measurements/shared-trace.csv) at `add98062` used
`build-fast` with 16 Rayon workers and 8 M-lane workers. A single 32,768-record
ML-DSA-44 proof verified in 99.291 seconds including 89.387 seconds of proving
on Flock Slim. This was the largest completed batch. The 8,192-record run
took 21.497 seconds in total. A 1,280-record proof still requires 2,048 slots.

For the [V18 layout](../../specs/nullstar/mldsa.md#v18-shared-trace-layout-experimental)
the program pins `shared-v1`. Omitting it preserves the legacy layout and digest.
A shared layout uses an aligned block outside the local constraints in every call.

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

The reusable placement and [Mosaic lift](../../crates/protocols/mosaic/src/mosaic.rs)
deal with components and coordinates. Application constants live in
[the lane](../../crates/arguments/mldsa/src/mldsa/lane.rs). The verifier never
loads a circuit or chooses an opening plan from prover data. The number
of calls and the public dimensions remain visible. Trace-dependent prover
work can affect timing. There is no constant-time or zero-knowledge claim.

### Throughput budget

At 1,000 signatures/s an 8,192-record proof has 8.192 seconds for the entire pipeline.
In the earlier [optional circuit run](https://github.com/LayerZero-Labs/nullstar/blob/67709d1f260692e5aa1978e3318fa1b86d66fba5/docs/notes/optional-circuits.md#what-the-timing-rules-out)
the Keccak phase alone took 9.912 seconds. Main-slot commitment, opening and
prime arithmetic took 3.574, 3.195 and 3.537 seconds respectively.
Reducing only the hash cost would have left over ten seconds of work in those
three phases. Later changes reduced the trace size, replayed the Boolean
witness and reused packed states and prime transforms. Timed phases can
overlap. Compare elapsed totals using the same build and profile.

## SLH-DSA-SHAKE-128s

The guest proves the message digest, signing addresses, FORS paths, WOTS+
digits and checksum, sponge chaining, path directions and the final root check.
Short SHAKE instructions authenticate 64- and 80-byte inputs including their
padded tails. A WOTS+ step can load its predecessor by pointer. The verifier
needs no list of chain lengths or public keys.

In the 30-record Flock Slim comparison both profiles used 63,375 permutations. Endpoint GKR
alone took 1.689 seconds in one additional run on the original guest.
With short blocks and direct WOTS pointers, active rows dropped from
3,279,248 to 1,959,612, halving the padded CPU domain. The trace fell
from 512 to 128 MiB. The permutation proof grew from 2,932 to 42,051
bytes and the full proof from 570,607 to 574,276 bytes. The combined
throughput ratio was **1.66×**. Reserving for any chain lengths at 30
records doubled the table to 131,072 entries and took 1.395 seconds
in one run, giving 21.51/s on this same corpus.

### Capacity

The [guest builder](../../tools/fixture-guests/slhdsa/build.py) reserves 512 bytes
per permutation, rounded to a power of two entries. At most 2^20 entries
fit next to the records and outputs in the current guest layout. The 486-record
prefix used 1,046,913 calls, leaving 1,663 slots. The first 487 needed
1,049,016. Exact prefix capacity depends on the ordered input records.

| Work per SLH record | Keccak-f[1600] permutations |
|---|---:|
| Message digest over R, PK, two domain bytes and the message | 5 |
| 14 FORS leaves and 12 levels per tree | 182 |
| Compress 14 roots, including the extra padding block at exactly 272 bytes | 3 |
| Compress 35 WOTS+ endpoints per layer | 35 |
| Seven XMSS paths of height nine | 63 |
| WOTS+ chains, including checksum digits | Sum of 15 minus each digit over 245 chains |

The fixed work totals 288 calls. In one layer let `c` be the sum of
`15 - digit` over the 32 message digits, between 0 and 480. The three checksum
digits add `45 - digit_sum_base16(c)`. Each carry adds 15 steps and all
other increments leave the sum unchanged. The maximum is 510 steps per layer.
Thus `288 + 7 × 510 = 3,858` permutations per record suffice for every key.
With `--worst-case` the builder accepts 271 and rejects 272 records.
This is a table bound. CPU and RAM dimensions remain public.

Each row below is one native Flock Fast proof. The fixed reservation protects
capacity for arbitrary chain lengths. Its timing uses the observed chains.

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
boundary, so the ratio need not carry over.

## Reproduction

Use the [native build recipe](prover-optimizations.md#reproduction).
The [ML-DSA guide](../../tools/fixture-guests/mldsa-linked/README.md) describes
the deterministic test keys. Generate `records` with the
[SLH guide](../../tools/fixture-guests/slhdsa/README.md) and use the same
ordered corpus for each comparison. The sweep instruments phases. For the
direct timings run the binary without that instrumentation.

```sh
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
bin=crates/magnetar/target/release
MAGNETAR_PCS=flock-fast python3 tools/fixture-guests/mldsa-linked/fresh.py \
  "$bin/mldsa_fresh_bench" --shared-trace --first 8192 --counts 8192 8192 8192
slh=tools/fixture-guests/slhdsa
python3 "$slh/check.py" "$bin/slhdsa_bench" "$records" --shake-blocks
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 30 --backend flock --gkr
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 30 --backend flock --shake-blocks
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --counts 271 --backend flock-fast --shake-blocks --worst-case
python3 "$slh/sweep.py" "$bin/slhdsa_bench" "$records" --largest --backend flock-fast --shake-blocks
```
