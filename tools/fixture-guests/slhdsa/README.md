# Proving SLH-DSA-SHAKE-128s batches

[Measurements and design review](../../../docs/notes/signature-aggregation.md#slh-dsa-shake-128s)

Each run proves one guest execution over distinct public keys, signatures and 512-byte messages. It uses
the [FIPS 205](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf) pure SHAKE variant with an empty
context. SHA2-128s, prehashing and arbitrary message lengths are outside this benchmark.

## Endpoint profiles

The [endpoint specification](../../../specs/nullstar/jolt/keccak-endpoints.md)
describes two independently selectable changes. Use `--gkr` on the original
guest to replace the intermediate Keccak columns with input and output
openings. Use `--shake-blocks` in the builder or sweep to enable the short
SHAKE instructions as well. These instructions require the `--shake`
profile on the benchmark binary. The verifier checks all hashes and
suffixes. Public admission remains closed.

After setting the variables in the quick check below, run

```sh
python3 "$tool/check.py" "$bin" "$out/small.bin" --shake-blocks
python3 "$tool/sweep.py" "$bin" "$out/small.bin" --backend flock --gkr --counts 4
python3 "$tool/sweep.py" "$bin" "$out/small.bin" --backend flock --shake-blocks --counts 4
python3 "$tool/sweep.py" "$bin" "$out/small.bin" --backend flock --shake-blocks --worst-case --counts 4
```

Both endpoint modes use the full public reservation. By default the builder
rounds the corpus permutation count up to a power of two. `--worst-case`
uses the record count times 3,858 before rounding. This fixes the capacity
across keys at that batch size. With the default million-entry layout,
271 records fit for any chain lengths. An ordered corpus prefix may fit
more when sized from actual calls. The CPU and RAM bounds still apply.
The mixed guest reserves half the space for its ML-DSA verdict prefix.

## Quick check

Run from the repository root with Python 3.10+, Rust and the RV64 target from `rust-toolchain.toml`, and
OpenSSL 3.5+ with SLH-DSA enabled. Point `--openssl` at the executable if the default is older. The generator
uses [deterministic signing](https://docs.openssl.org/3.5/man7/EVP_SIGNATURE-SLH-DSA/) and public seeds for
tests only. Each record is signed and verified in its own temporary directory. Generation refuses to replace
an existing file.

```sh
(cd crates/magnetar && cargo build --locked --profile build-fast --bin slhdsa_bench)
tool=tools/fixture-guests/slhdsa
bin=crates/magnetar/target/build-fast/slhdsa_bench
out=benchmark-runs/slh
mkdir -p "$out"
python3 "$tool/generate.py" "$out/small.bin" --count 4
python3 "$tool/check.py" "$bin" "$out/small.bin"
python3 "$tool/sweep.py" "$bin" "$out/small.bin" --backend flock-fast --counts 1 4 --reps 3
```

The compact Keccak code requires the `pcs-flock` build feature even with a different PCS. The default build
includes all backends. Use `--backend whir`, `flock` (Slim), `flock-fast` or `akita`. The default input binding
uses Shout. Pass `--checked-stores` for the 55-row alternative used in PR 93's Keccak chain.

## Capacity run

Start small. The largest runs need tens of GiB of RAM. The following commands reproduce the fixture order
and thread settings of the M4 Max run. Only fixture generation needs OpenSSL.

```sh
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
python3 "$tool/generate.py" "$out/records.bin" --count 512 --jobs 8
python3 "$tool/oracle.py" "$out/records.bin" > "$out/calls.csv"
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --largest > "$out/largest.jsonl"
```

For a scaling curve and an input-binding comparison, run the following separately.
The boundary sweep also includes the largest prefix.

```sh
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --boundaries > "$out/boundaries.jsonl"
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --counts 4 30 31 128 > "$out/fixed.jsonl"
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --counts 30 --checked-stores > "$out/store.jsonl"
```

The 512-record file has SHA-256 `3a9944f02961b0e536708cfd2c0e964e74f571b017e4ab3e8f7a9fd519daf13c`.
Each 8,400-byte record is `PK[32] || message[512] || signature[7856]`. The generator derives each seed and
message from its zero-based index. The sweep rejects duplicate keys, verifies every record with an independent
Python SHAKE256 implementation, and uses ordered prefixes. `--boundaries` selects the last available prefix
at each table size. To measure just one point, use e.g. `--counts 486`.

Each JSON line is a fresh process that completed proof verification. `count` counts SLH records.
`calls` counts actual SLH Keccak-f permutations. `padded_calls`, `padded_rows`, `ram_words` and
`trace_bytes` describe separate resources. `prove_s` times `e2e::prove` and `verify_s` times
`verify_unadmitted`. `end_to_end_s` includes table discovery, trusted commitment, guest assembly, key
setup, proving and verification. It excludes fixture generation, the Python oracle, ELF compilation, file
loading and diagnostic hashing. Peak process RSS includes assembly. The phase scopes overlap.
`--reps` repeats the same statement and checks that the proof digest stays fixed.

## Mixed proof

Supply a checked-in linked `m512` guest directory. The driver uses the fixed-message lane so ML-DSA checks
its own message. It reuses the lane descriptor and advice, builds a fresh combined ELF, and verifies one proof.
The `ml_dsa` object records the additional count, parameter set and record digest. The per-signature time
divides by the sum of both counts.

```sh
ml44=tests/fixtures/mldsa-linked-guests/mldsa-linked-m512-128
ml87=tests/fixtures/mldsa87-linked-guests/mldsa87-linked-m512-128
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --counts 243 --mldsa "$ml44"
python3 "$tool/sweep.py" "$bin" "$out/records.bin" --backend flock-fast --counts 4 --mldsa "$ml87"
```

For inspection, `python3 "$tool/build.py" "$out/records.bin" "$out/guest" --count 4` materializes a guest.
Run `"$bin" "$out/guest" --trace-only` for verdicts without proving, or `"$bin" "$out/guest" --test-binding`
to prove, verify, and check rejection of an altered commitment and public verdict. The benchmark trusts its
locally built ELF and configuration. An application must pin those inputs and obtain the intended batch
commitment independently. These are experimental research proofs.
