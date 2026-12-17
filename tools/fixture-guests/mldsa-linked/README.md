# Linked ML-DSA guests (`mldsa-linked-<N>`)

## Fresh public keys and 512-byte messages

Use [fresh.py](fresh.py) to benchmark the V17 lane or its shared V18 layout with independent keys and exact live
counts, including non-power-of-two batches. Run from the repository root with Python 3.10+,
Cargo and the Rust RV64 target in `rust-toolchain.toml`.

The driver uses Flock Slim by default. Set `MAGNETAR_PCS=whir`, `flock`, `flock-fast` or `akita` for
a specific backend. When comparing binaries, use the same backend for both runs. The
batch harness checks the backend, records, live count, slot count and proof digest. For
Akita, `BINARY_SOURCE_CATALOG_CACHE` can point at a working copy of the pinned catalogs
in `tests/fixtures/catalog-cache-wide`. The benchmark reads the final JSON line after
any catalog diagnostics.

```sh
(cd crates/magnetar && cargo build --locked --profile build-fast --bin mldsa_fresh_bench)
bin=crates/magnetar/target/build-fast/mldsa_fresh_bench
tool=tools/fixture-guests/mldsa-linked
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
python3 "$tool/check_fresh.py" "$bin"
python3 "$tool/fresh.py" "$bin" --counts 4 5 --partition-control
```

For the larger runs, allow tens of GiB of RAM. Each JSON line is one verified
proof in a new process. `--first` selects a zero-based test key index. Counts in one command
consume consecutive, disjoint ranges, limited by the generator to 32,768 records in total
including skipped indices. Repeating a command replays the same corpus for comparisons.

```sh
python3 "$tool/fresh.py" "$bin" --counts 128 1280 --partition-control > fresh44.jsonl
python3 "$tool/fresh.py" "$bin" --set 87 --first 1408 --counts 128 > fresh87.jsonl
```

The [shared trace profile](../../../docs/notes/signature-aggregation.md#shared-trace-layout) requires at
least 128 padded slots for set 44 and 512 for set 87 on this guest. It uses
the same hashes and ordered input, with a different program identity. The
first command below compares the original and shared layouts of this build.
Use an older binary as the argument of `--layout-baseline` for a cross-build
comparison. Both proofs must verify. The harness checks the common inputs
and the trace size reduction. Only `--baseline` checks identical proof hashes.

```sh
python3 "$tool/fresh.py" "$bin" --layout-baseline "$bin" --counts 128 129
python3 "$tool/fresh.py" "$bin" --shared-trace --counts 32768
```

The existing [generator](../mldsa/gen/) signs and verifies each message. The harness checks
that every live public key has a distinct 32-byte matrix seed. This is a workload property.
The signature relation still permits repeated keys. `--partition-control` reuses the exact
records of a padded batch in separate proofs of aligned slices. At 1,280 it emits one
`single` sample for the target and two `partition-control` samples at 1,024 and 256.
Only the first proves the entire batch.

Each guest pins its live count and compares every verdict with `index < live`. It outputs
two little-endian words, success and the live count. The harness checks zero-filled padding
records and the trusted record digest independently. Applications must pin the guest and
obtain the expected trusted commitment independently of the prover. The driver uses the
research verifier `verify_unadmitted`.

`prove_s` times the prover and `end_to_end_s` also includes guest loading, commitments,
witness generation, key setup and verification. Both exclude corpus preparation, guest
compilation and diagnostic hashing. `phases` includes process CPU seconds and elapsed seconds.
The phase scopes overlap. For a prover-only change compare proof hashes for the exact same
set, guest, records and backend.

For a paired comparison, build and save the binary at commit `185c2ce` and set
`baseline` to its path. Use the current Python driver and current binary as follows.
The first pair runs the baseline first, the next runs it second, and so on. Each pair
uses one ELF and the exact same records. A changed proof digest stops the run.

```sh
python3 "$tool/fresh.py" "$bin" --baseline "$baseline" --first 2816 \
    --counts 128 128 128 128 128 128 > paired44.jsonl
python3 "$tool/fresh.py" "$bin" --baseline "$baseline" --first 3584 \
    --counts 128 1280 > large44.jsonl
```

### Public computation only

To estimate the verifier work of the [alternative public statement](../../../docs/notes/signature-aggregation.md#committed-records),
run the following commands with the same environment.

```sh
python3 "$tool/fresh.py" "$bin" --counts 128 1280 --public-work-only > public44.jsonl
python3 "$tool/fresh.py" "$bin" --set 87 --first 1408 --counts 128 1280 --public-work-only > public87.jsonl
```

This mode generates **no proof**. It times five passes over live records, rebuilding A, tr,
μ, c and the NTT-domain product with the shifted public key on each pass. It checks the
stored tr and μ and counts permutations. It skips signature verification, statement hashing,
public table evaluations and proof checking in the timed section. The record digest covers
only live bytes here. The proof benchmark hashes the full padded input.

## Measuring the native prover

Build for the CPU that will prove the batch. This isolates the native release
build in its own directory. It uses thin LTO and one codegen unit. The default
enables Flock only. Add `--all-backends` to retain Akita and WHIR.

```sh
tool=tools/fixture-guests/mldsa-linked
export RAYON_NUM_THREADS=16 MAGNETAR_M_LANE_THREADS=8
bin=$(python3 "$tool/native.py" benchmark-runs/ml-native)
MAGNETAR_PCS=flock-fast python3 "$tool/fresh.py" "$bin" \
  --shared-trace --first 8192 --counts 8192 8192 8192 > benchmark-runs/ml-native/runs.jsonl
```

The optional `--pgo` flag on `native.py` needs the matching Rust toolchain's
`llvm-tools-preview` component. It trains on a verified Flock Fast proof for
keys 0 through 1,023. Keep those keys out of the timed runs. Never move a
native build to a CPU missing the instructions of the build machine.

`verified_per_second` uses the driver timer through verification. It includes
assembly, commitment and key setup. `process_per_second` also includes startup,
the driver's post-verification corpus and digest checks, and teardown. For a
sequence, divide the total number of live records by the sum of the matching
times. Fixture generation, guest compilation and signing are outside both
timers. `prove_per_second` isolates `e2e::prove`. The Fast and Slim Flock
profiles have distinct proof identities. Compare proof digests only within
one profile on identical records. Public admission remains disabled.
See the [fresh-key measurements](../../../docs/notes/signature-aggregation.md).

## SDK guests

Fixtures for linked ML-DSA mode ([specs/nullstar/mldsa.md](../../../specs/nullstar/mldsa.md) V12). The signatures sit
in trusted advice and the verdicts in untrusted advice; the ML-DSA lane proves the verifications, so the guest only
reads verdicts.

```sh
tools/fixture-guests/mldsa-linked/build.sh <build-dir> [N]   # N a power of two in 1..=256, default 4
rsync -a <build-dir>/out/mldsa-linked-<N>/ tests/fixtures/mldsa-linked-guests/mldsa-linked-<N>/
```

- **Advice.** Trusted advice: N records of 4096 bytes, record j = pk (1312) ‖ σ (2420) ‖ μ (64) ‖ zeros (V12.1,
  `STMT_*` of `crates/magnetar/src/mldsa/f2.rs`). Untrusted advice: N u64 LE words, word j = 1 iff record j verifies
  (V12.3). `max_trusted_advice_size = 4096 N`, `max_untrusted_advice_size = 8 N` (powers of two, at least 8); input
  8, output 32, stack 8192, heap 4096.
- **Guest** (`guest/src/lib.rs.in`, sized for N by `build.sh`): `linked_verdicts() -> (u64, u64)`. For each j it
  loads verdict word j (one LD; panics unless it is 0 or 1) and the first 8 bytes of record j's μ (trusted offset
  4096 j + 3732, two aligned LWUs), and folds them into `x = x.rotate_left(5) ^ word`. Output: (valid count, x),
  postcard-coded by the SDK. It reads the advice regions in place at the addresses of Jolt's `MemoryLayout` rather
  than through `TrustedAdvice<T>`/`UntrustedAdvice<T>` arguments, which the SDK postcard-decodes (a copy of every
  byte, and no raw V12 layout).
- **Cases**: `../mldsa/gen`, the same deterministic ML-DSA-44 cases as the `mldsa-batch` guests (5 of every 16
  invalid: flipped c̃ byte, wrong message, malformed hint, z out of range, wrong key). Verdicts are `ml-dsa` 0.1.2's
  native `verify_mu` on the exact bytes (FIPS 204, external μ).
- **Runner** (`runner/`): compiles the guest with Jolt's CLI at the execution pin `708e6a05`, traces it with Jolt's
  tracer with the raw advice, checks the guest's advice addresses against the host `MemoryLayout`, the output
  against the count and checksum computed natively, and that a verdict word of 2 panics the guest, then writes
  `program.elf`, `program.json` (`mem_conf`, and an `mldsa_linked` record with the trace length) and `fixture/`
  (`input.bin` (empty), `trusted_advice.bin`, `untrusted_advice.bin`, `expected.json` with per-record verdicts and
  the expected output).

Needs git, rustup (Rust 1.99.1, Jolt's toolchain) and network access. `JOLT_REPO` may point at a local Jolt clone
that has the pin.

## Experimental standalone ML-DSA-44 aggregation

The `--aggregate-sample-joint` option uses the same fresh records as the linked
benchmark. It proves that each ordered public key and 512-byte message has a
valid signature with an empty context. Only the prover receives signatures.
The verifier derives the public matrix, transformed key and message digest.
The proof covers the signature-dependent Keccak calls and the bounded
SampleInBall computation. A valid signature that exceeds the fixed stream
limits can fail to produce a proof.

This CPU profile uses an 8 KiB binary trace per padded slot. Flock Fast
opens the sampler checkpoints with the other binary claims. BitZ covers
8,192 bits per slot. A single prime Akita opening covers the quotient,
interleaved range queries and lookup counts. The profile has its own
transcript domain and does not prove guest execution. Its security analysis
and independent review are pending.

Run from the repository root. The driver generates fresh inputs and verifies
each proof before it prints the JSON result.

```sh
export RUSTFLAGS="-Ctarget-cpu=native"
cargo build --release --locked -p nullstar-cli --bin mldsa_fresh_bench \
  --no-default-features --features pcs-flock,mldsa-prime-akita
python3 tools/fixture-guests/mldsa-linked/fresh.py target/release/mldsa_fresh_bench \
  --aggregate-sample-joint --counts 3
```

Use `--counts 32768` for a full batch. Allow tens of GiB of RAM.
`prover_s` includes witness generation and grinding. `prove_s` excludes
witness generation. `verify_s` includes the public input work.
`end_to_end_s` is the sum of `prover_s` and `verify_s`. Phase times overlap.

Run the library tests and compare the five checked-in schedules with the
output of the pinned planner. Append `-- --write` to the second command
to regenerate the files.

```sh
cargo test --release --locked -p nullstar-mldsa --lib --features pcs-flock,mldsa-prime-akita
cargo run --release --locked -p nullstar-mldsa --example mldsa_batch_schedule \
  --features mldsa-prime-akita
```
