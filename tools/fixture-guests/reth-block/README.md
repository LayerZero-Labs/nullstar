# Ethereum mainnet block benchmarks

The RV64 guest uses the Reth v2.11.0 block executor. It authenticates reads against the parent state root, recovers senders, executes pre-block calls, transactions and withdrawals, then checks state and receipts. The PR harness checks the returned 96 bytes against the pinned block hash, state root and receipts root. It runs offline from a [shared ELF and one input per block](../../../tests/fixtures/reth-mainnet/). The guest, preparation tool and first input come from [PR #77](https://github.com/LayerZero-Labs/nullstar/pull/77).

## Workload selection

These are whole Osaka blocks with contract execution. We chose them by replaying the guest and counting active CPU operations. Transaction counts and gas alone are poor proxies for M work. The two 2^27 cases give a comparison at the same padded length.

| Block | Transactions | Gas used | Padded rows | Active rows | MUL family | DIV / REM | Branches |
|---|---:|---:|---:|---:|---:|---:|---:|
| 26,439,257 | 7 | 289,030 | 2^25 | 32,932,781 | 2,976,758 | 101 | 1,112,016 |
| 26,447,715 | 7 | 923,506 | 2^26 | 57,574,646 | 3,001,333 | 908 | 2,806,603 |
| 26,442,479 | 4 | 1,304,556 | 2^27 | 69,267,498 | 1,770,541 | 908 | 4,207,314 |
| 26,633,558 | 16 | 776,177 | 2^27 | 74,180,233 | 6,798,809 | 235 | 2,473,042 |

Every case exercises loads, stores, branches, paired and single multiplications, and division or remainder. The report counts both halves of a paired product in the MUL column. Expand the phase timings for the M router, multiplication checks and PCS. Phase timers can overlap and should not be added to get total time.

This is a targeted sample. It does not establish coverage of every PIOP component or the distribution of mainnet traffic. The guest does not support account deletions, account wipes or historical BLOCKHASH reads older than the parent. Magnetar constructs traces from the witnesses at run time and uses its research verifier.

## Rebuild the guest

Use Rust 1.99.1 with the RV64 IMAC target and the Jolt CLI from the SDK commit pinned in Cargo.toml. From this directory run the following command.

```sh
JOLT_FUNC_NAME=verify_block RUSTUP_TOOLCHAIN=1.99.1 jolt build \
  -p reth-block-guest --mode no-std --backtrace off --stack-size 524288 --heap-size 4194304 \
  -- --release --locked --features guest
sha256sum target/riscv64imac-unknown-none-elf/release/reth-block-guest
```

## Regenerate the witness

Use an Ethereum archive RPC with eth_getProof and eth_getRawTransactionByHash support. The preparation tool checks the header hashes, reruns the native guest to discover trie reads, and compares its output to the chain. RPC providers can supply different valid proof-node sets. CI uses the exact input pinned in block.json.

```sh
cargo +1.99.1 build --locked
python3 -m pip install rlp 'eth-hash[pycryptodome]'
python3 prepare.py 26439257 target/debug/reth-block-guest target/block --rpc "$ETH_RPC_URL"
```

The generated `fixture/input.bin` contains a length prefix and the RLP witness (child block, parent header, trie nodes and accessed bytecode). The tool also writes raw RPC data to `block.json` and the 96 expected bytes to `expected.bin` in the output directory. For a new case, run the driver below with the generated fixture directory in place of the numbered directory. Record its `steps` and `active_rows` as `guest_steps` and `cycles_to_halt`, respectively. Pin the block identity, transaction count, gas and SHA-256 hashes alongside the input using the existing numbered directories as examples. Add the padded log and block number to `RETH` in [benchmark_cases.py](../../../.github/scripts/benchmark_cases.py).

## Run a proof

From the repository root, select `whir`, `flock` or `akita`.

```sh
(cd crates/magnetar && cargo build --locked --profile build-fast --bin module_bench)
MAGNETAR_TIMING=1 MAGNETAR_PCS=whir crates/magnetar/target/build-fast/module_bench \
  tests/fixtures/reth-mainnet tests/fixtures/reth-mainnet/26439257 --reth
```

## Run the CI comparison

Build the same driver against both revisions, including its shared [memory measurement helper](../../../crates/magnetar/tools/bench_rss.rs). The comparison checks the outputs, trace shape, selected backend and proof determinism for each revision.

On Linux the comparison sets `MAGNETAR_BENCH_RSS=1` to record peak resident memory separately for proving and verification. The driver resets the process high-water mark before each call. Before verification it releases the prover key, witness and code table, clears the table pool and asks glibc to return unused memory. The verifier peak includes the proof, public inputs and any memory the process retains. End-to-end timing excludes measurement and cleanup. The PR report compares medians in MiB. Raw samples use bytes.

```sh
python3 tools/ci/trace_benchmark.py --base "$BASE_SHA" --head "$HEAD_SHA" \
  --base-bin "$BASE_MODULE_BENCH" --head-bin "$HEAD_MODULE_BENCH" --log 25 --kind reth-26439257 \
  --backend whir --output benchmark.json
```
