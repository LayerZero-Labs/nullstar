# Third-party notices

Binary Jolt is licensed under the MIT License or the Apache License, Version 2.0, at your option
([LICENSE-MIT](BINARY-JOLT-MIT), [LICENSE-APACHE](BINARY-JOLT-APACHE)). Some files adapt code from the
projects below. Each adapted file names its source repository, path and revision in its header and
keeps the upstream copyright and credit lines. Crates that the workspace only depends on, through
`Cargo.toml` or `Cargo.lock`, are not listed here.

## leanVM Keccak GKR reduction

The `binary-jolt-keccak-gkr` crate adapts the Keccak GKR prover and verifier of
[leanVM](https://github.com/leanEthereum/leanVM) at `5bd58de304ed6b4525a59ebdcee6a79f19d83dff`,
with selected kernel changes through `dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc`. Binary Jolt
replaces the field, the transcript interface and the boundary-table openings with its own.
The bit-transpose kernels in `src/primitives/bits.rs` credit
[flock](https://github.com/succinctlabs/flock) (MIT OR Apache-2.0).
[Original reduction](https://github.com/leanEthereum/leanVM/tree/5bd58de304ed6b4525a59ebdcee6a79f19d83dff/crates/keccak_gkr) ·
[Verifier](https://github.com/leanEthereum/leanVM/blob/5bd58de304ed6b4525a59ebdcee6a79f19d83dff/crates/verifier/src/keccak.rs) ·
[Kernel revision](https://github.com/leanEthereum/leanVM/tree/dd51f0f5e29461b1ea43f79d8e4bb079265b5ddc)

The crate keeps both upstream licence texts. The MIT notice reads
"Copyright (c) 2026 leanEthereum". The Apache License, Version 2.0, carries
"Copyright 2026 Succinct Labs, Benedikt Bunz, and William Wang".
[LICENSE-MIT](LICENSE-MIT) ·
[LICENSE-APACHE](LICENSE-APACHE)
