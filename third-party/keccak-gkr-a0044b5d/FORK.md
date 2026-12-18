# Packed Keccak CPU reduction

Source: [a16z/binary-jolt](https://github.com/a16z/binary-jolt/tree/a0044b5dd64c0099fee549364b734c74d91aba2d/crates/binary-jolt-keccak-gkr) at a0044b5dd64c0099fee549364b734c74d91aba2d. See NOTICE.md and the four license files. The original driver, tests, fixtures, schedule and workspace dependencies are omitted.

Local changes use the existing binary field, the depth-24 CPU backend and a streaming transcript. The driver in src/lib.rs replaces the host schedule. src/error.rs omits host schedule errors. The independent verification equations, pack representation, CPU kernels and field basis are from upstream. Integration, transcript binding, work checks and tests live in magnetar. The linked V17 prover uses this reduction for eligible batches. This change makes no production security claim.

The field API changes in open.rs, prover.rs and prover/position.rs select the associated accumulator, embed a raw word before multiply-add and implement small table folds in terms of field operations. The optional upstream test-utils gates are removed from primitives/mod.rs, transcript.rs and verify.rs. See the upstream revision for fixtures and the original standalone suite.

For the single segment, witness.rs accepts the complete vector of final states already checked by the host. prover.rs reuses its allocation. This path requires exactly one contiguous range of live blocks, including the expanded padding. open.rs omits the unused word-weight helper.
