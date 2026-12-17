// SPDX-License-Identifier: MIT OR Apache-2.0
//! The ML-DSA verification lane (specs/nullstar/mldsa.md): batch proofs of many ML-DSA verifications with two SIMD
//! constraint systems over one bit commitment, bridged by BitZ.
//!
//! One set of sources, one instance per parameter set: [`v44`] (ML-DSA-44) and [`v87`] (ML-DSA-87). Each instance's
//! modules read their constants from its own `params`:
//! - `params`: the FIPS 204 constants, the fixed stream lengths and the call layout's sizes.
//! - `reference`: `Verify_internal` with external μ and the `Trace` of one call.
//! - `prime`: the prime lane (V4.2): the per-call words, the mod-q relations, and their proof by a zerocheck over
//!   F_p plus batch-shared linear relations, ending in one BitZ claim on the committed bits.
//! - `reshape`: reduces the prime lane's rank-one claim to one evaluation of W, so BitZ takes the t rule.
//! - `circuit`, `f2`, `f2lane`: the F2 lane; `keccak_gkr`: the Keccak permutations; `batch`, `link`: the batch proof
//!   and linked mode.
//!
//! [`keccak`] (Keccak-f[1600] and SHAKE, recording every permutation) is shared. [`lane`] is what the zkVM uses:
//! linked mode for either set, chosen by [`Set`].

pub mod keccak;
pub mod lane;
// Record tests depend on the linked layout, the ExpandA filter and verdict semantics.
#[cfg(test)]
macro_rules! record_tests {
    ($($item:item)*) => { $($item)* };
}

pub mod v44;
pub mod v44m;

pub use lane::Set;
pub mod v87;
pub mod v87m;

mod arithmetic;
mod fused;
mod lookup;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldMode {
    Dense,
    #[cfg(all(test, feature = "mldsa-prime-akita", feature = "pcs-flock"))]
    Streamed,
    FuseBoth,
}

#[cfg(feature = "mldsa-prime-akita")]
mod quotient_akita;

/// Experimental public-input ML-DSA-44 proof with a single batched Akita opening.
#[cfg(feature = "mldsa-prime-akita")]
#[allow(dead_code)]
pub mod aggregate44_sample_joint;
