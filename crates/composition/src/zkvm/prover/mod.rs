//! Jolt-compatible proof construction and verification (EEI kind 1).
//!
//! [`assemble`] builds the public inputs and witness from a guest program. [`frontend`] runs
//! the reductions in transcript order and [`e2e`] binds the statement, commitments, and openings.

pub mod advice;
pub use nullstar_executor::advice_source;
pub mod assemble;
pub mod circuit;
pub mod e2e;
pub mod encoding;
pub mod plan;
pub use nullstar_executor::exec;
mod guest_trace;
pub mod frontend;
pub mod honest;
pub mod inputs;
pub mod modules;
pub mod keygen;
pub mod params;
pub mod program_slot;
pub mod ram;
pub use nullstar_shout::shout_sparse;
pub use nullstar_transcript::sites;
pub mod slots;
pub mod stage;
pub mod table;
pub mod templates;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod trace;
pub mod types;

use crate::pow::ParGrind;
use crate::protocol::Labeled;
use crate::protocol::VerifierTr;

/// The fixed EEI byte in the parameter-set identity (J4.1).
pub const JOLT_EEI_ID: u8 = 1;

/// The Jolt spec version string (J4.1 item 1).
pub const SPEC_VERSION: &[u8] = b"magnetar/jolt/register-selectors/v1";

/// `RAM_START` = code_base (J5.3, J9.1).
pub const RAM_START: u64 = 1 << 31;
pub use nullstar_riscv::{W_F_MIN, W_F_MAX};
/// Full-program mode bounds (J9.3): at most 2^15 table rows and 2^13 image doublewords.
pub const FULL_MODE_MAX_W_F: u32 = 15;
pub const FULL_MODE_MAX_IMAGE_WORDS: u64 = 1 << 13;
/// The longest template's rows after its entry (P4J.5; pinned in the spec:
/// NTT64_I32_POINTWISE_DOT6 has 3,311 rows).
pub const MAX_SEQ: usize = 3_310;
/// The RAM window's log2 doublewords (J14.3: 17 <= L <= 32).
pub const L_MIN: u32 = 17;
pub const L_MAX: u32 = 32;

pub use nullstar_riscv::cells;

/// The transcript bounds of every Jolt prover stage (the M block needs both, and the stages on the per-core pool move
/// the transcript to its workers).
pub trait ProverJ: ParGrind + Labeled + Send {}
impl<T: ParGrind + Labeled + Send> ProverJ for T {}
/// The transcript bounds of every Jolt verifier stage.
pub trait VerifierJ: VerifierTr + Labeled {}
impl<T: VerifierTr + Labeled> VerifierJ for T {}

/// Selects the error for a malformed witness or a rejected proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prover,
    Verifier,
}

/// Kind 1 is not admitted until J5's review (plan convention 8): the public verifier entry refuses it, and only
/// tests reach the kind-1 stages.
pub const fn admitted() -> bool {
    false
}

#[cfg(feature = "keccak")]
pub mod keccak_shout;
