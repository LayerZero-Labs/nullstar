//! Typed admission, proving, and verification failures.
use core::fmt;

/// An unsupported protocol shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ShapeError {
    /// The batch dimension is outside the documented protocol range.
    LogInstances,
    /// The depth is not a nonzero divisor of 24.
    Depth,
}
impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LogInstances => {
                return write!(
                    f,
                    "log_instances must be in {}..={}",
                    crate::Shape::MIN_LOG_INSTANCES,
                    crate::Shape::MAX_LOG_INSTANCES
                )
            }
            Self::Depth => "depth must be a nonzero divisor of 24",
        })
    }
}
impl std::error::Error for ShapeError {}

/// Failure to construct a witness or complete a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProveError {
    /// The input batch exceeds the padded shape, or the boundary storage is
    /// shorter than the padded table.
    InputLength,
    /// The instance point has the wrong dimension.
    InstanceLength,
    /// Prover storage exceeds address-space limits.
    Memory,
    /// A product challenge and its three redraws all lie in a proper subfield.
    /// This is a completeness failure with probability at most 2^-256 per layer
    /// for uniform challenges.
    SubfieldChallenge,
    /// A backend omitted h(1) when the incoming equality coordinate was zero.
    MissingRoundOne,
    /// A device kernel or transfer did not complete.
    Device,
}
impl fmt::Display for ProveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InputLength => "inputs exceed the padded shape or boundary storage is short",
            Self::InstanceLength => "instance point length does not match log_instances",
            Self::Memory => "prover storage exceeds address-space limits",
            Self::Device => "device Keccak GKR execution failed",
            Self::MissingRoundOne => {
                "native backend omitted h(1) for a zero incoming equality coordinate"
            }
            Self::SubfieldChallenge => {
                "product challenge and its redraws lie in a proper subfield (completeness failure)"
            }
        })
    }
}
impl std::error::Error for ProveError {}

/// Rejection of malformed input or an inconsistent reduction message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifierError {
    /// The product polynomial does not project to the incoming claim.
    KeccakProduct,
    /// A layer's terminal sumcheck identity fails.
    KeccakLayer,
    /// The middle-state opening identity fails.
    KeccakMiddleOpening,
    /// The input-state opening identity fails.
    KeccakInputOpening,
    /// A point or table has an inconsistent dimension.
    Shape,
    /// A required proof message is missing.
    Truncated,
    /// Messages remain after the complete reduction.
    Trailing,
    /// A product challenge and its three redraws all lie in a proper subfield.
    SubfieldChallenge,
}
impl fmt::Display for VerifierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::KeccakProduct => "Keccak product projection check failed",
            Self::KeccakLayer => "Keccak layer terminal check failed",
            Self::KeccakMiddleOpening => "middle-state opening check failed",
            Self::KeccakInputOpening => "input-state opening check failed",
            Self::Shape => "instance point or table dimension does not match the shape",
            Self::Truncated => "proof message stream is truncated",
            Self::Trailing => "proof contains trailing messages",
            Self::SubfieldChallenge => "product challenge and its redraws lie in a proper subfield",
        })
    }
}
impl std::error::Error for VerifierError {}
