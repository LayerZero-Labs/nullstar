use crate::{
    keccak::{LANE_VARS, WORD_VARS},
    primitives::multilinear::{dot, eq_table},
    Challenger, OutputClaim, F128,
};
use jolt_field::{Field, One};
use std::sync::LazyLock;

/// An evaluation of a committed binary state table.
#[must_use = "authenticate every opening against the commitment before accepting"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    /// LSB-first coordinates: instance, slot (lane then segment), bit within a word.
    pub point: Vec<F128>,
    /// Claimed multilinear evaluation at `point`.
    pub value: F128,
}

/// The commitment obligations left by a successful reduction.
/// `middle` and `inputs` refer to `Q(instance, slot, bit)` on [`crate::Shape`].
/// `output` refers to the caller's output-state table with 32 lane slots.
/// Unused slots 25–31 and padded segments must be zero in the committed layout;
/// enforcing this is the commitment layer's responsibility, not this reduction's.
/// Discharge `middle` and `inputs` against `Q` to accept the permutation relation.
/// Separately discharge `output` against the caller's output-state bit table to
/// connect the supplied output lane evaluations to that table.
#[must_use = "authenticate every opening against the commitment before accepting"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    /// Middle-state contribution; absent for the single segment at depth 24.
    pub middle: Option<Opening>,
    /// Input-state contribution after batching all 64 bit slices.
    pub inputs: Opening,
    /// Output-state claim, with coordinates instance, five lane bits, six word bits.
    /// Authenticate against the caller's committed output-state bit table.
    pub output: Opening,
}

impl Claims {
    /// The five LSB-first lane challenges in the output-state opening.
    #[must_use]
    pub fn lane_point(&self) -> &[F128] {
        let n = self.output.point.len() - LANE_VARS - WORD_VARS;
        &self.output.point[n..n + LANE_VARS]
    }
}

// These depend only on the fixed polynomial word basis, never on a challenge.
static WORD_TAIL: LazyLock<([F128; WORD_VARS], F128)> = LazyLock::new(|| {
    let mut gamma = F128::one();
    let point = std::array::from_fn(|k| {
        let xi = F128::from_raw(1 << (1 << k));
        let denominator = F128::one() + xi;
        gamma *= denominator;
        xi * denominator
            .inverse()
            .expect("one plus a nonconstant monomial")
    });
    (
        point,
        gamma.inverse().expect("product of nonzero denominators"),
    )
});

pub(crate) fn word_claim(mut point: Vec<F128>, value: F128) -> Opening {
    point.extend(WORD_TAIL.0);
    Opening {
        point,
        value: WORD_TAIL.1 * value,
    }
}

pub(crate) fn output_claim(statement: &OutputClaim, lane: &[F128]) -> Opening {
    word_claim(
        [statement.instance.as_slice(), lane].concat(),
        dot(&eq_table(lane)[..crate::keccak::LANES], &statement.lanes),
    )
}

// The caller must have observed all 64 slices before entering this function.
pub(crate) fn slice_claim(ch: &mut dyn Challenger, point: Vec<F128>, slices: &[F128]) -> Opening {
    let rho: Vec<_> = (0..WORD_VARS).map(|_| ch.sample()).collect();
    slice_at(point, slices, &rho)
}

pub(crate) fn slice_at(mut point: Vec<F128>, slices: &[F128], rho: &[F128]) -> Opening {
    let value = dot(&eq_table(rho), slices);
    point.extend(rho);
    Opening { point, value }
}
