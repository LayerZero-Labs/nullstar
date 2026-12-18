// SPDX-License-Identifier: MIT OR Apache-2.0
//! Depth-24 adaptation of the Binary Jolt CPU reduction. See FORK.md.
#![allow(clippy::inline_always)]
#![deny(unsafe_code)]
mod basis;
mod claims;
mod error;
mod keccak;
#[allow(unsafe_code)]
mod kernels;
mod open;
#[allow(unsafe_code)]
mod parallel;
mod power;
mod primitives;
mod protocol;
#[allow(unsafe_code)]
mod prover;
mod rmfe;
mod round_state;
mod shape;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "gfni"))]
#[allow(unsafe_code)]
mod skip_gfni;
mod transcript;
mod verify;
#[allow(unsafe_code)]
mod witness;

pub use claims::{Claims, Opening};
pub use error::{ProveError, ShapeError, VerifierError};
pub use jolt_field::F128;
pub use prover::CpuBackend;
pub use shape::Shape;
pub use transcript::{Challenger, GKR_DOMAIN};
pub use verify::{verify, verify_head_stream};
pub use witness::{BoundaryView, Witness};
use jolt_field::Field;
use power::PowerField;
use primitives::multilinear::{dot, eq_table, poly_eval};
use prover::PositionRounds;

/// A claim on the permutation's output, from outside the reduction: `lanes[l]` is lane `l` of
/// the output state, as words over the instances, evaluated at `instance` (an instance index's
/// low four variables first). Sample the point after committing, or bind an externally
/// supplied uniform point sampled after commitment before proving. Both prover and verifier
/// bind the output lanes before their first sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputClaim {
    /// LSB-first instance point, sampled after committing the boundary states.
    pub instance: Vec<F128>,
    /// The 25 claimed output lane evaluations in polynomial word basis.
    pub lanes: [F128; keccak::LANES],
}

/// A product challenge whose full extension-field degree has been checked.
/// The CPU backend also reuses the precomputed power basis.
pub struct LayerChallenge {
    pub(crate) field: PowerField,
    value: F128,
    kappa: F128,
    instances: [F128; 16],
}

impl LayerChallenge {
    /// The sampled product-polynomial evaluation point.
    #[must_use]
    pub fn value(&self) -> F128 {
        self.value
    }
    /// The embedding of all sixteen ones evaluated at this challenge.
    #[must_use]
    pub fn kappa(&self) -> F128 {
        self.kappa
    }
    /// The canonical weights of the sixteen instances in an RMFE pack.
    #[must_use]
    pub fn instance_weights(&self) -> &[F128; 16] {
        &self.instances
    }
}

/// The evaluations needed to reconstruct one factored equality round.
#[derive(Clone, Copy, Debug)]
pub enum RoundEvaluations {
    /// Values at zero, infinity and one, in that order.
    Full([F128; 3]),
    /// The evaluation at one is recovered from the current claim. This is
    /// valid only when the current incoming equality coordinate is nonzero.
    ZeroInfinity {
        /// Evaluation at zero.
        zero: F128,
        /// Leading coefficient, the evaluation at infinity.
        infinity: F128,
    },
}

/// Executes the trace-sized kernels while the prover retains transcript control.
/// Arrays use standard polynomial-basis field elements and low-first coordinates.
pub trait ProverBackend {
    /// A fallible execution operation's error.
    type Error;
    /// The admitted batch and segmentation.
    fn shape(&self) -> Shape;
    /// All padded committed slots, as words evaluated at an instance point.
    ///
    /// # Errors
    /// Returns the backend execution error if the evaluation fails.
    fn middle_words(&mut self, instance: &[F128]) -> Result<Vec<F128>, Self::Error>;
    /// The 47 product-polynomial coefficients for one layer's claim. Retains
    /// `weights` for the subsequent rounds of that layer.
    ///
    /// # Errors
    /// Returns the backend execution error if the layer reduction fails.
    fn products(
        &mut self,
        step: usize,
        point: &[F128],
        weights: &[F128],
    ) -> Result<[F128; 47], Self::Error>;
    /// Evaluates RMFE embeddings at the challenge and prepares the pack/segment table.
    ///
    /// # Errors
    /// Returns the backend execution error if preparing the table fails.
    fn prepare_layer(&mut self, step: usize, challenge: LayerChallenge) -> Result<(), Self::Error>;
    /// The weighted quadratic at zero, infinity and one. `later` contains the
    /// incoming coordinates after the current pack/segment variable.
    ///
    /// # Errors
    /// Returns the backend execution error if reducing the current table fails.
    fn round(&mut self, later: &[F128]) -> Result<RoundEvaluations, Self::Error>;
    /// Binds the leading table variable at `rho`.
    ///
    /// # Errors
    /// Returns the backend execution error if binding the table fails.
    fn bind(&mut self, rho: F128) -> Result<(), Self::Error>;
    /// The 1600 position values after all pack/segment coordinates are bound.
    ///
    /// # Errors
    /// Returns the backend execution error if obtaining the endpoint fails.
    fn finish_layer(&mut self) -> Result<Vec<F128>, Self::Error>;
    /// Committed bits folded at a pack point, retaining sixteen low instances:
    /// entry `(instance + 16 * slot) * 64 + bit`.
    ///
    /// # Errors
    /// Returns the backend execution error if folding the committed inputs fails.
    fn fold_inputs(&mut self, pack: &[F128]) -> Result<Vec<F128>, Self::Error>;
}

impl<B: BoundaryView> Witness<B> {
    /// Prepare the same CPU kernels used by the standalone native reduction.
    ///
    /// # Errors
    /// Returns an error if the packed tables do not fit in address space.
    pub fn cpu_backend(&self) -> Result<CpuBackend<'_, B>, ProveError> {
        CpuBackend::new(self)
    }
}

/// The host binds the statement before entering this driver. Only transmitted
/// fields go to write(). Every challenge uses the host's work schedule.
pub trait Writer: Challenger {
    fn write(&mut self, fields: &[F128]);
}

fn opening_rounds(w: &mut impl Writer, a: &mut open::OpeningRounds, count: usize) {
    for _ in 0..count {
        let q = a.coefficients();
        w.write(&[q[0], q[2]]);
        a.bind(w.sample(), &q);
    }
}

pub fn prove(w: &mut impl Writer, witness: &Witness<impl BoundaryView>, output: &OutputClaim, outputs: Vec<[u64; 25]>) -> Result<Claims, ProveError> {
    let shape = witness.shape();
    if shape.depth() != 24 || output.instance.len() != shape.n_log() {
        return Err(ProveError::InstanceLength);
    }
    let extent = witness::Extent::from_outputs(witness, outputs)?;
    let mut backend = CpuBackend::with_extent(witness, extent)?;
    transcript::bind(w, shape, &output.lanes);
    let lane: [F128; 5] = std::array::from_fn(|_| w.sample());
    let mut claim = protocol::first_claim(
        shape, dot(&eq_table(&lane)[..25], &output.lanes),
        &output.instance[..4], output.instance[4..].to_vec(), &lane,
    );
    for layer in 0..24 {
        let product = backend.products(layer, &claim.point, &claim.weights)?;
        w.write(&product);
        let s = transcript::product_point(w).ok_or(ProveError::SubfieldChallenge)?;
        let field = PowerField::new(s).ok_or(ProveError::SubfieldChallenge)?;
        claim.mu = protocol::mu_at(s);
        let kappa = claim.mu.iter().copied().sum();
        backend.prepare_layer(layer, LayerChallenge { field, value: s, kappa, instances: claim.mu })?;
        let mut value = poly_eval(&product, s);
        for j in 0..claim.point.len() {
            let q = match backend.round(&claim.point[j + 1..])? {
                RoundEvaluations::Full([a, c, b]) => [a, a + b + c, c],
                RoundEvaluations::ZeroInfinity { zero: a, infinity: c } => {
                    let inverse = claim.point[j].inverse().ok_or(ProveError::MissingRoundOne)?;
                    [a, (value + a) * inverse + c, c]
                }
            };
            w.write(&q[1..]);
            let rho = w.sample();
            value = poly_eval(&q, rho);
            claim.point[j] = rho;
            backend.bind(rho)?;
        }
        let mut positions = PositionRounds::new(&claim, kappa, backend.finish_layer()?);
        for _ in 0..11 {
            let q = positions.coefficients();
            w.write(&[q[0], q[2], q[3]]);
            positions.bind(w.sample());
        }
        let terminals: [F128; 3] = std::array::from_fn(|i| positions.terminal(i).expect("11 position rounds"));
        w.write(&terminals);
        positions.finish(w.sample(), &mut claim);
    }
    let folded = backend.fold_inputs(&claim.point)?;
    let weights = open::slot_weights(shape, &claim, 0, 1);
    let mut low = open::input_pack_rounds(shape, &claim, &folded, &weights);
    opening_rounds(w, &mut low, 4);
    let mut slots = open::input_slot_rounds(shape, &folded, weights, &low);
    opening_rounds(w, &mut slots, 5);
    w.write(&slots.a);
    let point = [low.point, claim.point, slots.point].concat();
    Ok(Claims {
        middle: None,
        inputs: claims::slice_claim(w, point, &slots.a),
        output: claims::output_claim(output, &lane),
    })
}
