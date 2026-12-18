//! Field messages and challenges use the caller's transcript implementation.
use crate::{primitives::multilinear::poly_eval, Shape, VerifierError, F128};
use jolt_field::Ring;
use std::iter::Sum;
/// The transcript operations required by the reduction.
/// `sample` must be uniform and unpredictable given all prior observations,
/// and must depend on all of them. Observations must use injective encodings
/// with domain separation between labels, field elements, and sampling.
/// Callers bind commitments before deriving the instance point. Any Fiat–Shamir
/// proof-of-work grinding is performed by this implementation before challenges.
pub trait Challenger {
    /// Fetch one unframed GKR payload from an enclosing proof stream.
    /// The reduction observes its fields separately with the usual framing.
    ///
    /// # Errors
    /// Rejects a missing payload. Component proofs supply their own field slice.
    fn read_fields(&mut self, _fields: &mut [F128]) -> Result<(), VerifierError> {
        Err(VerifierError::Truncated)
    }
    /// Observe a length-framed domain label.
    fn observe_label(&mut self, label: &[u8]);
    /// Observe a canonically encoded field element.
    fn observe(&mut self, x: F128);
    /// Sample a fresh field element conditioned on the complete transcript.
    fn sample(&mut self) -> F128;
    /// Draw one more challenge from the current state, with no observation,
    /// grinding or schedule event. The reduction calls it only to redraw a
    /// product point that lies in a proper subfield (see [`product_point`]).
    fn redraw(&mut self) -> F128;
}

/// Redraws after a product point in `F_(2^64)`; four subfield draws occur with probability `2^-256`.
pub(crate) const PRODUCT_REDRAWS: usize = 3;

/// The verifier's product point: the first of at most four draws outside every
/// proper subfield, or `None` when all four satisfy `s^(2^64) = s`.
pub(crate) fn product_point(ch: &mut dyn Challenger) -> Option<F128> {
    let mut s = ch.sample();
    for _ in 0..PRODUCT_REDRAWS {
        if !in_proper_subfield(s) {
            return Some(s);
        }
        s = ch.redraw();
    }
    (!in_proper_subfield(s)).then_some(s)
}

/// Every proper subfield of `F_(2^128)` lies in `F_(2^64)`, the fixed field of `s -> s^(2^64)`.
fn in_proper_subfield(s: F128) -> bool {
    (0..64).fold(s, |power, _| power.square()) == s
}
/// Which coefficient is recovered from the current sumcheck claim.
#[derive(Clone, Copy)]
pub(crate) enum RoundForm {
    /// The unfactored polynomial; recover its linear coefficient.
    Plain,
    /// Factor out equality at this incoming coordinate; recover the constant.
    Equality(F128),
}
pub fn require(ok: bool, e: VerifierError) -> Result<(), VerifierError> {
    if ok {
        Ok(())
    } else {
        Err(e)
    }
}
pub(crate) struct Transcript<'ch, 'proof> {
    pub(crate) ch: &'ch mut dyn Challenger,
    messages: Option<&'proof [F128]>,
}
impl<'ch, 'proof> Transcript<'ch, 'proof> {
    pub fn new(ch: &'ch mut dyn Challenger, messages: Option<&'proof [F128]>) -> Self {
        Self { ch, messages }
    }

    pub fn remaining(&self) -> Option<&'proof [F128]> {
        self.messages
    }
    pub fn sample(&mut self) -> F128 {
        self.ch.sample()
    }
    pub fn samples(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.sample()).collect()
    }
    pub fn next_scalar(&mut self) -> Result<F128, VerifierError> {
        self.with_scalars::<1, _>(|_, &[field]| Ok(field))
    }

    /// Component proofs lend their fields. Only the byte stream needs scratch space.
    pub fn with_scalars<const N: usize, R>(
        &mut self,
        consume: impl FnOnce(&mut dyn Challenger, &[F128; N]) -> Result<R, VerifierError>,
    ) -> Result<R, VerifierError> {
        let mut decoded;
        let fields = if let Some(messages) = self.messages {
            let (values, rest) = messages
                .split_first_chunk::<N>()
                .ok_or(VerifierError::Truncated)?;
            self.messages = Some(rest);
            values
        } else {
            decoded = [F128::default(); N];
            self.ch.read_fields(&mut decoded)?;
            &decoded
        };
        for &field in fields {
            self.ch.observe(field);
        }
        consume(self.ch, fields)
    }
    pub fn finish(self) -> Result<(), VerifierError> {
        require(
            self.messages.is_none_or(<[_]>::is_empty),
            VerifierError::Trailing,
        )
    }
    pub fn sumcheck_round(
        &mut self,
        count: usize,
        claim: F128,
        form: RoundForm,
    ) -> Result<(F128, F128), VerifierError> {
        let evaluate = |ch: &mut dyn Challenger, fields: &[F128]| {
            let (value, tail) = match form {
                RoundForm::Equality(r) => {
                    let constant = claim + r * F128::sum(fields.iter().copied());
                    let x = ch.sample();
                    return Ok((x, poly_eval(fields, x) * x + constant));
                }
                RoundForm::Plain => fields.split_first().ok_or(VerifierError::Shape)?,
            };
            let linear = claim + F128::sum(tail.iter().copied());
            let x = ch.sample();
            Ok((x, (poly_eval(tail, x) * x + linear) * x + *value))
        };
        match count {
            3 => self.with_scalars::<2, _>(|ch, fields| evaluate(ch, fields)),
            4 => self.with_scalars::<3, _>(|ch, fields| evaluate(ch, fields)),
            _ => Err(VerifierError::Shape),
        }
    }
}

pub fn sumcheck(
    transcript: &mut Transcript,
    mut claim: F128,
    count: usize,
    point: &mut [F128],
) -> Result<F128, VerifierError> {
    for coordinate in point {
        (*coordinate, claim) = transcript.sumcheck_round(count, claim, RoundForm::Plain)?;
    }
    Ok(claim)
}

/// Domain label of the Keccak GKR reduction.
pub const GKR_DOMAIN: &[u8] = b"binary-jolt-keccak-gkr-v1";

pub(crate) fn bind(ch: &mut dyn Challenger, shape: Shape, output: &[F128]) {
    ch.observe_label(GKR_DOMAIN);
    ch.observe(F128::from_raw(shape.n_log() as u128));
    ch.observe(F128::from_raw(shape.depth() as u128));
    for &lane in output {
        ch.observe(lane);
    }
}

/// Deterministic Keccak-f1600 duplex for reduction tests only.
#[cfg(test)]
pub(crate) mod test_challenger {
    use super::{Challenger, F128};
    use crate::primitives::packed::from_limbs;
    use binary_jolt_keccak_f::permute_one;
    use jolt_field::{CanonicalBytes, One, Zero};

    /// Deterministic Keccak duplex for tests and benchmarks, not a production transcript.
    #[derive(Clone, Default)]
    pub struct TestChallenger {
        state: [u64; 25],
        position: usize,
    }

    impl TestChallenger {
        /// Start a deterministic transcript with a label.
        #[must_use]
        pub fn new(label: &[u8]) -> Self {
            let mut ch = Self::default();
            ch.observe_label(label);
            ch
        }

        fn absorb(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                self.state[self.position / 8] ^= u64::from(byte) << (8 * (self.position % 8));
                self.position += 1;
                if self.position == 136 {
                    permute_one(&mut self.state);
                    self.position = 0;
                }
            }
        }

        fn frame(&mut self, tag: u8, bytes: &[u8]) {
            self.absorb(&[tag]);
            self.absorb(&(bytes.len() as u64).to_le_bytes());
            self.absorb(bytes);
            self.state[self.position / 8] ^= 0x1f << (8 * (self.position % 8));
            self.state[16] ^= 0x80 << 56;
            permute_one(&mut self.state);
            self.position = 0;
        }
    }

    impl Challenger for TestChallenger {
        fn observe_label(&mut self, label: &[u8]) {
            self.frame(1, label);
        }

        fn observe(&mut self, x: F128) {
            let mut bytes = [0; F128::NUM_BYTES];
            x.to_bytes_le(&mut bytes);
            self.frame(2, &bytes);
        }

        fn sample(&mut self) -> F128 {
            self.frame(3, &[]);
            from_limbs(self.state[0], self.state[1])
        }

        fn redraw(&mut self) -> F128 {
            self.sample()
        }
    }

    #[test]
    fn duplex_binds_labels_messages_and_sampling() {
        let mut a = TestChallenger::new(b"test");
        let mut b = TestChallenger::new(b"test");
        for _ in 0..4 {
            a.observe(F128::one());
            b.observe(F128::one());
            assert_eq!(a.sample(), b.sample());
        }
        b.observe(F128::zero());
        assert_ne!(a.sample(), b.sample());
        assert_ne!(a.sample(), a.sample());

        let mut a = TestChallenger::new(&[0; 300]);
        let mut b = TestChallenger::new(&[0; 299]);
        b.observe_label(&[0]);
        assert_ne!(a.sample(), b.sample());
        assert_ne!(
            TestChallenger::new(b"a").sample(),
            TestChallenger::new(b"b").sample()
        );
    }
}
