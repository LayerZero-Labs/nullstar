// SPDX-License-Identifier: MIT OR Apache-2.0
//! Depth-24 V17 reduction. The enclosing lane binds the
//! commitment, schedule, batch dimension and slot offset. Every returned
//! bit opening is passed to Mosaic, including the output word opening.
use super::keccak_gkr::{Endpoints, State, States};
use nullstar_field::simd::{Mul, V, Wide};
use nullstar_transcript::{grind_bits, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use packed_keccak_gkr::{self as gkr, Challenger, OutputClaim, Shape, VerifierError};
use rayon::prelude::*;

// One grind per fresh message, including the lane and slice vectors.
// A filtered product point has degree 46 over the complement of GF(2^64).
// Round payloads of length 3 include both cubic rounds and beta batching.
fn work(n: usize) -> u32 {
    grind_bits(match n {
        47 => 47,
        64 => 6,
        25 => 5,
        2 | 3 => 3,
        _ => unreachable!("unsupported depth-24 message"),
    })
}

struct SendFields<'a, T: ?Sized> {
    tr: &'a mut T,
    pending: Option<u32>,
}

impl<T: ProverTr + Labeled + ?Sized> Challenger for SendFields<'_, T> {
    fn observe_label(&mut self, label: &[u8]) { self.tr.label(label); }
    // Host send/recv already absorb fields. Shape is in the instance label.
    fn observe(&mut self, _: K) {}
    fn sample(&mut self) -> K {
        if let Some(bits) = self.pending.take() {
            self.tr.grind(bits);
        }
        self.tr.challenge()
    }
    fn redraw(&mut self) -> K { self.tr.challenge() }
}

impl<T: ProverTr + Labeled + ?Sized> gkr::Writer for SendFields<'_, T> {
    fn write(&mut self, fields: &[K]) {
        assert!(self.pending.is_none());
        self.tr.send(fields);
        self.pending = Some(work(fields.len()));
    }
}

struct ReadFields<'a, T: ?Sized> {
    tr: &'a mut T,
    pending: Option<u32>,
    invalid: bool,
}

impl<T: VerifierTr + Labeled + ?Sized> Challenger for ReadFields<'_, T> {
    fn observe_label(&mut self, label: &[u8]) { self.tr.label(label); }
    fn observe(&mut self, _: K) {}
    fn read_fields(&mut self, dst: &mut [K]) -> std::result::Result<(), VerifierError> {
        if self.invalid || self.pending.is_some() {
            return Err(VerifierError::Truncated);
        }
        let values = self.tr.recv(dst.len()).map_err(|_| VerifierError::Truncated)?;
        dst.copy_from_slice(&values);
        self.pending = Some(work(dst.len()));
        Ok(())
    }
    fn sample(&mut self) -> K {
        if let Some(bits) = self.pending.take() {
            self.invalid |= self.tr.check_grind(bits).is_err();
        }
        if self.invalid { zero() } else { self.tr.challenge() }
    }
    fn redraw(&mut self) -> K {
        if self.invalid { zero() } else { self.tr.challenge() }
    }
}

struct Inputs<F>(F);
impl<F: Fn(usize) -> State + Sync> gkr::BoundaryView for Inputs<F> {
    fn word(&self, _: Shape, slot: usize, i: usize) -> u64 {
        if slot < 25 { (self.0)(i)[slot] } else { 0 }
    }
    fn state(&self, _: Shape, segment: usize, i: usize) -> State {
        debug_assert_eq!(segment, 0);
        (self.0)(i)
    }
}

// instance || lane || bit becomes bit || lane || slot || call.
fn endpoints(c: gkr::Claims, n: usize) -> Result<Endpoints> {
    if c.middle.is_some() || c.inputs.point.len() != n + 11 || c.output.point.len() != n + 11 {
        return Err(Error::Reject("packed Keccak layout"));
    }
    let point = |p: &[K]| [&p[n+5..], &p[n..n+5], &p[..n]].concat();
    Ok(Endpoints {
        in_point: point(&c.inputs.point), in_value: c.inputs.value,
        out_point: point(&c.output.point), out_value: c.output.value,
    })
}

pub fn prove<T: ProverTr + Labeled + ?Sized>(
    tr: &mut T, n: usize, states: States, input: impl Fn(usize) -> State + Sync,
) -> Result<Endpoints> {
    let shape = Shape::new(n, 24).map_err(|_| Error::Witness("packed Keccak shape"))?;
    tr.grind(grind_bits(n as u64));
    let instance = tr.challenges(n);
    // The lane adapter checked the committed output against every state.
    let weights = states.plan.weights(&instance, Vec::new());
    let lanes = weights.par_iter().enumerate().with_min_len(256)
        .fold(|| [Wide::zero(); 25], |mut sums, (i, &weight)| {
            let mul = Mul::new(weight);
            for (s, &x) in sums.iter_mut().zip(states.at(i)) {
                s.madd(&mul, V::of(K::from_raw(x as u128)));
            }
            sums
        })
        .map(|sums| sums.map(Wide::get))
        .reduce(|| [zero(); 25], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    drop(weights);
    let outputs = states.into_full(shape.n());
    tr.send(&lanes);
    let output = OutputClaim { instance, lanes };
    let witness = gkr::Witness::from_boundary(shape, Inputs(input))
        .map_err(|_| Error::Witness("packed Keccak witness"))?;
    let mut writer = SendFields { tr, pending: Some(work(25)) };
    let claims = gkr::prove(&mut writer, &witness, &output, outputs)
        .map_err(|_| Error::Witness("packed Keccak reduction"))?;
    endpoints(claims, n)
}

pub fn verify<T: VerifierTr + Labeled + ?Sized>(tr: &mut T, n: usize) -> Result<Endpoints> {
    let shape = Shape::new(n, 24).map_err(|_| Error::Reject("packed Keccak shape"))?;
    tr.check_grind(grind_bits(n as u64))?;
    let instance = tr.challenges(n);
    let lanes = tr.recv(25)?.try_into().map_err(|_| Error::Decode("packed Keccak outputs"))?;
    let output = OutputClaim { instance, lanes };
    let mut reader = ReadFields { tr, pending: Some(work(25)), invalid: false };
    let reduction = || Error::Reject("packed Keccak reduction");
    let mut state = gkr::verify_head_stream(&mut reader, shape, &output).map_err(|_| reduction())?;
    for _ in 0..24 {
        state = state.verify_layer(&mut reader).map_err(|_| reduction())?;
    }
    let claims = state.verify_tail(&mut reader).map_err(|_| reduction())?;
    if reader.invalid || reader.pending.is_some() {
        return Err(Error::Reject("packed Keccak grinding"));
    }
    endpoints(claims, n)
}
