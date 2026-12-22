//! Position-variable sumcheck rounds (`LOCAL_VARS`) after folding a layer's table to one row.

use crate::keccak::{along, linear_transpose, BITS, LOCAL_VARS};
use crate::primitives::multilinear::eq_table;
use crate::protocol::{chi_weights, Claim};
use crate::F128;
type F128Accumulator = <F128 as jolt_field::WithAccumulator>::Accumulator;
use jolt_field::{Accumulator, Zero};

/// A round of the sumcheck over bit positions, on small tables in the standard basis: the
/// coefficients of `sum_j w (kappa t0 + (kappa + t1) t2)` in the variable being bound.
#[expect(
    clippy::many_single_char_names,
    reason = "The four linear factors use the polynomial notation of the sumcheck equation."
)]
fn local_round(w: &[F128], t: &[Vec<F128>; 3], kappa: F128) -> [F128; 4] {
    let mut h = [F128Accumulator::default(); 4];
    for i in 0..w.len() / 2 {
        let line = |v: &[F128]| (v[2 * i], v[2 * i] + v[2 * i + 1]);
        let (w, t0, t1, t2) = (line(w), line(&t[0]), line(&t[1]), line(&t[2]));
        let u = (kappa + t1.0, t1.1);
        let a = [
            kappa * t0.0 + u.0 * t2.0,
            kappa * t0.1 + u.0 * t2.1 + u.1 * t2.0,
            u.1 * t2.1,
        ];
        for (degree, coefficient) in a.into_iter().enumerate() {
            h[degree].fmadd(w.0, coefficient);
            h[degree + 1].fmadd(w.1, coefficient);
        }
    }
    h.map(Accumulator::reduce)
}

fn local_fold(table: &mut Vec<F128>, rho: F128) {
    let pairs = table.len() / 2;
    // Local field API has no in-place adjacent fold.
    for i in 0..pairs {
        let a = table[2 * i];
        table[i] = a + rho * (a + table[2 * i + 1]);
    }
    table.truncate(pairs);
}

pub(crate) struct PositionRounds {
    w: Vec<F128>,
    t: [Vec<F128>; 3],
    kappa: F128,
    point: Vec<F128>,
}

impl PositionRounds {
    pub(crate) fn new(claim: &Claim, kappa: F128, mut t0: Vec<F128>) -> Self {
        let cube = 1usize << LOCAL_VARS;
        t0.resize(cube, F128::zero());
        let shift = |k| {
            (0..cube)
                .map(|j| {
                    if j < BITS {
                        t0[along(j, k)]
                    } else {
                        F128::zero()
                    }
                })
                .collect()
        };
        let t = [shift(1), shift(2)];
        let [t1, t2] = t;
        let mut w = claim.weights.clone();
        w.resize(cube, F128::zero());
        Self {
            w,
            t: [t0, t1, t2],
            kappa,
            point: Vec::with_capacity(LOCAL_VARS),
        }
    }

    pub(crate) fn coefficients(&self) -> [F128; 4] {
        local_round(&self.w, &self.t, self.kappa)
    }

    pub(crate) fn bind(&mut self, rho: F128) {
        self.point.push(rho);
        local_fold(&mut self.w, rho);
        for table in &mut self.t {
            local_fold(table, rho);
        }
    }

    pub(crate) fn terminal(&self, index: usize) -> Option<F128> {
        self.t.get(index)?.first().copied()
    }

    pub(crate) fn finish(self, beta: F128, claim: &mut Claim) {
        let [t0, t1, t2] = self.t.map(|v| v[0]);
        claim.value = t0 + beta * (t1 + beta * t2);
        claim.weights = linear_transpose(&chi_weights(&eq_table(&self.point), beta));
    }
}
