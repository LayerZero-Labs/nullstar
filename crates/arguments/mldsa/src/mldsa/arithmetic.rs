// SPDX-License-Identifier: MIT OR Apache-2.0
use super::v44m::params::N;
use nullstar_field::prime::{eq_table, fp, inv, one, zero, Fp};
// The NTT claims are in slot order. Transpose the matrix once, then
// evaluate its weights in coefficient order at the new sumcheck point.
pub(super) struct Claims<'a> {
    pub v: [Fp; N],
    pub r: &'a [Fp],
    pub z: [Fp; 4],
    pub w: Fp,
    pub c: Fp,
}
impl Claims<'_> {
    pub(super) fn target(&self, rho: &[Fp]) -> Fp {
        let mut v = self.w * rho[18] + self.c * rho[19];
        for j in 0..4 {
            v += self.z[j] * rho[20 + j];
        }
        v
    }
    pub(super) fn local(&self, rho: &[Fp]) -> Vec<[Fp; 3]> {
        let poly = eq_table(&self.r[8..10]);
        (0..4 * N)
            .map(|i| {
                let j = i / N;
                let a = self.v[i % N];
                [
                    a * rho[20 + j],
                    a * rho[18] * poly[j],
                    if j == 0 { a * rho[19] } else { zero() },
                ]
            })
            .collect()
    }
}
pub(super) fn interpolate<const N: usize>(values: [Fp; N], t: Fp) -> Fp {
    let mut result = zero();
    for (i, v) in values.into_iter().enumerate() {
        let (mut n, mut d) = (v, one());
        for j in 0..N {
            if i != j {
                n *= t - fp(j as u64);
                d *= fp(i as u64) - fp(j as u64);
            }
        }
        result += n * inv(d).unwrap();
    }
    result
}
// Only the opt-in Akita opening path consumes the frequency claim and timing.
#[cfg_attr(not(feature = "mldsa-prime-akita"), allow(dead_code))]
#[derive(Clone, Debug)]
pub(crate) struct Output {
    pub counts: Option<(Vec<Fp>, Fp)>,
    pub grind: f64,
    pub point: Vec<Fp>,
    pub values: Vec<Fp>,
}
