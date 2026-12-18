// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! A field element as a binary polynomial in a challenge `s`, and back.
//!
//! In the power basis of `s`, a sum of bits weighted by powers of `s` is the bits themselves, and
//! multiplying it by a weight is a carry-less product. So the prover moves its weights into that
//! basis once, accumulates unreduced polynomials in `s`, and evaluates each total at `s` at the end.

use crate::primitives::packed::{FIELD_BITS, FIELD_WORDS};
use crate::F128;
use jolt_field::{One, Zero};

/// The map from a field element to its coefficients on `1, s, ..., s^127`.
pub struct PowerBasis {
    tables: Vec<[u128; 256]>,
}

impl PowerBasis {
    /// Return the basis and `s^128`, or `None` when the powers do not span the field.
    pub fn new(s: F128) -> Option<(Self, F128)> {
        // Invert the transpose directly. Each resulting row is the image of one input bit.
        let mut rows = [(0u128, 0u128); FIELD_BITS];
        let mut power = F128::one();
        for (b, row) in rows.iter_mut().enumerate() {
            *row = (power.to_raw(), 1 << b);
            power *= s;
        }
        for b in 0..FIELD_BITS {
            let pivot = (b..FIELD_BITS).find(|&r| rows[r].0 >> b & 1 == 1)?;
            rows.swap(b, pivot);
            let (pa, pi) = rows[b];
            for (a, inverse) in &mut rows {
                let mask = 0u128.wrapping_sub(*a >> b & 1);
                *a ^= pa & mask;
                *inverse ^= pi & mask;
            }
            // The uniform elimination loop also zeroed the pivot.
            rows[b] = (pa, pi);
        }
        let tables = (0..16)
            .map(|k| {
                let mut t = [0u128; 256];
                for byte in 1..256usize {
                    let low = byte.trailing_zeros() as usize;
                    t[byte] = t[byte & (byte - 1)] ^ rows[8 * k + low].1;
                }
                t
            })
            .collect();
        Some((Self { tables }, power))
    }

    pub fn to_poly(&self, a: F128) -> [u64; FIELD_WORDS] {
        let bytes = a.to_raw().to_le_bytes();
        let mut p = 0u128;
        for (&byte, table) in bytes.iter().zip(&self.tables) {
            p ^= table[usize::from(byte)];
        }
        [p as u64, (p >> 64) as u64]
    }
}

/// Evaluation at `s` of binary polynomials of at most `8 * n_bytes` coefficients.
pub struct PolyEval {
    tables: Vec<[F128; 256]>,
}

impl PolyEval {
    pub fn new(s: F128, n_bytes: usize) -> Self {
        let mut power = F128::one();
        let tables = (0..n_bytes)
            .map(|_| {
                let mut t = [F128::zero(); 256];
                for bit in 0..8 {
                    for byte in 1usize << bit..2 << bit {
                        t[byte] = t[byte - (1 << bit)] + power;
                    }
                    power *= s;
                }
                t
            })
            .collect();
        Self { tables }
    }

    #[inline]
    pub fn eval(&self, words: &[u64]) -> F128 {
        let mut acc = F128::zero();
        for (k, table) in self.tables[..size_of_val(words)].iter().enumerate() {
            acc += table[usize::from(words[k / 8].to_le_bytes()[k % 8])];
        }
        acc
    }
}

/// The polynomial whose word `i` starts `acc[i]`.
#[inline(always)]
pub fn carry<const N: usize, const M: usize>(acc: &[u128; N]) -> [u64; M] {
    let mut out = [0u64; M];
    for (i, &x) in acc.iter().enumerate() {
        out[i] ^= x as u64;
        out[i + 1] ^= (x >> 64) as u64;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::packed::gf2_64::mul_wide;
    use crate::primitives::test_rng::Rng;

    #[test]
    fn power_basis_round_trips_and_products_are_carryless() {
        let mut rng = Rng::new(11);
        let s = rng.ext();
        let (basis, _) = PowerBasis::new(s).expect("a generic element");
        let eval = PolyEval::new(s, 40);
        for _ in 0..50 {
            let (a, b) = (rng.ext(), rng.next_u64());
            let pa = basis.to_poly(a);
            assert_eq!(eval.eval(&[pa[0], pa[1], 0, 0, 0]), a);
            let acc: [u128; FIELD_WORDS] = std::array::from_fn(|k| mul_wide(pa[k], b));
            let product: [u64; 3] = carry(&acc);
            let pb = eval.eval(&[b, 0, 0, 0, 0]);
            assert_eq!(
                eval.eval(&[product[0], product[1], product[2], 0, 0]),
                a * pb
            );
        }
        assert!(PowerBasis::new(F128::one()).is_none());
    }
}
