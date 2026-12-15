// SPDX-License-Identifier: MIT OR Apache-2.0
//! Early rounds of an equality-weighted A(X) B(X) + C(X) sumcheck on bit tables.
//! All three inputs are arbitrary, including at points where the relation is false.

use crate::field::eq::{eq_table, subset_sums};
use crate::protocol::{zero, K};

pub(crate) struct Quadratic {
    width: usize,
    mask: u64,
    product: Vec<[K; 256]>,
    linear: Vec<[K; 256]>,
}

impl Quadratic {
    /// The low six variables index bits within a word. Bind the prefix, leave
    /// one variable X free and sum the remaining coordinates against eq(rest).
    pub(crate) fn new(prefix: &[K], rest: &[K]) -> Self {
        assert!(prefix.len() <= 2 && prefix.len() + 1 + rest.len() == 6);
        let width = 1 << prefix.len();
        let mask = u64::MAX / ((1 << width) + 1);
        let t = subset_sums(&eq_table(prefix));
        let weights = eq_table(rest);
        let stride = 2 * width;
        let low = (1 << width) - 1;
        let mut product = vec![[zero(); 256]; 8];
        let mut linear = vec![[zero(); 256]; 8];
        for byte in 0..8 {
            for index in 0..256 {
                for bit in (0..8).step_by(stride) {
                    let pair = index >> bit;
                    let x = t[pair & low];
                    let y = t[(pair >> width) & low];
                    let z = weights[(8 * byte + bit) / stride] * x;
                    product[byte][index] += z * y;
                    linear[byte][index] += z;
                }
            }
        }
        Self {
            width,
            mask,
            product,
            linear,
        }
    }

    /// Coefficients in increasing degree order. The three product indices
    /// select even positions, odd positions and their XOR. Each lookup folds
    /// the bound coordinates and sums all pairs in one byte.
    #[inline]
    pub(crate) fn word(&self, a: u64, b: u64, c: u64) -> [K; 3] {
        let pair = |x: u64, y: u64| (x & self.mask) | ((y & self.mask) << self.width);
        let lo = pair(a, b);
        let hi = pair(a >> self.width, b >> self.width);
        let (mut p0, mut p_at_one, mut p2) = (zero(), zero(), zero());
        for i in 0..8 {
            let byte = |x: u64| ((x >> (8 * i)) & 255) as usize;
            let (x, y) = (byte(lo), byte(hi));
            p0 += self.product[i][x] + self.linear[i][byte(c)];
            p_at_one += self.product[i][y] + self.linear[i][byte(c >> self.width)];
            p2 += self.product[i][x ^ y];
        }
        [p0, p_at_one + p0 + p2, p2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{one, TestRng};

    #[test]
    fn packed_quadratics_equal_direct_fold() {
        let mut rng = TestRng(0x513);
        for j in 0..3 {
            let width = 1 << j;
            let prefix = rng.ks(j);
            let rest = rng.ks(5 - j);
            let kernel = Quadratic::new(&prefix, &rest);
            let eq = eq_table(&prefix);
            for k in 0..32 {
                let [a, b, c] = std::array::from_fn(|_| match k {
                    0 => 0,
                    1 => u64::MAX,
                    _ => rng.next_u64(),
                });
                let [p0, p1, p2] = kernel.word(a, b, c);
                for x in [zero(), one(), rng.ks(1)[0]] {
                    let mut want = zero();
                    for (i, e) in eq_table(&rest).into_iter().enumerate() {
                        let at = |word: u64| {
                            let half = |h: usize| {
                                let bits = word >> ((2 * i + h) * width);
                                eq.iter()
                                    .enumerate()
                                    .filter(|(k, _)| bits >> k & 1 == 1)
                                    .fold(zero(), |s, (_, &v)| s + v)
                            };
                            half(0) * (one() + x) + half(1) * x
                        };
                        want += e * (at(a) * at(b) + at(c));
                    }
                    assert_eq!(p0 + x * (p1 + x * p2), want);
                }
            }
        }
    }
}
