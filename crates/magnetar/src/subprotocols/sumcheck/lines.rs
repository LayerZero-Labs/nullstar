// SPDX-License-Identifier: MIT OR Apache-2.0
//! Small products of multilinear factors in characteristic two. The first
//! round can read rows straight from the witness, including implicit padding.
use crate::protocol::{one, zero, K};
use rayon::prelude::*;

// Collect constant factors first. A factor vanishing at *both* endpoints
// kills this line. Vanishing at just one endpoint does not.
#[inline]
fn add_line<const N: usize, const M: usize>(sum: &mut [K; M], a: &[K; N], b: &[K; N]) {
    let mut varying = [(zero(), zero()); N];
    let mut n = 0;
    let mut scale = one();
    for i in 0..N {
        if a[i] == b[i] {
            if a[i] == zero() {
                return;
            }
            if a[i] != one() {
                scale *= a[i];
            }
        } else {
            varying[n] = (a[i], a[i] + b[i]);
            n += 1;
        }
    }
    let mut p = [zero(); M];
    p[0] = scale;
    for (deg, &(lo, slope)) in varying[..n].iter().enumerate() {
        p[deg + 1] = p[deg] * slope;
        for k in (1..=deg).rev() {
            p[k] = p[k] * lo + p[k - 1] * slope;
        }
        p[0] *= lo;
    }
    for i in 0..=n {
        sum[i] += p[i];
    }
}

/// Coefficients in ascending order, including the constant term.
pub(crate) fn round<const N: usize, const M: usize>(
    half: usize,
    pair: impl Fn(usize) -> ([K; N], [K; N]) + Sync,
) -> [K; M] {
    assert_eq!(M, N + 1);
    (0..half)
        .into_par_iter()
        .with_min_len(512)
        .fold(
            || [zero(); M],
            |mut sum, i| {
                let (a, b) = pair(i);
                add_line(&mut sum, &a, &b);
                sum
            },
        )
        .reduce(|| [zero(); M], |a, b| std::array::from_fn(|i| a[i] + b[i]))
}

#[inline]
pub(crate) fn fold<const N: usize>(a: &[K; N], b: &[K; N], r: K) -> [K; N] {
    std::array::from_fn(|i| a[i] + r * (a[i] + b[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::poly_eval;

    #[test]
    fn sparse_and_dense_lines_match_direct_evaluation() {
        let pair = |i: usize| {
            let a: [K; 11] = std::array::from_fn(|k| K::from_raw((i * 51 + k * 71 + 3) as u128));
            let mut b = a.map(|x| x + one());
            b[..i % 12].copy_from_slice(&a[..i % 12]);
            let mut a = a;
            if i % 3 == 0 {
                a[0] = zero();
            }
            if i % 7 == 0 {
                b[0] = zero();
            }
            (a, b)
        };
        let p: [K; 12] = round(2053, pair);
        for x in [zero(), one(), K::from_raw(0xf27f330d8c2973)] {
            let expected = (0..2053).fold(zero(), |total, i| {
                let (a, b) = pair(i);
                total + (0..11).fold(one(), |v, k| v * (a[k] * (one() + x) + b[k] * x))
            });
            assert_eq!(poly_eval(&p, x), expected);
        }
    }
}
