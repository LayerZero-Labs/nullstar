// SPDX-License-Identifier: MIT OR Apache-2.0
//! Equality-weighted quadratic checks over the prime field. Keep the cubic
//! messages at 0,1,2,3, including at singular equality challenges.
use super::field::{eq_table, one, zero, Acc, Fp};
use rayon::prelude::*;

/// `evaluate` gives Q(0), Q(1), [t²]Q on a line through two adjacent rows.
/// Sum these before extrapolating. The outer equality factor is common to
/// every row and the remaining factors separate across tiles.
pub(crate) fn round<const N: usize>(
    rows: &[[Fp; N]],
    tau: &[Fp],
    prefix: Fp,
    evaluate: impl Fn(&[Fp; N], &[Fp; N]) -> [Fp; 3] + Sync,
) -> [Fp; 4] {
    assert_eq!(rows.len(), 1 << tau.len());
    let (head, rest) = tau.split_first().unwrap();
    let (lo, hi) = rest.split_at(rest.len().min(8));
    let local = eq_table(lo);
    let outer = eq_table(hi);
    let [q0, q1, lead] = rows
        .par_chunks_exact(2 * local.len())
        .zip_eq(outer.par_iter())
        .map(|(chunk, &weight)| {
            let mut sums = [Acc::default(); 3];
            for (pair, &e) in chunk.chunks_exact(2).zip(&local) {
                let q = evaluate(&pair[0], &pair[1]);
                for k in 0..3 {
                    sums[k].fmadd(e, q[k]);
                }
            }
            sums.map(|s| weight * s.reduce())
        })
        .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    let mut e = prefix * (one() - *head);
    let delta = prefix * *head - e;
    // A quadratic has constant second difference 2 * lead.
    let dd = lead + lead;
    let q2 = q1 + q1 - q0 + dd;
    let q3 = q2 + q2 - q1 + dd;
    [q0, q1, q2, q3].map(|q| {
        let v = e * q;
        e += delta;
        v
    })
}

#[cfg(test)]
mod tests {
    use super::super::field::{eq1, fp};
    use super::*;

    #[test]
    fn matches_dense_interpolation() {
        for l in [1, 6, 12] {
            let rows: Vec<_> = (0..1 << l)
                .map(|i| [fp(13 * i), fp(i * i + 3), fp(8 * i + 17)])
                .collect();
            for head in [zero(), one(), fp(11)] {
                let mut tau: Vec<_> = (0..l).map(|i| fp(17 + i)).collect();
                tau[0] = head;
                let eq = eq_table(&tau[1..]);
                let q = |a: &[Fp; 3]| a[0] * a[1] - a[2];
                let actual = round(&rows, &tau, fp(7), |a, b| {
                    [q(a), q(b), (b[0] - a[0]) * (b[1] - a[1])]
                });
                for (j, y) in actual.iter().enumerate() {
                    let t = fp(j as u64);
                    let mut expected = zero();
                    for (pair, &e) in rows.chunks_exact(2).zip(&eq) {
                        let x = std::array::from_fn(|k| pair[0][k] + t * (pair[1][k] - pair[0][k]));
                        expected += fp(7) * eq1(head, t) * e * q(&x);
                    }
                    assert_eq!(*y, expected);
                }
            }
        }
    }
}
