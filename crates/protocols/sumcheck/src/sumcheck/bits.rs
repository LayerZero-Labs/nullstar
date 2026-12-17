// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sumcheck of an equality-weighted quadratic over three packed bit tables.
use nullstar_polynomial::eq::eq_table_par;
use nullstar_transcript::{compressed_eval, eq1, grind_bits, one, zero, Error, ProverTr, Result, K};
use rayon::prelude::*;

#[cfg(any(test,feature = "test-support"))]
#[inline]
pub fn kb(x: bool) -> K {
    K::from_raw(x as u128)
}

#[inline]
#[cfg(any(test,feature = "test-support"))]
pub fn bit(t: &[u64], x: usize) -> bool {
    (t[x / 64] >> (x % 64)) & 1 == 1
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h)
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1]))
        .collect();
}

/// Which zerocheck prover runs (the messages are the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prover {
    /// Bit-packed small rounds, then K tables of 2^(l − SMALL) entries; eq split in two half tables.
    Fast,
    /// The dense prover: every table lifted to K, the full 2^l eq table (test-only reference).
    #[cfg(any(test,feature = "test-support"))]
    Reference,
}

/// Rounds the zerocheck keeps A, B, C bit-packed before it materializes K tables (at most 5: a round-j lookup table
/// has 2^(2^j) entries).
const SMALL: usize = 5;

/// T[mask] = Σ_{u ∈ mask} e[u], every mask of e.len() ≤ 16 bits.
fn subset_sums(e: &[K]) -> Vec<K> {
    assert!(e.len() <= 16);
    let mut t = vec![zero(); 1 << e.len()];
    for msk in 1..t.len() {
        t[msk] = t[msk & (msk - 1)] + e[msk.trailing_zeros() as usize];
    }
    t
}

/// eq(τ', ·) as two half tables: E(y) = lo[y mod 2^|lo|]·hi[y >> |lo|] (Gruen / split eq).
struct SplitEq {
    lo: Vec<K>,
    hi: Vec<K>,
    nlo: usize,
}

impl SplitEq {
    fn new(tau: &[K]) -> Self {
        let nlo = tau.len() / 2;
        SplitEq {
            lo: eq_table_par(&tau[..nlo]),
            hi: eq_table_par(&tau[nlo..]),
            nlo,
        }
    }
    /// Σ_y E(y)·p(y) for the quadratics p(y) = [p0, p1, p2] (None: zero).
    fn sum<F: Fn(usize) -> Option<[K; 3]> + Sync>(&self, p: F) -> [K; 3] {
        let nlo = self.nlo;
        self.hi
            .par_iter()
            .enumerate()
            .with_min_len((1usize << 12 >> nlo).max(1))
            .map(|(yh, &eh)| {
                let base = yh << nlo;
                let mut acc = [zero(); 3];
                for (yl, &el) in self.lo.iter().enumerate() {
                    if let Some(q) = p(base + yl) {
                        acc[0] += el * q[0];
                        acc[1] += el * q[1];
                        acc[2] += el * q[2];
                    }
                }
                [eh * acc[0], eh * acc[1], eh * acc[2]]
            })
            .reduce(|| [zero(); 3], add3)
    }
}

fn add3(x: [K; 3], y: [K; 3]) -> [K; 3] {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}

/// p(X) = a(X)·b(X) + c(X) from the values at X = 0, 1: [p0, p1, p2] (three products).
#[inline]
fn quad(a0: K, a1: K, b0: K, b1: K, c0: K, c1: K) -> [K; 3] {
    let p0 = a0 * b0 + c0;
    let p2 = (a0 + a1) * (b0 + b1);
    // p(1) = a1·b1 + c1 = p0 + p1 + p2 (characteristic 2).
    [p0, a1 * b1 + c1 + p0 + p2, p2]
}

/// The zerocheck Σ_x eq(τ, x)·(A·B + C)(x) = claim over l = |τ| variables (low first) for bit tables A, B, C
/// (2^l bits each, packed u64); returns the point r and (A~(r), B~(r), C~(r)). Each round sends (c0, c2, c3) of
/// s(X) = Σ_y eq(τ, (r, X, y))·(A·B + C)(r, X, y), grinds 3 bits and draws the challenge.
///
/// **Fast prover.** eq(τ, (r_{<j}, X, y)) = α_j·eq1(τ_j, X)·E_j(y) with α_j = Π_{i<j} eq1(τ_i, r_i) and E_j the split
/// table of τ_{>j}, so with q(X) = Σ_y E_j(y)·(a·b + c)(X, y) = q0 + q1 X + q2 X² the message is
/// (α e q0, α (e q2 + q1), α q2), e = 1 + τ_j: the same field elements the dense prover computes. In round j < SMALL
/// the tables stay bits: a(X, y) = Σ_{u ∈ {0,1}^j} eq(r_{<j}, u)·A(u, X, y) is one lookup of the 2^j-bit mask
/// A(·, X, y) in the subset-sum table of eq(r_{<j}, ·). After SMALL rounds the K tables have 2^(l − SMALL) entries.
pub fn zerocheck_bits<T: ProverTr + ?Sized>(
    tr: &mut T,
    tau: &[K],
    tables: [Vec<u64>; 3],
    claim: K,
    how: Prover,
) -> Result<(Vec<K>, [K; 3])> {
    let l = tau.len();
    assert!(tables.iter().all(|t| t.len() * 64 >= 1 << l));
    #[cfg(any(test,feature = "test-support"))]
    if how == Prover::Reference {
        return reference::zerocheck_bits(tr, tau, tables, claim);
    }
    let _ = how;
    if l >= 17 && !tau.contains(&zero()) {
        return crate::packed::prove(tr, tau, tables, claim);
    }
    let g3 = grind_bits(3);
    let mut r: Vec<K> = Vec::with_capacity(l);
    let mut alpha = one();
    let mut claim = claim;
    let mut round = |tr: &mut T, r: &mut Vec<K>, q: [K; 3]| -> K {
        let j = r.len();
        let e = one() + tau[j];
        let s = [alpha * e * q[0], alpha * (e * q[2] + q[1]), alpha * q[2]];
        tr.send(&s);
        tr.grind(g3);
        let rv = tr.challenge();
        claim = compressed_eval(s[0], &s[1..], claim, rv);
        alpha *= eq1(tau[j], rv);
        r.push(rv);
        rv
    };
    let small = SMALL.min(l);
    let [ta, tb, tc] = &tables;
    for j in 0..small {
        let t = subset_sums(&nullstar_polynomial::eq::eq_table(&r));
        let (w, half) = (1usize << (j + 1), 1usize << j);
        let lo_mask = (1u64 << half) - 1;
        let full = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let chunk = |tab: &[u64], y: usize| (tab[w * y / 64] >> (w * y % 64)) & full;
        let q = SplitEq::new(&tau[j + 1..]).sum(|y| {
            let (ca, cb, cc) = (chunk(ta, y), chunk(tb, y), chunk(tc, y));
            if cc == 0 && (ca == 0 || cb == 0) {
                return None;
            }
            let lk = |c: u64| (t[(c & lo_mask) as usize], t[(c >> half) as usize]);
            let ((a0, a1), (b0, b1), (c0, c1)) = (lk(ca), lk(cb), lk(cc));
            Some(quad(a0, a1, b0, b1, c0, c1))
        });
        round(tr, &mut r, q);
    }
    // Materialize: a(y) = Σ_u eq(r_{<small}, u)·A(u, y) over 2^small-bit chunks (two 16-bit lookups when small = 5).
    let n = 1usize << (l - small);
    let lo_vars = small.min(4);
    let t = subset_sums(&nullstar_polynomial::eq::eq_table(&r[..lo_vars]));
    let hi = nullstar_polynomial::eq::eq_table(&r[lo_vars..]); // 1 or 2 entries
    let w = 1usize << small;
    let full = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    let lift = |tab: &[u64]| -> Vec<K> {
        (0..n)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|y| {
                let c = (tab[w * y / 64] >> (w * y % 64)) & full;
                if hi.len() == 1 {
                    t[c as usize]
                } else {
                    hi[0] * t[(c & 0xffff) as usize] + hi[1] * t[(c >> 16) as usize]
                }
            })
            .collect()
    };
    let (mut a, mut bt, mut c) = (lift(ta), lift(tb), lift(tc));
    drop(tables);
    for j in small..l {
        let q = SplitEq::new(&tau[j + 1..]).sum(|y| {
            let (x0, x1) = (2 * y, 2 * y + 1);
            Some(quad(a[x0], a[x1], bt[x0], bt[x1], c[x0], c[x1]))
        });
        let rv = round(tr, &mut r, q);
        for t in [&mut a, &mut bt, &mut c] {
            fold(t, rv);
        }
    }
    let v = [a[0], bt[0], c[0]];
    if alpha * (v[0] * v[1] + v[2]) != claim {
        return Err(Error::Witness("bit zerocheck: the claim is false"));
    }
    Ok((r, v))
}

/// The dense reference prover (test-only): the protocol's messages computed the simple way.
#[cfg(any(test,feature = "test-support"))]
pub mod reference {
    use super::*;

    /// (c0, c2, c3) of Σ_y e(y, X)·(a(y, X)·b(y, X) + c(y, X)), each factor linear in X.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn cubic(e0: K, de: K, a0: K, da: K, b0: K, db: K, c0: K, dc: K) -> [K; 3] {
        let p0 = a0 * b0 + c0;
        let p1 = a0 * db + da * b0 + dc;
        let p2 = da * db;
        [e0 * p0, e0 * p2 + de * p1, de * p2]
    }

    pub fn zerocheck_bits<T: ProverTr + ?Sized>(
        tr: &mut T,
        tau: &[K],
        tables: [Vec<u64>; 3],
        mut claim: K,
    ) -> Result<(Vec<K>, [K; 3])> {
        let l = tau.len();
        let lift = |t: &[u64]| -> Vec<K> { (0..1usize << l).map(|x| kb(bit(t, x))).collect() };
        let (mut a, mut bt, mut c) = (lift(&tables[0]), lift(&tables[1]), lift(&tables[2]));
        let mut eq = eq_table_par(tau);
        let g3 = grind_bits(3);
        let mut r = Vec::with_capacity(l);
        for _ in 0..l {
            let h = a.len() / 2;
            let s = (0..h)
                .into_par_iter()
                .map(|y| {
                    let (x0, x1) = (2 * y, 2 * y + 1);
                    cubic(
                        eq[x0],
                        eq[x0] + eq[x1],
                        a[x0],
                        a[x0] + a[x1],
                        bt[x0],
                        bt[x0] + bt[x1],
                        c[x0],
                        c[x0] + c[x1],
                    )
                })
                .reduce(|| [zero(); 3], add3);
            tr.send(&s);
            tr.grind(g3);
            let rv = tr.challenge();
            claim = compressed_eval(s[0], &s[1..], claim, rv);
            for t in [&mut a, &mut bt, &mut c, &mut eq] {
                fold(t, rv);
            }
            r.push(rv);
        }
        if eq[0] * (a[0] * bt[0] + c[0]) != claim {
            return Err(Error::Witness("bit zerocheck: the claim is false"));
        }
        Ok((r, [a[0], bt[0], c[0]]))
    }
}
