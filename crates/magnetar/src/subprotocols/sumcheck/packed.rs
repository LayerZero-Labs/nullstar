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

use super::{gruen_round, ProductBatch, ProductInst};
use crate::field::simd::{mul, Mul, Wide, V};
use crate::protocol::{grind_bits, one, Error, ProverTr, Result};
use rayon::prelude::*;

/// Pre-weight the bytes of a 2^j-bit prefix. Eight byte tables fit in 32 KiB.
/// For j=3,4,5 the prefix occurs several times in one word. For j=6 it
/// covers a whole word, which then becomes a row of the product sumcheck.
struct Bytes(Vec<[K; 256]>);

impl Bytes {
    fn new(point: &[K]) -> Self {
        Self(
            eq_table(point)
                .chunks_exact(8)
                .map(|w| {
                    let v = subset_sums(w);
                    std::array::from_fn(|i| v[i])
                })
                .collect(),
        )
    }

    #[inline(always)]
    fn eval<const N: usize>(&self, x: u64) -> V {
        let mut res = V::zero();
        for i in 0..N {
            res = res.add(V::at(&self.0[i], (x >> (8 * i)) as u8 as usize));
        }
        res
    }
}

/// N bytes per bound prefix. Process the entire word at once so every
/// load, padding check and index calculation is shared between pairs.
fn words<const N: usize>(t: &Bytes, tau: &[K], [a, b, c]: &[Vec<u64>; 3]) -> [K; 2] {
    let (lo, hi) = tau.split_at(10.min(tau.len()));
    let weights: Vec<_> = eq_table(lo).into_iter().map(Mul::new).collect();
    let pairs = 4 / N;
    let count = weights.len() / pairs;
    eq_table(hi)
        .into_par_iter()
        .enumerate()
        .map(|(block, h)| {
            let mut acc = [Wide::zero(); 2];
            for i in 0..count {
                let at = block * count + i;
                let (a, b, c) = (a[at], b[at], c[at]);
                if c == 0 && (a == 0 || b == 0) {
                    continue;
                }
                let (da, db) = (a ^ (a >> (8 * N)), b ^ (b >> (8 * N)));
                for k in 0..pairs {
                    let shift = 16 * N * k;
                    let x = t.eval::<N>(a >> shift);
                    let y = t.eval::<N>(b >> shift);
                    let z = t.eval::<N>(c >> shift);
                    let dx = t.eval::<N>(da >> shift);
                    let dy = t.eval::<N>(db >> shift);
                    let w = &weights[i * pairs + k];
                    acc[0].madd(w, mul(x, y).add(z));
                    acc[1].madd(w, mul(dx, dy));
                }
            }
            [acc[0].get() * h, acc[1].get() * h]
        })
        .reduce(|| [zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// Sum the constant and leading coefficients against the suffix equality
/// weights. The linear coefficient follows from the running claim. Blocks
/// keep one small equality table hot and delay field reduction until the
/// end of a dot product.
fn weighted(tau: &[K], at: impl Fn(usize) -> [K; 2] + Sync) -> [K; 2] {
    let (low, high) = tau.split_at(tau.len().min(10));
    let lo = eq_table(low);
    let hi = eq_table(high);
    hi.par_iter()
        .enumerate()
        .map(|(i, &h)| {
            let mut acc = [Wide::zero(); 2];
            for (k, &w) in lo.iter().enumerate() {
                let [q0, qi] = at(i * lo.len() + k);
                acc[0].madd2(V::of(q0), V::of(w));
                acc[1].madd2(V::of(qi), V::of(w));
            }
            [acc[0].get() * h, acc[1].get() * h]
        })
        .reduce(|| [zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
}

/// Prove an equality-weighted binary quadratic on large tables. The caller
/// retains the direct algorithm for points with a zero coordinate, where
/// Gruen interpolation at X=1 would be undefined. This is an arithmetic
/// optimization of the original cubic messages, with the same grinding.
pub(crate) fn prove<T: ProverTr + ?Sized>(
    tr: &mut T,
    tau: &[K],
    tables: [Vec<u64>; 3],
    claim: K,
) -> Result<(Vec<K>, [K; 3])> {
    let mut inst = ProductInst {
        tau: tau.to_vec(),
        coef: one(),
        claim,
        pi: one(),
        prods: vec![(0, 1)],
        lin: vec![2],
    };
    let grind = grind_bits(3);
    let mut r = Vec::with_capacity(tau.len());
    let [a, b, c] = &tables;
    let span = crate::runtime::measure::span("binary.byte_rounds");
    for j in 0..3 {
        let t = Quadratic::new(&r, &tau[j + 1..6]);
        let q = weighted(&tau[6..], |i| {
            if c[i] == 0 && (a[i] == 0 || b[i] == 0) {
                return [zero(); 2];
            }
            if j == 0 {
                let (x, y) = (a[i], b[i]);
                let lo = (x & y) ^ c[i];
                let lead = (x ^ (x >> 1)) & (y ^ (y >> 1));
                let sum = |w: u64| {
                    (0..8)
                        .fold(V::zero(), |s, k| {
                            s.add(V::at(&t.linear[k], (w >> (8 * k)) as u8 as usize))
                        })
                        .get()
                };
                return [sum(lo), sum(lead)];
            }
            let v = t.word(a[i], b[i], c[i]);
            [v[0], v[2]]
        });
        r.push(gruen_round(
            tr,
            std::slice::from_mut(&mut inst),
            j,
            &q,
            grind,
        )?);
    }
    drop(span);
    let span = crate::runtime::measure::span("binary.word_rounds");
    for j in 3..6 {
        let t = Bytes::new(&r);
        let rest = &tau[j + 1..];
        let q = match j {
            3 => words::<1>(&t, rest, &tables),
            4 => words::<2>(&t, rest, &tables),
            _ => words::<4>(&t, rest, &tables),
        };
        r.push(gruen_round(
            tr,
            std::slice::from_mut(&mut inst),
            j,
            &q,
            grind,
        )?);
    }
    drop(span);
    let span = crate::runtime::measure::span("binary.lift");
    let t = Bytes::new(&r);
    let mut batch = ProductBatch::produce(
        3,
        tau.len() - 6,
        vec![inst],
        6,
        (vec![], vec![]),
        |start, out| {
            for (k, row) in out.chunks_exact_mut(3).enumerate() {
                let i = start + k;
                for (v, x) in row.iter_mut().zip([a[i], b[i], c[i]]) {
                    *v = if x == 0 {
                        0
                    } else {
                        t.eval::<8>(x).get().to_raw()
                    };
                }
            }
        },
        0..0,
    );
    tables.into_iter().for_each(crate::runtime::pool::give);
    drop(span);
    let _span = crate::runtime::measure::span("binary.folds");
    r.extend(batch.prove_rounds(tr, grind)?);
    let v = batch.finals();
    let inst = &batch.insts[0];
    if inst.pi * (v[0] * v[1] + v[2]) != inst.claim {
        return Err(Error::Witness("binary quadratic: the claim is false"));
    }
    Ok((r, [v[0], v[1], v[2]]))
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
