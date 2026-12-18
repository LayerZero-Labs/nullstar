// SPDX-License-Identifier: MIT OR Apache-2.0
//! Early rounds of an equality-weighted A(X) B(X) + C(X) sumcheck on bit tables.
//! All three inputs are arbitrary, including at points where the relation is false.

use nullstar_polynomial::eq::{eq_table, subset_sums};
use nullstar_transcript::{zero, K};

pub struct Quadratic {
    width: usize,
    mask: u64,
    product: Vec<[K; 256]>,
    linear: Vec<[K; 256]>,
}

impl Quadratic {
    /// The low six variables index bits within a word. Bind the prefix, leave
    /// one variable X free and sum the remaining coordinates against eq(rest).
    pub fn new(prefix: &[K], rest: &[K]) -> Self {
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
        // A linear lookup only uses the low half of each pair.
        // Pack the first and second 32-bit halves into complementary
        // positions of the same byte, halving the table and the reads.
        for k in 0..4 {
            let lower = linear[k];
            for i in 0..256 {
                linear[k][i] = lower[i] + linear[k + 4][i >> width];
            }
        }
        linear.truncate(4);
        Self {
            width,
            mask,
            product,
            linear,
        }
    }

    #[inline(always)]
    pub(super) fn even(&self, word: u64) -> V {
        let both = (word & self.mask) | (((word >> 32) & self.mask) << self.width);
        (0..4).fold(V::zero(), |s, k| {
            s.add(V::at(&self.linear[k], (both >> (k * 8)) as u8 as usize))
        })
    }

    #[inline(always)]
    pub(super) fn end_coeffs(&self, a: u64, b: u64, c: u64) -> (V, V) {
        let pair = |x: u64, y: u64| (x & self.mask) | ((y & self.mask) << self.width);
        let lo = pair(a, b);
        let d = lo ^ pair(a >> self.width, b >> self.width);
        let mut p = self.even(c);
        let mut q = V::zero();
        for i in 0..8 {
            p = p.add(V::at(&self.product[i], (lo >> (i * 8)) as u8 as usize));
            q = q.add(V::at(&self.product[i], (d >> (i * 8)) as u8 as usize));
        }
        (p, q)
    }

    /// Coefficients in increasing degree order. The three product indices
    /// select even positions, odd positions and their XOR. Each lookup folds
    /// the bound coordinates and sums all pairs in one byte.
    #[cfg(test)]
    fn word(&self, a: u64, b: u64, c: u64) -> [K; 3] {
        let pair = |x: u64, y: u64| (x & self.mask) | ((y & self.mask) << self.width);
        let lo = pair(a, b);
        let hi = pair(a >> self.width, b >> self.width);
        let (mut p0, mut p_at_one, mut p2) =
            (self.even(c).get(), self.even(c >> self.width).get(), zero());
        for i in 0..8 {
            let byte = |x: u64| ((x >> (8 * i)) & 255) as usize;
            let (x, y) = (byte(lo), byte(hi));
            p0 += self.product[i][x];
            p_at_one += self.product[i][y];
            p2 += self.product[i][x ^ y];
        }
        [p0, p_at_one + p0 + p2, p2]
    }
}

use super::{gruen_round, ProductBatch, ProductInst};
use nullstar_field::simd::{mul, Mul, Wide, V};
use nullstar_transcript::{grind_bits, one, Error, ProverTr, Result};
use rayon::prelude::*;

/// Pre-weight the bytes of a 2^j-bit prefix. Eight byte tables fit in 32 KiB.
/// For j=3,4,5 the prefix occurs several times in one word. For j=6 it
/// covers a whole word, which then becomes a row of the product sumcheck.
pub(super) struct Bytes(Vec<[K; 256]>);

impl Bytes {
    pub(super) fn new(point: &[K]) -> Self {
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
    pub(super) fn eval<const N: usize>(&self, x: u64) -> V {
        self.offset::<N>(0, x)
    }

    #[inline(always)]
    pub(super) fn offset<const N: usize>(&self, start: usize, x: u64) -> V {
        let mut res = V::zero();
        for i in 0..N {
            res = res.add(V::at(&self.0[start + i], (x >> (8 * i)) as u8 as usize));
        }
        res
    }
}

/// A block has the same high weight throughout all six low rounds. When
/// the input triples of two blocks agree byte for byte, any low-round
/// polynomial computed from them is identical. Add their high weights
/// once. Keep the original arrays intact for the lift and every later fold.
struct Blocks {
    log: usize,
    work: Vec<(usize, K)>,
}

impl Blocks {
    fn new(tau: &[K], tables: &[Vec<u64>; 3]) -> Self {
        // 128 words per block keeps up to 4 weights per word cache resident.
        // Probe the first 32 blocks for periodic padding in batched circuits.
        let log = 7.min(tau.len());
        let len = 1 << log;
        let mut weights = eq_table(&tau[log..]);
        const PERIOD: usize = 32;
        if weights.len() >= 2 * PERIOD {
            let (head, rest) = weights.split_at_mut(PERIOD);
            let repeated = rest
                .par_chunks_mut(PERIOD)
                .enumerate()
                .fold(
                    || [zero(); PERIOD],
                    |mut sums, (i, chunk)| {
                        for (j, weight) in chunk.iter_mut().enumerate() {
                            let base = ((i + 1) * PERIOD + j) * len;
                            if tables
                                .iter()
                                .all(|t| t[base..base + len] == t[j * len..][..len])
                            {
                                sums[j] += *weight;
                                *weight = zero();
                            }
                        }
                        sums
                    },
                )
                .reduce(
                    || [zero(); PERIOD],
                    |a, b| std::array::from_fn(|i| a[i] + b[i]),
                );
            head.iter_mut().zip(repeated).for_each(|(h, sum)| *h += sum);
        }
        let work = weights
            .into_iter()
            .enumerate()
            .filter(|&(_, w)| w != zero())
            .collect();
        Self { log, work }
    }
}

/// N bytes per bound prefix. Process the entire word at once so every
/// load, padding check and index calculation is shared between pairs.
fn words<const N: usize>(
    t: &Bytes,
    tau: &[K],
    [a, b, c]: &[Vec<u64>; 3],
    blocks: &Blocks,
) -> [K; 2] {
    let lo = &tau[..blocks.log + (4 / N).ilog2() as usize];
    let weights: Vec<_> = eq_table(lo).into_iter().map(Mul::new).collect();
    let pairs = 4 / N;
    let count = weights.len() / pairs;
    blocks
        .work
        .par_iter()
        .map(|&(block, h)| {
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
fn weighted(lo: &[K], blocks: &Blocks, at: impl Fn(usize) -> [K; 2] + Sync) -> [K; 2] {
    blocks
        .work
        .par_iter()
        .map(|&(i, h)| {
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
pub fn prove<T: ProverTr + ?Sized>(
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
    let span = nullstar_runtime::measure::span("binary.byte_rounds");
    let blocks = Blocks::new(&tau[6..], &tables);
    let lo = eq_table(&tau[6..6 + blocks.log]);
    for j in 0..3 {
        let t = Quadratic::new(&r, &tau[j + 1..6]);
        let q = weighted(&lo, &blocks, |i| {
            if c[i] == 0 && (a[i] == 0 || b[i] == 0) {
                return [zero(); 2];
            }
            if j == 0 {
                let (x, y) = (a[i], b[i]);
                let lo = (x & y) ^ c[i];
                let lead = (x ^ (x >> 1)) & (y ^ (y >> 1));
                return [t.even(lo).get(), t.even(lead).get()];
            }
            let (p, q) = t.end_coeffs(a[i], b[i], c[i]);
            [p.get(), q.get()]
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
    let span = nullstar_runtime::measure::span("binary.word_rounds");
    for j in 3..6 {
        let t = Bytes::new(&r);
        let rest = &tau[j + 1..];
        let q = match j {
            3 => words::<1>(&t, rest, &tables, &blocks),
            4 => words::<2>(&t, rest, &tables, &blocks),
            _ => words::<4>(&t, rest, &tables, &blocks),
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
    drop(blocks);
    let span = nullstar_runtime::measure::span("binary.lift");
    let t = Bytes::new(&r);
    let fill = |start: usize, out: &mut [u128]| {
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
    };
    // At m = 25 the three dense tables alone take 1.5 GiB. Stream
    // one round before allocating them. Keep the two-round cap on
    // larger lifts where reading the packed words again is cheaper.
    let m = tau.len() - 6;
    let depth = if m >= 29 {
        2
    } else if m >= 25 {
        1
    } else {
        0
    };
    let mut batch = if depth != 0 {
        let (batch, bound) = ProductBatch::produce_bound(
            3,
            m,
            vec![inst],
            6,
            (vec![], vec![]),
            fill,
            tr,
            grind,
            0..0,
            depth,
        )?;
        r.extend(bound);
        batch
    } else {
        ProductBatch::produce(3, m, vec![inst], 6, (vec![], vec![]), fill, 0..0)
    };
    tables.into_iter().for_each(nullstar_runtime::pool::give);
    drop(span);
    let _span = nullstar_runtime::measure::span("binary.folds");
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
    use nullstar_transcript::{one, TestRng};

    #[test]
    fn repeated_blocks_merge_only_exact_triples() {
        let mut rng = TestRng(0x984);
        let mut tables: [Vec<u64>; 3] = std::array::from_fn(|_| {
            let base: Vec<_> = (0..4096).map(|_| rng.next_u64()).collect();
            base.repeat(4)
        });
        for (i, t) in tables.iter_mut().enumerate() {
            t[4096 + 128 * i + 127] ^= 1 << 63;
        }
        let point = rng.ks(14);
        let blocks = Blocks::new(&point, &tables);
        assert_eq!(blocks.work.len(), 35);
        let lo = eq_table(&point[..blocks.log]);
        let weights = eq_table(&point);
        let at = |j: usize| {
            let [x, y, z] = tables.each_ref().map(|t| K::from_raw(t[j] as u128));
            [x * y + z, x + y + z]
        };
        let actual = weighted(&lo, &blocks, at);
        let mut expected = [zero(); 2];
        for (i, w) in weights.into_iter().enumerate() {
            let pair = at(i);
            for j in 0..2 {
                expected[j] += w * pair[j];
            }
        }
        assert_eq!(actual, expected);
    }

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
