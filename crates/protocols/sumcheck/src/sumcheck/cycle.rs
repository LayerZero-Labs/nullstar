// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prover for repeated 5x5 cyclic quadratic layers. A state holds the 25
//! source words once. At position i the three inputs are the next two
//! words of its five-cycle and the XOR of this word and the second next.
//! Positions 25..32 are zero. The ordinary and paired reductions share
//! the first six bit rounds and diverge at the first lane round.

use super::packed::{Bytes, Quadratic};
use super::{gruen_round, ProductBatch, ProductInst};
use nullstar_polynomial::eq::{eq_table, eq_table_par};
use nullstar_field::simd::{mul, Mul, Wide, V};
use nullstar_transcript::{grind_bits, one, zero, Error, ProverTr, Result, K};
use rayon::prelude::*;

pub mod paired;

type State = [u64; 25];
type Triple = [K; 3];
const fn next(i: usize) -> usize {
    5 * (i / 5) + (i + 1) % 5
}
const fn second(i: usize) -> usize {
    5 * (i / 5) + (i + 2) % 5
}

// If every invocation ends with the same constant inputs, the deterministic
// circuit computes the same state on all these copies at every layer.
// Keep a single representative through the eleven state rounds. Restore
// the literal copy order before *any* copy variable is bound.
#[derive(Clone, Copy)]
pub struct Plan {
    slots: usize,
    used: usize,
    calls: usize,
}

impl Plan {
    pub fn new(slots: usize, used: usize, calls: usize) -> Self {
        assert!(used <= slots && slots.is_power_of_two() && calls.is_power_of_two());
        Self { slots, used, calls }
    }

    pub fn count(&self) -> usize {
        self.used * self.calls + usize::from(self.slots != self.used)
    }

    pub fn source(&self, i: usize) -> usize {
        if self.used == self.slots {
            return i;
        }
        if i == self.used * self.calls {
            self.used
        } else {
            i / self.used * self.slots + i % self.used
        }
    }

    pub fn index(&self, i: usize) -> usize {
        if self.used == self.slots {
            return i;
        }
        let slot = i % self.slots;
        if slot < self.used {
            i / self.slots * self.used + slot
        } else {
            self.calls * self.used
        }
    }

    pub fn weights(&self, tau: &[K], mut mass: Vec<K>) -> Vec<K> {
        assert_eq!(1 << tau.len(), self.calls * self.slots);
        if self.used == self.slots {
            return eq_table_par(tau);
        }
        if self.calls == 1 {
            // A single padded guest table has no call dimension. Fold
            // its repeated suffix once, with no multiply-by-one pass.
            mass = eq_table_par(tau);
            let rest = mass[self.used..]
                .par_iter()
                .copied()
                .with_min_len(4096)
                .reduce(zero, |a, b| a + b);
            mass.truncate(self.used);
            mass.push(rest);
            return mass;
        }
        let (lo, hi) = tau.split_at(self.slots.ilog2() as usize);
        let low = eq_table(lo);
        let high = eq_table_par(hi);
        mass.resize(self.count(), zero());
        if self.used > 0 {
            mass[..self.used * self.calls]
                .par_chunks_mut(self.used)
                .zip_eq(high.par_iter())
                .for_each(|(a, &h)| {
                    for (dst, &l) in a.iter_mut().zip(&low) {
                        *dst = h * l
                    }
                });
        }
        // Sum of all call weights is exactly one, including Boolean points.
        mass[self.used * self.calls] = low[self.used..].iter().copied().fold(zero(), |a, b| a + b);
        mass
    }
}

/// Per-proof scratch across successive layers. Includes no persistent
/// key material. Each producer overwrites all entries that it reads.
#[derive(Default)]
pub struct Scratch {
    weights: Vec<K>,
    paired_gates: Vec<K>,
    tables: (Vec<u128>, Vec<u128>),
}

impl Drop for Scratch {
    fn drop(&mut self) {
        nullstar_runtime::pool::give(std::mem::take(&mut self.paired_gates));
        nullstar_runtime::pool::give(std::mem::take(&mut self.tables.0));
        nullstar_runtime::pool::give(std::mem::take(&mut self.tables.1));
    }
}

struct Copies<'a> {
    states: &'a [State],
    weights: Vec<K>,
}

impl Copies<'_> {
    fn accumulate(&self, f: impl Fn(&State) -> [K; 2] + Sync) -> [K; 2] {
        self.states
            .par_iter()
            .zip_eq(&self.weights)
            .with_min_len(64)
            .fold(
                || [Wide::zero(); 2],
                |mut a, (state, &w)| {
                    let q = f(state);
                    let m = Mul::new(w);
                    for i in 0..2 {
                        a[i].madd(&m, V::of(q[i]));
                    }
                    a
                },
            )
            .map(|a| a.map(Wide::get))
            .reduce(|| [zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    }
}

fn bytes(rows: &Copies, t: &Quadratic, w: &[Mul], j: usize) -> [K; 2] {
    rows.accumulate(|s| {
        let mut a = [Wide::zero(); 2];
        for i in 0..25 {
            let (x, y) = (s[next(i)], s[second(i)]);
            let c = s[i] ^ y;
            let (p, q) = if j == 0 {
                let lo = (x & y) ^ c;
                let lead = (x ^ (x >> 1)) & (y ^ (y >> 1));
                (t.even(lo), t.even(lead))
            } else {
                t.end_coeffs(x, y, c)
            };
            a[0].madd(&w[i], p);
            a[1].madd(&w[i], q);
        }
        a.map(Wide::get)
    })
}

// For the first two word rounds absorb the residual position weight
// into the lookup for one factor and the linear term. Accumulate each
// lane's products before reducing and applying its lane weight, instead
// of two full reductions and two lane multiplications per pair.
fn weighted<const N: usize>(rows: &Copies, t: &Bytes, low: &[K], high: &[Mul]) -> [K; 2] {
    let scaled = Bytes::new(low);
    rows.accumulate(|s| {
        let mut sum = [Wide::zero(); 2];
        for i in 0..25 {
            let (a, b) = (s[next(i)], s[second(i)]);
            let c = s[i] ^ b;
            let mut q = [Wide::zero(); 2];
            let mut lin = V::zero();
            for k in 0..4 / N {
                let start = 16 * N * k;
                let x = a >> start;
                let y = b >> start;
                let u = scaled.offset::<N>(k * N, x);
                let v = t.eval::<N>(y);
                q[0].madd2(u, v);
                q[1].madd2(
                    u.add(scaled.offset::<N>(k * N, x >> (8 * N))),
                    v.add(t.eval::<N>(y >> (8 * N))),
                );
                lin = lin.add(scaled.offset::<N>(k * N, c >> start));
            }
            sum[0].madd(&high[i], q[0].reduced().add(lin));
            sum[1].madd(&high[i], q[1].reduced());
        }
        sum.map(Wide::get)
    })
}

// Fold one position across all five words in the cycle once. The low
// and difference halves contribute to the constant and leading terms.
fn words<const N: usize>(rows: &Copies, t: &Bytes, tau: &[K]) -> [K; 2] {
    let weights: Vec<_> = eq_table(tau).into_iter().map(Mul::new).collect();
    let pairs = 4 / N;
    rows.accumulate(|s| {
        let mut a = [Wide::zero(); 2];
        for row in 0..5 {
            for k in 0..pairs {
                let pair = |i: usize| {
                    let v = s[5 * row + i] >> (16 * N * k);
                    let x = t.eval::<N>(v);
                    let y = t.eval::<N>(v >> (8 * N));
                    (x, x.add(y))
                };
                let [lane0, lane1, lane2, lane3, lane4] = std::array::from_fn(pair);
                let mut gate = |i: usize, (x, _): (V, V), (y, dy): (V, V), (z, dz): (V, V)| {
                    let w = &weights[(5 * row + i) * pairs + k];
                    a[0].madd(w, mul(y, z).add(x).add(z));
                    a[1].madd(w, mul(dy, dz));
                };
                gate(0, lane0, lane1, lane2);
                gate(1, lane1, lane2, lane3);
                gate(2, lane2, lane3, lane4);
                gate(3, lane3, lane4, lane0);
                gate(4, lane4, lane0, lane1);
            }
        }
        a.map(Wide::get)
    })
}

// The first lane round needs only the 25 distinct words. After the
// first challenge there are 13 triples. Keep one 39-element row across
// all five rounds instead of writing out the initial 75 elements.
const STRIDE: usize = 13 * 3;
// Keep the base of each tile fixed. Once the first challenge has
// expanded a row into 13 triples, pack the shrinking rows forward in
// the same tile. No write can overwrite a later row's unread data.
const TILE: usize = 64;

#[inline(always)]
fn gate(v: &[K; 25], i: usize) -> Triple {
    if i >= 25 {
        return [zero(); 3];
    }
    let y = v[second(i)];
    [v[next(i)], y, v[i] + y]
}

#[inline(always)]
fn bind(a: Triple, b: Triple, r: &Mul) -> Triple {
    std::array::from_fn(|k| {
        let x = V::of(a[k]);
        x.add(r.mul(x.add(V::of(b[k])))).get()
    })
}

#[inline(always)]
fn terms(sum: &mut [Wide; 2], w: &Mul, a: Triple, b: Triple) {
    let [x, y, z] = a.map(V::of);
    let [u, v, _] = b.map(V::of);
    sum[0].madd(w, mul(x, y).add(z));
    sum[1].madd(w, mul(x.add(u), y.add(v)));
}

fn add(a: [K; 2], b: [K; 2]) -> [K; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
fn lane_terms<const N: usize>(w: &[Mul], bound: &[Triple; N], h: K) -> [K; 2] {
    let mut sum = [Wide::zero(); 2];
    for i in 0..N.div_ceil(2) {
        let hi = if 2 * i + 1 < N {
            bound[2 * i + 1]
        } else {
            [zero(); 3]
        };
        terms(&mut sum, &w[i], bound[2 * i], hi);
    }
    sum.map(|a| a.get() * h)
}

fn shrink<const OLD: usize, const NEW: usize>(
    data: &mut [K],
    weights: &[K],
    w: &[Mul],
    r: K,
) -> [K; 2] {
    const {
        assert!(NEW == OLD.div_ceil(2));
    }
    let r = Mul::new(r);
    data.par_chunks_mut(STRIDE * TILE)
        .zip_eq(weights.par_chunks(TILE))
        .map(|(tile, mass)| {
            let rows = tile.as_chunks_mut::<3>().0;
            let mut total = [zero(); 2];
            for (i, &h) in mass.iter().enumerate() {
                let prev = &rows[i * OLD..][..OLD];
                let bound = std::array::from_fn::<_, NEW, _>(|j| {
                    let hi = if 2 * j + 1 < OLD {
                        prev[2 * j + 1]
                    } else {
                        [zero(); 3]
                    };
                    bind(prev[2 * j], hi, &r)
                });
                total = add(total, lane_terms(w, &bound, h));
                rows[i * NEW..][..NEW].copy_from_slice(&bound);
            }
            total
        })
        .reduce(|| [zero(); 2], add)
}

pub fn prove<P: ProverTr + ?Sized>(
    tr: &mut P,
    tau: &[K],
    states: &[State],
    plan: &Plan,
    workspace: &mut Scratch,
    claim: K,
    paired: bool,
) -> Result<(Vec<K>, Triple)> {
    let mut inst = ProductInst {
        tau: tau.to_vec(),
        coef: one(),
        claim,
        pi: one(),
        prods: vec![(0, 1)],
        lin: vec![2],
    };
    let g = grind_bits(3);
    let mut point = Vec::with_capacity(tau.len());
    let span = nullstar_runtime::measure::span("cycle.bytes");
    let rows = Copies {
        states,
        weights: plan.weights(&tau[11..], std::mem::take(&mut workspace.weights)),
    };
    let w: Vec<_> = eq_table(&tau[6..11]).into_iter().map(Mul::new).collect();
    for j in 0..3 {
        let q = bytes(&rows, &Quadratic::new(&point, &tau[j + 1..6]), &w, j);
        point.push(gruen_round(tr, std::slice::from_mut(&mut inst), j, &q, g)?);
    }
    drop(span);
    let span = nullstar_runtime::measure::span("cycle.words");
    for j in 3..6 {
        let t = Bytes::new(&point);
        let rest = &tau[j + 1..11];
        let q = if j < 5 {
            let low = [point.as_slice(), &tau[j + 1..6]].concat();
            if j == 3 {
                weighted::<1>(&rows, &t, &low, &w)
            } else {
                weighted::<2>(&rows, &t, &low, &w)
            }
        } else {
            words::<4>(&rows, &t, rest)
        };
        point.push(gruen_round(tr, std::slice::from_mut(&mut inst), j, &q, g)?);
    }
    drop(span);
    if paired {
        return paired::prove(tr, inst, point, rows, plan, workspace, &w);
    }
    let span = nullstar_runtime::measure::span("cycle.lanes");
    let t = Bytes::new(&point);
    let n = rows.states.len();
    let mut data = nullstar_runtime::pool::take::<K>(n * STRIDE);
    for j in 6..11 {
        let w: Vec<_> = eq_table(&tau[j + 1..11])
            .into_iter()
            .map(Mul::new)
            .collect();
        let q = match j {
            6 => data
                .par_chunks_exact_mut(STRIDE)
                .zip_eq(rows.states)
                .zip_eq(&rows.weights)
                .with_min_len(64)
                .map(|((row, s), &h)| {
                    let mut sum = [Wide::zero(); 2];
                    let raw = s.map(|x| t.eval::<8>(x).get());
                    row[..25].copy_from_slice(&raw);
                    for i in 0..13 {
                        terms(&mut sum, &w[i], gate(&raw, 2 * i), gate(&raw, 2 * i + 1));
                    }
                    sum.map(|a| a.get() * h)
                })
                .reduce(|| [zero(); 2], add),
            7 => data
                .par_chunks_exact_mut(STRIDE)
                .zip_eq(&rows.weights)
                .with_min_len(64)
                .map(|(row, &h)| {
                    let r = Mul::new(point[6]);
                    let raw: [K; 25] = row[..25].try_into().unwrap();
                    let bound = std::array::from_fn::<_, 13, _>(|i| {
                        bind(gate(&raw, 2 * i), gate(&raw, 2 * i + 1), &r)
                    });
                    row.copy_from_slice(bound.as_flattened());
                    lane_terms(&w, &bound, h)
                })
                .reduce(|| [zero(); 2], add),
            8 => shrink::<13, 7>(&mut data, &rows.weights, &w, point[7]),
            9 => shrink::<7, 4>(&mut data, &rows.weights, &w, point[8]),
            10 => shrink::<4, 2>(&mut data, &rows.weights, &w, point[9]),
            _ => unreachable!(),
        };
        let r = gruen_round(tr, std::slice::from_mut(&mut inst), j, &q, g)?;
        point.push(r);
    }
    let r = Mul::new(point[10]);
    // Restore the original logical order before binding copy variables.
    let fill = |start: usize, out: &mut [u128]| {
        let triples = data.as_chunks::<3>().0;
        for (i, row) in out.chunks_exact_mut(3).enumerate() {
            let pos = plan.index(start + i);
            let index = (pos / TILE) * TILE * (STRIDE / 3) + (pos % TILE) * 2;
            row.copy_from_slice(&bind(triples[index], triples[index + 1], &r).map(|x| x.to_raw()));
        }
    };
    let mut batch = ProductBatch::produce(
        3,
        tau.len() - 11,
        vec![inst],
        11,
        std::mem::take(&mut workspace.tables),
        fill,
        0..0,
    );
    nullstar_runtime::pool::give(data);
    drop(span);
    point.extend(batch.prove_rounds(tr, g)?);
    let v = batch.finals();
    let inst = &batch.insts[0];
    if inst.pi * (v[0] * v[1] + v[2]) != inst.claim {
        return Err(Error::Witness("cyclic quadratic: false claim"));
    }
    workspace.weights = rows.weights;
    workspace.tables = batch.into_buffers();
    // ProductBatch may swap the two sides when folding.
    if workspace.tables.1.capacity() > workspace.tables.0.capacity() {
        std::mem::swap(&mut workspace.tables.0, &mut workspace.tables.1);
    }
    Ok((point, [v[0], v[1], v[2]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::{jt, TestRng};
    #[test]
    fn cyclic_sumcheck_matches_literal_tables() {
        let mut rng = TestRng(0xbeef);
        let mut workspace = Scratch::default();
        for used in [0, 1, 5, 8] {
            let plan = Plan::new(8, used, 16);
            let words: Vec<State> = (0..plan.count())
                .map(|_| std::array::from_fn(|_| rng.next_u64()))
                .collect();
            let mut tabs: [Vec<u64>; 3] = std::array::from_fn(|_| vec![0; 128 * 32]);
            for copy in 0..128 {
                let pos = plan.index(copy);
                assert_eq!(plan.index(plan.source(pos)), pos);
                let x = &words[pos];
                for lane in 0..25 {
                    let at = copy * 32 + lane;
                    tabs[0][at] = x[next(lane)];
                    tabs[1][at] = x[second(lane)];
                    tabs[2][at] = x[lane] ^ x[second(lane)];
                }
            }
            let tau = rng.ks(18);
            let claim = eq_table(&tau)
                .iter()
                .enumerate()
                .fold(zero(), |v, (i, &e)| {
                    let w = i / 64;
                    let bit = (tabs[0][w] & tabs[1][w]) ^ tabs[2][w];
                    if bit >> (i % 64) & 1 == 1 {
                        v + e
                    } else {
                        v
                    }
                });
            let mut a = jt::prover(b"cycle");
            let mut b = jt::prover(b"cycle");
            let expected = super::super::packed::prove(&mut a, &tau, tabs, claim).unwrap();
            let got = prove(&mut b, &tau, &words, &plan, &mut workspace, claim, false).unwrap();
            assert_eq!(expected, got);
            assert_eq!(a.narg(), b.narg());
            let mut literal = jt::prover(b"paired");
            let mut fast = jt::prover(b"paired");
            let expected = paired::reference(&mut literal, &tau, &words, &plan, claim).unwrap();
            let got = prove(&mut fast, &tau, &words, &plan, &mut workspace, claim, true).unwrap();
            assert_eq!(got, expected);
            assert_eq!(literal.narg(), fast.narg());
            assert!(prove(
                &mut jt::prover(b"paired"),
                &tau,
                &words,
                &plan,
                &mut workspace,
                claim + one(),
                true,
            )
            .is_err());
            assert!(prove(
                &mut jt::prover(b"cycle"),
                &tau,
                &words,
                &plan,
                &mut workspace,
                claim + one(),
                false,
            )
            .is_err());
        }
    }
}
