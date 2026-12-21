//! Project the first cycle rounds onto the low bits of a block. In a term with
//! cycle point tau, sum over block indices h with weight eq(tau_high, h).
//! All low-coordinate binds commute with this sum. Only the polynomial's
//! products are projected: multiplying two separately projected factors would
//! introduce cross terms. Identical port sequences let us pull the address
//! factor out of the sum and project just the register words and increments.

use super::trace::{mask_of, CellSet, SNAP_BITS, WRITE};
use super::{Layout, Rows, CELLS};
use crate::sparse::{CycleMajor, CycleRows, Segment, EXTRA_CHUNK};
use nullstar_field::simd::{Mul, Wide, V};
use nullstar_polynomial::eq::eq_table;
use nullstar_transcript::{one, zero, K};
use rayon::prelude::*;

type Table<const N: usize> = Vec<[K; N]>;

struct Group<const N: usize> {
    start: usize,
    regs: [[K; N]; CELLS],
    inc: Table<N>,
}

pub(super) struct Prefix<'a, const N: usize> {
    rows: &'a Rows<'a, N>,
    cycle: &'a [&'a [K]],
    /// Cycle point for each term. Several terms may share a cycle point.
    js: [usize; N],
    groups: Vec<Group<N>>,
    /// Per low row and term, the projected sum of address times value, plus
    /// the linear write term. Per pair, d is the projected quadratic coefficient.
    q: Table<N>,
    d: Table<N>,
}

fn sum_tables<const N: usize>(mut a: Table<N>, b: Table<N>) -> Table<N> {
    for (x, y) in a.iter_mut().zip(b) {
        for t in 0..N {
            x[t] += y[t];
        }
    }
    a
}

impl<'a, const N: usize> Prefix<'a, N> {
    pub fn new(rows: &'a Rows<'a, N>, lay: &Layout, cycle: &'a [&'a [K]]) -> Self {
        // Plan numbers both terms and values in first-occurrence order. Their
        // equal counts imply a bijection, hence slot t uses value t.
        let js = std::array::from_fn(|t| {
            let (j, a, q) = lay.terms[t];
            assert!(a == t && q == t);
            j
        });
        Self {
            rows,
            cycle,
            js,
            groups: vec![],
            q: vec![],
            d: vec![],
        }
    }

    fn width(&self) -> usize {
        1 << self.rows.blocks.depth
    }

    /// Walk whole snapshot chunks in each task on the ungrouped path.
    fn tasks(&self) -> impl IndexedParallelIterator<Item = std::ops::Range<usize>> {
        let w = self.width();
        let live = self.rows.trace.tail.div_ceil(w);
        let chunk = crate::chunk_len(live).next_multiple_of((1 << SNAP_BITS) / w);
        (0..live.div_ceil(chunk))
            .into_par_iter()
            .map(move |k| k * chunk..((k + 1) * chunk).min(live))
    }

    fn project(&self, e: &[Vec<K>]) -> Vec<Group<N>> {
        let tr = self.rows.trace;
        let w = self.width();
        self.rows
            .blocks
            .groups
            .par_iter()
            .map(|group| {
                let scale = |h: usize| -> [Mul; N] { std::array::from_fn(|t| Mul::new(e[self.js[t]][h])) };
                let add = |a: &mut [Wide; N], x: u64, m: &[Mul; N]| {
                    if x != 0 {
                        let f = self.rows.mf.fold::<N>(x);
                        for t in 0..N {
                            a[t].madd(&m[t], V::of(f[t]));
                        }
                    }
                };
                let mut regs = [[Wide::zero(); N]; CELLS];
                for &h in group {
                    let m = scale(h);
                    for (a, x) in regs.iter_mut().zip(tr.regs_at(h * w)) {
                        add(a, x, &m);
                    }
                }
                // A full block of unreduced products can exceed L1. Reduce
                // tiles into the final array so it only stores field elements.
                let mut inc = Vec::with_capacity(w);
                const TILE: usize = 128;
                for lo in (0..w).step_by(TILE) {
                    let len = (w - lo).min(TILE);
                    let mut sums = [[Wide::zero(); N]; TILE];
                    for &h in group {
                        let m = scale(h);
                        for (a, &x) in sums.iter_mut().zip(&tr.inc[h * w + lo..h * w + lo + len]) {
                            add(a, x, &m);
                        }
                    }
                    inc.extend(sums[..len].iter().map(|a| a.map(Wide::get)));
                }
                Group {
                    start: group[0] * w,
                    regs: regs.map(|a| a.map(Wide::get)),
                    inc,
                }
            })
            .collect()
    }

    /// At a Boolean cycle reads use the old word and writes use the new word.
    /// Only the even write can change the register file between a pair of cycles.
    fn initial(&mut self, e: &[Vec<K>]) {
        let tr = self.rows.trace;
        let w = self.width();
        let comb = &self.rows.comb;
        let mut ph = crate::Phases::new("register projection");
        self.groups = self.project(e);
        ph.mark("weighted blocks");
        if self.groups.is_empty() {
            let sums = self
                .tasks()
                .map(|range| {
                    let mut state = tr.regs_at(range.start * w).map(|x| self.rows.mf.fold::<N>(x));
                    let mut sums = vec![[Wide::zero(); N]; w + w / 2];
                    let (q, d) = sums.split_at_mut(w);
                    for h in range {
                        let scaled: [[K; 8]; N] = std::array::from_fn(|t| comb[t].map(|x| x * e[self.js[t]][h]));
                        for c in 0..w {
                            let u = h * w + c;
                            let a = tr.ports(u);
                            let col = a[WRITE];
                            for t in 0..N {
                                q[c][t].madd2(V::of(scaled[t][1]), V::of(state[a[0]][t]));
                                q[c][t].madd2(V::of(scaled[t][2]), V::of(state[a[1]][t]));
                            }
                            if tr.inc[u] != 0 {
                                let f = self.rows.mf.fold::<N>(tr.inc[u]);
                                if c & 1 == 0 {
                                    let mask = mask_of(&a, col) ^ mask_of(&tr.ports(u + 1), col);
                                    for t in 0..N {
                                        d[c / 2][t].madd2(V::of(scaled[t][mask]), V::of(f[t]));
                                    }
                                }
                                for t in 0..N {
                                    state[col][t] += f[t];
                                }
                            }
                            for t in 0..N {
                                q[c][t].madd2(V::of(scaled[t][4]), V::of(state[col][t]));
                            }
                        }
                    }
                    sums.into_iter().map(|a| a.map(Wide::get)).collect()
                })
                .reduce_with(sum_tables);
            self.q = sums.unwrap_or_else(|| vec![[zero(); N]; w + w / 2]);
            self.d = self.q.split_off(w);
        } else {
            self.q = self
                .groups
                .par_iter()
                .map(|group| {
                    let mut state = group.regs;
                    let mut q = vec![[zero(); N]; w];
                    for (c, inc) in group.inc.iter().enumerate() {
                        let [a, b, k] = tr.ports(group.start + c);
                        for t in 0..N {
                            q[c][t] = comb[t][1] * state[a][t] + comb[t][2] * state[b][t] + comb[t][4] * (state[k][t] + inc[t]);
                            state[k][t] += inc[t];
                        }
                    }
                    q
                })
                .reduce_with(sum_tables)
                .unwrap();
            self.d = self.differences(&[], e);
        }

        ph.mark("initial products");

        // The last partial block was processed in full. Each remaining block
        // contributes the same constant to every q and zero to every d.
        let live = tr.tail.div_ceil(w);
        if live < tr.len() / w {
            let a = tr.ports(tr.len() - 1);
            let state = tr.regs_at(tr.tail).map(|x| self.rows.mf.fold::<N>(x));
            for t in 0..N {
                let hi = &e[self.js[t]];
                let mass = nullstar_sumcheck::tail::hole_mass(hi, live..hi.len());
                let v = mass * (0..a.len()).fold(zero(), |s, p| s + comb[t][1 << p] * state[a[p]][t]);
                for q in &mut self.q {
                    q[t] += v;
                }
            }
        }
    }

    /// For each pair compute sum_k (A_even + A_odd)(V_even + V_odd).
    /// Starting words cancel. An even write contributes its inclusive prefix
    /// weight to the difference, an odd write its strict suffix weight.
    fn differences(&self, point: &[K], e: &[Vec<K>]) -> Table<N> {
        let tr = self.rows.trace;
        let weights = eq_table(point);
        let b = weights.len();
        let len = self.width() / (2 * b);
        let mut acc = zero();
        let mut factors = vec![zero(); 2 * b];
        for c in 0..b {
            acc += weights[c];
            factors[c] = acc;
            factors[c + b] = one() + acc;
        }
        let ports = self.rows.port_weights(&weights);
        let pair = |start: usize, inc: Option<&[[K; N]]>, ra: &mut [[K; N]; CELLS], delta: &mut [[K; N]; CELLS]| {
            let mut written = CellSet::default();
            for (c, &s) in factors[..2 * b - 1].iter().enumerate() {
                let f = match inc {
                    Some(x) => x[c],
                    None if tr.inc[start + c] == 0 => continue,
                    None => self.rows.mf.fold::<N>(tr.inc[start + c]),
                };
                let col = tr.wa(start + c);
                written.insert(col);
                // Only written columns enter the dot product. Clear their old
                // address sums before accumulating the two halves together.
                ra[col] = [zero(); N];
                let sw = Mul::new(s);
                for t in 0..N {
                    delta[col][t] += sw.mul(V::of(f[t])).get();
                }
            }
            for c in 0..2 * b {
                let wc = &ports[c & (b - 1)];
                for (p, col) in tr.ports(start + c).into_iter().enumerate() {
                    for t in 0..N {
                        ra[col][t] += wc[p][t];
                    }
                }
            }
            let mut dot = [Wide::zero(); N];
            while let Some(col) = written.pop() {
                for t in 0..N {
                    dot[t].madd2(V::of(ra[col][t]), V::of(delta[col][t]));
                }
                delta[col] = [zero(); N];
            }
            dot.map(Wide::get)
        };
        if !self.groups.is_empty() {
            return self
                .groups
                .par_iter()
                .map(|group| {
                    let mut ra = [[zero(); N]; CELLS];
                    let mut delta = [[zero(); N]; CELLS];
                    group
                        .inc
                        .chunks_exact(2 * b)
                        .enumerate()
                        .map(|(m, inc)| pair(group.start + 2 * m * b, Some(inc), &mut ra, &mut delta))
                        .collect()
                })
                .reduce_with(sum_tables)
                .unwrap();
        }
        self.tasks()
            .map(|range| {
                let mut sums = vec![[Wide::zero(); N]; len];
                let mut ra = [[zero(); N]; CELLS];
                let mut delta = [[zero(); N]; CELLS];
                for h in range {
                    let scale: [Mul; N] = std::array::from_fn(|t| Mul::new(e[self.js[t]][h]));
                    for (m, d) in sums.iter_mut().enumerate() {
                        let dot = pair(h * self.width() + 2 * m * b, None, &mut ra, &mut delta);
                        for t in 0..N {
                            d[t].madd(&scale[t], V::of(dot[t]));
                        }
                    }
                }
                sums.into_iter().map(|a| a.map(Wide::get)).collect()
            })
            .reduce_with(sum_tables)
            .unwrap_or_else(|| vec![[zero(); N]; len])
    }
}

impl<const N: usize> CycleRows for Prefix<'_, N> {
    fn eq_start(&self) -> usize {
        self.rows.blocks.depth
    }

    fn message(&mut self, point: &[K], _: &[(usize, usize, usize)], e: &[Vec<K>], _: bool) -> Vec<[K; 3]> {
        if let Some(&r) = point.last() {
            // Interpolate the quadratic from its endpoints and leading coefficient.
            // The same r binds every high block, so this works on their projections.
            for (m, d) in self.d.iter().enumerate() {
                for (t, &quadratic) in d.iter().enumerate() {
                    let a = self.q[2 * m][t];
                    self.q[m][t] = a + r * (a + self.q[2 * m + 1][t] + (one() + r) * quadratic);
                }
            }
            self.q.truncate(self.d.len());
            self.d = self.differences(point, e);
        } else {
            self.initial(e);
        }
        (0..N)
            .map(|t| {
                let low = eq_table(&self.cycle[self.js[t]][point.len() + 1..self.eq_start()]);
                let mut sum = [zero(); 3];
                for (m, &v) in low.iter().enumerate() {
                    sum[0] += v * self.q[2 * m][t];
                    sum[1] += v * self.q[2 * m + 1][t];
                    sum[2] += v * self.d[m][t];
                }
                sum
            })
            .collect()
    }

    fn materialize_then<B: Send>(
        &self,
        point: &[K],
        rows: usize,
        stride: usize,
        after: impl Fn(usize, &Segment) -> B + Sync,
    ) -> (CycleMajor, Vec<B>) {
        self.rows.materialize_then(point, rows, stride, after)
    }

    fn bound_extras(&self) -> Option<Vec<(usize, Vec<K>)>> {
        // Beyond the projection each write term is a dense linear polynomial
        // in the remaining cycles. Fully halted blocks have zero increment.
        let rows = self.rows;
        let stored = rows
            .inc
            .len()
            .max(1)
            .next_multiple_of(EXTRA_CHUNK)
            .min(rows.trace.len() / self.width());
        Some(
            rows.writes
                .iter()
                .map(|&q| {
                    let weight = rows.comb[q][1 << WRITE];
                    let mut extra: Vec<_> = rows.inc.par_iter().map(|v| weight * v.get().expect("live row")[q]).collect();
                    extra.resize(stored, zero());
                    (self.js[q], extra)
                })
                .collect(),
        )
    }
}
