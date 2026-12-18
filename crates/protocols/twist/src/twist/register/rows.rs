//! First stored register rows, after the projected rounds. Each row binds a
//! consecutive block of cycles. Entries stay in ascending cell order.

use super::trace::{Blocks, CellSet, Trace, PORTS};
use super::CELLS;
use crate::sparse::{CycleMajor, Meta, MultiFold, Segment, Sink, TailRow};
use nullstar_field::simd::{Mul, Wide, V};
use nullstar_polynomial::eq::{eq_table, eq_table_par};
use nullstar_transcript::{zero, K};
use rayon::prelude::*;

pub(super) struct Rows<'a, const N: usize> {
    pub trace: &'a Trace<'a>,
    pub comb: [[K; 8]; N],
    pub mf: &'a MultiFold,
    /// Each segment fills disjoint rows in parallel. Keep the unweighted
    /// increments for the final openings, including when a gamma is zero.
    pub inc: Vec<std::sync::OnceLock<[K; N]>>,
    pub writes: &'a [usize],
    pub blocks: &'a Blocks,
}

type Addresses<const N: usize> = Vec<(usize, [K; N])>;

impl<const N: usize> Rows<'_, N> {
    /// A port adds its coefficient even when another port selects the same cell.
    /// Only the port sequence determines these slots and the order of the entries.
    fn addresses(&self, row: usize, weights: &[[[K; N]; PORTS]]) -> Addresses<N> {
        let mut ra = [[zero(); N]; CELLS];
        let mut touched = CellSet::default();
        for (c, wc) in weights.iter().enumerate() {
            for (p, col) in self.trace.ports(row * weights.len() + c).into_iter().enumerate() {
                touched.insert(col);
                for t in 0..N {
                    ra[col][t] += wc[p][t];
                }
            }
        }
        let mut out = Vec::with_capacity(touched.len());
        while let Some(col) = touched.pop() {
            out.push((col, ra[col]));
        }
        out
    }

    pub fn port_weights(&self, weights: &[K]) -> Vec<[[K; N]; PORTS]> {
        weights
            .iter()
            .map(|&w| std::array::from_fn(|p| std::array::from_fn(|t| self.comb[t][1 << p] * w)))
            .collect()
    }

    /// Val is the fold of the starting word plus, for each write in the block,
    /// the fold of its increment times the sum of the weights strictly after it.
    /// Keep these products unreduced until emitting the cell.
    fn fill(
        &self,
        regs: &mut [u64; CELLS],
        row: usize,
        weights: &[K],
        suffix: &[Mul],
        addresses: &Addresses<N>,
        out: &mut impl Sink,
    ) {
        let start = row * suffix.len();
        let first = *regs;
        let mut dots = [Wide::zero(); N];
        let mut delta = [[Wide::zero(); N]; CELLS];
        for (c, (&inc, sw)) in self.trace.inc[start..start + suffix.len()].iter().zip(suffix).enumerate() {
            if inc != 0 {
                let col = self.trace.wa(start + c);
                let f = self.mf.fold::<N>(inc);
                for q in 0..N {
                    delta[col][q].madd(sw, V::of(f[q]));
                }
                let w = Mul::new(weights[c]);
                for &q in self.writes {
                    dots[q].madd(&w, V::of(f[q]));
                }
                regs[col] ^= inc;
            }
        }
        if let Some(slot) = self.inc.get(row) {
            slot.set(dots.map(Wide::get)).expect("each live row is filled once");
        }
        for &(col, ra) in addresses {
            let mut val = self.mf.fold::<N>(first[col]);
            for q in 0..N {
                val[q] += delta[col][q].get();
            }
            out.push(
                Meta {
                    prev: first[col],
                    next: regs[col],
                    col: col as u32,
                },
                &ra,
                &val,
            );
        }
    }

    pub fn openings(&self, r: &[K]) -> Vec<K> {
        let eq = eq_table_par(&r[self.blocks.depth..]);
        self.writes
            .iter()
            .map(|&q| {
                self.inc
                    .par_iter()
                    .zip(&eq)
                    .map(|(v, &e)| v.get().expect("live row")[q] * e)
                    .reduce(zero, |a, b| a + b)
            })
            .collect()
    }

    pub fn materialize_then<B: Send>(
        &self,
        point: &[K],
        rows: usize,
        stride: usize,
        after: impl Fn(usize, &Segment) -> B + Sync,
    ) -> (CycleMajor, Vec<B>) {
        let weights = eq_table(point);
        let width = weights.len();
        let ports = self.port_weights(&weights);
        let mut acc = zero();
        let mut suffix = vec![Mul::new(zero()); width];
        for c in (0..width).rev() {
            suffix[c] = Mul::new(acc);
            acc += weights[c];
        }

        let tr = self.trace;
        let from = tr.tail.div_ceil(width);
        let tail = (from < rows).then(|| {
            let regs = tr.regs_at(tr.tail);
            let mut ks = Vec::new();
            let mut meta = Vec::new();
            for (col, ra) in self.addresses(rows - 1, &ports) {
                ks.extend(ra);
                ks.extend(self.mf.fold::<N>(regs[col]));
                meta.push(Meta {
                    prev: regs[col],
                    next: regs[col],
                    col: col as u32,
                });
            }
            TailRow { from, ks, meta }
        });

        // Fully padded rows at the end of a live segment have no group.
        let groups = &self.blocks.groups;
        let mut ids = vec![0; if groups.is_empty() { 0 } else { from }];
        for (id, group) in groups.iter().enumerate() {
            for &h in group {
                ids[h] = id;
            }
        }
        let templates: Vec<_> = groups.par_iter().map(|group| self.addresses(group[0], &ports)).collect();
        let cached = |row: usize| ids.get(row).map(|&id| &templates[id]);
        let count = |row: usize| {
            if let Some(template) = cached(row) {
                return template.len();
            }
            let mut cells = CellSet::default();
            for u in row * width..(row + 1) * width {
                for col in tr.ports(u) {
                    cells.insert(col);
                }
            }
            cells.len()
        };
        CycleMajor::build_with_then(
            rows,
            stride,
            count,
            |row| tr.regs_at(row * width),
            |regs, row, out| {
                let local;
                let addresses = match cached(row) {
                    Some(template) => template,
                    None => {
                        local = self.addresses(row, &ports);
                        &local
                    }
                };
                self.fill(regs, row, &weights, &suffix, addresses, out);
            },
            after,
            tail,
        )
    }
}
