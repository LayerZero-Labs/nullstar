//! DL-B's operands normally have two weighted sums per source, one per
//! cycle point. Keep both in vector registers and use the same byte tables
//! for the grid and for the first stored rows.

use super::{Chunk, Form, Layout, Slot, Source};
use nullstar_field::simd::{Mul, Wide, V};
use nullstar_polynomial::eq::{eq_table, ByteTables};
use nullstar_transcript::{zero, K};
use nullstar_witness::Planes;

pub(super) struct Operands {
    pub words: Vec<Word>,
    /// For bit k of a lane, XOR the columns at start + k for these starts.
    /// Irregular forms use the ordinary chunk loader.
    pub runs: Vec<Option<Vec<usize>>>,
}

fn runs(bits: &[Form]) -> Option<Vec<usize>> {
    let first = bits.first()?;
    bits.iter()
        .enumerate()
        .all(|(k, f)| f.len() == first.len() && f.iter().zip(first).all(|(&z, &start)| z == start + k))
        .then(|| first.clone())
}

pub(super) struct Word {
    pub slot: Slot,
    pub outs: [usize; 2],
    // A point claim on just the low bits needs only the first table.
    low_byte: bool,
    tables: Box<[[[V; 2]; 256]; 8]>,
}

impl Word {
    fn new((slot, outs): &Source) -> Self {
        let mut tables = vec![[[V::zero(); 2]; 256]; 8];
        for (c, (_, weights)) in outs.iter().enumerate() {
            for (t, sums) in tables.iter_mut().zip(ByteTables::new(weights).tables) {
                for (row, x) in t.iter_mut().zip(sums) {
                    row[c] = V::of(x);
                }
            }
        }
        Self {
            slot: *slot,
            outs: [outs[0].0, outs[1].0],
            low_byte: outs[1].1.iter().skip(8).all(|&x| x == zero()),
            tables: tables.try_into().unwrap_or_else(|_| unreachable!("eight byte tables")),
        }
    }

    #[inline(always)]
    pub fn sums(&self, word: u64) -> [V; 2] {
        let b = word.to_le_bytes();
        std::array::from_fn(|p| {
            let at = |i: usize| self.tables[i][b[i] as usize][p];
            if p == 1 && self.low_byte {
                return at(0);
            }
            let lo = at(0).add3(at(1), at(2)).add(at(3));
            if word >> 32 == 0 {
                return lo;
            }
            lo.add3(at(4), at(5)).add3(at(6), at(7))
        })
    }
}

impl Operands {
    pub fn new(layout: &Layout, sources: &[Source]) -> Option<Self> {
        if !sources.iter().all(|(s, outs)| s.used != 0 && outs.len() == 2) {
            return None;
        }
        Some(Self {
            words: sources.iter().map(Word::new).collect(),
            runs: layout.lanes.iter().map(|bits| runs(bits)).collect(),
        })
    }

    /// Each row is eight cycles evaluated at the three grid challenges.
    /// For guard byte b this is the subset sum of eq(r, i) over its set bits.
    /// For L and O it is the dot product of the same weights with the eight
    /// per-cycle sums. Even a locally zero guard needs its L values here:
    /// subsequent folds can pair them with nonzero guards in other rows.
    pub fn rows<'a>(&'a self, planes: &'a Planes, layout: &'a Layout, r: &[K], width: usize) -> impl Fn(usize, &mut [u128]) + Sync + 'a {
        assert_eq!(r.len(), 3);
        let weights = eq_table(r);
        let guard = ByteTables::new(&weights).tables.pop().expect("one guard byte");
        let coeff: Vec<_> = weights.into_iter().map(Mul::new).collect();
        move |mut start, mut rows| {
            assert_eq!(rows.len() % width, 0);
            let mut ch = Chunk::new(layout);
            rows.fill(0);
            // Process one source at a time across a chunk to keep its tables
            // hot. Calls for the tail can request just part of a chunk.
            while !rows.is_empty() {
                ch.load(layout, planes, start / 8);
                let first = start % 8;
                let len = (8 - first).min(rows.len() / width);
                let (batch, rest) = rows.split_at_mut(width * len);
                for (k, row) in batch.chunks_exact_mut(width).enumerate() {
                    let u = 8 * (first + k);
                    for (dst, g) in row.iter_mut().zip(&ch.guards) {
                        *dst = guard[(g >> u) as u8 as usize].to_raw();
                    }
                }
                for word in &self.words {
                    let slot = word.slot;
                    let mask = u64::MAX >> (64 - slot.used);
                    let lane = &ch.lanes[slot.lane];
                    for (k, row) in batch.chunks_exact_mut(width).enumerate() {
                        let u = 8 * (first + k);
                        let mut acc = [Wide::zero(); 2];
                        for (&raw, w) in lane[u..u + 8].iter().zip(&coeff) {
                            let x = (raw >> slot.off) & mask;
                            if x != 0 {
                                let v = word.sums(x);
                                acc[0].madd(w, v[0]);
                                acc[1].madd(w, v[1]);
                            }
                        }
                        for (out, a) in word.outs.into_iter().zip(acc) {
                            row[out] ^= a.get().to_raw();
                        }
                    }
                }
                start += len;
                rows = rest;
            }
        }
    }
}

#[cfg(test)]
mod tests;
