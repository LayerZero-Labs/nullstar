//! Compile the two packed linear forms once per cycle sumcheck.
use super::{transpose64, zero, ByteTables, Circuit, WordAcc, K};

// Once the row challenges are known we only need the weighted B and C
// columns. Combine equal witness coordinates before unpacking any cycles.
pub(super) struct CycleWords {
    tiles: Vec<ProductTile>,
    short: Vec<(Vec<usize>, ByteTables)>,
}

struct Run {
    start: usize,
    len: usize,
    weight: K,
}

// Bound the transpose scratch to 4 KiB even on larger circuits.
const SLOTS: usize = 8;
const BATCH: usize = 8;

struct ProductTile {
    slots: usize,
    copies: Vec<(usize, usize, usize)>,
    products: Vec<(usize, u64, K)>,
}

impl ProductTile {
    fn new(slots: &[Vec<Run>]) -> Self {
        use jolt_algebra::Field;
        let mut copies = Vec::new();
        let mut products = Vec::new();
        for (slot, runs) in slots.iter().enumerate() {
            let mut shift = 0;
            for &Run { start, len, weight } in runs {
                copies.push((slot * 64 + shift, start, len));
                // Keep the bits at their packed positions and undo the
                // resulting x^shift once in the coefficient.
                let mask = (u64::MAX >> (64 - len)) << shift;
                let factor = if shift == 0 {
                    weight
                } else {
                    weight
                        * K::from_raw(1 << shift)
                            .inverse()
                            .expect("nonzero basis word")
                };
                products.push((slot, mask, factor));
                shift += len;
            }
        }
        Self {
            slots: slots.len(),
            copies,
            products,
        }
    }

    fn add(&self, cw: &[u64], out: &mut [K; 64]) {
        let mut words = [0; SLOTS * 64];
        for &(dst, src, len) in &self.copies {
            words[dst..dst + len].copy_from_slice(&cw[src..src + len]);
        }
        for slot in &mut words.as_chunks_mut::<64>().0[..self.slots] {
            transpose64(slot);
        }
        // Keep a few independent cycles in registers while walking the
        // products. Reduce only after the last product in this tile.
        let blocks = words.as_chunks::<BATCH>().0;
        for (i, dst) in out.as_chunks_mut::<BATCH>().0.iter_mut().enumerate() {
            let mut sums = [WordAcc::default(); BATCH];
            for &(slot, mask, factor) in &self.products {
                let batch = &blocks[slot * (64 / BATCH) + i];
                for (acc, &word) in sums.iter_mut().zip(batch) {
                    acc.fmadd_word(factor, word & mask);
                }
            }
            for (value, acc) in dst.iter_mut().zip(sums) {
                *value += acc.reduce();
            }
        }
    }
}

impl CycleWords {
    pub(super) fn new(c: &Circuit, side: usize, weights: &[K], columns: usize) -> Self {
        let mut coeffs = vec![zero(); columns];
        for (row, &weight) in c.f128.iter().zip(weights) {
            for &(z, coefficient) in &row[side] {
                coeffs[z] += weight * K::from_raw(coefficient);
            }
        }
        // In the polynomial basis, w, x*w, ... multiply the bits of a
        // single word by w. Below one byte, use subset sums instead.
        // Both choices evaluate the same linear form.
        let x = K::from_raw(2);
        let mut runs = Vec::new();
        let mut short = Vec::new();
        let mut i = 0;
        while i < columns {
            if coeffs[i] == zero() {
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            while i < columns && i - start < 64 && coeffs[i] == coeffs[i - 1] * x {
                i += 1;
            }
            if i - start < 8 {
                short.extend(start..i);
            } else {
                runs.push(Run {
                    start,
                    len: i - start,
                    weight: coeffs[start],
                });
            }
        }
        // Several disjoint runs can share a single 64x64 transpose.
        runs.sort_unstable_by_key(|run| std::cmp::Reverse(run.len));
        let mut used = Vec::new();
        let mut slots = Vec::<Vec<Run>>::new();
        for run in runs {
            let slot = used
                .iter()
                .position(|&bits| bits + run.len <= 64)
                .unwrap_or_else(|| {
                    used.push(0);
                    slots.push(Vec::new());
                    slots.len() - 1
                });
            used[slot] += run.len;
            slots[slot].push(run);
        }
        let short = short
            .chunks(64)
            .map(|cols| {
                let values: Vec<_> = cols.iter().map(|&z| coeffs[z]).collect();
                (cols.to_vec(), ByteTables::new(&values))
            })
            .collect();
        let tiles = slots.chunks(SLOTS).map(ProductTile::new).collect();
        Self { tiles, short }
    }

    pub(super) fn evaluate(&self, cw: &[u64]) -> [K; 64] {
        let mut out = [zero(); 64];
        for tile in &self.tiles {
            tile.add(cw, &mut out);
        }
        for (columns, tables) in &self.short {
            let mut words = [0; 64];
            for (word, &z) in words.iter_mut().zip(columns) {
                *word = cw[z];
            }
            transpose64(&mut words);
            for (sum, &word) in out.iter_mut().zip(&words) {
                for (tab, byte) in tables.tables.iter().zip(word.to_le_bytes()) {
                    *sum += tab[byte as usize];
                }
            }
        }
        out
    }
}

#[test]
fn products_accumulate_across_tiles() {
    let mut c = Circuit::pair_table();
    let word = |i: usize| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let weights: Vec<_> = (0..=SLOTS)
        .map(|i| K::from_raw((word(i) as u128) << 64 | word(i + 1) as u128))
        .collect();
    for i in 0..weights.len() {
        let b = (0..64).map(|j| (64 * i + j, 1 << j)).collect();
        c.f128.push([vec![], b, vec![]]);
    }
    let cw: Vec<_> = (0..64 * weights.len()).map(word).collect();
    let actual = CycleWords::new(&c, 1, &weights, cw.len()).evaluate(&cw);
    for (t, value) in actual.into_iter().enumerate() {
        let mut expected = zero();
        for (bits, &weight) in cw.chunks_exact(64).zip(&weights) {
            let mut raw = 0;
            for (j, &plane) in bits.iter().enumerate() {
                raw |= ((plane >> t) & 1) << j;
            }
            expected += weight * K::from_raw(raw as u128);
        }
        assert_eq!(value, expected, "cycle {t}");
    }
}
