// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prover kernels for many copies of the same binary relation.
//! The order at both boundaries is copy-major, low bit first. No circuit
//! layout, challenge or proof data is inferred from the values of the wires.

use crate::BitRow;
use nullstar_polynomial::{bit_sums::BitSums, eq::eq_table_par};
use nullstar_transcript::{zero, K};
use nullstar_witness::transpose64;
use rayon::prelude::*;

/// Transpose one full tile of independent bit vectors into wire masks.
pub(crate) fn pack64(copies: &[impl BitRow]) -> Vec<u64> {
    assert_eq!(copies.len(), 64);
    let mut wires: Vec<u64> = nullstar_runtime::pool::take(copies[0].len() * 64);
    for (wi, tile) in wires.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        for (dst, call) in tile.iter_mut().zip(copies) {
            *dst = call[wi];
        }
        transpose64(tile);
    }
    wires
}

/// Return wire masks to the original copy order and release the scratch.
pub(crate) fn unpack64(mut wires: Vec<u64>, copies: &mut [Vec<u64>]) {
    assert_eq!(copies.len(), 64);
    assert_eq!(wires.len(), copies[0].len() * 64);
    for (wi, tile) in wires.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        transpose64(tile);
        for (call, &word) in copies.iter_mut().zip(tile.iter()) {
            call[wi] = word;
        }
    }
    nullstar_runtime::pool::give(wires);
}

/// Evaluate a row on 64 witnesses with one pass over its sparse wiring. The
/// evaluator sees one u64 per wire, with bit c belonging to copy c.
pub(crate) fn apply_rows(
    calls: &[impl BitRow],
    rows: usize,
    stride: usize,
    evaluate: impl Fn(usize, &[u64]) -> [u64; 3] + Sync,
) -> [Vec<u64>; 3] {
    assert!(calls.len().is_multiple_of(64) && rows <= stride * 64);
    let mut out = std::array::from_fn(|_| vec![0; calls.len() * stride]);
    let [a, b, c] = &mut out;
    a.par_chunks_mut(stride * 64)
        .zip_eq(b.par_chunks_mut(stride * 64))
        .zip_eq(c.par_chunks_mut(stride * 64))
        .zip_eq(calls.par_chunks(64))
        .for_each(|(((a, b), c), copies)| {
            let wires = pack64(copies);
            for start in (0..rows).step_by(64) {
                let mut values = [[0u64; 64]; 3];
                for j in 0..64.min(rows - start) {
                    let v = evaluate(start + j, &wires);
                    for k in 0..3 {
                        values[k][j] = v[k];
                    }
                }
                for (tile, dst) in values.iter_mut().zip([&mut *a, &mut *b, &mut *c]) {
                    transpose64(tile);
                    for (row, &x) in dst.chunks_exact_mut(stride).zip(tile.iter()) {
                        row[start / 64] = x;
                    }
                }
            }
            nullstar_runtime::pool::give(wires);
        });
    out
}

/// Fold a word-aligned interval along the copy dimension. Tiling output
/// coordinates keeps the byte tables hot without a full transposed matrix.
pub(crate) fn fold_bits(calls: &[impl BitRow], start: usize, words: usize, point: &[K]) -> Vec<K> {
    let weights = eq_table_par(point);
    assert_eq!(calls.len(), weights.len());
    let mut out = vec![zero(); words * 64];
    const TILE: usize = 16;
    let sums: Vec<_> = weights.chunks_exact(64).map(BitSums::new).collect();
    out.par_chunks_mut(64 * TILE)
        .enumerate()
        .for_each(|(i, block)| {
            let first = start + TILE * i;
            if calls.len() < 64 {
                for (w, &e) in calls.iter().zip(&weights) {
                    for (col, &word) in block.chunks_exact_mut(64).zip(&w[first..]) {
                        let mut x = word;
                        while x != 0 {
                            col[x.trailing_zeros() as usize] += e;
                            x &= x - 1;
                        }
                    }
                }
                return;
            }
            for (copies, sums) in calls.chunks_exact(64).zip(&sums) {
                for (j, col) in block.chunks_exact_mut(64).enumerate() {
                    let mut masks = std::array::from_fn(|c| copies[c][first + j]);
                    transpose64(&mut masks);
                    for (dst, src) in col
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(masks.as_chunks::<8>().0)
                    {
                        let add = sums.sums_at(0, src);
                        for k in 0..8 {
                            dst[k] += add[k];
                        }
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::TestRng;

    #[test]
    fn copied_wiring_and_folds_match_individual_bits() {
        let mut rng = TestRng(8376);
        for b in [0, 5, 6, 8] {
            let calls: Vec<Vec<u64>> = (0..1 << b)
                .map(|_| (0..21).map(|_| rng.next_u64()).collect())
                .collect();
            let point = rng.ks(b);
            let weights = eq_table_par(&point);
            let got = fold_bits(&calls, 2, 17, &point);
            let bit = |c: usize, j: usize| (calls[c][j / 64] >> (j % 64)) & 1;
            for (i, v) in got.iter().enumerate() {
                let want = (0..calls.len())
                    .filter(|&c| bit(c, 128 + i) == 1)
                    .fold(zero(), |acc, c| acc + weights[c]);
                assert_eq!(*v, want);
            }
            if b >= 6 {
                let [a, y, z] =
                    apply_rows(&calls, 97, 4, |i, w| [!w[i], w[i] ^ w[i + 3], w[i + 7]]);
                for c in 0..calls.len() {
                    for j in 0..256 {
                        let got = [&a, &y, &z].map(|t| t[c * 4 + j / 64] >> (j % 64) & 1);
                        let want = if j < 97 {
                            [1 ^ bit(c, j), bit(c, j) ^ bit(c, j + 3), bit(c, j + 7)]
                        } else {
                            [0; 3]
                        };
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }
}
