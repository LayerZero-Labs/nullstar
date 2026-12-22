// Adapted from leanEthereum/leanVM, commit 5bd58de304ed6b4525a59ebdcee6a79f19d83dff.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! From the two claims the layers leave to openings of the commitment.
//!
//! A claim weighs every bit of the committed states it speaks of. The commitment holds those
//! bits as lanes, 64 positions to a word, so an opening is the 64 partial evaluations along `z`
//! at one point of the word index, an instance then a slot. A short sumcheck over the slot (and,
//! for a claim whose instance weights are not an `eq`, over the instances of a pack) gets there.
//! The first claim weighs the bits of a word as the word itself does, so its 64 evaluations
//! are only ever needed as the one they add up to: the committed polynomial at that point.

use crate::keccak::STATE_SLOTS;
use jolt_field::{One, Zero};
use rayon::prelude::*;

use crate::primitives::multilinear::{eq_table, poly_eval, try_eq_table};
use crate::{ProveError, F128};
use jolt_field::Accumulator;
type F128Accumulator = <F128 as jolt_field::WithAccumulator>::Accumulator;

use crate::keccak::{BITS, LANES};
use crate::protocol::Claim;
use crate::prover::words;
use crate::witness::{zero_boundaries, BoundaryView, Extent, Shape, BLOCK_WORDS};

/// The weight a claim puts on each `(slot, z)`: its position weights, on the slots of the states
/// it speaks of, scaled by the segment. `first` is the state segment 0 claims, and only the first
/// `count` segments' states are committed.
pub fn slot_weights(shape: Shape, claim: &Claim, first: usize, count: usize) -> Vec<F128> {
    let segments = eq_table(&claim.point[shape.pack_vars()..]);
    let mut out = vec![F128::zero(); 64 << shape.slot_log()];
    for (segment, &weight) in segments.iter().enumerate().take(count) {
        let base = 64 * STATE_SLOTS * (first + segment);
        for j in 0..BITS {
            out[base + j] = weight * claim.weights[j];
        }
    }
    out
}

fn subset_sums(weights: &[F128]) -> Vec<[F128; 256]> {
    weights
        .chunks(8)
        .map(|chunk| {
            let mut t = [F128::zero(); 256];
            for (bit, &w) in chunk.iter().enumerate() {
                for byte in 1usize << bit..2 << bit {
                    t[byte] = t[byte - (1 << bit)] + w;
                }
            }
            t
        })
        .collect()
}

/// Every position of every committed state, at a pack `point`, keeping the sixteen instances
/// of a pack apart: entry `(i + 16 * slot) * 64 + z`.
///
/// The weight of a pack is a product over its index in a run of blocks and the run's own
/// index. The first factor meets the bits as subset sums, a table per pack of a word and block
/// of the run, so only a run's sum is multiplied.
pub(crate) fn fold_packs(extent: &Extent<'_>, point: &[F128]) -> Result<Vec<F128>, ProveError> {
    let shape = extent.shape;
    let run_vars = (point.len() - 5).min(3);
    let (low, runs) = (
        eq_table(&point[..5 + run_vars]),
        try_eq_table(&point[5 + run_vars..])?,
    );
    // Table `4 * block + p`: pack `p + 4 * w` of the run's block, over the eight words `w`.
    let tables: Vec<[F128; 256]> = (0..4 << run_vars)
        .map(|t| {
            subset_sums(
                &(0..8)
                    .map(|w| low[t % 4 + 4 * w + 32 * (t / 4)])
                    .collect::<Vec<_>>(),
            )[0]
        })
        .collect();
    // Precompute the sum of all 32 pack weights for each block position in a run,
    // used when a padding block has all 512 instances set to 1.
    let block_sums: Vec<F128> = (0..1usize << run_vars)
        .map(|block| {
            (0..4).fold(F128::zero(), |acc, p| {
                acc + tables[4 * block + p][usize::from(u8::MAX)]
            })
        })
        .collect();
    // Process one committed lane (64 z-positions) per task, keeping block tables
    // (16 KiB) and the 4 KiB lane slice sequential and L1-resident across each run.
    let mut out = vec![F128::zero(); (16 * 64) << shape.slot_log()];
    let lane_stride = 16 * 64;
    out[..shape.slots() * lane_stride]
        .par_chunks_exact_mut(lane_stride)
        .enumerate()
        .for_each(|(lane, lane_out)| {
            if lane % STATE_SLOTS >= LANES {
                return;
            }
            let segment = lane / STATE_SLOTS;
            let pos_base = 64 * (lane % STATE_SLOTS);
            let pad_bits: [bool; 64] = if extent.has_padding() {
                let pad_slice = extent.compact_slice(segment, extent.live_blocks());
                std::array::from_fn(|z| (words(pad_slice, pos_base + z)[0] & 1) != 0)
            } else {
                [false; 64]
            };
            let mut acc = vec![[F128Accumulator::default(); 16]; 64];
            let mut sums = [[F128::zero(); 16]; 64];
            let mut padding = F128Accumulator::default();
            for (run, &scale) in runs.iter().enumerate() {
                let run_base = run << run_vars;
                let mut pad_scale = F128::zero();
                let mut live = false;
                for block in 0..1 << run_vars {
                    let g = run_base + block;
                    if extent.is_padding_block(g) {
                        pad_scale += block_sums[block];
                        continue;
                    }
                    if !live {
                        sums.fill([F128::zero(); 16]);
                        live = true;
                    }
                    let blk = extent.block(segment, g);
                    let tbl = &tables[4 * block..4 * block + 4];
                    for (z, z_sums) in sums.iter_mut().enumerate() {
                        let w = words(blk, pos_base + z);
                        // Byte `8 * b + t` gathers bit `t` of byte `b` of each word: instance
                        // `8 * (b % 2) + t` of pack `b / 2`, across the eight words.
                        let mut gathered = [0u8; 64];
                        crate::primitives::bits::bit_transpose_64bytes(&bytes_of(w), &mut gathered);
                        for (i, sum) in z_sums.iter_mut().enumerate() {
                            let hi = i / 8;
                            let lo = i % 8;
                            *sum += tbl[0][gathered[8 * hi + lo] as usize]
                                + tbl[1][gathered[8 * (2 + hi) + lo] as usize]
                                + tbl[2][gathered[8 * (4 + hi) + lo] as usize]
                                + tbl[3][gathered[8 * (6 + hi) + lo] as usize];
                        }
                    }
                }
                // All padding blocks use the same lane, independent of the run and instance.
                if pad_scale != F128::zero() {
                    padding.fmadd(scale, pad_scale);
                }
                if !live {
                    continue;
                }
                for (z_acc, z_sums) in acc.iter_mut().zip(&sums) {
                    for (a, &sum) in z_acc.iter_mut().zip(z_sums) {
                        if sum != F128::zero() {
                            a.fmadd(scale, sum);
                        }
                    }
                }
            }
            let padding = padding.reduce();
            for z in 0..64 {
                let offset = if pad_bits[z] { padding } else { F128::zero() };
                for i in 0..16 {
                    lane_out[i * 64 + z] = acc[z][i].reduce() + offset;
                }
            }
        });
    Ok(out)
}

fn bytes_of(words: &[u64; BLOCK_WORDS]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (word, out) in words.iter().zip(bytes.as_chunks_mut::<8>().0) {
        *out = word.to_le_bytes();
    }
    bytes
}

/// The sum over rows of the two tables' dot product: its round values at `0` and infinity.
fn round_values(a: &[F128], b: &[F128], width: usize) -> (F128, F128) {
    let mut zero = F128Accumulator::default();
    let mut infinity = F128Accumulator::default();
    for (a, b) in a.chunks_exact(2 * width).zip(b.chunks_exact(2 * width)) {
        for j in 0..width {
            zero.fmadd(a[j], b[j]);
            infinity.fmadd(a[j] + a[width + j], b[j] + b[width + j]);
        }
    }
    (zero.reduce(), infinity.reduce())
}

fn fold(table: &mut Vec<F128>, width: usize, rho: F128) {
    if width == 1 {
        for i in 0..table.len() / 2 {
            let a = table[2 * i];
            table[i] = a + rho * (a + table[2 * i + 1]);
        }
    } else {
        for start in (0..table.len()).step_by(2 * width) {
            let (lo, hi) = table[start..start + 2 * width].split_at_mut(width);
            for (a, &b) in lo.iter_mut().zip(hi.iter()) {
                *a += rho * (*a + b);
            }
            table.copy_within(start..start + width, start / 2);
        }
    }
    table.truncate(table.len() / 2);
}

pub(crate) struct OpeningRounds {
    pub(crate) a: Vec<F128>,
    pub(crate) b: Vec<F128>,
    pub(crate) point: Vec<F128>,
    width: usize,
    scale: F128,
    value: F128,
}

impl OpeningRounds {
    pub(crate) fn new(a: Vec<F128>, b: Vec<F128>, width: usize, scale: F128, value: F128) -> Self {
        Self {
            a,
            b,
            point: Vec::new(),
            width,
            scale,
            value,
        }
    }

    pub(crate) fn coefficients(&self) -> [F128; 3] {
        let (zero, infinity) = round_values(&self.a, &self.b, self.width);
        let (zero, infinity) = (self.scale * zero, self.scale * infinity);
        [zero, self.value + infinity, infinity]
    }

    pub(crate) fn bind(&mut self, rho: F128, coefficients: &[F128]) {
        self.value = poly_eval(coefficients, rho);
        self.point.push(rho);
        fold(&mut self.a, self.width, rho);
        fold(&mut self.b, self.width, rho);
    }

    pub(crate) fn value(&self) -> F128 {
        self.value
    }
}
/// Every padded committed lane as a word evaluated at the instance point.
pub(crate) fn middle_words(
    shape: Shape,
    committed: &impl BoundaryView,
    instance: &[F128],
) -> Result<Vec<F128>, ProveError> {
    let n = shape.n();
    let eq = try_eq_table(instance)?;
    assert_eq!(n, eq.len());
    let sparse = committed.input_ranges().map(|ranges| {
        let mut live_eq = F128::zero();
        for range in ranges {
            for &w in &eq[range.clone()] {
                live_eq += w;
            }
        }
        (ranges, zero_boundaries(shape), F128::one() + live_eq)
    });
    let mut words = (0..shape.slots())
        .into_par_iter()
        .map(|slot| {
            let lane = slot % STATE_SLOTS;
            if lane >= LANES {
                return F128::zero();
            }
            if let Some((ranges, ref zero, pad_eq)) = sparse {
                let mut acc = F128Accumulator::default();
                for range in ranges {
                    for (i, &weight) in (range.start..range.end).zip(&eq[range.clone()]) {
                        let word = committed.word(shape, slot, i);
                        if word != 0 {
                            acc.fmadd(weight, F128::from_raw(u128::from(word)));
                        }
                    }
                }
                let pad_word = zero[slot / STATE_SLOTS][lane];
                if pad_word != 0 && pad_eq != F128::zero() {
                    acc.fmadd(pad_eq, F128::from_raw(u128::from(pad_word)));
                }
                return acc.reduce();
            }
            eq.iter()
                .enumerate()
                .fold(F128Accumulator::default(), |mut acc, (i, &weight)| {
                    let word = committed.word(shape, slot, i);
                    if word != 0 {
                        acc.fmadd(weight, F128::from_raw(u128::from(word)));
                    }
                    acc
                })
                .reduce()
        })
        .collect::<Vec<_>>();
    words.resize(1 << shape.slot_log(), F128::zero());
    Ok(words)
}

pub(crate) fn input_pack_rounds(
    shape: Shape,
    claim: &Claim,
    folded: &[F128],
    weights: &[F128],
) -> OpeningRounds {
    let per_instance: Vec<F128> = (0..16)
        .map(|i| {
            let mut sum = F128Accumulator::default();
            for slot in 0..1usize << shape.slot_log() {
                let values = &folded[(i + 16 * slot) * 64..][..64];
                for (&value, &weight) in values.iter().zip(&weights[slot * 64..][..64]) {
                    sum.fmadd(value, weight);
                }
            }
            sum.reduce()
        })
        .collect();
    OpeningRounds::new(per_instance, claim.mu.to_vec(), 1, F128::one(), claim.value)
}

pub(crate) fn input_slot_rounds(
    shape: Shape,
    folded: &[F128],
    weights: Vec<F128>,
    low: &OpeningRounds,
) -> OpeningRounds {
    let mut at_instance = vec![F128::zero(); 64 << shape.slot_log()];
    let low_eq = eq_table(&low.point);
    for (slot, out) in at_instance.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        for (j, tile) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut sums = [F128Accumulator::default(); 4];
            for (i, &weight) in low_eq.iter().enumerate() {
                let start = (i + 16 * slot) * 64 + j * 4;
                for (sum, &value) in sums.iter_mut().zip(&folded[start..start + 4]) {
                    sum.fmadd(weight, value);
                }
            }
            *tile = sums.map(Accumulator::reduce);
        }
    }
    OpeningRounds::new(at_instance, weights, 64, low.b[0], low.value())
}
