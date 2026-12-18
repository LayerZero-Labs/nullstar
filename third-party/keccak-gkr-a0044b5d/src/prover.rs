// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 4dc0f82a and the two-round fold from 28dcbbcbf.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The layer prover.
//!
//! One layer makes three passes over the bits of the states it reduces to:
//!
//! 1. the product polynomial, before its evaluation point `s` is known;
//! 2. the first sumcheck rounds, over the packs of half a block, as sums of bit-level products;
//! 3. one field element per half block and position, for the rounds that remain.
//!
//! From `s` on, everything stays in the power basis of `s` ([`crate::power`]) until the tables
//! are down to one row.

mod padding;
mod position;
mod products;

use padding::PadSummary;
pub(crate) use position::PositionRounds;

use crate::primitives::multilinear::{eq_table, poly_eval, try_eq_table};
use crate::primitives::packed::{from_limbs, FIELD_BITS, FIELD_WORDS, WORD_BITS};
use crate::F128;
type F128Accumulator = <F128 as jolt_field::WithAccumulator>::Accumulator;
use jolt_field::{Accumulator, Ring, Zero};
use products::{
    Groups, ProductChunk, DIGIT_BITS, PAYLOAD_BITS, PRODUCT_STORAGE_BITS, QUARTER, QUARTER_WORDS,
};

use crate::basis::{carry, PolyEval};
use crate::keccak::{along, BITS, LANES};
use crate::kernels::{
    embed, fold_group, mixed_points, mixed_slot, SkipBlock, SkipWeights, GROUP, MIXED, PACKS, SKIP,
    TERNARY,
};
use crate::parallel::SendPtr;
use crate::power::{add_mul, get, set, Element, PowerField};
use crate::rmfe::PROD_BITS;
use crate::witness::{transpose64_rows, BoundaryView, Extent, Shape, Witness, BLOCK_WORDS};
use crate::{LayerChallenge, ProveError, ProverBackend, RoundEvaluations};

/// The pattern index of a binary assignment.
fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| {
        acc + (b >> k & 1) * 3usize.pow(u32::try_from(k).expect("four variables"))
    })
}

/// The five positions of a row and slice, which `chi` mixes.
#[inline(always)]
pub(crate) fn row_positions(row: usize, z: usize) -> [usize; 5] {
    std::array::from_fn(|x| 64 * (x + 5 * row) + z)
}

#[inline(always)]
pub(crate) fn words(block: &[u64], j: usize) -> &[u64; BLOCK_WORDS] {
    block[j * BLOCK_WORDS..][..BLOCK_WORDS]
        .try_into()
        .expect("eight words")
}

struct LayerInputs {
    point: Vec<F128>,
    weights: Vec<F128>,
    blocks: Vec<F128>,
}

struct Layer<'a> {
    extent: &'a Extent<'a>,
}

/// Words in an embedding multiplied by a field weight.
pub(super) const TABLE_WORDS: usize = FIELD_WORDS + 1;
/// Words in a weighted Skip product, multiplied by its group weight.
const SKIP_SUM_WORDS: usize = TABLE_WORDS + FIELD_WORDS;
/// Words in a product of three field elements before reduction.
const ROUND_SUM_WORDS: usize = 3 * FIELD_WORDS;

/// A table row in the power basis, with words stored in separate position planes.
pub(super) const ROW: usize = FIELD_WORDS * BITS;

impl Layer<'_> {
    fn n_tasks(&self) -> usize {
        self.extent.shape.segments() * self.extent.shape.n_blocks()
    }

    /// Per pack `q` of a block, the coefficients of
    /// `sum over blocks and positions of eq(point[5..], block) * weights[j] * product(q, j)`,
    /// where the product is `ones * u[j] + (ones + u[j + 1]) * u[j + 2]` on embeddings, the
    /// unprojected `chi`.
    ///
    /// Nothing here knows where the polynomials will be evaluated, so each product meets its
    /// weight bit by bit. The position weights are the same in every block, so a block's sum
    /// over positions is grouped by their digits ([`Groups`]); only that sum meets the block's
    /// weight, as field elements.
    #[allow(
        clippy::large_stack_arrays,
        reason = "The fixed product scratch is bounded to one worker and reused across positions."
    )]
    fn pack_products(&self, inputs: &LayerInputs) -> Vec<[F128; PROD_BITS]> {
        let blocks = &inputs.blocks;
        let groups = Groups::new(&inputs.weights);
        let nb = self.extent.shape.n_blocks();
        let segments = self.extent.shape.segments();
        let compact = self.extent.compact_blocks();
        let pad_weights: Vec<F128> = if self.extent.has_padding() {
            (0..segments)
                .map(|segment| {
                    let base = segment * nb;
                    (0..nb)
                        .filter(|&g| self.extent.is_padding_block(g))
                        .fold(F128::zero(), |acc, g| acc + blocks[base + g])
                })
                .collect()
        } else {
            Vec::new()
        };
        let sums = crate::parallel::map_reduce_with_state(
            segments * compact,
            || {
                (
                    vec![[ProductChunk::ZERO; BITS]; PACKS / QUARTER],
                    Box::new([[0u64; QUARTER_WORDS]; FIELD_BITS]),
                    Box::new([ProductChunk::ZERO; 1 << DIGIT_BITS]),
                )
            },
            || vec![F128Accumulator::default(); PAYLOAD_BITS],
            |(payloads, rows, digit_sums), sums, task| {
                let (segment, slot) = (task / compact, task % compact);
                let weight = match self.extent.logical_block(slot) {
                    Some(g) => blocks[segment * nb + g],
                    None => pad_weights[segment],
                };
                if weight == F128::zero() {
                    return;
                }
                let block = self.extent.compact_slice(segment, slot);
                for r in 0..5 {
                    for z in 0..64 {
                        let js = row_positions(r, z);
                        let mut e = [[0u32; PACKS]; 5];
                        for (dst, &j) in e.iter_mut().zip(&js) {
                            *dst = embed(words(block, j));
                        }
                        for x in 0..5 {
                            ProductChunk::products(
                                &e[x],
                                &e[(x + 1) % 5],
                                &e[(x + 2) % 5],
                                |q, chunk| payloads[q][js[x]] = chunk,
                            );
                        }
                    }
                }
                for (payload, quarter) in payloads
                    .iter()
                    .zip(sums.as_chunks_mut::<{ QUARTER_WORDS * WORD_BITS }>().0)
                {
                    groups.add_rows(payload, rows, digit_sums);
                    // Each limb is a 64-row matrix. Transpose all six words together.
                    transpose64_rows(rows.as_mut_slice());
                    for (w, column) in quarter
                        .as_chunks_mut::<WORD_BITS>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        for (t, sum) in column.iter_mut().enumerate() {
                            sum.fmadd(weight, from_limbs(rows[t][w], rows[WORD_BITS + t][w]));
                        }
                    }
                }
            },
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    x.merge(y);
                }
                a
            },
        );
        (0..PACKS)
            .map(|q| std::array::from_fn(|c| sums[PRODUCT_STORAGE_BITS * q + c].reduce()))
            .collect()
    }

    /// The layer's summand at `s`, extended over the packs of a group and summed over the groups:
    /// for every point `p` of `{0, 1, infinity}^SKIP`,
    /// `sum over groups of eq(point[SKIP..], group) * Q(p, group)`.
    ///
    /// A point at infinity in some variable keeps only the product `u[j + 1] * u[j + 2]`, summed
    /// here. Padding blocks have identical instances across all 512 slots, so every mixed-point
    /// extension vanishes and only live blocks are visited. A binary one is a pack, whose sum
    /// `binary` already holds.
    fn skip_sums(
        &self,
        inputs: &LayerInputs,
        field: &PowerField,
        weights: &[Element],
        eval: &PolyEval,
        binary: &[F128; GROUP],
    ) -> Vec<F128> {
        let weights = SkipWeights::new(weights);
        let nb = self.extent.shape.n_blocks();
        let live_blocks = self.extent.live_blocks();
        let tasks = self.extent.shape.segments() * live_blocks;
        let mixed = if tasks == 0 {
            vec![[0u64; SKIP_SUM_WORDS]; MIXED]
        } else {
            crate::parallel::map_reduce_with_state(
                tasks,
                || SkipBlock::new(&weights),
                || vec![[0u64; SKIP_SUM_WORDS]; MIXED],
                |skip, total, task| {
                    let (segment, slot) = (task / live_blocks, task % live_blocks);
                    let g = self.extent.logical_block(slot).expect("live compact block");
                    let row = segment * nb + g;
                    let block = self.extent.compact_slice(segment, slot);
                    skip.run(block);
                    let weight = inputs.blocks[row];
                    let hi = weight * inputs.point[SKIP];
                    for (half, group) in [weight + hi, hi].into_iter().enumerate() {
                        let group = field.encode(group);
                        for (i, total) in total.iter_mut().enumerate() {
                            add_mul(total, &skip.get(mixed_slot(half, i)), &group);
                        }
                    }
                },
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        for (x, y) in x.iter_mut().zip(y) {
                            *x ^= y;
                        }
                    }
                    a
                },
            )
        };
        let mut sums = vec![F128::zero(); TERNARY];
        for (mixed_slot, p) in mixed_points().into_iter().enumerate() {
            sums[p] = eval.eval(&mixed[mixed_slot]);
        }
        for (q, &value) in binary.iter().enumerate() {
            sums[ternary(q)] = value;
        }
        sums
    }

    /// Build both pack-group rows of each block and sum the next rounds while the rows
    /// are in cache. Slots for absent segments hold the zero row; padding blocks share one
    /// precomputed row per segment.
    fn table(
        &self,
        round: &Round,
        rhos: &[F128],
        point: &[F128],
        scratch: &mut Scratch,
    ) -> Result<Option<Tail>, ProveError> {
        let fold: Vec<Element> = eq_table(rhos)
            .iter()
            .map(|&e| round.field.encode(e))
            .collect();
        let fold: [[u64; GROUP]; FIELD_WORDS] =
            std::array::from_fn(|k| std::array::from_fn(|q| fold[q][k]));
        let nb = self.extent.shape.n_blocks();
        scratch.pad = PadSummary::build(self.extent, round, &fold);

        let live_rows = 2 * self.n_tasks();
        scratch.ensure(self.extent.shape)?;
        let (dst, dst_pad, pad) = scratch.initial_table(live_rows);
        round.pass(dst, dst_pad, pad, live_rows, point, |start, rows, pads| {
            if let Some(tag) = PadSummary::uniform_tag(self.extent, start, pads.len()) {
                pads.fill(tag);
                return;
            }
            pads.fill(0);
            for (task, pair) in (start / 2..).zip(rows.as_chunks_mut::<{ 2 * ROW }>().0) {
                let (seg, g) = (task / nb, task % nb);
                if self.extent.is_padding_block(g) {
                    for out in pair.as_chunks_mut::<ROW>().0 {
                        out.copy_from_slice(&pad.rows[seg]);
                    }
                    continue;
                }
                let block = self.extent.block(seg, g);
                fold_block(&round.field, block, &fold, pair);
            }
        })
    }
}

/// Reduce one vector of positions at a time. Both halves share the embedding,
/// and the unreduced partial products need no full-width scratch row.
fn fold_block(
    field: &PowerField,
    block: &[u64],
    weights: &[[u64; GROUP]; FIELD_WORDS],
    pair: &mut [u64; 2 * ROW],
) {
    const TILE: usize = if cfg!(target_arch = "aarch64") { 2 } else { 8 };
    const { assert!(BITS.is_multiple_of(TILE)) }
    for base in (0..BITS).step_by(TILE) {
        let mut wide = [[0u64; TABLE_WORDS * TILE]; 2];
        for j in 0..TILE {
            let e = embed(words(block, base + j));
            for (dst, group) in wide.iter_mut().zip(e.as_chunks::<GROUP>().0) {
                let sum: [u64; TABLE_WORDS] = carry(&fold_group(group, weights));
                for (k, word) in sum.into_iter().enumerate() {
                    dst[k * TILE + j] = word;
                }
            }
        }
        for (out, partial) in pair.as_chunks_mut::<ROW>().0.iter_mut().zip(&wide) {
            let mut reduced = [0u64; FIELD_WORDS * TILE];
            field.reduce_row(&mut reduced, partial, TILE);
            for (plane, values) in out
                .as_chunks_mut::<BITS>()
                .0
                .iter_mut()
                .zip(reduced.as_chunks::<TILE>().0)
            {
                plane[base..base + TILE].copy_from_slice(values);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RoundSums {
    terms: [[u64; ROUND_SUM_WORDS]; 8],
    fourth: [u64; ROUND_SUM_WORDS],
}

impl RoundSums {
    fn merge(mut self, other: Self) -> Self {
        for (dst, src) in self
            .terms
            .iter_mut()
            .chain([&mut self.fourth])
            .zip(other.terms.iter().chain([&other.fourth]))
        {
            for (x, y) in dst.iter_mut().zip(src) {
                *x ^= *y;
            }
        }
        self
    }
}

/// Values of a quadratic at zero, one and infinity.
struct Quadratic {
    zero: F128,
    one: F128,
    infinity: F128,
}

impl Quadratic {
    fn at(&self, rho: F128, curvature: F128) -> F128 {
        self.zero + rho * (self.zero + self.one) + curvature * self.infinity
    }
}

struct Quad {
    zero: Quadratic,
    infinity: Quadratic,
    one: Option<Quadratic>,
}

impl Quad {
    /// After binding the first variable, the two rows A and B each vary linearly
    /// in rho. Their round evaluations F(A), Q(A+B) and F(B) are quadratic in rho.
    fn bind(&self, rho: F128) -> RoundEvaluations {
        let curvature = rho.square() + rho;
        let zero = self.zero.at(rho, curvature);
        let infinity = self.infinity.at(rho, curvature);
        self.one
            .as_ref()
            .map_or(RoundEvaluations::ZeroInfinity { zero, infinity }, |one| {
                RoundEvaluations::Full([zero, infinity, one.at(rho, curvature)])
            })
    }
}

enum Tail {
    Pair(RoundEvaluations),
    First(RoundEvaluations, Quad),
    Second(RoundEvaluations, F128),
}

impl Tail {
    fn evaluations(&self) -> RoundEvaluations {
        match self {
            Self::Pair(values) | Self::First(values, _) | Self::Second(values, _) => *values,
        }
    }
}

/// Per-position coefficients for `F(T) = sum_j (w[j] T[j+1] + c[j]) T[j+2]`.
/// Its homogeneous quadratic part Q uses the same weights and zero constant.
pub(super) struct Round {
    pub(super) field: PowerField,
    eval: PolyEval,
    pub(super) weights: Vec<u64>,
    pub(super) constant: Vec<u64>,
}

impl Round {
    fn new(
        field: PowerField,
        inputs: &LayerInputs,
        polys: &[Element],
        eval: PolyEval,
        kappa: F128,
    ) -> Self {
        let (mut weights, mut constant) = (vec![0u64; ROW], vec![0u64; ROW]);
        for (j, poly) in polys[..BITS].iter().enumerate() {
            set(&mut weights, BITS, j, poly);
            set(
                &mut constant,
                BITS,
                j,
                &field.encode(kappa * (inputs.weights[j] + inputs.weights[along(j, 2)])),
            );
        }
        let weights = field.split_row(&weights, BITS);
        Self {
            field,
            eval,
            weights,
            constant,
        }
    }

    /// Write groups of four rows (two on the last unpaired round). Each worker
    /// accumulates their contributions before another pass reads the table.
    /// Groups whose rows all share one segment's padding tag skip `quad_sums`
    /// and add that segment's precomputed `pad.sums` directly.
    fn pass(
        &self,
        dst: &mut [u64],
        dst_pad: &mut [u8],
        pad: &PadSummary,
        live_rows: usize,
        point: &[F128],
        write: impl Fn(usize, &mut [u64], &mut [u8]) + Sync,
    ) -> Result<Option<Tail>, ProveError> {
        if point.is_empty() {
            write(0, dst, &mut dst_pad[..1]);
            return Ok(None);
        }
        let group = if point.len() == 1 { 2 } else { 4 };
        let eq = try_eq_table(&point[point.len().min(2)..])?;
        let shifted: [_; BITS / 64] = std::array::from_fn(|i| (along(64 * i, 1), along(64 * i, 2)));
        let first_direct = point[0] == F128::zero();
        let second_direct = point.get(1) == Some(&F128::zero());
        assert_eq!(dst.len(), eq.len() * group * ROW);
        dst[live_rows * ROW..].fill(0);
        dst_pad[live_rows..eq.len() * group].fill(0);
        let ptr = SendPtr(dst.as_mut_ptr());
        let pad_ptr = SendPtr(dst_pad.as_mut_ptr());
        let sums = crate::parallel::map_reduce_with_state(
            live_rows.div_ceil(group),
            || (),
            RoundSums::default,
            |(), sums, task| {
                let start = task * group;
                let active = (live_rows - start).min(group);
                // SAFETY: each task owns a disjoint `group`-row slice in `dst`.
                let rows = unsafe { ptr.slice(start * ROW, group * ROW) };
                // SAFETY: each task owns a disjoint `group`-byte slice in `dst_pad`.
                let pads = unsafe { pad_ptr.slice(start, group) };
                write(start, &mut rows[..active * ROW], &mut pads[..active]);
                let weight = self.field.encode(eq[task]);
                self.accumulate_group(
                    sums,
                    rows,
                    pads,
                    pad,
                    group,
                    active,
                    &weight,
                    &shifted,
                    first_direct || second_direct,
                );
            },
            RoundSums::merge,
        );
        Ok(Some(self.finish_pass(
            &sums,
            group,
            point,
            first_direct,
            second_direct,
        )))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Inner per-group accumulation helper extracted from `Round::pass`."
    )]
    fn accumulate_group(
        &self,
        sums: &mut RoundSums,
        rows: &[u64],
        pads: &[u8],
        pad: &PadSummary,
        group: usize,
        active: usize,
        weight: &Element,
        shifted: &[(usize, usize); BITS / 64],
        need_fourth: bool,
    ) {
        if active == group && pads[0] != 0 && pads[1..group].iter().all(|&tag| tag == pads[0]) {
            let f = &pad.sums[(pads[0] - 1) as usize];
            add_mul(&mut sums.terms[0], f, weight);
            add_mul(&mut sums.terms[2], f, weight);
            add_mul(&mut sums.terms[4], f, weight);
            if group == 4 && need_fourth {
                add_mul(&mut sums.fourth, f, weight);
            }
            return;
        }
        let row_refs: [&[u64]; 4] = std::array::from_fn(|i| {
            let slot = i % group;
            let tag = pads[slot];
            if tag != 0 {
                pad.rows[(tag - 1) as usize].as_slice()
            } else {
                &rows[slot * ROW..][..ROW]
            }
        });
        let terms =
            self.field
                .quad_sums(&self.weights, &self.constant, row_refs, BITS, 64, shifted);
        for (sum, term) in sums.terms.iter_mut().zip(&terms) {
            add_mul(sum, term, weight);
        }
        // The first eight terms omit F(R3). Only a direct evaluation at one needs it.
        if group == 4 && need_fourth {
            let term = self.field.row_sum(
                &self.weights,
                &self.constant,
                row_refs[3],
                BITS,
                64,
                shifted,
            );
            add_mul(&mut sums.fourth, &term, weight);
        }
    }

    fn finish_pass(
        &self,
        sums: &RoundSums,
        group: usize,
        point: &[F128],
        first_direct: bool,
        second_direct: bool,
    ) -> Tail {
        let [f0, q01, f2, q23, f1, q02, q13, q0123] = sums.terms.map(|sum| self.eval.eval(&sum));
        if group == 2 {
            return Tail::Pair(if first_direct {
                RoundEvaluations::Full([f0, q01, f1])
            } else {
                RoundEvaluations::ZeroInfinity {
                    zero: f0,
                    infinity: q01,
                }
            });
        }
        let interpolate = |lo: F128, hi: F128| lo + point[1] * (lo + hi);
        let zero = interpolate(f0, f2);
        let infinity = interpolate(q01, q23);
        let f3 = || self.eval.eval(&sums.fourth);
        let first = if first_direct {
            RoundEvaluations::Full([zero, infinity, interpolate(f1, f3())])
        } else {
            RoundEvaluations::ZeroInfinity { zero, infinity }
        };
        Tail::First(
            first,
            Quad {
                zero: Quadratic {
                    zero: f0,
                    one: f1,
                    infinity: q01,
                },
                infinity: Quadratic {
                    zero: q02,
                    one: q13,
                    infinity: q0123,
                },
                one: second_direct.then(|| Quadratic {
                    zero: f2,
                    one: f3(),
                    infinity: q23,
                }),
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Passes source/dest tables alongside compact padding tags."
    )]
    fn fold<const N: usize>(
        &self,
        src: &[u64],
        src_pad: &[u8],
        dst: &mut [u64],
        dst_pad: &mut [u8],
        pad: &PadSummary,
        live_rows: usize,
        weights: [F128; N],
        remaining: &[F128],
    ) -> Result<Option<Tail>, ProveError> {
        let weights = weights.map(|w| self.field.encode(w));
        self.pass(
            dst,
            dst_pad,
            pad,
            live_rows,
            remaining,
            |start, rows, pads| {
                let row_at = |idx: usize| -> &[u64] {
                    let tag = src_pad[idx];
                    if tag != 0 {
                        pad.rows[(tag - 1) as usize].as_slice()
                    } else {
                        &src[idx * ROW..][..ROW]
                    }
                };
                for ((i, out), pad_out) in (start..)
                    .zip(rows.as_chunks_mut::<ROW>().0)
                    .zip(pads.iter_mut())
                {
                    let base = (N + 1) * i;
                    let first = src_pad[base];
                    if first != 0 && src_pad[(base + 1)..=(base + N)].iter().all(|&t| t == first) {
                        *pad_out = first;
                        continue;
                    }
                    *pad_out = 0;
                    let lo = row_at(base);
                    let other =
                        std::array::from_fn::<_, N, _>(|j| (row_at(base + j + 1), &weights[j]));
                    self.field.fold_row(out, lo, other, BITS);
                }
            },
        )
    }
}

/// A pass binds two challenges, except on the final two rows. The smaller
/// destination therefore needs at most a quarter of the initial table, or one row.
struct Scratch {
    src: Vec<u64>,
    dst: Vec<u64>,
    src_pad: Vec<u8>,
    dst_pad: Vec<u8>,
    pad: PadSummary,
    live_rows: usize,
}

impl Scratch {
    fn new(shape: Shape) -> Result<Self, ProveError> {
        let mut scratch = Self {
            src: Vec::new(),
            dst: Vec::new(),
            src_pad: Vec::new(),
            dst_pad: Vec::new(),
            pad: PadSummary::EMPTY,
            live_rows: 0,
        };
        scratch.ensure(shape)?;
        Ok(scratch)
    }

    fn ensure(&mut self, shape: Shape) -> Result<(), ProveError> {
        if !self.src.is_empty() {
            return Ok(());
        }
        let allocate = |rows: usize| {
            let len = rows.checked_mul(ROW).ok_or(ProveError::Memory)?;
            let mut words = Vec::new();
            words
                .try_reserve_exact(len)
                .map_err(|_| ProveError::Memory)?;
            words.resize(len, 0);
            Ok(words)
        };
        let bits = u32::try_from(shape.y_vars() - SKIP).map_err(|_| ProveError::Memory)?;
        let rows = 1_usize.checked_shl(bits).ok_or(ProveError::Memory)?;
        let dst_rows = (rows / 4).max(1);
        let allocate_tags = |len: usize| {
            let mut tags = Vec::new();
            tags.try_reserve_exact(len)
                .map_err(|_| ProveError::Memory)?;
            tags.resize(len, 0);
            Ok(tags)
        };
        let src = allocate(rows)?;
        let dst = allocate(dst_rows)?;
        let src_pad = allocate_tags(rows)?;
        let dst_pad = allocate_tags(dst_rows)?;
        self.src = src;
        self.dst = dst;
        self.src_pad = src_pad;
        self.dst_pad = dst_pad;
        Ok(())
    }

    fn initial_table(&mut self, live_rows: usize) -> (&mut [u64], &mut [u8], &PadSummary) {
        if self.src.len() < self.dst.len() {
            std::mem::swap(&mut self.src, &mut self.dst);
            std::mem::swap(&mut self.src_pad, &mut self.dst_pad);
        }
        self.live_rows = live_rows;
        (&mut self.src, &mut self.src_pad, &self.pad)
    }

    fn fold<const N: usize>(
        &mut self,
        round: &Round,
        weights: [F128; N],
        remaining: &[F128],
    ) -> Result<Option<Tail>, ProveError> {
        let dst_rows = 1usize << remaining.len();
        let dst = &mut self.dst[..ROW * dst_rows];
        let dst_pad = &mut self.dst_pad[..dst_rows];
        // A partially live source group still contributes one destination row.
        self.live_rows = self.live_rows.div_ceil(N + 1);
        let tail = round.fold(
            &self.src,
            &self.src_pad,
            dst,
            dst_pad,
            &self.pad,
            self.live_rows,
            weights,
            remaining,
        )?;
        std::mem::swap(&mut self.src, &mut self.dst);
        std::mem::swap(&mut self.src_pad, &mut self.dst_pad);
        Ok(tail)
    }

    fn final_row(&self) -> &[u64] {
        let tag = self.src_pad[0];
        if tag != 0 {
            &self.pad.rows[(tag - 1) as usize][..ROW]
        } else {
            &self.src[..ROW]
        }
    }

    fn release(&mut self) {
        self.src.clear();
        self.src.shrink_to_fit();
        self.dst.clear();
        self.dst.shrink_to_fit();
        self.src_pad.clear();
        self.src_pad.shrink_to_fit();
        self.dst_pad.clear();
        self.dst_pad.shrink_to_fit();
        self.pad.release();
    }
}

/// The optimized CPU kernels under the common native transcript driver.
pub struct CpuBackend<'a, B> {
    extent: Extent<'a>,
    pub(crate) committed: &'a B,
    scratch: Scratch,
    inputs: Option<LayerInputs>,
    #[cfg(test)]
    pub(crate) splice: Option<(Extent<'a>, usize)>,
    per_pack: Vec<[F128; PROD_BITS]>,
    round: Option<Round>,
    skips: Vec<F128>,
    point: Vec<F128>,
    tail: Option<Tail>,
}

impl<'a, B: BoundaryView> CpuBackend<'a, B> {
    pub(crate) fn new(witness: &'a Witness<B>) -> Result<Self, ProveError> {
        Self::with_extent(witness, Extent::from_committed(witness)?)
    }

    pub(crate) fn with_extent(witness: &'a Witness<B>, extent: Extent<'a>) -> Result<Self, ProveError> {
        Ok(Self {
            scratch: Scratch::new(witness.shape)?,
            extent,
            committed: &witness.committed,
            inputs: None,
            #[cfg(test)]
            splice: None,
            per_pack: Vec::new(),
            round: None,
            skips: Vec::new(),
            point: Vec::new(),
            tail: None,
        })
    }
    /// The computed final state of an instance before the first layer.
    /// Available when the witness has more than one round per segment.
    #[must_use]
    pub fn final_state(&self, instance: usize) -> Option<&[u64; LANES]> {
        self.extent.final_state(instance)
    }
}

impl<B: BoundaryView> ProverBackend for CpuBackend<'_, B> {
    type Error = ProveError;

    fn shape(&self) -> Shape {
        self.extent.shape
    }

    fn middle_words(&mut self, instance: &[F128]) -> Result<Vec<F128>, Self::Error> {
        crate::open::middle_words(self.extent.shape, self.committed, instance)
    }

    fn products(
        &mut self,
        step: usize,
        point: &[F128],
        weights: &[F128],
    ) -> Result<[F128; PROD_BITS], Self::Error> {
        #[cfg(test)]
        if let Some((extent, cut)) = &mut self.splice {
            // Restore the honest walk before advancing across the splice boundary.
            if step != 0 && step <= *cut {
                self.extent.swap_last(extent);
            }
            if step < *cut {
                extent.advance(step, self.committed);
            }
        }
        self.extent.advance(step, self.committed);
        #[cfg(test)]
        if let Some((extent, _)) = self.splice.as_mut().filter(|(_, cut)| step < *cut) {
            self.extent.swap_last(extent);
        }
        self.inputs = Some(LayerInputs {
            point: point.to_vec(),
            weights: weights.to_vec(),
            blocks: try_eq_table(&point[SKIP + 1..])?,
        });
        let inputs = self.inputs.as_ref().ok_or(ProveError::Memory)?;
        self.per_pack = Layer {
            extent: &self.extent,
        }
        .pack_products(inputs);
        let pack_weights = eq_table(&point[..=SKIP]);
        Ok(std::array::from_fn(|coefficient| {
            (0..PACKS).fold(F128::zero(), |sum, pack| {
                sum + pack_weights[pack] * self.per_pack[pack][coefficient]
            })
        }))
    }

    fn prepare_layer(
        &mut self,
        _step: usize,
        challenge: LayerChallenge,
    ) -> Result<(), Self::Error> {
        let s = challenge.value();
        let kappa = challenge.kappa();
        let field = challenge.field;
        let inputs = self.inputs.as_mut().ok_or(ProveError::Memory)?;
        let half = inputs.point[SKIP];
        let binary = std::array::from_fn(|q| {
            let lo = poly_eval(&self.per_pack[q], s);
            lo + half * (lo + poly_eval(&self.per_pack[GROUP + q], s))
        });
        let weights: Vec<Element> = inputs.weights.iter().map(|&w| field.encode(w)).collect();
        let eval = PolyEval::new(s, ROUND_SUM_WORDS * size_of::<u64>());
        self.skips = tracing::info_span!("Skip").in_scope(|| {
            Layer {
                extent: &self.extent,
            }
            .skip_sums(inputs, &field, &weights, &eval, &binary)
        });
        inputs.blocks = Vec::new();
        self.round = Some(Round::new(field, inputs, &weights, eval, kappa));
        self.point.clear();
        self.tail = None;
        Ok(())
    }

    fn round(&mut self, later: &[F128]) -> Result<RoundEvaluations, Self::Error> {
        let bound = self.point.len();
        let inputs = self.inputs.as_ref().ok_or(ProveError::Memory)?;
        if bound < SKIP {
            let equality = eq_table(&later[..SKIP - bound - 1]);
            let mut h = [F128::zero(); 3];
            for (b, &weight) in equality.iter().enumerate() {
                for (degree, sum) in h.iter_mut().enumerate() {
                    *sum += weight * self.skips[degree + 3 * ternary(b)];
                }
            }
            return Ok(RoundEvaluations::Full([h[0], h[2], h[1]]));
        }
        if self.tail.is_none() {
            let round = self.round.as_ref().ok_or(ProveError::Memory)?;
            let states = Layer {
                extent: &self.extent,
            };
            self.tail = tracing::info_span!("Tables").in_scope(|| {
                states.table(
                    round,
                    &self.point,
                    &inputs.point[bound..],
                    &mut self.scratch,
                )
            })?;
        }
        self.tail
            .as_ref()
            .map(Tail::evaluations)
            .ok_or(ProveError::Memory)
    }

    fn bind(&mut self, rho: F128) -> Result<(), Self::Error> {
        let bound = self.point.len();
        let inputs = self.inputs.as_ref().ok_or(ProveError::Memory)?;
        if bound < SKIP {
            self.skips = self
                .skips
                .as_chunks::<3>()
                .0
                .iter()
                .map(|v| v[0] + rho * (v[0] + v[1]) + (rho.square() + rho) * v[2])
                .collect();
        } else {
            let round = self.round.as_ref().ok_or(ProveError::Memory)?;
            let remaining = &inputs.point[bound + 1..];
            self.tail = match self.tail.take().ok_or(ProveError::Memory)? {
                Tail::First(_, quad) => Some(Tail::Second(quad.bind(rho), rho)),
                Tail::Pair(_) => self.scratch.fold(round, [rho], remaining)?,
                Tail::Second(_, first) => {
                    let both = first * rho;
                    self.scratch
                        .fold(round, [first + both, rho + both, both], remaining)?
                }
            };
        }
        self.point.push(rho);
        Ok(())
    }

    fn finish_layer(&mut self) -> Result<Vec<F128>, Self::Error> {
        let round = self.round.as_ref().ok_or(ProveError::Memory)?;
        let table = self.scratch.final_row();
        Ok((0..BITS)
            .map(|j| round.field.to_field(&get(table, BITS, j)))
            .collect())
    }

    fn fold_inputs(&mut self, pack: &[F128]) -> Result<Vec<F128>, Self::Error> {
        self.scratch.release();
        self.extent.slice_inputs(self.committed);
        crate::open::fold_packs(&self.extent, pack)
    }
}
