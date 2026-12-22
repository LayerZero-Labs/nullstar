// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, 1d49da05 and 5bee2b12a.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Committed boundary lanes and the current layer of sliced pre-chi states.
//!
//! A word holds one position of 64 instances, and a block is 512 instances: eight such words
//! per position, laid out position after position. Only every `depth`-th state is committed,
//! as lanes.

use crate::keccak::{linear, BITS, LANES, RC, ROUNDS, STATE_SLOTS};
use crate::parallel::SendPtr;
use crate::round_state::{forward, pre_chi, step_back, State};
use crate::ProveError;
use rayon::prelude::*;
use std::ops::Range;

/// Instances a block holds, and the words one position of a block takes.
pub const BLOCK: usize = 512;
pub const BLOCK_WORDS: usize = 8;
/// Words one block of one state takes.
pub const BLOCK_LEN: usize = BITS * BLOCK_WORDS;

pub(crate) use crate::Shape;

/// One live state per segment and instance. The first layer slices each block in place.
pub(crate) struct Extent<'a> {
    pub(crate) shape: Shape,
    blocks: usize,
    live: &'a [ExtentRange],
    words: Vec<u64>,
    ends_prepared: bool,
}

struct ExtentRange {
    domain: Range<usize>,
    first: usize,
}

impl<'a> Extent<'a> {
    fn word_len(blocks: usize, segments: usize) -> Result<usize, ProveError> {
        segments
            .checked_mul(blocks)
            .and_then(|n| n.checked_mul(BLOCK_LEN))
            .filter(|&n| n <= isize::MAX as usize / size_of::<u64>())
            .ok_or(ProveError::Memory)
    }

    // A single segment with every block present uses ordinary instance order.
    pub(crate) fn from_outputs(
        witness: &'a Witness<impl BoundaryView>,
        outputs: Vec<State>,
    ) -> Result<Self, ProveError> {
        let shape = witness.shape;
        if shape.depth != ROUNDS || outputs.len() != shape.n()
            || witness.live.len() != 1 || witness.live[0].domain != (0..shape.n_blocks())
        {
            return Err(ProveError::InputLength);
        }
        Ok(Self {
            shape,
            blocks: shape.n_blocks(),
            live: &witness.live,
            words: outputs.into_flattened(),
            ends_prepared: true,
        })
    }

    pub(crate) fn from_committed(
        witness: &'a Witness<impl BoundaryView>,
    ) -> Result<Self, ProveError> {
        let shape = witness.shape;
        let live = &witness.live;
        let written = live
            .last()
            .map_or(0, |range| range.first + range.domain.len());
        let blocks = written + usize::from(written < shape.n_blocks());
        let len = Self::word_len(blocks, shape.segments())?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(len)
            .map_err(|_| ProveError::Memory)?;
        let ends_prepared = shape.depth > 1;
        if ends_prepared {
            Self::seed_ends(
                &mut words.spare_capacity_mut()[..len],
                shape,
                live,
                blocks,
                &witness.committed,
                |word, value| {
                    word.write(value);
                },
            );
            // SAFETY: the workers initialized every word before exiting.
            unsafe { words.set_len(len) };
        } else {
            words.resize(len, 0);
        }
        Ok(Self {
            shape,
            blocks,
            live,
            words,
            ends_prepared,
        })
    }

    fn seed_ends<T: Send>(
        words: &mut [T],
        shape: Shape,
        live: &[ExtentRange],
        blocks: usize,
        committed: &impl BoundaryView,
        write: impl Fn(&mut T, u64) + Sync,
    ) {
        let zero = zero_boundaries(shape);
        words
            .par_chunks_exact_mut(BLOCK_LEN)
            .enumerate()
            .for_each(|(task, words)| {
                let (segment, block) = (task / blocks, task % blocks);
                let input = input_block(live, block);
                let slot = (segment + 1).min(shape.segments() - 1);
                for (i, dst) in words.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
                    let state = input.map_or(zero[segment + 1], |input| {
                        let mut state = committed.state(shape, slot, input + i);
                        if segment + 1 == shape.segments() {
                            forward(&mut state, shape.depth * slot..ROUNDS);
                        }
                        state
                    });
                    for (word, value) in dst.iter_mut().zip(state) {
                        write(word, value);
                    }
                }
            });
    }

    fn compact_block(&self, g: usize) -> usize {
        let index = self.live.partition_point(|range| range.domain.end <= g);
        self.live
            .get(index)
            .filter(|range| range.domain.contains(&g))
            .map_or(self.blocks - 1, |range| {
                range.first + g - range.domain.start
            })
    }

    pub(crate) fn block(&self, segment: usize, g: usize) -> &[u64] {
        let block = self.compact_block(g);
        &self.words[(segment * self.blocks + block) * BLOCK_LEN..][..BLOCK_LEN]
    }

    pub(crate) fn live_blocks(&self) -> usize {
        self.live
            .last()
            .map_or(0, |range| range.first + range.domain.len())
    }

    pub(crate) fn has_padding(&self) -> bool {
        self.live_blocks() < self.shape.n_blocks()
    }

    pub(crate) fn compact_blocks(&self) -> usize {
        self.blocks
    }

    pub(crate) fn compact_slice(&self, segment: usize, compact: usize) -> &[u64] {
        &self.words[(segment * self.blocks + compact) * BLOCK_LEN..][..BLOCK_LEN]
    }

    pub(crate) fn logical_block(&self, compact: usize) -> Option<usize> {
        input_block(self.live, compact).map(|instance| instance / BLOCK)
    }

    pub(crate) fn is_padding_block(&self, g: usize) -> bool {
        let index = self.live.partition_point(|range| range.domain.end <= g);
        !self
            .live
            .get(index)
            .is_some_and(|range| range.domain.contains(&g))
    }

    #[cfg(test)]
    pub(crate) fn swap_last(&mut self, other: &mut Self) {
        let start = (self.shape.segments() - 1) * self.blocks * BLOCK_LEN;
        self.words[start..].swap_with_slice(&mut other.words[start..]);
    }

    pub(crate) fn final_state(&self, instance: usize) -> Option<&State> {
        if !self.ends_prepared || instance >= self.shape.n() {
            return None;
        }
        let block = self.compact_block(instance / BLOCK);
        let last = self.shape.segments() - 1;
        let start = (last * self.blocks + block) * BLOCK_LEN;
        self.words[start..][..BLOCK_LEN]
            .as_chunks::<LANES>()
            .0
            .get(instance % BLOCK)
    }

    pub(crate) fn advance(&mut self, step: usize, committed: &impl BoundaryView) {
        let shape = self.shape;
        if shape.depth == 1 {
            self.slice_boundary(committed, |state| pre_chi(&state));
            return;
        }
        let blocks = self.blocks;
        if step == 0 && !self.ends_prepared {
            Self::seed_ends(
                &mut self.words,
                shape,
                self.live,
                blocks,
                committed,
                |word, value| {
                    *word = value;
                },
            );
        }
        self.ends_prepared = false;
        let rows = self.words.par_chunks_exact_mut(BLOCK_LEN).enumerate();
        if step == 0 {
            rows.for_each_init(
                || vec![[0; LANES]; BLOCK],
                |states, (task, rows)| {
                    states.copy_from_slice(rows.as_chunks::<LANES>().0);
                    slice_block(rows, |i, lane| states[i][lane]);
                    step_back(rows, shape.round(task / blocks, step), true);
                },
            );
        } else {
            rows.for_each(|(task, rows)| {
                step_back(rows, shape.round(task / blocks, step), false);
            });
        }
    }

    pub(crate) fn slice_inputs(&mut self, committed: &impl BoundaryView) {
        self.slice_boundary(committed, |state| state);
    }

    fn slice_boundary(
        &mut self,
        committed: &impl BoundaryView,
        map: impl Fn(State) -> State + Sync,
    ) {
        self.ends_prepared = false;
        let shape = self.shape;
        let (live, blocks) = (self.live, self.blocks);
        let zero = zero_boundaries(shape);
        self.words
            .par_chunks_exact_mut(BLOCK_LEN)
            .enumerate()
            .for_each_init(
                || vec![[0; LANES]; BLOCK],
                |states, (task, rows)| {
                    let (segment, block) = (task / blocks, task % blocks);
                    if let Some(input) = input_block(live, block) {
                        for (state, i) in states.iter_mut().zip(input..input + BLOCK) {
                            *state = map(committed.state(shape, segment, i));
                        }
                        slice_block(rows, |i, lane| states[i][lane]);
                    } else {
                        let state = map(zero[segment]);
                        slice_block(rows, |_, lane| state[lane]);
                    }
                },
            );
    }
}

fn input_block(live: &[ExtentRange], block: usize) -> Option<usize> {
    let index = live.partition_point(|range| range.first + range.domain.len() <= block);
    live.get(index)
        .map(|range| (range.domain.start + block - range.first) * BLOCK)
}

pub(crate) fn zero_boundaries(shape: Shape) -> [State; ROUNDS + 1] {
    let mut states = [[0; LANES]; ROUNDS + 1];
    for segment in 0..shape.segments() {
        let mut state = states[segment];
        forward(
            &mut state,
            shape.depth * segment..shape.depth * (segment + 1),
        );
        states[segment + 1] = state;
    }
    states
}

pub(crate) fn slice_block(rows: &mut [u64], word_at: impl Fn(usize, usize) -> u64) {
    for (lane, rows) in rows
        .as_chunks_mut::<{ 64 * BLOCK_WORDS }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let rows = rows.as_chunks_mut::<BLOCK_WORDS>().0;
        for (i, row) in rows.iter_mut().enumerate() {
            *row = std::array::from_fn(|w| word_at(64 * w + i, lane));
        }
        transpose64_rows(rows);
    }
}

/// Committed boundary states prepared before sampling the instance point.
pub struct Witness<B = Vec<u64>> {
    pub(crate) shape: Shape,
    live: Vec<ExtentRange>,
    pub(crate) committed: B,
}

/// Access to a padded boundary table in `slot * shape.n() + instance` order.
pub trait BoundaryView: Sync {
    /// Whether the backing storage covers the padded word count. A view that
    /// supplies implicit padding can accept the count without storing those words.
    fn covers(&self, _words: usize) -> bool {
        true
    }

    /// Sorted, disjoint ranges of instances that may contain nonzero input.
    /// Each range starts on a block boundary. Omitted instances must have
    /// zero input. The default uses the entire domain.
    fn input_ranges(&self) -> Option<&[Range<usize>]> {
        None
    }

    /// Returns the active lanes of a committed boundary, including padding.
    fn state(&self, shape: Shape, segment: usize, instance: usize) -> [u64; LANES] {
        std::array::from_fn(|lane| self.word(shape, STATE_SLOTS * segment + lane, instance))
    }

    /// Returns the word at the given slot and instance, including padding.
    fn word(&self, shape: Shape, slot: usize, instance: usize) -> u64;
}

impl BoundaryView for Vec<u64> {
    fn covers(&self, words: usize) -> bool {
        self.len() >= words
    }

    fn word(&self, shape: Shape, slot: usize, instance: usize) -> u64 {
        self[slot * shape.n() + instance]
    }
}

/// Transpose a 64 by 64 bit matrix: bit `c` of row `r` becomes bit `r` of row `c`.
#[inline]
pub fn transpose64(a: &mut [u64; 64]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VBMI are enabled by this cfg; a exclusively owns
    // all 64 rows read and written by the transpose.
    unsafe {
        x86::transpose64(a);
    }
    #[cfg(target_arch = "aarch64")]
    neon::transpose64(a);
    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        )
    )))]
    transpose64_portable(a);
}

#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512vbmi",
            target_feature = "gfni"
        )
    ))
))]
pub fn transpose64_portable(a: &mut [u64; 64]) {
    transpose64_rows(a.as_chunks_mut::<1>().0);
}

/// Transpose adjacent bit matrices together so each butterfly operates on whole rows.
#[inline]
pub(crate) fn transpose64_rows<const WORDS: usize>(rows: &mut [[u64; WORDS]]) {
    transpose_step::<WORDS, 64, 32, 32>(rows, 0x0000_0000_ffff_ffff);
    transpose_step::<WORDS, 32, 16, 16>(rows, 0x0000_ffff_0000_ffff);
    transpose_step::<WORDS, 16, 8, 8>(rows, 0x00ff_00ff_00ff_00ff);
    transpose_step::<WORDS, 8, 4, 4>(rows, 0x0f0f_0f0f_0f0f_0f0f);
    transpose_step::<WORDS, 4, 2, 2>(rows, 0x3333_3333_3333_3333);
    transpose_step::<WORDS, 2, 1, 1>(rows, 0x5555_5555_5555_5555);
}

#[inline(always)]
fn transpose_step<
    const WORDS: usize,
    const PAIR: usize,
    const SHIFT: usize,
    const SHIFT_I32: i32,
>(
    rows: &mut [[u64; WORDS]],
    mask: u64,
) {
    #[cfg(target_arch = "aarch64")]
    if WORDS.is_multiple_of(2) {
        use core::arch::aarch64::{
            vandq_u64, vdupq_n_u64, veorq_u64, vld1q_u64, vshlq_n_u64, vshrq_n_u64, vst1q_u64,
        };
        // SAFETY: aarch64 has NEON and `WORDS` is even, so `w..w+2` is in bounds.
        #[expect(unsafe_code, reason = "NEON butterfly over even-width rows")]
        unsafe {
            let mask_v = vdupq_n_u64(mask);
            for pair in rows.as_chunks_mut::<PAIR>().0 {
                let (lower, upper) = pair.split_at_mut(SHIFT);
                for (low, high) in lower.iter_mut().zip(upper) {
                    let lp = low.as_mut_ptr();
                    let hp = high.as_mut_ptr();
                    for w in (0..WORDS).step_by(2) {
                        let lo = vld1q_u64(lp.add(w));
                        let hi = vld1q_u64(hp.add(w));
                        let ex = vandq_u64(veorq_u64(vshrq_n_u64::<SHIFT_I32>(lo), hi), mask_v);
                        vst1q_u64(hp.add(w), veorq_u64(hi, ex));
                        vst1q_u64(lp.add(w), veorq_u64(lo, vshlq_n_u64::<SHIFT_I32>(ex)));
                    }
                }
            }
        }
        return;
    }
    for pair in rows.as_chunks_mut::<PAIR>().0 {
        let (lower, upper) = pair.split_at_mut(SHIFT);
        for (low, high) in lower.iter_mut().zip(upper) {
            for (low, high) in low.iter_mut().zip(high) {
                let exchange = ((*low >> SHIFT) ^ *high) & mask;
                *high ^= exchange;
                *low ^= exchange << SHIFT;
            }
        }
    }
}

type Word = [u64; BLOCK_WORDS];

fn xor(a: Word, b: Word) -> Word {
    std::array::from_fn(|i| a[i] ^ b[i])
}

#[expect(
    clippy::needless_range_loop,
    reason = "The loops transpose bit positions and word columns with distinct index roles."
)]
fn block(
    depth: usize,
    load: impl Fn(usize, usize, &mut [u64; 64]),
    mut commit: impl FnMut(usize, usize, &[u64; 64]),
) {
    let last = ROUNDS - depth;
    let mut rows = [0u64; 64];
    if last == 0 {
        for lane in 0..LANES {
            for w in 0..BLOCK_WORDS {
                load(lane, w, &mut rows);
                commit(lane, w, &rows);
            }
        }
        return;
    }
    let mut state = vec![[0u64; BLOCK_WORDS]; BITS];
    let mut u = vec![[0u64; BLOCK_WORDS]; BITS];
    for lane in 0..LANES {
        for w in 0..BLOCK_WORDS {
            load(lane, w, &mut rows);
            commit(lane, w, &rows);
            transpose64(&mut rows);
            for z in 0..64 {
                state[64 * lane + z][w] = rows[z];
            }
        }
    }
    let mut lanes = |m: usize, state: &[Word]| {
        let mut rows = [0u64; 64];
        for lane in 0..LANES {
            for w in 0..BLOCK_WORDS {
                for z in 0..64 {
                    rows[z] = state[64 * lane + z][w];
                }
                transpose64(&mut rows);
                commit(STATE_SLOTS * m + lane, w, &rows);
            }
        }
    };
    for round in 1..=last {
        linear(&state, &mut u, xor);
        for row in 0..5 {
            for x in 0..5 {
                let (a, b, c) = (
                    64 * (x + 5 * row),
                    64 * ((x + 1) % 5 + 5 * row),
                    64 * ((x + 2) % 5 + 5 * row),
                );
                for z in 0..64 {
                    state[a + z] =
                        std::array::from_fn(|i| u[a + z][i] ^ (!u[b + z][i] & u[c + z][i]));
                }
            }
        }
        for z in (0..64).filter(|z| RC[round - 1] >> z & 1 == 1) {
            state[z] = state[z].map(|w| !w);
        }
        if round.is_multiple_of(depth) {
            lanes(round / depth, &state);
        }
    }
}

fn boundary_words(shape: Shape) -> Result<usize, ProveError> {
    1usize
        .checked_shl(u32::try_from(shape.stack_log()).map_err(|_| ProveError::Memory)?)
        .ok_or(ProveError::Memory)
}

impl Witness {
    /// Run every instance, padding with all-zero inputs, and retain the committed
    /// boundary words. Lane `l` after `depth * m` rounds is slot `32 * m + l`,
    /// one word per instance. The honest witness writes zero unused lanes and padded
    /// segments. The reduction does not enforce these zeros; the commitment layer
    /// must constrain them in its layout.
    ///
    /// # Errors
    /// Returns [`ProveError::InputLength`] if the inputs exceed the shape, or
    /// [`ProveError::Memory`] if the boundary table or round extent exceeds host limits.
    pub fn generate(shape: Shape, inputs: &[[u64; LANES]]) -> Result<Self, ProveError> {
        let len = boundary_words(shape)?;
        let n = shape.n();
        if inputs.len() > n {
            return Err(ProveError::InputLength);
        }
        let written = inputs.len().div_ceil(BLOCK);
        let blocks = written + usize::from(written < shape.n_blocks());
        Extent::word_len(blocks, shape.segments())?;
        let mut committed = Vec::new();
        committed
            .try_reserve_exact(len)
            .map_err(|_| ProveError::Memory)?;
        committed.resize(len, 0);
        let column = SendPtr(committed.as_mut_ptr());
        (0..blocks).into_par_iter().for_each(|g| {
            let start = g * BLOCK;
            block(
                shape.depth,
                |lane, w, rows| {
                    for (i, row) in rows.iter_mut().enumerate() {
                        *row = inputs.get(start + 64 * w + i).map_or(0, |x| x[lane]);
                    }
                },
                |slot, w, lanes| {
                    let offset = slot * n + start;
                    // SAFETY: workers own disjoint intervals in every slot. The padding
                    // worker alone owns the suffix of whole padding blocks.
                    unsafe {
                        if g < written {
                            column.slice(offset + 64 * w, 64).copy_from_slice(lanes);
                        } else if w == 0 {
                            column.slice(offset, n - start).fill(lanes[0]);
                        }
                    }
                },
            );
        });
        Ok(Self {
            shape,
            live: (written != 0)
                .then_some(ExtentRange {
                    domain: 0..written,
                    first: 0,
                })
                .into_iter()
                .collect(),
            committed,
        })
    }
}

impl<B: BoundaryView> Witness<B> {
    /// Uses a view over an already padded boundary table. The view must supply
    /// all slots and instances of `shape`, with zero words in unused slots.
    ///
    /// # Errors
    /// Returns [`ProveError::InputLength`] if the backing storage is too short, or
    /// [`ProveError::Memory`] if the padded word count exceeds the host's pointer width.
    pub fn from_boundary(shape: Shape, committed: B) -> Result<Self, ProveError> {
        if !committed.covers(boundary_words(shape)?) {
            return Err(ProveError::InputLength);
        }
        let full = 0..shape.n();
        let mut live = Vec::new();
        let mut first = 0;
        let mut end = 0;
        for range in committed
            .input_ranges()
            .unwrap_or(std::slice::from_ref(&full))
        {
            if range.is_empty()
                || range.start < end
                || range.end > full.end
                || !range.start.is_multiple_of(BLOCK)
            {
                return Err(ProveError::InputLength);
            }
            let domain = range.start / BLOCK..range.end.div_ceil(BLOCK);
            let len = domain.len();
            live.push(ExtentRange { domain, first });
            first += len;
            end = range.end;
        }
        Ok(Self {
            shape,
            live,
            committed,
        })
    }

    /// The validated batch shape.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Boundary words in instance-major-within-slot order: word `slot * n + instance`.
    /// Bit `z` is the binary table entry `Q(instance, slot, z)`. Slots are
    /// `32 * segment + lane`; unused lanes and padded segments are zero.
    #[must_use]
    pub fn committed(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        let n = self.shape.n();
        (0..1 << self.shape.stack_log()).map(move |i| {
            self.committed
                .word(self.shape, i >> self.shape.n_log(), i & (n - 1))
        })
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
mod x86 {
    use core::arch::x86_64::{
        __m512i, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_permutexvar_epi8,
        _mm512_set1_epi64, _mm512_shuffle_i64x2, _mm512_storeu_si512, _mm512_unpackhi_epi64,
        _mm512_unpacklo_epi64,
    };

    /// Byte `8 * b + j` of a group of eight rows gathered: byte `b` of row `7 - j`, so that a
    /// word holds an 8 by 8 block, rows reversed as the affine map reads its matrix.
    const GATHER: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            idx[i] = ((7 - i % 8) * 8 + i / 8) as u8;
            i += 1;
        }
        idx
    };

    /// The register of group `g` after the word transpose: groups 0, 1, 4, 5, 2, 3, 6, 7.
    const ORDER: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

    /// Byte `8 * c + g` of eight output rows: byte `c` of group `g`'s word.
    const SCATTER: [u8; 64] = {
        let mut idx = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            idx[i] = (8 * ORDER[i % 8] + i / 8) as u8;
            i += 1;
        }
        idx
    };

    /// An 8 by 8 grid of 8 by 8 blocks: a block's bytes gathered into a word, its bits
    /// transposed there by an affine map, then the grid transposed, words across registers and
    /// bytes within them.
    #[inline(always)]
    pub unsafe fn transpose64(a: &mut [u64; 64]) {
        // SAFETY: the module is compiled only with AVX-512/GFNI enabled. Every
        // 64-byte access lies in a, GATHER or SCATTER; unaligned intrinsics are used.
        unsafe {
            let unit = _mm512_set1_epi64(0x8040_2010_0804_0201_u64.cast_signed());
            let gather = _mm512_loadu_si512(GATHER.as_ptr().cast());
            // Word `b` of register `g`: the transposed block of rows `8 * g ..` and byte `b`.
            let w: [__m512i; 8] = std::array::from_fn(|g| {
                let rows = _mm512_loadu_si512(a.as_ptr().add(8 * g).cast());
                _mm512_gf2p8affine_epi64_epi8::<0>(unit, _mm512_permutexvar_epi8(gather, rows))
            });
            // Word `b` of every register into register `b`: halves, quarters, then words.
            let mut r = w;
            for g in 0..4 {
                r[g] = _mm512_shuffle_i64x2::<0b01_00_01_00>(w[g], w[g + 4]);
                r[g + 4] = _mm512_shuffle_i64x2::<0b11_10_11_10>(w[g], w[g + 4]);
            }
            let mut q = r;
            for g in [0, 1, 4, 5] {
                q[g] = _mm512_shuffle_i64x2::<0b10_00_10_00>(r[g], r[g + 2]);
                q[g + 2] = _mm512_shuffle_i64x2::<0b11_01_11_01>(r[g], r[g + 2]);
            }
            let scatter = _mm512_loadu_si512(SCATTER.as_ptr().cast());
            for b in (0..8).step_by(2) {
                let (lo, hi) = (
                    _mm512_unpacklo_epi64(q[b], q[b + 1]),
                    _mm512_unpackhi_epi64(q[b], q[b + 1]),
                );
                _mm512_storeu_si512(
                    a.as_mut_ptr().add(8 * b).cast(),
                    _mm512_permutexvar_epi8(scatter, lo),
                );
                _mm512_storeu_si512(
                    a.as_mut_ptr().add(8 * b + 8).cast(),
                    _mm512_permutexvar_epi8(scatter, hi),
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        uint64x2_t, vandq_u64, vcombine_u64, vdupq_n_u64, veorq_u64, vextq_u64, vget_low_u64,
        vld1q_u64, vreinterpretq_u16_u64, vreinterpretq_u32_u64, vreinterpretq_u64_u16,
        vreinterpretq_u64_u32, vreinterpretq_u64_u8, vreinterpretq_u8_u64, vshlq_n_u64,
        vshrq_n_u64, vst1q_u64, vtrn1q_u16, vtrn1q_u32, vtrn1q_u8, vtrn2q_u16, vtrn2q_u32,
        vtrn2q_u8,
    };

    /// The portable form's swaps, two rows to a register: rows `k` and `k + j` exchange the
    /// `j`-bit halves of each `2j`-bit field. For `j` of 8 and more that is a lane transpose of
    /// the two registers at width `j`; below, a masked swap by shifts.
    #[inline(always)]
    pub fn transpose64(a: &mut [u64; 64]) {
        // SAFETY: NEON is available; all loads and stores cover exactly the 64 rows.
        unsafe {
            let mut v: [uint64x2_t; 32] = std::array::from_fn(|i| vld1q_u64(a.as_ptr().add(2 * i)));
            // Registers `i` and `i + d` hold rows `2i, 2i + 1` and `2i + 2d, 2i + 2d + 1`.
            macro_rules! lanes {
                ($d:expr, $trn1:ident, $trn2:ident, $as:ident, $back:ident) => {
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let (x, y) = ($as(v[i]), $as(v[i + $d]));
                        (v[i], v[i + $d]) = ($back($trn1(x, y)), $back($trn2(x, y)));
                    }
                };
            }
            lanes!(
                16,
                vtrn1q_u32,
                vtrn2q_u32,
                vreinterpretq_u32_u64,
                vreinterpretq_u64_u32
            );
            lanes!(
                8,
                vtrn1q_u16,
                vtrn2q_u16,
                vreinterpretq_u16_u64,
                vreinterpretq_u64_u16
            );
            lanes!(
                4,
                vtrn1q_u8,
                vtrn2q_u8,
                vreinterpretq_u8_u64,
                vreinterpretq_u64_u8
            );
            macro_rules! swap {
                ($d:expr, $j:expr, $mask:expr) => {
                    let mask = vdupq_n_u64($mask);
                    for i in (0..32).filter(|i| i & $d == 0) {
                        let t = vandq_u64(veorq_u64(vshrq_n_u64::<$j>(v[i]), v[i + $d]), mask);
                        v[i + $d] = veorq_u64(v[i + $d], t);
                        v[i] = veorq_u64(v[i], vshlq_n_u64::<$j>(t));
                    }
                };
            }
            swap!(2, 4, 0x0f0f_0f0f_0f0f_0f0f);
            swap!(1, 2, 0x3333_3333_3333_3333);
            // Rows `2i` and `2i + 1` share a register: swap its halves to pair them across.
            let mask = vdupq_n_u64(0x5555_5555_5555_5555);
            for x in &mut v {
                let partner = vextq_u64::<1>(*x, *x);
                let t = vandq_u64(veorq_u64(vshrq_n_u64::<1>(*x), partner), mask);
                // Lane 0 is row `k`, taking `t << 1`; lane 1 is row `k + 1`, taking `t`.
                let t = vcombine_u64(vget_low_u64(vshlq_n_u64::<1>(t)), vget_low_u64(t));
                *x = veorq_u64(*x, t);
            }
            for (i, x) in v.iter().enumerate() {
                vst1q_u64(a.as_mut_ptr().add(2 * i), *x);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keccak::{along, iota_bit};
    use crate::primitives::test_rng::Rng;

    #[test]
    fn transpose_matches_the_portable_one() {
        let mut rng = Rng::new(8);
        let a: [u64; 64] = std::array::from_fn(|_| rng.next_u64());
        let (mut fast, mut slow) = (a, a);
        transpose64(&mut fast);
        transpose64_portable(&mut slow);
        assert_eq!(fast, slow);
        for (r, &row) in a.iter().enumerate() {
            for (c, &column) in slow.iter().enumerate() {
                assert_eq!(column >> r & 1, row >> c & 1);
            }
        }
    }

    #[test]
    fn committed_states_follow_the_permutation() {
        let mut rng = Rng::new(9);
        let inputs: Vec<[u64; LANES]> = (0..700)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let shape = Shape::new(10, 8).unwrap();
        let witness = Witness::generate(shape, &inputs).unwrap();
        let committed = &witness.committed;
        let n = shape.n();
        for x in (0..n).step_by(37) {
            let state = inputs.get(x).copied().unwrap_or([0; LANES]);
            for lane in 0..LANES {
                assert_eq!(committed[lane * n + x], state[lane]);
            }
            // The state after 16 rounds, bit by bit.
            let mut bits: Vec<bool> = (0..BITS)
                .map(|j| state[j / 64] >> (j % 64) & 1 == 1)
                .collect();
            for round in 1..=16 {
                let mut u = vec![false; BITS];
                linear(&bits, &mut u, |a, b| a ^ b);
                for j in 0..BITS {
                    bits[j] =
                        u[j] ^ (!u[along(j, 1)] & u[along(j, 2)]) ^ (j < 64 && iota_bit(round, j));
                }
            }
            for lane in 0..LANES {
                let word = (0..64).fold(0u64, |w, z| w | u64::from(bits[64 * lane + z]) << z);
                assert_eq!(
                    committed[(2 * STATE_SLOTS + lane) * n + x],
                    word,
                    "instance {x}"
                );
            }
        }
        assert!(committed[shape.slots() * n..].iter().all(|&w| w == 0));
    }

    #[test]
    fn overflowing_extents_are_rejected_without_allocating() {
        for blocks in [usize::MAX, 1usize << (usize::BITS - 9)] {
            assert_eq!(Extent::word_len(blocks, 2), Err(ProveError::Memory));
        }
    }

    // keep: (c) a gap between live partitions uses the same round states as explicit padding.
    #[test]
    fn extent_shares_padding_between_live_blocks() {
        use crate::prover::CpuBackend;
        use crate::tests::{prove_with_backend, transcript};
        use crate::OutputClaim;

        struct Sparse {
            words: Vec<u64>,
            live: [Range<usize>; 2],
        }

        impl BoundaryView for Sparse {
            fn input_ranges(&self) -> Option<&[Range<usize>]> {
                Some(&self.live)
            }

            fn word(&self, shape: Shape, slot: usize, instance: usize) -> u64 {
                self.words.word(shape, slot, instance)
            }
        }

        let shape = Shape::new(11, 12).unwrap();
        let mut inputs = vec![[0; LANES]; shape.n()];
        inputs[0][0] = 1;
        inputs[2 * BLOCK][0] = 2;
        let dense = Witness::generate(shape, &inputs).unwrap();
        let mut expected = Extent::from_committed(&dense).unwrap();
        let sparse = Witness::from_boundary(
            shape,
            Sparse {
                words: dense.committed.clone(),
                live: [0..1, 2 * BLOCK..2 * BLOCK + 1],
            },
        )
        .unwrap();
        let mut actual = Extent::from_committed(&sparse).unwrap();
        assert_eq!(actual.blocks, 3);
        for step in 0..shape.depth() {
            actual.advance(step, &sparse.committed);
            expected.advance(step, &dense.committed);
            for segment in 0..shape.segments() {
                for block in 0..shape.n_blocks() {
                    assert_eq!(actual.block(segment, block), expected.block(segment, block));
                }
            }
        }
        // Compact padding-block proving matches dense proving bit for bit.
        let mut rng = Rng::new(71);
        let point = rng.ext_vec(shape.n_log());
        let output = OutputClaim::of_inputs(shape, &inputs, point).unwrap();
        let mut dense_backend = CpuBackend::new(&dense).unwrap();
        let mut sparse_backend = CpuBackend::new(&sparse).unwrap();
        let (dense_msgs, dense_claims) = prove_with_backend(
            &mut transcript(&dense, &output),
            &mut dense_backend,
            &output,
        )
        .unwrap();
        let (sparse_msgs, sparse_claims) = prove_with_backend(
            &mut transcript(&dense, &output),
            &mut sparse_backend,
            &output,
        )
        .unwrap();
        assert_eq!(sparse_msgs, dense_msgs);
        assert_eq!(sparse_claims, dense_claims);
    }

    // keep: (e) splice a false suffix at each transition of the last segment.
    #[test]
    fn spliced_intermediate_states_reject_at_every_transition() {
        use crate::prover::CpuBackend;
        use crate::tests::{endpoints_hold, prove_with_backend, setup, transcript};
        use crate::{verify, OutputClaim, VerifierError};
        let (witness, original) = setup(512, 12);
        let shape = witness.shape;
        let alternative_inputs = vec![[0; LANES]; shape.n()];
        let alternative = Witness::generate(shape, &alternative_inputs).unwrap();
        let output = OutputClaim::of_inputs(shape, &alternative_inputs, original.instance).unwrap();
        assert_ne!(output.lanes, original.lanes);
        // Extend a false suffix backwards across every transition in the last segment.
        // At cut 1 only round 24's pre-chi rows differ (the review's exact attack).
        // Cut depth reaches the final transition to the authenticated segment input.
        for cut in 0..=shape.depth() {
            let mut backend = CpuBackend::new(&witness).unwrap();
            backend.splice = Some((Extent::from_committed(&alternative).unwrap(), cut));
            let (messages, claims) =
                prove_with_backend(&mut transcript(&witness, &output), &mut backend, &output)
                    .unwrap();
            assert!(
                endpoints_hold(&witness, &claims),
                "cut {cut}: actual boundary openings"
            );
            let result = verify(
                &mut transcript(&witness, &output),
                shape,
                &output,
                &messages,
            );
            let expected = if cut == shape.depth() {
                VerifierError::KeccakInputOpening
            } else {
                VerifierError::KeccakProduct
            };
            assert_eq!(result, Err(expected), "cut {cut}");
        }
    }
}
