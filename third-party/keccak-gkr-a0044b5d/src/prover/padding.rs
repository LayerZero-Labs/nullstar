//! Per-segment padding-row summaries shared across identical padding blocks during `table`/`fold`.

use super::{words, Round, ROW, TABLE_WORDS};
use crate::basis::carry;
use crate::keccak::{along, BITS};
use crate::kernels::{embed, fold_group, GROUP};
use crate::primitives::packed::FIELD_WORDS;
use crate::witness::Extent;

pub(super) struct PadSummary {
    pub(super) rows: Vec<Vec<u64>>,
    pub(super) sums: Vec<[u64; 4]>,
}

impl PadSummary {
    pub(super) const EMPTY: Self = Self {
        rows: Vec::new(),
        sums: Vec::new(),
    };

    pub(super) fn build(
        extent: &Extent<'_>,
        round: &Round,
        fold: &[[u64; GROUP]; FIELD_WORDS],
    ) -> Self {
        if !extent.has_padding() {
            return Self::EMPTY;
        }
        let segments = extent.shape.segments();
        let shifted: [_; BITS / 64] = std::array::from_fn(|i| (along(64 * i, 1), along(64 * i, 2)));
        let mut wide = vec![0u64; TABLE_WORDS * BITS];
        let pad_slot = extent.live_blocks();
        let mut rows = Vec::with_capacity(segments);
        let mut sums = Vec::with_capacity(segments);
        for segment in 0..segments {
            let block = extent.compact_slice(segment, pad_slot);
            for j in 0..BITS {
                let e = embed(words(block, j));
                let sum: [u64; TABLE_WORDS] =
                    carry(&fold_group(e[..GROUP].try_into().unwrap(), fold));
                for (k, &word) in sum.iter().enumerate() {
                    wide[k * BITS + j] = word;
                }
            }
            let mut row = vec![0u64; ROW];
            round.field.reduce_row(&mut row, &wide, BITS);
            let f = round
                .field
                .row_sum(&round.weights, &round.constant, &row, BITS, 64, &shifted);
            rows.push(row);
            sums.push(f);
        }
        Self { rows, sums }
    }

    pub(super) fn uniform_tag(extent: &Extent<'_>, start: usize, count: usize) -> Option<u8> {
        if count == 0 || !extent.has_padding() {
            return None;
        }
        let nb = extent.shape.n_blocks();
        let mut first = 0u8;
        for offset in 0..count {
            let block_idx = usize::midpoint(start, offset);
            let (seg, g) = (block_idx / nb, block_idx % nb);
            if !extent.is_padding_block(g) {
                return None;
            }
            let tag = u8::try_from(seg + 1).expect("at most 24 segments");
            if offset == 0 {
                first = tag;
            } else if tag != first {
                return None;
            }
        }
        Some(first)
    }

    pub(super) fn release(&mut self) {
        self.rows.clear();
        self.rows.shrink_to_fit();
        self.sums.clear();
        self.sums.shrink_to_fit();
    }
}
