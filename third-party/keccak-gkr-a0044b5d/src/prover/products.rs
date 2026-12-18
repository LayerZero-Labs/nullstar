//! Bit-packed RMFE product chunks and Four-Russians digit grouping for `pack_products`.

use crate::keccak::BITS;
use crate::kernels::PACKS;
use crate::primitives::packed::{FIELD_BITS, WORD_BITS};
use crate::rmfe::PROD_BITS;
use crate::F128;

/// Bits per grouping digit; byte lookup tables require exactly eight.
pub(super) const DIGIT_BITS: usize = u8::BITS as usize;
/// Digits in one field weight.
const DIGITS: usize = FIELD_BITS / DIGIT_BITS;
/// Byte-aligned storage bits per RMFE product; its highest padding bit is zero.
pub(super) const PRODUCT_STORAGE_BITS: usize = PROD_BITS.next_multiple_of(DIGIT_BITS);
/// Bits in all product packs of a block position.
pub(super) const PAYLOAD_BITS: usize = PRODUCT_STORAGE_BITS * PACKS;
/// Packs processed together, one quarter of a block position (`1600 * 48 B = 76.8 KiB`, fits in 128 KiB L1D).
pub(super) const QUARTER: usize = PACKS / 4;
/// Storage words in one quarter's packed products (`6 u64` = 3 NEON 128-bit registers).
pub(super) const QUARTER_WORDS: usize = PRODUCT_STORAGE_BITS * QUARTER / WORD_BITS;

// The packing equations below require 48-bit products and four packs per three words.
const _: () =
    assert!(PRODUCT_STORAGE_BITS == 48 && DIGIT_BITS == 8 && WORD_BITS.is_multiple_of(DIGIT_BITS));
const _: () = assert!(QUARTER.is_multiple_of(4) && PACKS.is_multiple_of(QUARTER));
const _: () = assert!(BITS * QUARTER_WORDS <= u16::MAX as usize);
const _: () = assert!(size_of::<ProductChunk>() == QUARTER_WORDS * size_of::<u64>());

/// The products of a quarter of a block position's packs, 48 bits each: a block's worth stays in
/// L1D cache while every digit of the weights groups it.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(super) struct ProductChunk(pub(super) [u64; QUARTER_WORDS]);

impl ProductChunk {
    pub(super) const ZERO: Self = Self([0; QUARTER_WORDS]);

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "aes",
        target_endian = "little"
    ))]
    #[inline(always)]
    pub(super) fn products(
        a: &[u32; PACKS],
        b: &[u32; PACKS],
        c: &[u32; PACKS],
        mut write: impl FnMut(usize, Self),
    ) {
        use crate::kernels::neon;
        use core::arch::aarch64::{uint8x16x2_t, vld1q_u8, vqtbl2q_u8, vst1q_u8};

        // Each output vector spans two neighboring pairs of products. Select
        // six bytes per product, dropping the two zero bytes in each lane.
        const INDEX: [[u8; 16]; 3] = {
            let mut index = [[0; 16]; 3];
            let mut i = 0;
            while i < 48 {
                let byte = (i / 6) * 8 + i % 6;
                index[i / 16][i % 16] = (byte - (i / 16) * 16) as u8;
                i += 1;
            }
            index
        };
        const { assert!(QUARTER == 8 && QUARTER_WORDS == 6) }
        for q in 0..PACKS / QUARTER {
            let p = neon::products(
                &a.as_chunks::<QUARTER>().0[q],
                &b.as_chunks::<QUARTER>().0[q],
                &c.as_chunks::<QUARTER>().0[q],
            );
            let mut out = Self::ZERO;
            // SAFETY: three overlapping 32-byte loads cover the 64-byte input,
            // and three disjoint 16-byte stores cover the entire packed chunk.
            unsafe {
                for (i, index) in INDEX.iter().enumerate() {
                    let src = p.as_ptr().cast::<u8>().add(16 * i);
                    let pair = uint8x16x2_t(vld1q_u8(src), vld1q_u8(src.add(16)));
                    let packed = vqtbl2q_u8(pair, vld1q_u8(index.as_ptr()));
                    vst1q_u8(out.0.as_mut_ptr().cast::<u8>().add(16 * i), packed);
                }
            }
            write(q, out);
        }
    }

    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "aes",
        target_endian = "little"
    )))]
    #[inline(always)]
    pub(super) fn products(
        a: &[u32; PACKS],
        b: &[u32; PACKS],
        c: &[u32; PACKS],
        mut write: impl FnMut(usize, Self),
    ) {
        let p = crate::kernels::products(a, b, c);
        for (q, chunk) in p.as_chunks::<QUARTER>().0.iter().enumerate() {
            write(q, Self::pack(chunk));
        }
    }

    #[cfg(any(
        test,
        not(all(
            target_arch = "aarch64",
            target_feature = "aes",
            target_endian = "little"
        ))
    ))]
    /// Product `q` at bits `48 * q ..`: four products to three words.
    #[inline(always)]
    fn pack(products: &[u64; QUARTER]) -> Self {
        let mut out = [0u64; QUARTER_WORDS];
        for (out, p) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(products.as_chunks::<4>().0)
        {
            *out = [
                p[0] | p[1] << 48,
                p[1] >> 16 | p[2] << 32,
                p[2] >> 32 | p[3] << 16,
            ];
        }
        Self(out)
    }

    #[inline(always)]
    fn add(&mut self, other: &Self) {
        for (x, y) in self.0.iter_mut().zip(&other.0) {
            *x ^= y;
        }
    }
}

const BUCKETS: usize = 1 << DIGIT_BITS;
const BATCH: usize = 8;

// Each record starts with the destination bucket followed by word offsets into a quarter.
// Grouping records by length moves the irregular loop bounds out of the block traversal.
#[derive(Default)]
struct Digit {
    initial: [Vec<u16>; BATCH + 1],
    extra: Vec<u16>,
}

impl Digit {
    fn new(weights: &[F128], digit: usize) -> Self {
        let mut starts = [0usize; BUCKETS + 1];
        let values = weights[..BITS]
            .iter()
            .map(|w| usize::from(w.to_raw().to_le_bytes()[digit]));
        for value in values.clone() {
            starts[value] += 1;
        }
        for i in 1..=BUCKETS {
            starts[i] += starts[i - 1];
        }
        let mut order = [0u16; BITS];
        for (p, value) in values.enumerate() {
            starts[value] -= 1;
            order[starts[value]] = (p * QUARTER_WORDS) as u16;
        }
        let mut plan = Self::default();
        for v in 1..BUCKETS {
            let positions = &order[starts[v]..starts[v + 1]];
            let n = positions.len();
            let (extra, head) = positions.split_at(n.saturating_sub(1) / BATCH * BATCH);
            let initial = &mut plan.initial[head.len()];
            initial.push(v as u16);
            initial.extend_from_slice(head);
            for chunk in extra.as_chunks::<BATCH>().0 {
                plan.extra.push(v as u16);
                plan.extra.extend_from_slice(chunk);
            }
        }
        plan
    }

    #[inline(always)]
    fn accumulate<const WIDTH: usize, const UPDATE: bool>(
        &self,
        payloads: &[ProductChunk; BITS],
        sums: &mut [ProductChunk; BUCKETS],
    ) {
        const { assert!(WIDTH >= 2 && WIDTH <= BATCH + 1 && (!UPDATE || WIDTH == BATCH + 1)) }
        let records = if UPDATE {
            &self.extra
        } else {
            &self.initial[WIDTH - 1]
        };
        let base = payloads.as_ptr();
        for record in records.as_chunks::<WIDTH>().0 {
            let (dst, offsets) = record.split_first().unwrap();
            // SAFETY: Digit::new emits one bucket in 1..BUCKETS followed by offsets
            // p * QUARTER_WORDS with p < BITS. ProductChunk has no trailing padding.
            unsafe {
                let sum = sums.get_unchecked_mut(usize::from(*dst));
                let mut acc = if UPDATE { *sum } else { ProductChunk::ZERO };
                for &off in offsets {
                    acc.add(&*base.byte_add(usize::from(off) * size_of::<u64>()));
                }
                *sum = acc;
            }
        }
    }

    fn fill(&self, payloads: &[ProductChunk; BITS], sums: &mut [ProductChunk; BUCKETS]) {
        for &v in &self.initial[0] {
            sums[usize::from(v)] = ProductChunk::ZERO;
        }
        macro_rules! initial {
            ($($n:literal),*) => {
                $(self.accumulate::<{ $n + 1 }, false>(payloads, sums);)*
            };
        }
        initial!(1, 2, 3, 4, 5, 6, 7, 8);
        self.accumulate::<{ BATCH + 1 }, true>(payloads, sums);
    }
}

pub(super) struct Groups([Digit; DIGITS]);

impl Groups {
    pub(super) fn new(weights: &[F128]) -> Self {
        Self(std::array::from_fn(|d| Digit::new(weights, d)))
    }

    /// Row `DIGIT_BITS * d + i` sums the payloads whose weight has that bit set.
    pub(super) fn add_rows(
        &self,
        payloads: &[ProductChunk; BITS],
        rows: &mut [[u64; QUARTER_WORDS]; FIELD_BITS],
        sums: &mut [ProductChunk; BUCKETS],
    ) {
        for (rows, digit) in rows.as_chunks_mut::<DIGIT_BITS>().0.iter_mut().zip(&self.0) {
            digit.fill(payloads, sums);
            rows[6..8].copy_from_slice(&fold_digit::<64>(sums));
            rows[4..6].copy_from_slice(&fold_digit::<16>(sums));
            rows[2..4].copy_from_slice(&fold_digit::<4>(sums));
            rows[..2].copy_from_slice(&fold_digit::<1>(sums));
        }
    }
}

/// Sum both bit marginals before folding the four quarters into the first.
/// Bucket zero may be stale. Only the next bucket zero ever includes it.
#[inline(always)]
fn fold_digit<const N: usize>(sums: &mut [ProductChunk; BUCKETS]) -> [[u64; QUARTER_WORDS]; 2] {
    let (mut low, mut high) = (ProductChunk::ZERO, ProductChunk::ZERO);
    for i in 0..N {
        let mut odd = sums[N + i];
        odd.add(&sums[3 * N + i]);
        low.add(&odd);
        high.add(&sums[2 * N + i]);
        high.add(&sums[3 * N + i]);
        let mut total = sums[i];
        total.add(&odd);
        total.add(&sums[2 * N + i]);
        sums[i] = total;
    }
    [low.0, high.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) vector packing must preserve each coefficient in pack order.
    #[test]
    fn packed_products_match_scalar() {
        let a = std::array::from_fn(|q| (q as u32 * 0x0007_8521) & 0xff_ffff);
        let b = a.map(|x| x ^ 0xa9_1e37);
        let c = a.map(|x| x ^ 0x57_2ec1);
        let p = crate::kernels::products_portable(&a, &b, &c);
        let mut chunks = [ProductChunk::ZERO; PACKS / QUARTER];
        ProductChunk::products(&a, &b, &c, |q, chunk| chunks[q] = chunk);
        for (chunk, values) in chunks.iter().zip(p.as_chunks::<QUARTER>().0) {
            assert_eq!(chunk.0, ProductChunk::pack(values).0);
        }
    }

    // keep: (c) empty, full and multi-batch buckets must replace all prior scratch values.
    #[test]
    fn repeated_digits_match_bit_sums() {
        let payloads = std::array::from_fn(|i| ProductChunk([i as u64 + 1; QUARTER_WORDS]));
        let weights: [F128; BITS] = std::array::from_fn(|i| {
            F128::from_raw(match i {
                0..8 => 1,
                8..25 => 2,
                _ => u128::MAX,
            })
        });
        let mut rows = [[0u64; QUARTER_WORDS]; FIELD_BITS];
        let mut sums = [ProductChunk([u64::MAX; QUARTER_WORDS]); BUCKETS];
        Groups::new(&weights).add_rows(&payloads, &mut rows, &mut sums);
        for (bit, row) in rows.iter().enumerate() {
            let mut expected = ProductChunk::ZERO;
            for (w, p) in weights.iter().zip(&payloads) {
                if w.to_raw() >> bit & 1 == 1 {
                    expected.add(p);
                }
            }
            assert_eq!(*row, expected.0);
        }
    }
}
