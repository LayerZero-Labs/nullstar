// Adapted from leanEthereum/leanVM at 5bd58de3; includes 8216589d, dd51f0f5.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The bit-level kernels of the layer prover, over one block position at a time: the 32 packs of
//! one bit position of one block.
//!
//! Each has a portable form, an AVX-512 one (AVX-512BW, VPCLMULQDQ, GFNI) and a NEON one (PMULL),
//! which agree bit for bit. On x86 with AVX2 and GFNI, Skip computes the whole block on byte residues.

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
use crate::primitives::packed::gf2_64::mul_wide;

use crate::primitives::packed::FIELD_WORDS;
use crate::rmfe::RMFE;
use crate::witness::BLOCK_WORDS;

/// Packs in a block position.
pub const PACKS: usize = 2 * GROUP;
/// Packs the bit-level rounds fold together: half a block.
pub const GROUP: usize = 1 << SKIP;
/// Variables indexing the packs of a group.
pub const SKIP: usize = 4;
/// Points of `{0, 1, infinity}^SKIP`, and those of them with a coordinate at infinity.
pub const TERNARY: usize = 3usize.pow(4);
pub const MIXED: usize = TERNARY - GROUP;
/// The mixed points of a block position's two groups, rounded up to whole vectors.
pub const MIXED_PADDED: usize = (2 * MIXED).next_multiple_of(8);
/// Lanes in each vector of values on the low two Boolean variables.
const VECTOR_LANES: usize = 4;
/// New high-variable vectors, beyond the four Boolean assignments.
const NEW_VECTORS: usize = HIGH.len() - VECTOR_LANES;
/// Start of the low-variable mixed points after the new vectors' Boolean points.
pub(crate) const LOW_AT: usize = VECTOR_LANES * NEW_VECTORS;
/// Start of each high-variable vector's sum over all four low-variable lanes.
pub(crate) const SUMS_AT: usize = LOW_AT + VECTOR_LANES * HIGH.len();
/// Whole-vector outputs per group; the remaining lane sums share a final vector.
const VECTOR_OUTPUTS: usize = MIXED - 1;
/// Start of the last output of each group.
const LAST_AT: usize = 2 * VECTOR_OUTPUTS;
// The extension equations are fixed to four variables, split two by two.
const _: () = assert!(SKIP == 4 && SUMS_AT + HIGH.len() == MIXED);
const _: () = assert!(VECTOR_OUTPUTS.is_multiple_of(VECTOR_LANES) && LAST_AT + 2 <= MIXED_PADDED);

/// The points of `{0, 1, infinity}^2` of the high two variables, with infinity as 2, in the
/// order [`extend_group`] builds their values: the four binary points, then the mixed ones.
const HIGH: [(usize, usize); 9] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (2, 1),
    (0, 2),
    (1, 2),
    (2, 2),
];
/// The mixed points of the low two variables, in the order their values fill a vector.
const LOW_MIXED: [(usize, usize); 4] = [(2, 0), (2, 1), (0, 2), (1, 2)];

/// The mixed slot of output `i` of group `half` of a block position: each group's first 64 outputs
/// are whole vectors, and their last outputs share a pair of slots.
#[inline(always)]
pub const fn mixed_slot(half: usize, i: usize) -> usize {
    if i < VECTOR_OUTPUTS {
        VECTOR_OUTPUTS * half + i
    } else {
        LAST_AT + half
    }
}

/// Extend one group's values on the binary cube to the mixed points of `{0, 1, infinity}^SKIP`:
/// along each variable, the value at infinity is the sum of the two others.
///
/// The values are four vectors of four, the high two variables across the vectors and the low
/// two within them. Across, there are nine vectors, five of them new. Within each of the nine,
/// the low variables have five mixed points: four filling a vector, and the sum of all four
/// lanes. The outputs are the new vectors' binary points, every vector's four low mixed points,
/// then every vector's lane sum; [`mixed_points`] names each by its ternary digits.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
pub fn extend_group(v: &[u32; GROUP]) -> [u32; MIXED] {
    let q = |k: usize| -> [u32; 4] { v[4 * k..][..4].try_into().unwrap() };
    let x = |a: [u32; 4], b: [u32; 4]| -> [u32; 4] { std::array::from_fn(|l| a[l] ^ b[l]) };
    let (w4, w5) = (x(q(0), q(1)), x(q(2), q(3)));
    let w = [
        q(0),
        q(1),
        q(2),
        q(3),
        w4,
        w5,
        x(q(0), q(2)),
        x(q(1), q(3)),
        x(w4, w5),
    ];
    let mut out = [0u32; MIXED];
    for (k, w) in w[4..].iter().enumerate() {
        out[4 * k..][..4].copy_from_slice(w);
    }
    for (k, w) in w.iter().enumerate() {
        out[LOW_AT + VECTOR_LANES * k..][..4].copy_from_slice(&[
            w[0] ^ w[1],
            w[2] ^ w[3],
            w[0] ^ w[2],
            w[1] ^ w[3],
        ]);
        out[SUMS_AT + k] = w[0] ^ w[1] ^ w[2] ^ w[3];
    }
    out
}

/// The ternary index of each output of [`extend_group`]: variable `k`'s point is its `k`-th
/// digit, with infinity as 2.
pub fn mixed_points() -> [usize; MIXED] {
    let index = |(c0, c1): (usize, usize), (c2, c3): (usize, usize)| c0 + 3 * c1 + 9 * c2 + 27 * c3;
    std::array::from_fn(|i| match i {
        0..LOW_AT => index(((i % 4) & 1, (i % 4) >> 1), HIGH[4 + i / 4]),
        LOW_AT..SUMS_AT => index(LOW_MIXED[(i - LOW_AT) % 4], HIGH[(i - LOW_AT) / 4]),
        _ => index((2, 2), HIGH[i - SUMS_AT]),
    })
}

/// Both groups of a block position, at their [`mixed_slot`]s.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
pub fn extend(packs: &[u32; PACKS], out: &mut [u32; MIXED_PADDED]) {
    for half in 0..2 {
        let e = extend_group(packs[GROUP * half..][..GROUP].try_into().unwrap());
        for (i, &e) in e.iter().enumerate() {
            out[mixed_slot(half, i)] = e;
        }
    }
}

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "gfni"
    ))
))]
/// [`extend`] of [`embed`].
#[inline(always)]
pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    neon::embed_extend(words, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    extend(&embed(words), out);
}

/// The 32 packs of a block position, embedded.
#[inline(always)]
pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::embed(words)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        neon::embed(words)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    embed_portable(words)
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn embed_portable(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
    std::array::from_fn(|q| RMFE.embed((words[q / 4] >> (16 * (q % 4))) as u16))
}

#[cfg(any(
    test,
    not(all(
        target_arch = "aarch64",
        target_feature = "aes",
        target_endian = "little"
    ))
))]
/// The unprojected `chi` of 32 packs: `ones * (a + c) + b * c`.
#[inline(always)]
pub fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::products(a, b, c)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        neon::products(a, b, c)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    products_portable(a, b, c)
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn products_portable(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
    let ones = u64::from(RMFE.ones);
    std::array::from_fn(|q| {
        (mul_wide(ones, u64::from(a[q] ^ c[q])) ^ mul_wide(u64::from(b[q]), u64::from(c[q]))) as u64
    })
}

// Block-level Skip dispatch adapted from leanEthereum/leanVM ce8ec4ff9 and 1e674918a.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni"
))]
pub(crate) use crate::skip_gfni::{SkipBlock, SkipWeights};
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "gfni"
)))]
pub(crate) use skip_words::{SkipBlock, SkipWeights};

#[cfg(any(
    test,
    not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "gfni"
    ))
))]
mod skip_words {
    use super::{embed_extend, FIELD_WORDS, MIXED_PADDED};
    use crate::basis::carry;
    #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
    use crate::primitives::packed::gf2_64::mul_wide;
    use crate::prover::{row_positions, words};
    use crate::witness::BLOCK_WORDS;

    /// One partial polynomial product per word of the position weight and mixed slot,
    /// stored contiguously per slot so NEON loads and stores stay linear.
    #[repr(C, align(64))]
    pub(super) struct SkipAcc(pub(super) [[u128; MIXED_PADDED]; FIELD_WORDS]);

    pub(crate) struct SkipBlock<'a> {
        acc: SkipAcc,
        weights: &'a [[u64; FIELD_WORDS]],
    }

    impl SkipAcc {
        pub(super) const ZERO: Self = Self([[0; MIXED_PADDED]; FIELD_WORDS]);
    }

    pub(crate) struct SkipWeights<'a>(&'a [[u64; FIELD_WORDS]]);

    impl<'a> SkipWeights<'a> {
        pub(crate) fn new(weights: &'a [[u64; FIELD_WORDS]]) -> Self {
            Self(weights)
        }
    }

    impl<'a> SkipBlock<'a> {
        pub(crate) fn new(weights: &SkipWeights<'a>) -> Box<Self> {
            Box::new(Self {
                acc: SkipAcc::ZERO,
                weights: weights.0,
            })
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "gfni"
        )))]
        pub(crate) fn run(&mut self, block: &[u64]) {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            use super::neon::skip_row;
            #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
            use skip_row_portable as skip_row;
            self.run_with(block, embed_extend, skip_row);
        }

        #[cfg(test)]
        pub(super) fn run_portable(&mut self, block: &[u64]) {
            use super::{embed_portable, extend};
            self.run_with(
                block,
                |words, out| extend(&embed_portable(words), out),
                skip_row_portable,
            );
        }

        fn run_with(
            &mut self,
            block: &[u64],
            embed: impl Fn(&[u64; BLOCK_WORDS], &mut [u32; MIXED_PADDED]),
            sum_row: impl Fn(&mut SkipAcc, &[[u32; MIXED_PADDED]; 5], [&[u64; FIELD_WORDS]; 5]),
        ) {
            self.acc = SkipAcc::ZERO;
            let mut extended = [[0u32; MIXED_PADDED]; 5];
            for r in 0..5 {
                for z in 0..64 {
                    let js = row_positions(r, z);
                    for (out, &j) in extended.iter_mut().zip(&js) {
                        embed(words(block, j), out);
                    }
                    sum_row(&mut self.acc, &extended, js.map(|j| &self.weights[j]));
                }
            }
        }

        pub(crate) fn get(&self, i: usize) -> [u64; FIELD_WORDS + 1] {
            let partial: [u128; FIELD_WORDS] = std::array::from_fn(|k| self.acc.0[k][i]);
            carry(&partial)
        }
    }

    /// Add the weighted cyclic products of five positions to every mixed slot.
    #[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
    pub(super) fn skip_row_portable(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        for x in 0..5 {
            let (b, c) = (&e[(x + 1) % 5], &e[(x + 2) % 5]);
            for p in 0..MIXED_PADDED {
                let product = mul_wide(u64::from(b[p]), u64::from(c[p])) as u64;
                for (k, &weight) in weights[x].iter().enumerate() {
                    acc.0[k][p] ^= mul_wide(product, weight);
                }
            }
        }
    }
}

/// `sum over a group's packs of weights[.][q] * e[q]`, as two partial products.
#[inline(always)]
pub fn fold_group(e: &[u32; GROUP], weights: &[[u64; GROUP]; FIELD_WORDS]) -> [u128; FIELD_WORDS] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq",
        target_feature = "gfni"
    ))]
    // SAFETY: AVX-512/GFNI/VPCLMULQDQ are enabled by this cfg; the fixed-size
    // array references provide the complete input and exclusive output regions.
    unsafe {
        x86::fold_group(e, weights)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        neon::fold_group(e, weights)
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    fold_group_portable(e, weights)
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq",
            target_feature = "gfni"
        )
    ))
))]
pub fn fold_group_portable(
    e: &[u32; GROUP],
    weights: &[[u64; GROUP]; FIELD_WORDS],
) -> [u128; FIELD_WORDS] {
    std::array::from_fn(|k| {
        (0..GROUP).fold(0, |acc, q| acc ^ mul_wide(u64::from(e[q]), weights[k][q]))
    })
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq",
    target_feature = "gfni"
))]
mod x86 {
    use core::arch::x86_64::{
        __m512i, _mm256_loadu_si256, _mm512_and_si512, _mm512_clmulepi64_epi128,
        _mm512_cvtepu32_epi64, _mm512_gf2p8affine_epi64_epi8, _mm512_loadu_si512, _mm512_or_si512,
        _mm512_permutex2var_epi64, _mm512_set1_epi16, _mm512_set1_epi64, _mm512_setr_epi64,
        _mm512_setzero_si512, _mm512_slli_epi16, _mm512_srli_epi16, _mm512_storeu_si512,
        _mm512_unpackhi_epi16, _mm512_unpacklo_epi16, _mm512_unpacklo_epi64, _mm512_xor_si512,
    };

    use super::{BLOCK_WORDS, FIELD_WORDS, GROUP, PACKS, RMFE};

    /// The matrices sending a pack's low and high byte to each byte of its embedding. An affine
    /// byte map reads output bit `t` off matrix byte `7 - t`.
    const MATRICES: [[i64; 3]; 2] = {
        let mut out = [[0; 3]; 2];
        let mut half = 0;
        while half < 2 {
            let mut k = 0;
            while k < 3 {
                let mut matrix = 0u64;
                let mut t = 0;
                while t < 8 {
                    let mut row = 0u64;
                    let mut i = 0;
                    while i < 8 {
                        row |= ((RMFE.emb[8 * half + i] >> (8 * k + t) & 1) as u64) << i;
                        i += 1;
                    }
                    matrix |= row << (8 * (7 - t));
                    t += 1;
                }
                out[half][k] = matrix.cast_signed();
                k += 1;
            }
            half += 1;
        }
        out
    };

    #[inline(always)]
    pub unsafe fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        // SAFETY: AVX-512/GFNI features are enabled at compile time; the input is 64 bytes
        // and the two unaligned output stores each cover 16 of PACKS u32s.
        unsafe {
            let m = &MATRICES;
            let v = _mm512_loadu_si512(words.as_ptr().cast());
            // Byte `k` of the embedding, in the low byte of each pack's 16 bits.
            let byte = |k: usize| {
                let lo = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[0][k]), 0);
                let hi = _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(m[1][k]), 0);
                _mm512_and_si512(
                    _mm512_xor_si512(lo, _mm512_srli_epi16(hi, 8)),
                    _mm512_set1_epi16(0x00ff),
                )
            };
            let low = _mm512_or_si512(byte(0), _mm512_slli_epi16(byte(1), 8));
            let high = byte(2);
            // Interleaving the halves leaves each lane's four low packs, then its four high ones.
            let (first, second) = (
                _mm512_unpacklo_epi16(low, high),
                _mm512_unpackhi_epi16(low, high),
            );
            let mut out = [0u32; PACKS];
            let order = |from: i64| {
                _mm512_setr_epi64(
                    from,
                    from + 1,
                    8 + from,
                    9 + from,
                    from + 2,
                    from + 3,
                    10 + from,
                    11 + from,
                )
            };
            _mm512_storeu_si512(
                out.as_mut_ptr().cast(),
                _mm512_permutex2var_epi64(first, order(0), second),
            );
            _mm512_storeu_si512(
                out.as_mut_ptr().add(16).cast(),
                _mm512_permutex2var_epi64(first, order(4), second),
            );
            out
        }
    }

    /// Eight packs, a word each.
    #[inline(always)]
    unsafe fn load(p: *const u32) -> __m512i {
        // SAFETY: the caller provides eight readable u32s at p; the load is unaligned and
        // AVX-512 is enabled at compile time.
        unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(p.cast())) }
    }

    #[inline(always)]
    pub unsafe fn products(a: &[u32; PACKS], b: &[u32; PACKS], c: &[u32; PACKS]) -> [u64; PACKS] {
        // SAFETY: each group reads eight of PACKS elements and writes eight outputs; all
        // required vector features are enabled at compile time.
        unsafe {
            let ones = _mm512_set1_epi64(i64::from(RMFE.ones));
            let mut out = [0u64; PACKS];
            for g in 0..4 {
                let (za, zb, zc) = (
                    load(a.as_ptr().add(8 * g)),
                    load(b.as_ptr().add(8 * g)),
                    load(c.as_ptr().add(8 * g)),
                );
                let linear = _mm512_xor_si512(za, zc);
                let even = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x00),
                    _mm512_clmulepi64_epi128(linear, ones, 0x00),
                );
                let odd = _mm512_xor_si512(
                    _mm512_clmulepi64_epi128(zb, zc, 0x11),
                    _mm512_clmulepi64_epi128(linear, ones, 0x01),
                );
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(8 * g).cast(),
                    _mm512_unpacklo_epi64(even, odd),
                );
            }
            out
        }
    }

    #[inline(always)]
    pub unsafe fn fold_group(
        e: &[u32; GROUP],
        weights: &[[u64; GROUP]; FIELD_WORDS],
    ) -> [u128; FIELD_WORDS] {
        // SAFETY: GROUP is a multiple of eight; vector reads stay within e and weights and
        // the final store fills the four-u128 lanes array. Required features are enabled at
        // compile time.
        unsafe {
            let mut out = [0u128; FIELD_WORDS];
            for k in 0..FIELD_WORDS {
                let mut acc = _mm512_setzero_si512();
                for g in 0..GROUP / 8 {
                    let ze = load(e.as_ptr().add(8 * g));
                    let zw = _mm512_loadu_si512(weights[k].as_ptr().add(8 * g).cast());
                    acc = _mm512_xor_si512(acc, _mm512_clmulepi64_epi128(ze, zw, 0x00));
                    acc = _mm512_xor_si512(acc, _mm512_clmulepi64_epi128(ze, zw, 0x11));
                }
                let mut lanes = [0u128; 4];
                _mm512_storeu_si512(lanes.as_mut_ptr().cast(), acc);
                out[k] = lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
            }
            out
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) mod neon {
    use super::skip_words::SkipAcc;
    use core::arch::aarch64::{
        uint32x4_t, uint64x2_t, uint8x16_t, vandq_u8, vdupq_n_u64, vdupq_n_u8, veorq_u32,
        veorq_u64, veorq_u8, vextq_u32, vget_high_u32, vget_low_u32, vld1_u32, vld1q_u32,
        vld1q_u64, vld1q_u8, vld2q_u8, vmovl_u32, vqtbl1q_u8, vreinterpretq_u16_u8,
        vreinterpretq_u32_u16, vreinterpretq_u32_u64, vreinterpretq_u32_u8, vreinterpretq_u64_u32,
        vreinterpretq_u8_u32, vshrq_n_u8, vst1_u32, vst1q_u32, vst1q_u64, vzip1q_u16, vzip1q_u32,
        vzip1q_u64, vzip1q_u8, vzip2q_u16, vzip2q_u8,
    };
    use core::mem::transmute;

    use super::{
        BLOCK_WORDS, FIELD_WORDS, GROUP, LAST_AT, LOW_AT, MIXED, MIXED_PADDED, PACKS, RMFE,
        SUMS_AT, VECTOR_LANES, VECTOR_OUTPUTS,
    };

    /// Byte `k` of the embedding of each nibble of a pack: table `4 * k + n` is nibble `n`, low
    /// first.
    static NIBBLES: [[u8; 16]; 12] = {
        let mut tables = [[0u8; 16]; 12];
        let mut i = 0;
        while i < 12 {
            let (k, n) = (i / 4, i % 4);
            let mut v = 0;
            while v < 16 {
                let mut e = 0;
                let mut t = 0;
                while t < 4 {
                    if v >> t & 1 == 1 {
                        e ^= RMFE.emb[4 * n + t];
                    }
                    t += 1;
                }
                tables[i][v] = e.to_le_bytes()[k];
                v += 1;
            }
            i += 1;
        }
        tables
    };

    /// A linear map is the sum of its nibbles' images, so each byte of sixteen embeddings is four
    /// table lookups.
    #[inline(always)]
    pub fn embed(words: &[u64; BLOCK_WORDS]) -> [u32; PACKS] {
        // SAFETY: NEON/PMULL are enabled at compile time; table loads read 16 bytes, each
        // interleaved load reads 32 of the 64 input bytes, and stores stay within PACKS
        // outputs.
        unsafe {
            let t: [uint8x16_t; 12] = std::array::from_fn(|i| vld1q_u8(NIBBLES[i].as_ptr()));
            let mask = vdupq_n_u8(0x0f);
            let mut out = [0u32; PACKS];
            for half in 0..2 {
                // Pack `q` is bytes `2q` and `2q + 1`: the low bytes and the high bytes of sixteen.
                let bytes = vld2q_u8(words.as_ptr().cast::<u8>().add(32 * half));
                let nibbles = [
                    vandq_u8(bytes.0, mask),
                    vshrq_n_u8(bytes.0, 4),
                    vandq_u8(bytes.1, mask),
                    vshrq_n_u8(bytes.1, 4),
                ];
                let byte = |k: usize| {
                    let look = |n: usize| vqtbl1q_u8(t[4 * k + n], nibbles[n]);
                    veorq_u8(veorq_u8(look(0), look(1)), veorq_u8(look(2), look(3)))
                };
                let (b0, b1, b2) = (byte(0), byte(1), byte(2));
                let zero = vdupq_n_u8(0);
                let (lo, hi) = (vzip1q_u8(b0, b1), vzip2q_u8(b0, b1));
                let (top_lo, top_hi) = (vzip1q_u8(b2, zero), vzip2q_u8(b2, zero));
                let dst = out.as_mut_ptr().add(16 * half);
                for (i, (l, h)) in [(lo, top_lo), (hi, top_hi)].into_iter().enumerate() {
                    let (l, h) = (vreinterpretq_u16_u8(l), vreinterpretq_u16_u8(h));
                    vst1q_u32(dst.add(8 * i), vreinterpretq_u32_u16(vzip1q_u16(l, h)));
                    vst1q_u32(dst.add(8 * i + 4), vreinterpretq_u32_u16(vzip2q_u16(l, h)));
                }
            }
            out
        }
    }

    /// Two packs, a lane each.
    #[inline(always)]
    unsafe fn load(p: *const u32) -> uint64x2_t {
        // SAFETY: the caller provides two readable u32s at p; NEON is available and the load
        // permits unaligned addresses.
        unsafe { vmovl_u32(vld1_u32(p)) }
    }

    /// The low and high extensions commute. Shuffle only the four input vectors,
    /// then form the other five vectors of low mixed points by addition.
    #[inline(always)]
    fn extend_vectors(v: [uint32x4_t; 4], out: &mut [u32; VECTOR_OUTPUTS]) -> uint32x4_t {
        const FIRST: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7];
        const SECOND: [u8; 16] = [4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
        // SAFETY: NEON is enabled; both lookup tables hold 16 bytes. Stores cover
        // slots 0..SUMS_AT and SUMS_AT..VECTOR_OUTPUTS of the exclusive output array.
        unsafe {
            let out = out.as_mut_ptr();
            let (first, second) = (vld1q_u8(FIRST.as_ptr()), vld1q_u8(SECOND.as_ptr()));
            let high = |[a, b, c, d]: [uint32x4_t; 4]| {
                let (ab, cd) = (veorq_u32(a, b), veorq_u32(c, d));
                [ab, cd, veorq_u32(a, c), veorq_u32(b, d), veorq_u32(ab, cd)]
            };
            let mixed = |w| {
                let b = vreinterpretq_u8_u32(w);
                vreinterpretq_u32_u8(veorq_u8(vqtbl1q_u8(b, first), vqtbl1q_u8(b, second)))
            };
            let low = v.map(mixed);
            for (k, w) in high(v).into_iter().enumerate() {
                vst1q_u32(out.add(VECTOR_LANES * k), w);
            }
            for (k, w) in low.into_iter().enumerate() {
                vst1q_u32(out.add(LOW_AT + VECTOR_LANES * k), w);
            }
            for (k, w) in high(low).into_iter().enumerate() {
                vst1q_u32(out.add(LOW_AT + VECTOR_LANES * (k + low.len())), w);
            }
            // Lanes 0 and 1 of a vector's low mixed points add to its lane sum: two vectors at a time.
            let pair = |a: uint32x4_t, b: uint32x4_t| {
                let z = vzip1q_u32(a, b);
                veorq_u32(z, vextq_u32::<2>(z, z))
            };
            let sums = vreinterpretq_u32_u64(vzip1q_u64(
                vreinterpretq_u64_u32(pair(low[0], low[1])),
                vreinterpretq_u64_u32(pair(low[2], low[3])),
            ));
            let mixed_sums = mixed(sums);
            vst1q_u32(out.add(SUMS_AT), sums);
            vst1q_u32(out.add(SUMS_AT + VECTOR_LANES), mixed_sums);
            mixed_sums
        }
    }

    #[inline(always)]
    pub fn embed_extend(words: &[u64; BLOCK_WORDS], out: &mut [u32; MIXED_PADDED]) {
        // SAFETY: NEON is enabled; the eight four-word loads cover exactly PACKS
        // embeddings. The final two-word store covers LAST_AT..LAST_AT + 2 within MIXED_PADDED.
        unsafe {
            let e = embed(words);
            let v = |half: usize| -> [uint32x4_t; 4] {
                std::array::from_fn(|k| vld1q_u32(e.as_ptr().add(16 * half + 4 * k)))
            };
            let last0 = extend_vectors(v(0), (&mut out[..VECTOR_OUTPUTS]).try_into().unwrap());
            let last1 = extend_vectors(
                v(1),
                (&mut out[VECTOR_OUTPUTS..LAST_AT]).try_into().unwrap(),
            );
            let z = vzip1q_u32(last0, last1);
            vst1_u32(
                out.as_mut_ptr().add(LAST_AT),
                vget_low_u32(veorq_u32(z, vextq_u32::<2>(z, z))),
            );
        }
    }

    /// The product of the low lanes, and of the high lanes, written out: the intrinsics take the
    /// lanes as scalars, so the compiler splits loads in general registers and moves each
    /// operand over on its own.
    #[inline(always)]
    pub(crate) fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out;
        // SAFETY: PMULL is enabled at compile time; the assembly uses only its value operands
        // and declared vector output, with no memory or stack access.
        unsafe {
            core::arch::asm!(
                "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
                o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    pub(crate) fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out;
        // SAFETY: PMULL is enabled at compile time; the assembly uses only its value operands
        // and declared vector output, with no memory or stack access.
        unsafe {
            core::arch::asm!(
                "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
                o = lateout(vreg) out, a = in(vreg) a, b = in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    pub fn products<const N: usize>(a: &[u32; N], b: &[u32; N], c: &[u32; N]) -> [u64; N] {
        const { assert!(N.is_multiple_of(2)) }
        // SAFETY: PMULL is enabled and each load covers one of the N/2 pairs.
        unsafe {
            let ones = vdupq_n_u64(u64::from(RMFE.ones));
            let mut out = [0u64; N];
            for (i, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (za, zb, zc) = (
                    load(a.as_ptr().add(2 * i)),
                    load(b.as_ptr().add(2 * i)),
                    load(c.as_ptr().add(2 * i)),
                );
                let linear = veorq_u64(za, zc);
                let even = veorq_u64(mul_lo(zb, zc), mul_lo(linear, ones));
                let odd = veorq_u64(mul_hi(zb, zc), mul_hi(linear, ones));
                vst1q_u64(pair.as_mut_ptr(), vzip1q_u64(even, odd));
            }
            out
        }
    }

    /// Each product has at most 47 bits, even the one from the high lanes.
    /// Use its low lane directly for both weight limbs to avoid repacking.
    /// Padding slots past `2 * MIXED` are skipped because [`extend`] leaves them zero.
    #[inline(always)]
    pub(super) fn skip_row(
        acc: &mut SkipAcc,
        e: &[[u32; MIXED_PADDED]; 5],
        weights: [&[u64; FIELD_WORDS]; 5],
    ) {
        // SAFETY: NEON/PMULL are enabled at compile time; two-slot loads stay within MIXED_PADDED,
        // and contiguous accumulator pointers stay within `acc.0[k][..2 * MIXED]`.
        unsafe {
            let w: [[uint64x2_t; FIELD_WORDS]; 5] =
                std::array::from_fn(|x| std::array::from_fn(|k| vdupq_n_u64(weights[x][k])));
            let acc0 = acc.0[0].as_mut_ptr().cast::<u64>();
            let acc1 = acc.0[1].as_mut_ptr().cast::<u64>();
            for p in (0..2 * MIXED).step_by(2) {
                let z: [uint64x2_t; 5] = std::array::from_fn(|x| load(e[x].as_ptr().add(p)));
                let mut sums = [[vdupq_n_u64(0); 2]; FIELD_WORDS];
                for x in 0..5 {
                    let (zb, zc) = (z[(x + 1) % 5], z[(x + 2) % 5]);
                    let (even, odd) = (mul_lo(zb, zc), mul_hi(zb, zc));
                    for k in 0..FIELD_WORDS {
                        sums[k][0] = veorq_u64(sums[k][0], mul_lo(even, w[x][k]));
                        sums[k][1] = veorq_u64(sums[k][1], mul_lo(odd, w[x][k]));
                    }
                }
                let dst0 = acc0.add(2 * p);
                vst1q_u64(dst0, veorq_u64(vld1q_u64(dst0), sums[0][0]));
                vst1q_u64(dst0.add(2), veorq_u64(vld1q_u64(dst0.add(2)), sums[0][1]));
                let dst1 = acc1.add(2 * p);
                vst1q_u64(dst1, veorq_u64(vld1q_u64(dst1), sums[1][0]));
                vst1q_u64(dst1.add(2), veorq_u64(vld1q_u64(dst1.add(2)), sums[1][1]));
            }
        }
    }

    #[inline(always)]
    pub fn fold_group(
        e: &[u32; GROUP],
        weights: &[[u64; GROUP]; FIELD_WORDS],
    ) -> [u128; FIELD_WORDS] {
        const { assert!(GROUP.is_multiple_of(4)) }
        // SAFETY: Each four-pack load and both pairs of weight loads stay in GROUP.
        // NEON and PMULL are enabled, and u128 accepts every 128-bit vector pattern.
        unsafe {
            let mut sums = [[vdupq_n_u64(0); FIELD_WORDS]; 2];
            for q in (0..GROUP).step_by(4) {
                let packs = vld1q_u32(e.as_ptr().add(q));
                let pairs = [
                    vmovl_u32(vget_low_u32(packs)),
                    vmovl_u32(vget_high_u32(packs)),
                ];
                for (i, pair) in pairs.into_iter().enumerate() {
                    for (sum, weight) in sums[i].iter_mut().zip(weights) {
                        let w = vld1q_u64(weight.as_ptr().add(q + 2 * i));
                        *sum = veorq_u64(*sum, veorq_u64(mul_lo(pair, w), mul_hi(pair, w)));
                    }
                }
            }
            std::array::from_fn(|k| {
                transmute::<uint64x2_t, u128>(veorq_u64(sums[0][k], sums[1][k]))
            })
        }
    }
}

#[cfg(test)]
mod tests;
