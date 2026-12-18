// Adapted from leanEthereum/leanVM at 5bd58de3; includes dd51f0f5, 3a311696, 28dcbbcb.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The field in the power basis of a challenge `s`: an element is its 128 coefficients on
//! `1, s, ..., s^127`, and a product is a carry-less one reduced modulo the minimal polynomial
//! of `s`.
//!
//! The rounds after the bit-level ones stay in this basis. Their tables come out of carry-less
//! sums already in it, and moving every entry to the standard basis would cost more than
//! reducing by a dense modulus does.
//!
//! A table row is laid out by word: word `k` of entry `j` at `k * width + j`.

use crate::primitives::packed::gf2_64::mul_wide;
use crate::primitives::packed::FIELD_WORDS;
use crate::F128;

use crate::basis::{PolyEval, PowerBasis};

pub type Element = [u64; FIELD_WORDS];

/// Use the SIMD kernel when a register divides the run or row exactly.
macro_rules! row_kernel {
    ($width:expr, $kernel:ident($($arg:expr),*), $portable:expr) => {
        cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2", target_feature = "pclmulqdq") => {
                if $width.is_multiple_of(x86::STEP) {
                    // SAFETY: the features are enabled at compile time, and the caller bounds every row.
                    #[expect(unsafe_code, reason = "compile-time SIMD selection and checked row bounds")]
                    unsafe { x86::$kernel($($arg),*) }
                } else {
                    $portable
                }
            }
            all(target_arch = "aarch64", target_feature = "aes") => {
                if $width.is_multiple_of(2) {
                    // SAFETY: the feature is enabled at compile time, and the caller bounds every row.
                    #[expect(unsafe_code, reason = "compile-time SIMD selection and checked row bounds")]
                    unsafe { neon::$kernel($($arg),*) }
                } else {
                    $portable
                }
            }
            _ => $portable,
        }
    };
}

pub struct PowerField {
    pub basis: PowerBasis,
    /// `s^128`, the modulus without its leading term.
    modulus: Element,
    /// `floor(x^256 / modulus)` without its leading term, for Barrett's reduction.
    barrett: Element,
    eval: PolyEval,
}

/// Accumulate a carry-less polynomial product, with each word covering 64 coefficients.
#[inline(always)]
pub(super) fn add_mul<const A: usize, const B: usize, const N: usize>(
    acc: &mut [u64; N],
    a: &[u64; A],
    b: &[u64; B],
) {
    for (i, &x) in a.iter().enumerate() {
        for (k, &y) in b.iter().enumerate() {
            let product = mul_wide(x, y);
            acc[i + k] ^= product as u64;
            acc[i + k + 1] ^= (product >> 64) as u64;
        }
    }
}

impl PowerField {
    /// `None` when `s` lies in a proper subfield.
    pub fn new(s: F128) -> Option<Self> {
        let (basis, power) = PowerBasis::new(s)?;
        let modulus = basis.to_poly(power);
        // Long division of `x^256` by `x^128 + modulus`.
        let mut dividend = [0u64; 5];
        dividend[4] = 1;
        let mut barrett = [0u64; 2];
        for bit in (128..=256).rev() {
            if dividend[bit / 64] >> (bit % 64) & 1 == 1 {
                let shift = bit - 128;
                if shift < 128 {
                    barrett[shift / 64] |= 1 << (shift % 64);
                }
                dividend[bit / 64] ^= 1 << (bit % 64);
                let (words, bits) = (shift / 64, shift % 64);
                for (i, &m) in modulus.iter().enumerate() {
                    dividend[words + i] ^= m << bits;
                    if bits > 0 {
                        dividend[words + i + 1] ^= m >> (64 - bits);
                    }
                }
            }
        }
        Some(Self {
            basis,
            modulus,
            barrett,
            eval: PolyEval::new(s, 16),
        })
    }

    pub fn encode(&self, a: F128) -> Element {
        self.basis.to_poly(a)
    }

    pub fn to_field(&self, a: &Element) -> F128 {
        self.eval.eval(a)
    }

    /// Reduce three words. The quotient fits in one word.
    #[inline(always)]
    fn reduce3(&self, p: &[u64; 3]) -> Element {
        let q = p[2] ^ (mul_wide(p[2], self.barrett[1]) >> 64) as u64;
        let mut r = [0u64; 3];
        add_mul(&mut r, &[q], &self.modulus);
        [p[0] ^ r[0], p[1] ^ r[1]]
    }

    /// Return `c` and `c * x^64 mod modulus`. Multiplying each limb of a row entry by its
    /// corresponding constant leaves a three-word polynomial for one reduction.
    pub fn split(&self, c: &Element) -> [Element; 2] {
        [*c, self.reduce3(&[0, c[0], c[1]])]
    }

    /// The split constants of a row's entries, a row each.
    pub fn split_row(&self, row: &[u64], width: usize) -> Vec<u64> {
        assert!(width <= row.len() / FIELD_WORDS);
        let row = &row[..FIELD_WORDS * width];
        let mut out = vec![0u64; 4 * width];
        out[..row.len()].copy_from_slice(row);
        for j in 0..width {
            let [_, shifted] = self.split(&get(row, width, j));
            set(&mut out[2 * width..], width, j, &shifted);
        }
        out
    }

    /// `a` times the element whose split constants are `split`.
    #[inline(always)]
    pub(super) fn mul_split(&self, a: &Element, split: &[Element; 2]) -> Element {
        let mut product = [0u64; 3];
        add_split(&mut product, a, split);
        self.reduce3(&product)
    }

    /// Unreduced sums for two successive rounds. For a row `t`, set
    /// `F(t) = sum_j (weights[j] * t[s1 + o] + constant[j]) * t[s2 + o]`.
    /// Here `(s1, s2) = sources[j / run]` and `o = j % run`. Dropping the constant gives `Q`.
    /// The eight outputs are `F(t0)`, `Q(t0+t1)`, `F(t2)`, `Q(t2+t3)`, `F(t1)`,
    /// `Q(t0+t2)`, `Q(t1+t3)` and `Q(t0+t1+t2+t3)`. Supply weights from [`Self::split_row`].
    pub fn quad_sums(
        &self,
        weights: &[u64],
        constant: &[u64],
        rows: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        assert!(
            width <= weights.len() / 4
                && rows
                    .iter()
                    .chain([&constant])
                    .all(|row| width <= row.len() / FIELD_WORDS)
        );
        assert!(run > 0 && width.is_multiple_of(run));
        assert!(
            sources.len() == width / run
                && sources.iter().all(|&(s1, s2)| s1.max(s2) <= width - run)
        );
        row_kernel!(
            run,
            quad_sums(self, weights, constant, rows, width, run, sources),
            self.quad_sums_portable(weights, constant, rows, width, run, sources)
        )
    }

    /// F(t) for the direct value at one when either incoming coordinate is zero.
    pub fn row_sum(
        &self,
        weights: &[u64],
        constant: &[u64],
        row: &[u64],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [u64; 4] {
        let mut sum = [0u64; 4];
        for (base, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
            for offset in 0..run {
                let split = [0, 1].map(|k| get(&weights[2 * k * width..], width, base + offset));
                let b = self.mul_split(&get(row, width, s1 + offset), &split);
                add_mul(
                    &mut sum,
                    &add(&b, &get(constant, width, base + offset)),
                    &get(row, width, s2 + offset),
                );
            }
        }
        sum
    }

    fn quad_sums_portable(
        &self,
        weights: &[u64],
        constant: &[u64],
        rows: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        let mut sums = [[0u64; 4]; 8];
        for (base, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
            for offset in 0..run {
                let split = [0, 1].map(|k| get(&weights[2 * k * width..], width, base + offset));
                let b = rows.map(|row| self.mul_split(&get(row, width, s1 + offset), &split));
                let y = rows.map(|row| get(row, width, s2 + offset));
                let terms = quad_terms(b, y, get(constant, width, base + offset), |x, y| {
                    add(&x, &y)
                });
                for (sum, (b, y)) in sums.iter_mut().zip(terms) {
                    add_mul(sum, &b, &y);
                }
            }
        }
        sums
    }

    /// Fold two or four rows whose weights sum to one. The weight of `lo` is implicit.
    /// Each entry needs one reduction after accumulating `weight * (row[j] + lo[j])`.
    pub fn fold_row<const N: usize>(
        &self,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        assert!(width <= dst.len() / FIELD_WORDS && width <= lo.len() / FIELD_WORDS);
        assert!(others
            .iter()
            .all(|(row, _)| width <= row.len() / FIELD_WORDS));
        row_kernel!(
            width,
            fold_row(self, dst, lo, others, width),
            self.fold_row_portable(dst, lo, others, width)
        );
    }

    /// `dst[j] = wide[j]` reduced, for a row of three-word polynomials laid out by word.
    #[inline(always)]
    pub fn reduce_row(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        assert!(width <= dst.len() / FIELD_WORDS && width <= wide.len() / (FIELD_WORDS + 1));
        row_kernel!(
            width,
            reduce_row(self, dst, wide, width),
            self.reduce_row_portable(dst, wide, width)
        );
    }

    fn reduce_row_portable(&self, dst: &mut [u64], wide: &[u64], width: usize) {
        for j in 0..width {
            let p = [wide[j], wide[width + j], wide[2 * width + j]];
            set(dst, width, j, &self.reduce3(&p));
        }
    }

    fn fold_row_portable<const N: usize>(
        &self,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        let others = others.map(|(row, weight)| (row, self.split(weight)));
        for j in 0..width {
            let l = get(lo, width, j);
            let mut product = [0u64; 3];
            for (row, split) in &others {
                add_split(&mut product, &add(&l, &get(row, width, j)), split);
            }
            set(dst, width, j, &add(&l, &self.reduce3(&product)));
        }
    }
}

#[inline(always)]
fn add(a: &Element, b: &Element) -> Element {
    [a[0] ^ b[0], a[1] ^ b[1]]
}

/// `product += a * c`, unreduced, for `c` given by its split constants.
#[inline(always)]
fn add_split(product: &mut [u64; 3], a: &Element, split: &[Element; 2]) {
    for (&a, c) in a.iter().zip(split) {
        add_mul(product, &[a], c);
    }
}

/// The factors whose products [`PowerField::quad_sums`] sums, in its order, from the four rows' `b = a * T1` and
/// `y = T2` at an entry: `c` is in every row's `B`, so not in a sum of two.
#[inline(always)]
fn quad_terms<T: Copy>(b: [T; 4], y: [T; 4], c: T, add: impl Fn(T, T) -> T) -> [(T, T); 8] {
    let (b02, b13, y02, y13) = (
        add(b[0], b[2]),
        add(b[1], b[3]),
        add(y[0], y[2]),
        add(y[1], y[3]),
    );
    [
        (add(b[0], c), y[0]),
        (add(b[0], b[1]), add(y[0], y[1])),
        (add(b[2], c), y[2]),
        (add(b[2], b[3]), add(y[2], y[3])),
        (add(b[1], c), y[1]),
        (b02, y02),
        (b13, y13),
        (add(b02, b13), add(y02, y13)),
    ]
}

/// Entry `j` of a row.
#[inline(always)]
pub fn get(row: &[u64], width: usize, j: usize) -> Element {
    [row[j], row[width + j]]
}

#[inline(always)]
pub fn set(row: &mut [u64], width: usize, j: usize, value: &Element) {
    for k in 0..2 {
        row[k * width + j] = value[k];
    }
}

/// Each 128-bit lane holds two consecutive row entries.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "pclmulqdq"
))]
#[expect(unsafe_code, reason = "compile-time selected PCLMULQDQ row kernels")]
mod x86 {
    use super::{quad_terms, Element, PowerField};
    use core::mem;

    cfg_select! {
        all(target_feature = "avx512f", target_feature = "vpclmulqdq") => {
            use core::arch::x86_64::{
                __m512i as Register, _mm512_loadu_si512 as load, _mm512_storeu_si512 as store,
                _mm512_setzero_si512 as zero, _mm512_set1_epi64 as splat, _mm512_xor_si512 as xor,
                _mm512_clmulepi64_epi128 as clmul, _mm512_unpacklo_epi64 as unpacklo, _mm512_unpackhi_epi64 as unpackhi,
            };
        }
        target_feature = "vpclmulqdq" => {
            use core::arch::x86_64::{
                __m256i as Register, _mm256_loadu_si256 as load, _mm256_storeu_si256 as store,
                _mm256_setzero_si256 as zero, _mm256_set1_epi64x as splat, _mm256_xor_si256 as xor,
                _mm256_clmulepi64_epi128 as clmul, _mm256_unpacklo_epi64 as unpacklo, _mm256_unpackhi_epi64 as unpackhi,
            };
        }
        _ => {
            use core::arch::x86_64::{
                __m128i as Register, _mm_loadu_si128 as load, _mm_storeu_si128 as store,
                _mm_setzero_si128 as zero, _mm_set1_epi64x as splat, _mm_xor_si128 as xor,
                _mm_clmulepi64_si128 as clmul, _mm_unpacklo_epi64 as unpacklo, _mm_unpackhi_epi64 as unpackhi,
            };
        }
    }

    #[derive(Clone, Copy)]
    struct V(Register);

    impl V {
        #[inline(always)]
        unsafe fn load(p: *const u64) -> Self {
            // SAFETY: the caller provides a full register of readable words; the load accepts unaligned pointers.
            unsafe { Self(load(p.cast())) }
        }
        #[inline(always)]
        unsafe fn store(p: *mut u64, value: Self) {
            // SAFETY: the caller provides a full register of writable words; the store accepts unaligned pointers.
            unsafe { store(p.cast(), value.0) }
        }
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: the module selects register instructions by compile-time features.
            unsafe { Self(zero()) }
        }
        #[inline(always)]
        fn splat(x: u64) -> Self {
            // SAFETY: the module selects register instructions by compile-time features.
            unsafe { Self(splat(x.cast_signed())) }
        }
        #[inline(always)]
        fn xor(self, other: Self) -> Self {
            // SAFETY: the module selects register instructions by compile-time features.
            unsafe { Self(xor(self.0, other.0)) }
        }
        #[inline(always)]
        fn clmul<const IMM: i32>(self, other: Self) -> Self {
            // SAFETY: the selected width has PCLMULQDQ or VPCLMULQDQ enabled.
            unsafe { Self(clmul::<IMM>(self.0, other.0)) }
        }
        #[inline(always)]
        fn high(self) -> Self {
            // SAFETY: the x86_64 AVX2 gate covers SSE2 and AVX2 unpack instructions.
            // The 512-bit variant also requires AVX-512F at compile time.
            unsafe { Self(unpackhi(self.0, zero())) }
        }
        #[inline(always)]
        fn unpacklo(self, other: Self) -> Self {
            // SAFETY: the module selects register instructions by compile-time features.
            unsafe { Self(unpacklo(self.0, other.0)) }
        }
        #[inline(always)]
        fn sum(self) -> u128 {
            // SAFETY: the vector consists of complete 128-bit lanes and all bit patterns are valid.
            let lanes: [u128; STEP / 2] = unsafe { mem::transmute(self.0) };
            lanes.into_iter().fold(0, |sum, lane| sum ^ lane)
        }
    }

    /// Entries to a register.
    pub(super) const STEP: usize = mem::size_of::<Register>() / mem::size_of::<u64>();

    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [V; 2] {
        // SAFETY: j + STEP <= width and the row contains both width-word planes.
        unsafe { std::array::from_fn(|k| V::load(row.as_ptr().add(k * width + j))) }
    }

    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, value: [V; 2]) {
        for (k, v) in value.into_iter().enumerate() {
            // SAFETY: j + STEP <= width and the row contains both width-word planes.
            unsafe { V::store(row.as_mut_ptr().add(k * width + j), v) };
        }
    }

    #[inline(always)]
    fn xor2(a: &[V; 2], b: &[V; 2]) -> [V; 2] {
        std::array::from_fn(|k| a[k].xor(b[k]))
    }

    /// Leave Karatsuba's middle product intact until all entries have been summed.
    #[inline(always)]
    fn partial(a: &[V; 2], b: &[V; 2]) -> [[V; 3]; 2] {
        let product = |x: V, y: V| [x.clmul::<0x00>(y), x.clmul::<0x11>(y)];
        let (p0, p1, m) = (
            product(a[0], b[0]),
            product(a[1], b[1]),
            product(a[0].xor(a[1]), b[0].xor(b[1])),
        );
        std::array::from_fn(|h| [p0[h], m[h], p1[h]])
    }

    /// Word `w` of a product from its partial sums by offset, in the low word of each lane.
    #[inline(always)]
    fn word(sums: &[V; 3], w: usize) -> V {
        let low = if w < 3 { sums[w] } else { V::zero() };
        let high = if w > 0 { sums[w - 1].high() } else { V::zero() };
        low.xor(high)
    }

    /// [`PowerField::reduce3`] of the polynomials given by their words in the low word of each lane.
    #[inline(always)]
    fn reduce3(field: &PowerField, p: &[V; 3]) -> [V; 2] {
        let q = p[2].xor(p[2].clmul::<0x00>(V::splat(field.barrett[1])).high());
        let r: [V; 2] = std::array::from_fn(|k| q.clmul::<0x00>(V::splat(field.modulus[k])));
        std::array::from_fn(|k| word(&[r[0], r[1], V::zero()], k).xor(p[k]))
    }

    /// `sums += a * c`, for the entries of `a` and the elements `c` whose split constants are `split`
    /// ([`PowerField::split`]): word `k` of an entry times constant `k`, summed by word offset for the even and
    /// the odd entries.
    #[inline(always)]
    fn add_split(sums: &mut [[V; 3]; 2], a: &[V; 2], split: &[[V; 2]; 2]) {
        for (a, c) in a.iter().zip(split) {
            for (m, &c) in c.iter().enumerate() {
                sums[0][m] = sums[0][m].xor(a.clmul::<0x00>(c));
                sums[1][m] = sums[1][m].xor(a.clmul::<0x11>(c));
            }
        }
    }

    /// The even and the odd entries' reductions, interleaved back.
    #[inline(always)]
    fn reduce_pair(field: &PowerField, sums: &[[V; 3]; 2]) -> [V; 2] {
        let [even, odd] = sums.map(|sums| reduce3(field, &std::array::from_fn(|w| word(&sums, w))));
        std::array::from_fn(|k| even[k].unpacklo(odd[k]))
    }

    #[inline(always)]
    fn mul_split(field: &PowerField, a: &[V; 2], split: &[[V; 2]; 2]) -> [V; 2] {
        let mut sums = [[V::zero(); 3]; 2];
        add_split(&mut sums, a, split);
        reduce_pair(field, &sums)
    }

    pub(super) unsafe fn quad_sums(
        field: &PowerField,
        weights: &[u64],
        constant: &[u64],
        rows: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        let mut acc = [[V::zero(); 3]; 8];
        for (base, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
            for offset in (0..run).step_by(STEP) {
                // SAFETY: the caller bounds each source interval and both rows of split
                // weights. STEP divides run, so the last load fits in its interval.
                let (split, affine_constant, x, y) = unsafe {
                    (
                        [0, 1].map(|k| load2(&weights[2 * k * width..], width, base + offset)),
                        load2(constant, width, base + offset),
                        rows.map(|row| load2(row, width, s1 + offset)),
                        rows.map(|row| load2(row, width, s2 + offset)),
                    )
                };
                let b = x.map(|x| mul_split(field, &x, &split));
                for (acc, (b, y)) in
                    acc.iter_mut()
                        .zip(quad_terms(b, y, affine_constant, |x, y| xor2(&x, &y)))
                {
                    let p = partial(&b, &y);
                    for s in 0..3 {
                        acc[s] = acc[s].xor(p[0][s].xor(p[1][s]));
                    }
                }
            }
        }
        let finish = |[lo, mid, hi]: [V; 3]| {
            let acc = [lo, mid.xor(lo).xor(hi), hi];
            let mut out = [0u64; 4];
            for (s, sum) in acc.iter().enumerate() {
                let sum = sum.sum();
                out[s] ^= sum as u64;
                out[s + 1] ^= (sum >> 64) as u64;
            }
            out
        };
        acc.map(finish)
    }

    #[inline(always)]
    pub(super) unsafe fn reduce_row(
        field: &PowerField,
        dst: &mut [u64],
        wide: &[u64],
        width: usize,
    ) {
        // SAFETY: the caller checked both row lengths and that STEP divides width.
        unsafe {
            for j in (0..width).step_by(STEP) {
                let w: [V; 3] = std::array::from_fn(|k| V::load(wide.as_ptr().add(k * width + j)));
                let [even, odd] = [0, 1].map(|half| {
                    let at = |x: V| if half == 0 { x } else { x.high() };
                    reduce3(field, &w.map(at))
                });
                store2(
                    dst,
                    width,
                    j,
                    std::array::from_fn(|k| even[k].unpacklo(odd[k])),
                );
            }
        }
    }

    pub(super) unsafe fn fold_row<const N: usize>(
        field: &PowerField,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        let others =
            others.map(|(row, weight)| (row, field.split(weight).map(|c| c.map(V::splat))));
        // SAFETY: the caller checked all row lengths and that STEP divides width.
        unsafe {
            for j in (0..width).step_by(STEP) {
                let l = load2(lo, width, j);
                let mut sums = [[V::zero(); 3]; 2];
                for (row, split) in &others {
                    add_split(&mut sums, &xor2(&l, &load2(row, width, j)), split);
                }
                store2(dst, width, j, xor2(&l, &reduce_pair(field, &sums)));
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[expect(unsafe_code, reason = "compile-time selected NEON/PMULL row kernels")]
mod neon {
    use core::arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veorq_u64, vgetq_lane_u64, vld1q_u64, vst1q_u64, vzip1q_u64,
        vzip2q_u64,
    };

    use crate::kernels::neon::{mul_hi, mul_lo};

    use super::{quad_terms, Element, PowerField};

    /// Entries `j` and `j + 1` of a row, a lane each, by word.
    #[inline(always)]
    unsafe fn load2(row: &[u64], width: usize, j: usize) -> [uint64x2_t; 2] {
        // SAFETY: callers ensure j + 2 <= width and row.len() >= 2 * width.
        // NEON loads accept the slice's u64 alignment.
        unsafe { std::array::from_fn(|k| vld1q_u64(row.as_ptr().add(k * width + j))) }
    }

    #[inline(always)]
    unsafe fn xor2(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [uint64x2_t; 2] {
        // SAFETY: NEON is enabled; all inputs are vector values.
        unsafe { std::array::from_fn(|k| veorq_u64(a[k], b[k])) }
    }

    /// Leave Karatsuba's middle product intact until all entries have been summed.
    #[inline(always)]
    unsafe fn karatsuba(a: &[uint64x2_t; 2], b: &[uint64x2_t; 2]) -> [[uint64x2_t; 3]; 2] {
        // SAFETY: this module requires NEON/PMULL; all operands are vector values.
        unsafe {
            let sa = veorq_u64(a[0], a[1]);
            let sb = veorq_u64(b[0], b[1]);
            let lo = [mul_lo(a[0], b[0]), mul_hi(a[0], b[0])];
            let hi = [mul_lo(a[1], b[1]), mul_hi(a[1], b[1])];
            let cross = [mul_lo(sa, sb), mul_hi(sa, sb)];
            std::array::from_fn(|h| [lo[h], cross[h], hi[h]])
        }
    }

    /// Word `w` of each lane's product: the low half of its sum `w` and the high half of its
    /// sum `w - 1`.
    #[inline(always)]
    unsafe fn word(sums: &[[uint64x2_t; 3]; 2], w: usize) -> uint64x2_t {
        // SAFETY: NEON is enabled; callers request product words 0 through 3.
        unsafe {
            let low = if w < 3 {
                vzip1q_u64(sums[0][w], sums[1][w])
            } else {
                vdupq_n_u64(0)
            };
            let high = if w > 0 {
                vzip2q_u64(sums[0][w - 1], sums[1][w - 1])
            } else {
                vdupq_n_u64(0)
            };
            veorq_u64(low, high)
        }
    }

    #[derive(Clone, Copy)]
    struct ReduceConsts {
        barrett: uint64x2_t,
        modulus: [uint64x2_t; 2],
    }

    impl ReduceConsts {
        #[inline(always)]
        unsafe fn new(field: &PowerField) -> Self {
            // SAFETY: NEON is enabled; constants come from valid `PowerField` limbs.
            unsafe {
                Self {
                    barrett: vdupq_n_u64(field.barrett[1]),
                    modulus: [vdupq_n_u64(field.modulus[0]), vdupq_n_u64(field.modulus[1])],
                }
            }
        }
    }

    /// A three-word product has one high word, so its quotient has only one word.
    #[inline(always)]
    unsafe fn reduce3(rc: ReduceConsts, p: &[uint64x2_t; 3]) -> [uint64x2_t; 2] {
        // SAFETY: NEON/PMULL is enabled and all operands are initialized vector values.
        unsafe {
            let t = vzip2q_u64(mul_lo(p[2], rc.barrett), mul_hi(p[2], rc.barrett));
            let q = veorq_u64(p[2], t);
            let lo = [mul_lo(q, rc.modulus[0]), mul_hi(q, rc.modulus[0])];
            let hi = [mul_lo(q, rc.modulus[1]), mul_hi(q, rc.modulus[1])];
            [
                veorq_u64(p[0], vzip1q_u64(lo[0], lo[1])),
                veorq_u64(
                    p[1],
                    veorq_u64(vzip2q_u64(lo[0], lo[1]), vzip1q_u64(hi[0], hi[1])),
                ),
            ]
        }
    }

    #[inline(always)]
    unsafe fn store2(row: &mut [u64], width: usize, j: usize, value: &[uint64x2_t; 2]) {
        // SAFETY: callers ensure j + 2 <= width and row.len() >= 2 * width; stores accept u64 alignment.
        unsafe {
            for (k, &v) in value.iter().enumerate() {
                vst1q_u64(row.as_mut_ptr().add(k * width + j), v);
            }
        }
    }

    /// `sums += a * c`, for two entries of `a`, a lane each, and the elements `c` whose split constants are
    /// `split` ([`PowerField::split`]): word `k` of an entry times constant `k`, summed by word offset.
    #[inline(always)]
    unsafe fn add_split(
        sums: &mut [[uint64x2_t; 3]; 2],
        a: &[uint64x2_t; 2],
        split: &[[uint64x2_t; 2]; 2],
    ) {
        // SAFETY: NEON/PMULL is enabled; every input is an initialized vector.
        unsafe {
            for (&a, c) in a.iter().zip(split) {
                for (m, &c) in c.iter().enumerate() {
                    sums[0][m] = veorq_u64(sums[0][m], mul_lo(a, c));
                    sums[1][m] = veorq_u64(sums[1][m], mul_hi(a, c));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn mul_split(
        rc: ReduceConsts,
        a: &[uint64x2_t; 2],
        split: &[[uint64x2_t; 2]; 2],
    ) -> [uint64x2_t; 2] {
        // SAFETY: NEON/PMULL is enabled; every input is an initialized vector.
        unsafe {
            let mut sums = [[vdupq_n_u64(0); 3]; 2];
            add_split(&mut sums, a, split);
            reduce3(rc, &std::array::from_fn(|w| word(&sums, w)))
        }
    }

    pub(super) unsafe fn quad_sums(
        field: &PowerField,
        weights: &[u64],
        constant: &[u64],
        rows: [&[u64]; 4],
        width: usize,
        run: usize,
        sources: &[(usize, usize)],
    ) -> [[u64; 4]; 8] {
        // SAFETY: the caller checked the row lengths and source ranges; run is even.
        unsafe {
            let rc = ReduceConsts::new(field);
            let mut acc = [[vdupq_n_u64(0); 3]; 8];
            for (base, &(s1, s2)) in (0..width).step_by(run).zip(sources) {
                for offset in (0..run).step_by(2) {
                    let split =
                        [0, 1].map(|k| load2(&weights[2 * k * width..], width, base + offset));
                    let b = rows.map(|row| mul_split(rc, &load2(row, width, s1 + offset), &split));
                    let y = rows.map(|row| load2(row, width, s2 + offset));
                    let terms = quad_terms(b, y, load2(constant, width, base + offset), |x, y| {
                        xor2(&x, &y)
                    });
                    for (acc, (b, y)) in acc.iter_mut().zip(terms) {
                        let p = karatsuba(&b, &y);
                        for s in 0..3 {
                            acc[s] = veorq_u64(acc[s], veorq_u64(p[0][s], p[1][s]));
                        }
                    }
                }
            }
            let finish = |[lo, mid, hi]: [uint64x2_t; 3]| {
                let acc = [lo, veorq_u64(mid, veorq_u64(lo, hi)), hi];
                let mut out = [0u64; 4];
                for (s, &sum) in acc.iter().enumerate() {
                    out[s] ^= vgetq_lane_u64(sum, 0);
                    out[s + 1] ^= vgetq_lane_u64(sum, 1);
                }
                out
            };
            acc.map(finish)
        }
    }

    #[inline(always)]
    pub(super) unsafe fn reduce_row(
        field: &PowerField,
        dst: &mut [u64],
        wide: &[u64],
        width: usize,
    ) {
        // SAFETY: the caller checked both row lengths and that width is even.
        unsafe {
            let rc = ReduceConsts::new(field);
            for j in (0..width).step_by(2) {
                let w: [uint64x2_t; 3] =
                    std::array::from_fn(|k| vld1q_u64(wide.as_ptr().add(k * width + j)));
                store2(dst, width, j, &reduce3(rc, &w));
            }
        }
    }

    pub(super) unsafe fn fold_row<const N: usize>(
        field: &PowerField,
        dst: &mut [u64],
        lo: &[u64],
        others: [(&[u64], &Element); N],
        width: usize,
    ) {
        // SAFETY: the caller checked all row lengths and that width is even.
        unsafe {
            let rc = ReduceConsts::new(field);
            let others = others
                .map(|(row, weight)| (row, field.split(weight).map(|c| c.map(|x| vdupq_n_u64(x)))));
            for j in (0..width).step_by(2) {
                let l = load2(lo, width, j);
                let mut sums = [[vdupq_n_u64(0); 3]; 2];
                for (row, split) in &others {
                    add_split(&mut sums, &xor2(&l, &load2(row, width, j)), split);
                }
                let folded = reduce3(rc, &std::array::from_fn(|w| word(&sums, w)));
                store2(dst, width, j, &xor2(&l, &folded));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::test_rng::Rng;

    // keep: (c) compare row kernels with arithmetic in the standard field basis.
    #[test]
    fn arithmetic_matches_the_standard_basis() {
        let mut rng = Rng::new(41);
        let s = rng.ext();
        let field = PowerField::new(s).unwrap();
        for (width, run) in [(1, 1), (2, 2), (3, 1), (16, 8), (64, 8)] {
            for _ in 0..3 {
                let mut elements = || {
                    let values = rng.ext_vec(width);
                    let mut encoded = vec![0; FIELD_WORDS * width];
                    for (j, &value) in values.iter().enumerate() {
                        set(&mut encoded, width, j, &field.encode(value));
                    }
                    (values, encoded)
                };
                let (weights, encoded_weights) = elements();
                let (constant, encoded_constant) = elements();
                let inputs: [_; 4] = std::array::from_fn(|_| elements());
                let rows = inputs.each_ref().map(|(_, row)| row.as_slice());
                let sources: Vec<_> = (0..width)
                    .step_by(run)
                    .map(|base| ((base + run) % width, base))
                    .collect();
                let split = field.split_row(&encoded_weights, width);
                let sums = field.quad_sums(&split, &encoded_constant, rows, width, run, &sources);
                assert_eq!(
                    sums,
                    field.quad_sums_portable(&split, &encoded_constant, rows, width, run, &sources)
                );

                let value = |picked: &[usize], scale: F128| -> F128 {
                    let row: Vec<F128> = (0..width)
                        .map(|j| picked.iter().map(|&i| inputs[i].0[j]).sum())
                        .collect();
                    (0..width)
                        .map(|j| {
                            (weights[j] * row[(j + run) % width] + scale * constant[j]) * row[j]
                        })
                        .sum()
                };
                let affine = |i| value(&[i], F128::one());
                let quadratic = |picked| value(picked, F128::zero());
                let expected = [
                    affine(0),
                    quadratic(&[0, 1]),
                    affine(2),
                    quadratic(&[2, 3]),
                    affine(1),
                    quadratic(&[0, 2]),
                    quadratic(&[1, 3]),
                    quadratic(&[0, 1, 2, 3]),
                ];
                let eval = PolyEval::new(s, 32);
                assert_eq!(sums.map(|sum| eval.eval(&sum)), expected);
                assert_eq!(
                    eval.eval(&field.row_sum(
                        &split,
                        &encoded_constant,
                        rows[3],
                        width,
                        run,
                        &sources
                    )),
                    affine(3)
                );

                let pair = [rows[0], rows[1], rows[0], rows[1]];
                let sums = field.quad_sums(&split, &encoded_constant, pair, width, run, &sources);
                let [f0, q01, _, _, f1, _, _, _] = expected;
                let zero = F128::zero();
                assert_eq!(
                    sums.map(|sum| eval.eval(&sum)),
                    [f0, q01, f0, q01, f1, zero, zero, zero]
                );

                check_folds(&field, &inputs, width, [rng.ext(), rng.ext()]);
                let (mut fast, mut slow) = (vec![0u64; 2 * width], vec![0u64; 2 * width]);
                let wide: Vec<u64> = (0..3 * width).map(|_| rng.next_u64()).collect();
                field.reduce_row(&mut fast, &wide, width);
                field.reduce_row_portable(&mut slow, &wide, width);
                assert_eq!(fast, slow);
                let eval = PolyEval::new(s, 24);
                for j in 0..width {
                    let p = [wide[j], wide[width + j], wide[2 * width + j]];
                    assert_eq!(field.to_field(&get(&fast, width, j)), eval.eval(&p));
                }
            }
        }
    }

    fn check_folds(
        field: &PowerField,
        inputs: &[(Vec<F128>, Vec<u64>); 4],
        width: usize,
        [u, v]: [F128; 2],
    ) {
        let rows = inputs.each_ref().map(|(_, row)| row.as_slice());
        let zero = F128::zero();
        let (mut fast, mut slow) = (vec![0; FIELD_WORDS * width], vec![0; FIELD_WORDS * width]);
        for u in [u, zero] {
            let challenge = field.encode(u);
            let pair = [(rows[1], &challenge)];
            field.fold_row(&mut fast, rows[0], pair, width);
            field.fold_row_portable(&mut slow, rows[0], pair, width);
            assert_eq!(fast, slow);
            for j in 0..width {
                let [t0, t1, _, _] = inputs.each_ref().map(|(values, _)| values[j]);
                assert_eq!(field.to_field(&get(&fast, width, j)), t0 + u * (t0 + t1));
            }
        }
        for (u, v) in [(u, v), (zero, v), (u, zero), (zero, zero)] {
            let [w1, w2, w3] =
                [u * (F128::one() + v), (F128::one() + u) * v, u * v].map(|w| field.encode(w));
            let quad = [(rows[1], &w1), (rows[2], &w2), (rows[3], &w3)];
            field.fold_row(&mut fast, rows[0], quad, width);
            field.fold_row_portable(&mut slow, rows[0], quad, width);
            assert_eq!(fast, slow);
            for j in 0..width {
                let [t0, t1, t2, t3] = inputs.each_ref().map(|(values, _)| values[j]);
                let low = t0 + u * (t0 + t1);
                let high = t2 + u * (t2 + t3);
                assert_eq!(
                    field.to_field(&get(&fast, width, j)),
                    low + v * (low + high)
                );
            }
        }
    }
}
