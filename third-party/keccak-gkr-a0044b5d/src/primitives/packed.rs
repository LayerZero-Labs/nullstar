//! Raw polynomial limbs for the packed prover kernels.
use jolt_field::F128;

/// Bits in the fixed binary extension field.
#[cfg(feature = "prover")]
pub(crate) const FIELD_BITS: usize = u128::BITS as usize;
/// Bits in a polynomial storage word.
pub(crate) const WORD_BITS: usize = u64::BITS as usize;
/// Words in a field element.
#[cfg(feature = "prover")]
pub(crate) const FIELD_WORDS: usize = FIELD_BITS / WORD_BITS;

#[inline]
pub(crate) const fn from_limbs(low: u64, high: u64) -> F128 {
    F128::from_raw((low as u128) | ((high as u128) << WORD_BITS))
}

#[allow(unsafe_code)] // Carry-less multiplication intrinsics.
#[allow(clippy::inline_always)] // Packed kernels call `mul_wide` inside their inner loops.
#[cfg(feature = "prover")]
pub mod gf2_64 {
    /// Carryless polynomial product; no GF(2^64) reduction.
    ///
    /// A target that enables PMULL (`aes` on aarch64) or PCLMULQDQ uses the
    /// instruction inline. Otherwise each call asks the CPU, whose answer std
    /// caches: the default `x86_64` and `aarch64-unknown-linux-gnu` targets
    /// enable neither, yet the CPUs they run on usually have one, and the
    /// portable loop is about nine times slower per product.
    #[inline(always)]
    pub fn mul_wide(a: u64, b: u64) -> u128 {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        // SAFETY: AES/PMULL is enabled at compile time; the operands are values.
        unsafe {
            core::arch::aarch64::vmull_p64(a, b)
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        // SAFETY: PCLMULQDQ is enabled at compile time.
        unsafe {
            clmul_x86(a, b)
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: the CPU reports AES/PMULL.
                unsafe { clmul_aarch64(a, b) }
            } else {
                portable(a, b)
            }
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
        {
            if std::arch::is_x86_feature_detected!("pclmulqdq") {
                // SAFETY: the CPU reports PCLMULQDQ.
                unsafe { clmul_x86(a, b) }
            } else {
                portable(a, b)
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            portable(a, b)
        }
    }

    #[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
    #[target_feature(enable = "aes")]
    #[inline]
    unsafe fn clmul_aarch64(a: u64, b: u64) -> u128 {
        core::arch::aarch64::vmull_p64(a, b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "pclmulqdq")]
    #[inline]
    unsafe fn clmul_x86(a: u64, b: u64) -> u128 {
        use core::arch::x86_64::{_mm_clmulepi64_si128, _mm_set_epi64x};
        // SAFETY: the vector and u128 have identical size.
        unsafe {
            core::mem::transmute(_mm_clmulepi64_si128::<0>(
                _mm_set_epi64x(0, a.cast_signed()),
                _mm_set_epi64x(0, b.cast_signed()),
            ))
        }
    }

    /// Shift-and-xor product for CPUs without a carry-less multiply.
    #[cfg_attr(
        any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq")
        ),
        allow(dead_code)
    )]
    pub(crate) fn portable(a: u64, b: u64) -> u128 {
        (0..64)
            .filter(|i| b >> i & 1 != 0)
            .fold(0, |acc, i| acc ^ (u128::from(a) << i))
    }
}
