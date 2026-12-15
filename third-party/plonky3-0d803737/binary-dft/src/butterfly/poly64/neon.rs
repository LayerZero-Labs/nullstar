// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.
//! Paired polynomial-field butterflies without extracting scalar lanes.
//! NULLSTAR FORK (prover-only). Use explicit lane loops in the
//! forward and inverse kernels to avoid out-of-line array combinators.

use core::arch::aarch64::*;

use p3_binary_field::Poly64;

/// Apply each butterfly to two words at a time, returning the covered prefix length.
#[inline]
pub(super) fn butterfly<const INVERSE: bool>(
    lo: &mut [Poly64],
    hi: &mut [Poly64],
    t: Poly64,
) -> usize {
    let covered = lo.len() / 2 * 2;
    // SAFETY: both slices have the same length and each iteration accesses two valid elements.
    // The module is only compiled when the carryless-multiply feature is enabled.
    unsafe {
        let twiddle = vdupq_n_u64(t.to_bits());
        let bulk = covered / 8 * 8;
        for start in (0..bulk).step_by(8) {
            // Independent pairs let the multiply chains overlap. Array
            // map/from_fn can turn into calls in downstream monomorphizations.
            for offset in [0, 2, 4, 6] {
                let i = start + offset;
                let x = vld1q_u64(lo.as_ptr().add(i).cast());
                let y = vld1q_u64(hi.as_ptr().add(i).cast());
                let rhs = if INVERSE { veorq_u64(y, x) } else { y };
                let out = veorq_u64(x, multiply(rhs, twiddle));
                vst1q_u64(lo.as_mut_ptr().add(i).cast(), out);
                vst1q_u64(
                    hi.as_mut_ptr().add(i).cast(),
                    if INVERSE { rhs } else { veorq_u64(rhs, out) },
                );
            }
        }
        for start in (bulk..covered).step_by(2) {
            let low = vld1q_u64(lo.as_ptr().add(start).cast());
            let high = vld1q_u64(hi.as_ptr().add(start).cast());
            let high = if INVERSE { veorq_u64(high, low) } else { high };
            let low = veorq_u64(low, multiply(high, twiddle));
            let high = if INVERSE { high } else { veorq_u64(high, low) };
            vst1q_u64(lo.as_mut_ptr().add(start).cast(), low);
            vst1q_u64(hi.as_mut_ptr().add(start).cast(), high);
        }
    }
    covered
}

/// Keep eight rows in registers through all twelve butterflies of three stages.
#[inline]
pub(super) fn radix8<const INVERSE: bool>(rows: &mut [&mut [Poly64]; 8], t: &[Poly64; 7]) -> usize {
    let covered = rows[0].len() / 2 * 2;
    let bulk = covered / 4 * 4;
    radix8_groups::<INVERSE, 2>(rows, t, 0..bulk);
    radix8_groups::<INVERSE, 1>(rows, t, bulk..covered);
    covered
}

/// Process independent lane pairs together to overlap their multiplication chains.
#[inline(always)]
fn radix8_groups<const INVERSE: bool, const PAIRS: usize>(
    rows: &mut [&mut [Poly64]; 8],
    t: &[Poly64; 7],
    range: core::ops::Range<usize>,
) {
    // SAFETY: the caller checked equal row lengths. Every load/store covers one valid
    // pair in a disjoint row, and this module requires the carryless-multiply feature.
    unsafe {
        let mut twiddles = [vdupq_n_u64(0); 7];
        for j in 0..7 {
            twiddles[j] = vdupq_n_u64(t[j].to_bits());
        }
        for start in range.step_by(2 * PAIRS) {
            let mut values = [[vdupq_n_u64(0); PAIRS]; 8];
            for row in 0..8 {
                for pair in 0..PAIRS {
                    values[row][pair] =
                        vld1q_u64(rows[row].as_ptr().add(start + 2 * pair).cast());
                }
            }
            macro_rules! step {
                ($lo:literal, $hi:literal, $t:literal) => {{
                    for pair in 0..PAIRS {
                        let mut lo = values[$lo][pair];
                        let mut hi = values[$hi][pair];
                        if INVERSE {
                            hi = veorq_u64(hi, lo);
                        }
                        if t[$t].to_bits() != 0 {
                            lo = veorq_u64(lo, multiply(hi, twiddles[$t]));
                        }
                        if !INVERSE {
                            hi = veorq_u64(hi, lo);
                        }
                        values[$lo][pair] = lo;
                        values[$hi][pair] = hi;
                    }
                }};
            }
            if INVERSE {
                step!(0, 1, 3);
                step!(2, 3, 4);
                step!(4, 5, 5);
                step!(6, 7, 6);
                step!(0, 2, 1);
                step!(1, 3, 1);
                step!(4, 6, 2);
                step!(5, 7, 2);
                step!(0, 4, 0);
                step!(1, 5, 0);
                step!(2, 6, 0);
                step!(3, 7, 0);
            } else {
                step!(0, 4, 0);
                step!(1, 5, 0);
                step!(2, 6, 0);
                step!(3, 7, 0);
                step!(0, 2, 1);
                step!(1, 3, 1);
                step!(4, 6, 2);
                step!(5, 7, 2);
                step!(0, 1, 3);
                step!(2, 3, 4);
                step!(4, 5, 5);
                step!(6, 7, 6);
            }
            for row in 0..8 {
                for pair in 0..PAIRS {
                    vst1q_u64(
                        rows[row].as_mut_ptr().add(start + 2 * pair).cast(),
                        values[row][pair],
                    );
                }
            }
        }
    }
}

/// Multiply and reduce two independent word products in the vector register file.
///
/// # Safety
/// Requires carryless multiplication enabled by the enclosing module's target gate.
#[inline(always)]
unsafe fn multiply(value: uint64x2_t, twiddle: uint64x2_t) -> uint64x2_t {
    // SAFETY: all operations use registers and the module requires the multiplication feature.
    unsafe {
        let a = vreinterpretq_p64_u64(value);
        let b = vreinterpretq_p64_u64(twiddle);
        let p0 = vreinterpretq_u64_p128(vmull_p64(vgetq_lane_p64::<0>(a), vgetq_lane_p64::<0>(b)));
        let p1 = vreinterpretq_u64_p128(vmull_high_p64(a, b));
        let tail = vreinterpretq_p64_u64(vdupq_n_u64(0x1b));
        let t0 = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(p0), tail));
        let t1 = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(p1), tail));
        let u0 = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(t0), tail));
        let u1 = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(t1), tail));
        let (mut e0, mut e1) = (xor3(p0, t0, u0), xor3(p1, t1, u1));
        // Keep the reductions separate until their low lanes are interleaved.
        core::arch::asm!(
            "/* {0:v} {1:v} */",
            inout(vreg) e0,
            inout(vreg) e1,
            options(pure, nomem, nostack, preserves_flags)
        );
        vzip1q_u64(e0, e1)
    }
}

/// Sum three vectors, using the three-input instruction when available.
#[inline(always)]
unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    // SAFETY: the optional instruction is guarded by its compile-time target feature.
    #[cfg(target_feature = "sha3")]
    {
        unsafe { veor3q_u64(a, b, c) }
    }
    #[cfg(not(target_feature = "sha3"))]
    {
        unsafe { veorq_u64(a, veorq_u64(b, c)) }
    }
}
