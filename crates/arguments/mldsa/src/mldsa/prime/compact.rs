// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lift the forward NTT matrix M to integers once. Prove
//! M w - A (M z) + (M c) t = 0 mod q in every NTT slot.
//! This is equivalent to the original equation because M is invertible mod q.
//! We shift M z and M c by fixed multiples of q to keep the prover's scratch
//! columns unsigned. Their evaluations are linear in the original bits.
use super::*;
use nullstar_field::prime::Acc;

const Z_SHIFT: u64 = N as u64 * Q as u64 * GAMMA1 as u64;
const C_SHIFT: u64 = N as u64 * Q as u64;

// Include one sign bit. The bound below accounts for all encoded inputs.
pub(super) const QUOTIENT_BITS: usize =
    1 + L.next_power_of_two().ilog2() as usize + LOG_N + 23 + Z_BITS;

fn forward() -> &'static [[u32; N]] {
    static M: std::sync::OnceLock<Vec<[u32; N]>> = std::sync::OnceLock::new();
    M.get_or_init(|| matrices().0)
}

pub(super) fn ranges_fit() -> bool {
    let q = Q as u128;
    let max_sum = N as u128 * (q - 1);
    // |z| <= gamma1, |cp-cn| <= 1. Bound w using the raw u and R0
    // widths, even before the Boolean circuit checks their ranges.
    let z = Z_SHIFT as u128 + max_sum * GAMMA1 as u128;
    let c = C_SHIFT as u128 + max_sum;
    let w = max_sum * (2 * GAMMA2 as u128 * ((1 << U_BITS) - 1) + (1 << R0_BITS));
    let numerator = w + (q - 1) * (c + L as u128 * z);
    let capacity = q * G_OFF as u128;
    // The split profile checks the catalog's signed source digit span.
    // Allow its entire envelope in the no-wrap bound, including the offset.
    let max_term = capacity + q * (1u128 << 80);
    forward().iter().flatten().all(|&x| x < Q)
        && z.max(c).max(w) <= u64::MAX as u128
        && numerator < capacity
        && numerator + max_term < nullstar_fpcheck::P / 2
}

fn dot(row: &[u32; N], input: &[i32; N]) -> i64 {
    row.iter()
        .zip(input)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum()
}

// Zh, Ch and Wh are temporary zerocheck inputs only. The three transform
// quotients and the coefficient column W are never allocated.
pub(super) fn fill(t: &Trace, words: &mut Words) {
    let matrix = forward();
    for j in 0..L {
        let z = t.z_enc[j].map(|e| GAMMA1 as i32 - e as i32);
        for (s, row) in matrix.iter().enumerate() {
            words.get_mut(Grp::Zh)[j * N + s] = (Z_SHIFT as i64 + dot(row, &z)) as u64;
        }
    }
    let c = t.c.map(i32::from);
    for (s, row) in matrix.iter().enumerate() {
        words.get_mut(Grp::Ch)[s] = (C_SHIFT as i64 + dot(row, &c)) as u64;
    }
    for i in 0..K {
        let w = t.w[i].map(|x| x as i32);
        for (s, row) in matrix.iter().enumerate() {
            let x = i * N + s;
            let wh = dot(row, &w);
            words.get_mut(Grp::Wh)[x] = wh as u64;
            let mut acc = wh as i128 + words.get(Grp::Ch)[s] as i128 * t.t1_hat[i][s] as i128;
            for j in 0..L {
                acc -= t.a_hat[i][j][s] as i128 * words.get(Grp::Zh)[j * N + s] as i128;
            }
            let quotient = acc / Q as i128;
            assert_eq!(quotient * Q as i128, acc, "compact NTT relation");
            words.get_mut(Grp::G)[x] = u64::try_from(quotient + G_OFF as i128).unwrap();
        }
    }
}

fn transpose(slot: &[Fp]) -> [Fp; N] {
    let mut v = [Acc::default(); N];
    for (&weight, row) in slot.iter().zip(forward()) {
        for (a, &m) in v.iter_mut().zip(row) {
            a.fmadd_u64(weight, u64::from(m));
        }
    }
    v.map(|a| a.reduce())
}

pub(super) fn coefficients<'a>(r: &'a [Fp], evals: &[Fp]) -> arithmetic::Claims<'a> {
    arithmetic::Claims {
        v: transpose(&eq_table(&r[..LOG_N])),
        r,
        z: std::array::from_fn(|j| evals[I_ZH + j] - fp(Z_SHIFT)),
        w: evals[I_WH],
        c: evals[I_CH] - fp(C_SHIFT),
    }
}

// The first round can read the packed integer columns directly. Avoid
// materializing all twelve field columns before their first fold.
fn source(w: &Words, i: usize, s: usize) -> [u64; INPUTS] {
    let mut a = [0; INPUTS];
    a[I_WH] = w.get(Grp::Wh)[i * N + s];
    for j in 0..L {
        a[I_AH + j] = w.get(Grp::Ah)[(i * L + j) * N + s];
        a[I_ZH + j] = w.get(Grp::Zh)[j * N + s];
    }
    a[I_CH] = w.get(Grp::Ch)[s];
    a[I_TH] = w.get(Grp::Th)[i * N + s];
    a[I_G] = w.get(Grp::G)[i * N + s];
    a
}

// Each product has one public factor below 2^23. The signed sums
// and the differences of products therefore fit comfortably in i128.
fn check_source(x: &[u64; INPUTS]) -> bool {
    if x[I_TH] >= Q as u64 || x[I_AH..I_ZH].iter().any(|&a| a >= Q as u64) {
        return false;
    }
    let mut v = x[I_WH] as i128
        + x[I_CH] as i128 * x[I_TH] as i128
        + Q as i128 * (G_OFF as i128 - x[I_G] as i128);
    for j in 0..L {
        v -= x[I_AH + j] as i128 * x[I_ZH + j] as i128;
    }
    v == 0
}

pub(super) fn first_round(calls: &[Words], tau: &[Fp]) -> Result<[Fp; 4]> {
    let local = eq_table(&tau[1..LOG_ROWS]);
    let weights = eq_table(&tau[LOG_ROWS..]);
    let lead = calls
        .par_iter()
        .zip_eq(weights.par_iter())
        .map(|(w, &weight)| {
            let mut sum = Acc::default();
            for i in 0..K {
                for s in (0..N).step_by(2) {
                    let x = source(w, i, s);
                    let y = source(w, i, s + 1);
                    if !check_source(&x) || !check_source(&y) {
                        return Err(Error::Witness("invalid streamed zerocheck row"));
                    }
                    let d = |k: usize| y[k] as i128 - x[k] as i128;
                    let mut a = d(I_CH) * d(I_TH);
                    for j in 0..L {
                        a -= d(I_AH + j) * d(I_ZH + j);
                    }
                    let e = local[(i * N + s) / 2];
                    sum.fmadd_u128(if a < 0 { -e } else { e }, a.unsigned_abs());
                }
            }
            Ok(weight * sum.reduce())
        })
        .try_reduce(zero, |a, b| Ok(a + b))?;
    // Both endpoints vanish, so the unweighted quadratic is lead*t*(t-1).
    let eq = |t| nullstar_field::prime::eq1(tau[0], fp(t));
    Ok([zero(), zero(), eq(2) * fp(2) * lead, eq(3) * fp(6) * lead])
}

pub(super) fn first_fold(calls: &[Words], t: Fp) -> Vec<[Fp; INPUTS]> {
    use nullstar_field::prime::mul_u64;
    let u = one() - t;
    (0..calls.len() * (K * N / 2))
        .into_par_iter()
        .with_min_len(512)
        .map(|j| {
            let w = &calls[j / (K * N / 2)];
            let i = 2 * j / N % K;
            let s = 2 * j % N;
            let a = source(w, i, s);
            let b = source(w, i, s + 1);
            std::array::from_fn(|k| mul_u64(u, a[k]) + mul_u64(t, b[k]))
        })
        .collect()
}
