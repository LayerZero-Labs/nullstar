//! LSB-first interpolation for the packed permutation reduction.
use crate::{VerifierError, F128};
use jolt_field::{One, Zero};
pub fn eq_table(r: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::zero(); 1 << r.len()];
    eq_table_into(r, &mut out);
    out
}

#[cfg(feature = "prover")]
pub(crate) fn try_eq_table(r: &[F128]) -> Result<Vec<F128>, crate::ProveError> {
    use crate::ProveError;

    let bits = u32::try_from(r.len()).map_err(|_| ProveError::Memory)?;
    let len = 1_usize.checked_shl(bits).ok_or(ProveError::Memory)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| ProveError::Memory)?;
    out.resize(len, F128::zero());
    eq_table_into(r, &mut out);
    Ok(out)
}

pub(crate) fn eq_table_into(r: &[F128], out: &mut [F128]) {
    out[0] = F128::one();
    for (i, &r) in r.iter().enumerate() {
        for j in 0..1 << i {
            let hi = out[j] * r;
            out[j + (1 << i)] = hi;
            out[j] += hi;
        }
    }
}

pub fn poly_eval(a: &[F128], x: F128) -> F128 {
    a.iter().rev().fold(F128::zero(), |acc, &a| acc * x + a)
}
pub fn dot(a: &[F128], b: &[F128]) -> F128 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}
pub fn multilinear_eval(a: &[F128], r: &[F128]) -> Result<F128, VerifierError> {
    if a.len() != 1 << r.len() {
        return Err(VerifierError::Shape);
    }
    Ok(dot(a, &eq_table(r)))
}
