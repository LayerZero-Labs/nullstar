//! Fixed-width arithmetic and advice for GLV decomposition.
pub const N: [u64; 4] = [0xBFD2_5E8C_D036_4141, 0xBAAE_DCE6_AF48_A03B, 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFF];
pub const A1: [u64; 2] = [0xE86C_90E4_9284_EB15, 0x3086_D221_A7D4_6BCD];
pub const B1: [u64; 2] = [0x6F54_7FA9_0ABF_E4C3, 0xE443_7ED6_010E_8828];
pub const A2: [u64; 3] = [0x57C1_108D_9D44_CFD8, 0x14CA_50F7_A8E2_F3F6, 1];

/// Advice words the check consumes after the template's six: β1 (3), ρ1 (5), β2 (3), ρ2 (5).
pub const EXTRA_ADVICE: usize = 16;

// ---------------------------------------------------------------------------------------------------------------
// Fixed-width little-endian limb arithmetic (for the honest advice and the constants; public for J4d's tests).
// ---------------------------------------------------------------------------------------------------------------

/// a · b, length len a + len b.
pub fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = out[i + j] as u128 + x as u128 * y as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

/// a + b, length max(len) + 1.
pub fn add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = vec![0u64; n + 1];
    let mut carry = 0u128;
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let t = a.get(i).copied().unwrap_or(0) as u128 + b.get(i).copied().unwrap_or(0) as u128 + carry;
        *o = t as u64;
        carry = t >> 64;
    }
    out[n] = carry as u64;
    out
}

/// a - b for a >= b (len a).
pub fn sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = a.to_vec();
    let mut borrow = 0u64;
    for (i, o) in out.iter_mut().enumerate() {
        let (d1, b1) = o.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (d2, b2) = d1.overflowing_sub(borrow);
        *o = d2;
        borrow = (b1 || b2) as u64;
    }
    out
}

/// a >= b.
pub fn ge(a: &[u64], b: &[u64]) -> bool {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
        if x != y {
            return x > y;
        }
    }
    true
}

/// (⌊a / d⌋, a mod d) by binary long division.
pub fn divrem(a: &[u64], d: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let bits = a.len() * 64;
    let mut q = vec![0u64; a.len()];
    let mut r = vec![0u64; d.len() + 1];
    for i in (0..bits).rev() {
        // r = 2r + bit_i(a)
        let mut carry = (a[i / 64] >> (i % 64)) & 1;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = *limb << 1 | carry;
            carry = next;
        }
        if ge(&r, d) {
            r = sub(&r, d);
            q[i / 64] |= 1 << (i % 64);
        }
    }
    (q, r)
}

/// The low n limbs of v (zero-padded).
pub fn limbs(v: &[u64], n: usize) -> Vec<u64> {
    (0..n).map(|i| v.get(i).copied().unwrap_or(0)).collect()
}

/// The check's honest advice for the scalar k (the four words at rs1): β1 (3 limbs), ρ1 (5), β2 (3), ρ2 (5).
pub fn advice(k: [u64; 4]) -> [u64; EXTRA_ADVICE] {
    let kp = if ge(&k, &N) { sub(&k, &N) } else { k.to_vec() };
    let two_n = add(&N, &N);
    let n_minus_1 = sub(&N, &[1]);
    let mut out = [0u64; EXTRA_ADVICE];
    for (j, c) in [&A1[..], &B1[..]].into_iter().enumerate() {
        let two_c = add(c, c);
        let num = add(&mul(&kp, &two_c), &n_minus_1);
        let (beta, rho) = divrem(&num, &two_n);
        out[8 * j..8 * j + 3].copy_from_slice(&limbs(&beta, 3));
        out[8 * j + 3..8 * j + 8].copy_from_slice(&limbs(&rho, 5));
    }
    out
}
