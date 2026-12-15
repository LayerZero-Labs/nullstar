// SPDX-License-Identifier: MIT OR Apache-2.0
//! The reshape sumcheck (specs/nullstar/mldsa.md V5.3): turns the prime lane's rank-one claim
//!   Σ_{x,c} u1[x]·eq(r_call, c)·W(x, c) = µ   (x ∈ {0,1}^19 a call's bits, c a call; over F_p)
//! into one evaluation W~_p(r* ‖ r_call) = v of W's multilinear extension over F_p, so that BitZ sees the claim
//! eq_p(r* ‖ r_call), which is a tensor at every split of the flat bit index. BitZ can then take the protocol's t
//! rule (t = 17 below 2^30 bits) instead of t = 19 fixed by the local region, and its columns stop being the calls.
//!
//! **Why no call rounds.** Σ_c eq(r_call, c)·W(x, c) is W~_p(x, r_call) by definition, so the sum is
//! Σ_x u1[x]·Wc(x) with Wc = W~_p(·, r_call): 19 rounds of degree 2 over the local variables (low first) end at
//! u1~(r*)·Wc~(r*), the prover sends v = Wc~(r*) = W~_p(r* ‖ r_call), and the verifier evaluates u1~(r*) itself:
//! O(2^19) field operations, independent of the number of calls.
//!
//! **Fiat–Shamir.** Each round sends (s(0), s(2)), grinds and draws r_v ∈ F_p: loss 2 (degree 2), grind_bits_fp(2).
//! A false µ makes the claim false; a false round survives with probability ≤ 2/p; a false v fails the final check
//! u1~(r*)·v = claim unless u1~(r*) = 0 (then BitZ is asked to prove W~_p = v, which binding catches unless v is
//! true). The output claim is a linear claim on W's bits over F_p with weights eq_p(r* ‖ r_call), which BitZ
//! proves as usual (its κ₀ argument holds for any canonical weights).

use crate::protocol::{FpProver, FpVerifier, ProverTr, Result, VerifierTr, Error};
use crate::subprotocols::fpcheck::field::{eq_table, fp, grind_bits_fp, inv, one, zero, Fp};
use rayon::prelude::*;

/// Grinding of a reshape round (loss 2).
pub fn g_round() -> u32 {
    grind_bits_fp(2)
}

/// Wc(x) = Σ_c eq(r_call, c)·W(x, c) for every local bit x, from each call's bits (`calls[c]` holds 2^n_loc bits
/// as u64 words).
pub fn fold_calls(calls: &[Vec<u64>], r_call: &[Fp], n_loc: usize) -> Vec<Fp> {
    let e = eq_table(r_call);
    let words = (1usize << n_loc) / 64;
    if calls.len() >= 64 && calls.len() == e.len() {
        // For each group of eight copy weights precompute all subset sums.
        // A 64x64 transpose gives eight selection bytes per output bit.
        let tables: Vec<_> = e
            .par_chunks_exact(8)
            .map(|chunk| {
                let mut table = [zero(); 256];
                for (i, &w) in chunk.iter().enumerate() {
                    let n = 1 << i;
                    for j in 0..n {
                        table[n + j] = table[j] + w;
                    }
                }
                table
            })
            .collect();
        let mut out = vec![zero(); words * 64];
        out.par_chunks_mut(64 * 16).enumerate().for_each(|(block, dst)| {
            for (tile, tabs) in calls.chunks_exact(64).zip(tables.chunks_exact(8)) {
                for (k, col) in dst.chunks_exact_mut(64).enumerate() {
                    let mut masks = std::array::from_fn(|i| tile[i][16 * block + k]);
                    crate::zkvm::witness::transpose64(&mut masks);
                    for (x, mask) in col.iter_mut().zip(masks) {
                        for (t, byte) in tabs.iter().zip(mask.to_le_bytes()) {
                            *x += t[byte as usize];
                        }
                    }
                }
            }
        });
        return out;
    }
    (0..words)
        .into_par_iter()
        .flat_map_iter(|wi| {
            let mut out = [zero(); 64];
            for (c, bits) in calls.iter().enumerate() {
                let mut x = bits[wi];
                while x != 0 {
                    let j = x.trailing_zeros() as usize;
                    out[j] += e[c];
                    x &= x - 1;
                }
            }
            out
        })
        .collect()
}

/// s(r) of a quadratic from s(0), s(1), s(2).
fn interp2(s: [Fp; 3], r: Fp) -> Fp {
    let i2 = inv(fp(2)).unwrap_or_else(zero);
    let (a, b, c) = (r - one(), r - fp(2), r);
    s[0] * a * b * i2 - s[1] * c * b + s[2] * c * a * i2
}

fn fold(t: &mut Vec<Fp>, r: Fp) {
    let h = t.len() / 2;
    let n: Vec<Fp> = (0..h).into_par_iter().with_min_len(1 << 12).map(|y| t[2 * y] + r * (t[2 * y + 1] - t[2 * y])).collect();
    *t = n;
}

/// Prover: reduce Σ_x u1[x]·wc[x] = claim to (r*, v = wc~(r*)).
pub fn prove<T: ProverTr + ?Sized>(tr: &mut T, mut u1: Vec<Fp>, mut wc: Vec<Fp>, mut claim: Fp) -> Result<(Vec<Fp>, Fp)> {
    let n = u1.len().trailing_zeros() as usize;
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let h = u1.len() / 2;
        let s: [Fp; 3] = (0..h)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|y| {
                let (a0, a1, b0, b1) = (u1[2 * y], u1[2 * y + 1], wc[2 * y], wc[2 * y + 1]);
                let (da, db) = (a1 - a0, b1 - b0);
                [a0 * b0, a1 * b1, (a1 + da) * (b1 + db)]
            })
            .reduce(|| [zero(); 3], |x, y| [x[0] + y[0], x[1] + y[1], x[2] + y[2]]);
        if s[0] + s[1] != claim {
            return Err(Error::Witness("reshape: the claim is false"));
        }
        tr.send_fp(&[s[0], s[2]]);
        tr.grind(g_round());
        let rv = tr.challenge_fp();
        claim = interp2(s, rv);
        fold(&mut u1, rv);
        fold(&mut wc, rv);
        r.push(rv);
    }
    tr.send_fp(&[wc[0]]);
    Ok((r, wc[0]))
}

/// Verifier: the rounds, then the final check with u1~(r*) (computed from the dense u1 here: O(2^n)).
pub fn verify<T: VerifierTr + ?Sized>(tr: &mut T, u1: &[Fp], mut claim: Fp) -> Result<(Vec<Fp>, Fp)> {
    let n = u1.len().trailing_zeros() as usize;
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let m = tr.recv_fp(2)?;
        tr.check_grind(g_round())?;
        let rv = tr.challenge_fp();
        claim = interp2([m[0], claim - m[0], m[1]], rv);
        r.push(rv);
    }
    let v = tr.recv_fp(1)?[0];
    let e = eq_table(&r);
    let u_at: Fp = u1.par_iter().zip(e.par_iter()).with_min_len(1 << 12).map(|(&a, &b)| a * b).reduce(zero, |a, b| a + b);
    if u_at * v != claim {
        return Err(Error::Reject("reshape: final evaluation"));
    }
    Ok((r, v))
}

#[cfg(test)]
#[test]
fn subset_folds_match_scalar_prime_sums() {
    use crate::protocol::TestRng;
    use crate::subprotocols::fpcheck::field::fp_u;
    let mut rng = TestRng(0x673);
    for log in [5, 6, 7, 9] {
        let pt: Vec<_> = (0..log)
            .map(|_| fp_u((rng.next_u64() as u128) << 64 | rng.next_u64() as u128))
            .collect();
        let cols: Vec<Vec<u64>> = (0..1 << log)
            .map(|_| (0..32).map(|_| rng.next_u64()).collect())
            .collect();
        let weights = eq_table(&pt);
        let out = fold_calls(&cols, &pt, 11);
        for (i, &value) in out.iter().enumerate() {
            let direct = cols.iter().zip(&weights).fold(
                zero(),
                |a, (w, &e)| if w[i / 64] >> (i % 64) & 1 == 1 { a + e } else { a },
            );
            assert_eq!(value, direct);
        }
    }
}
