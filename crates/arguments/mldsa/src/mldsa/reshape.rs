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

use crate::BitRow;
use nullstar_transcript::{FpProver, FpVerifier, ProverTr, Result, VerifierTr, Error};
use nullstar_field::prime::{eq_table, fp, grind_bits_fp, inv, one, zero, Fp};
use rayon::prelude::*;

/// Grinding of a reshape round (loss 2).
pub fn g_round() -> u32 {
    grind_bits_fp(2)
}

/// Wc(x) = Σ_c eq(r_call, c)·W(x, c) for every local bit x, from each call's bits (`calls[c]` holds 2^n_loc bits
/// as u64 words).
pub fn fold_calls(calls: &[impl BitRow], r_call: &[Fp], n_loc: usize) -> Vec<Fp> {
    fold_inner(calls, r_call, n_loc, None)
}

/// A matrix row word has one column per (call, local high coordinate).
/// Group the output slices by row so a worker owns disjoint destinations
/// in both layouts and reads each witness word just once.
pub(super) fn fold_matrix(
    calls: &[impl BitRow], r_call: &[Fp], n_loc: usize, t: usize,
) -> (Vec<Fp>, Vec<u64>) {
    assert!((10..=n_loc).contains(&t) && calls.len() >= 64 && calls.len() == 1 << r_call.len());
    let mut matrix = vec![0; calls.len() << (n_loc - 6)];
    let out = fold_inner(calls, r_call, n_loc, Some((t, &mut matrix)));
    (out, matrix)
}

fn fold_inner(
    calls: &[impl BitRow], r_call: &[Fp], n_loc: usize, matrix: Option<(usize, &mut [u64])>,
) -> Vec<Fp> {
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
        if let Some((t, matrix)) = matrix {
            let parts = 1 << (n_loc - t);
            let width = calls.len() * parts;
            let blocks = 1 << (t - 10);
            let mut tiles: Vec<_> = out.chunks_exact_mut(64 * 16).enumerate().collect();
            tiles.sort_unstable_by_key(|(i, _)| (i % blocks, i / blocks));
            matrix.par_chunks_exact_mut(16 * width)
                .zip_eq(tiles.par_chunks_exact_mut(parts))
                .for_each(|(rows, dst)| {
                    for (group, (tile, tabs)) in calls.chunks_exact(64).zip(tables.chunks_exact(8)).enumerate() {
                        for (part, (block, output)) in dst.iter_mut().enumerate() {
                            for (k, col) in output.chunks_exact_mut(64).enumerate() {
                                let mut masks = std::array::from_fn(|i| tile[i][16 * *block + k]);
                                let start = k * width + group * 64 * parts + part;
                                for (i, &word) in masks.iter().enumerate() {
                                    rows[start + i * parts] = word;
                                }
                                accumulate(col, &mut masks, tabs);
                            }
                        }
                    }
                });
            return out;
        }
        out.par_chunks_mut(64 * 16).enumerate().for_each(|(block, dst)| {
            for (tile, tabs) in calls.chunks_exact(64).zip(tables.chunks_exact(8)) {
                for (k, col) in dst.chunks_exact_mut(64).enumerate() {
                    let mut masks = std::array::from_fn(|i| tile[i][16 * block + k]);
                    accumulate(col, &mut masks, tabs);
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

#[inline(always)]
fn accumulate(col: &mut [Fp], masks: &mut [u64; 64], tabs: &[[Fp; 256]]) {
    nullstar_witness::transpose64(masks);
    for (x, mask) in col.iter_mut().zip(masks) {
        for (t, byte) in tabs.iter().zip(mask.to_le_bytes()) {
            *x += t[byte as usize];
        }
    }
}

#[test]
fn fused_matrix_matches_independent_layouts() {
    let mut rng = nullstar_transcript::TestRng(1717);
    let calls: Vec<Vec<_>> = (0..128).map(|_| (0..128).map(|_| rng.next_u64()).collect()).collect();
    let r: Vec<_> = (1..=7).map(fp).collect();
    let reference = fold_calls(&calls, &r, 13);
    for t in 10..=13 {
        let (folded, matrix) = fold_matrix(&calls, &r, 13, t);
        assert_eq!(folded, reference);
        let height = 1 << (t - 6);
        for (i, w) in calls.iter().flatten().enumerate() {
            assert_eq!(matrix[i % height * (matrix.len() / height) + i / height], *w);
        }
    }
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
    use nullstar_transcript::TestRng;
    use nullstar_field::prime::fp_u;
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
