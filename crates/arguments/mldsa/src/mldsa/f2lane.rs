// SPDX-License-Identifier: MIT OR Apache-2.0
//! The F2 lane's proof (specs/nullstar/mldsa.md V4.1): the uniform GF(2) R1CS of [`super::f2`] on every call,
//! proved over K = GF(2^128), ending in one evaluation of W's multilinear extension over K.
//!
//! **Statement.** For every call c and row i: A_i(w_c)·B_i(w_c) = C_i(w_c) over GF(2), where A_i(w) = ⊕ bits ⊕ one.
//! In characteristic 2 the XOR is the sum in K, so A_i(w) = Σ_b A[i][b]·w(b) + one_i exactly, and the relation is
//! Σ_{i,c} eq(τ, (i, c))·(A·B + C)(i, c) = 0 for a random τ iff every row holds (Schwartz–Zippel, degree m + b).
//!
//! **Protocol.** After W's commitment and the label:
//! 1. τ ∈ K^(m+b) (loss m + b); m + b rounds of degree 3 (loss 3 each), rows low, calls high; the prover sends
//!    (A·z)~(r), (B·z)~(r), (C·z)~(r) and the verifier checks eq(τ, r)·(a·b + c) against the last claim. The prover
//!    is [`zerocheck_bits`]: A·z, B·z, C·z stay bit-packed for the first rounds and eq is never tabulated in full.
//! 2. γ (loss 2): Σ_b u(b)·W~(b, r_call) = a + γb + γ²c + κ with u(b) = Σ_i eq(r_row, i)·(A + γB + γ²C)[i][b]
//!    and κ the constants' part. u and κ are computed by the verifier from the circuit in O(nonzeros), independent of
//!    the number of calls.
//! 3. The reshape sumcheck over the 21 local variables (degree 2, loss 2 each) reduces it to W~(r* ‖ r_call) = v,
//!    the lane's output claim, opened by W's commitment.

use super::f2::{Circuit, Lin, CALL_LOG};
use nullstar_polynomial::eq::eq_table_par;
use nullstar_transcript::{compressed_eval, eq1, grind_bits, one, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;

pub const LABEL: &[u8] = super::params::F2_LABEL;

/// The lane's output: W~(point) = value, point over W's flat index x + 2^21·c (21 local coordinates, then b).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WEval {
    pub point: Vec<K>,
    pub value: K,
}

fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], m: usize, b: usize) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [CALL_LOG, m, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// Bit tables of A·z, B·z, C·z over x = i + 2^m·c (packed u64).
pub(super) fn bit_tables(circ: &Circuit, m: usize, calls: &[Vec<u64>]) -> [Vec<u64>; 3] {
    let rows = 1usize << m;
    let _span = nullstar_runtime::measure::span("binary.apply_rows");
    if calls.len() >= 64 && calls.len().is_multiple_of(64) && rows >= calls[0].len() {
        return crate::binary::apply_rows(calls, circ.rows.len(), rows / 64, |i, wires| {
            let form = |l: &Lin| l.bits.iter().fold(if l.one { u64::MAX } else { 0 }, |x, &j| x ^ wires[j as usize]);
            let row = &circ.rows[i];
            [form(&row.a), form(&row.b), form(&row.c)]
        });
    }
    let words = (rows * calls.len()).div_ceil(64);
    let mk = |sel: fn(&super::f2::Row) -> &Lin| -> Vec<u64> {
        let mut t = vec![0u64; words];
        t.par_chunks_mut(rows / 64).enumerate().for_each(|(wi, chunk)| {
            // chunk wi covers x ∈ [64·wi·(rows/64)...]: one call when rows ≥ 64.
            let c = wi;
            let w = &calls[c];
            for (k, word) in chunk.iter_mut().enumerate() {
                let mut acc = 0u64;
                for j in 0..64 {
                    let i = k * 64 + j;
                    if i < circ.rows.len() && sel(&circ.rows[i]).eval(w) {
                        acc |= 1 << j;
                    }
                }
                *word = acc;
            }
        });
        t
    };
    assert!(rows >= 64);
    [mk(|r| &r.a), mk(|r| &r.b), mk(|r| &r.c)]
}

/// The verifier-side weights u(b) (2^21 entries) and constant κ from the circuit, at the row point and γ:
/// u = u_A + γ·u_B + γ²·u_C with u_M(b) = Σ_i eq(r_row, i)·M[i][b], one dense accumulator per matrix (3 threads).
pub fn weights(circ: &Circuit, r_row: &[K], gamma: K) -> (Vec<K>, K) {
    layer_weights(circ, r_row, gamma, 1 << CALL_LOG)
}

fn layer_weights(circ: &Circuit, r_row: &[K], gamma: K, n: usize) -> (Vec<K>, K) {
    let e = eq_table_par(r_row);
    let acc = |sel: fn(&super::f2::Row) -> &Lin| -> (Vec<K>, K) {
        let mut u = vec![zero(); n];
        let mut k = zero();
        for (row, &ei) in circ.rows.iter().zip(&e) {
            let lin = sel(row);
            if lin.one {
                k += ei;
            }
            for &bb in &lin.bits {
                u[bb as usize] += ei;
            }
        }
        (u, k)
    };
    let ((ua, ka), ((ub, kb_), (uc, kc))) =
        rayon::join(|| acc(|r| &r.a), || rayon::join(|| acc(|r| &r.b), || acc(|r| &r.c)));
    let g2 = gamma * gamma;
    let u: Vec<K> = ua.par_iter().zip(ub.par_iter()).zip(uc.par_iter()).with_min_len(1 << 14).map(|((&a, &b), &c)| a + gamma * b + g2 * c).collect();
    (u, ka + gamma * kb_ + g2 * kc)
}

/// Grinding: τ (loss m + b), rounds (3), γ (2), reshape rounds (2).
fn g_tau(l: usize) -> u32 {
    grind_bits(l as u64)
}

/// Prove the circuit on every call (2^b calls, each 2^21 bits), W committed as `commitment`.
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], circ: &Circuit, calls: &[Vec<u64>]) -> Result<WEval> {
    prove_with(tr, commitment, circ, calls, Prover::Fast)
}

pub(crate) fn prove_with<T: ProverTr + Labeled + ?Sized>(
    tr: &mut T,
    commitment: &[u8],
    circ: &Circuit,
    calls: &[Vec<u64>],
    how: Prover,
) -> Result<WEval> {
    assert!(calls.len().is_power_of_two());
    let b = calls.len().trailing_zeros() as usize;
    let m = circ.log_rows().max(6);
    let l = m + b;
    bind(tr, commitment, m, b);
    tr.grind(g_tau(l));
    let tau = tr.challenges(l);
    let tables = bit_tables(circ, m, calls);
    // Honest check: every row holds on every call (padding rows are 0·0 = 0).
    let [ta, tb, tc] = &tables;
    if ta.par_iter().zip(tb.par_iter()).zip(tc.par_iter()).any(|((&a, &b), &c)| (a & b) ^ c != 0) {
        return Err(Error::Witness("mldsa F2 lane: a row is violated"));
    }
    reduce_layer(tr, circ, calls, tables, WEval { point: tau, value: zero() }, how)
}

/// Reduce one claim on the layer of A·B+C gates to a claim on its input.
pub(super) fn reduce_layer<T: ProverTr + ?Sized>(
    tr: &mut T, circ: &Circuit, calls: &[Vec<u64>], tables: [Vec<u64>; 3], output: WEval, how: Prover,
) -> Result<WEval> {
    let m = circ.log_rows().max(6);
    let (r, [va, vb, vc]) = zerocheck_bits(tr, &output.point, tables, output.value, how)?;
    tr.send(&[va, vb, vc]);
    tr.grind(grind_bits(2));
    let gamma = tr.challenge();
    // Reshape: Σ_x u(x)·Wc(x) with Wc = W~(·, r_call).
    let (r_row, r_call) = r.split_at(m);
    let _span = nullstar_runtime::measure::span("binary.weights_and_fold");
    let ((u, kappa), wc) = rayon::join(|| layer_weights(circ, r_row, gamma, calls[0].len() * 64), || fold_calls_k(calls, r_call));
    drop(_span);
    let target = va + gamma * vb + gamma * gamma * vc + kappa;
    let (r_star, v) = reshape_prove(tr, u, wc, target)?;
    Ok(WEval { point: r_star.into_iter().chain(r_call.iter().copied()).collect(), value: v })
}

pub(crate) use nullstar_sumcheck::bits::{zerocheck_bits, Prover};
#[cfg(test)]
use nullstar_sumcheck::bits::{kb, bit};

/// Wc(x) = Σ_c eq(r_call, c)·W(x, c) over K.
pub fn fold_calls_k(calls: &[Vec<u64>], r_call: &[K]) -> Vec<K> {
    crate::binary::fold_bits(calls, 0, calls[0].len(), r_call)
}

/// The reshape sumcheck over K: Σ_x u(x)·wc(x) = claim → (r*, wc~(r*)). Degree 2: sends (c0, c2).
pub fn reshape_prove<T: ProverTr + ?Sized>(tr: &mut T, u: Vec<K>, wc: Vec<K>, claim: K) -> Result<(Vec<K>, K)> {
    let n = u.len().trailing_zeros() as usize;
    let (r, a, b, final_claim) = nullstar_sumcheck::dense_product_rounds(tr, u, wc, claim, n, grind_bits(2));
    if a * b != final_claim {
        return Err(Error::Witness("mldsa reshape over K: the claim is false"));
    }
    tr.send(&[b]);
    Ok((r, b))
}

/// Verifier side of [`reshape_prove`]; `u` is the verifier's own weight table.
pub fn reshape_verify<V: VerifierTr + ?Sized>(tr: &mut V, u: &[K], mut claim: K) -> Result<(Vec<K>, K)> {
    let n = u.len().trailing_zeros() as usize;
    let g = grind_bits(2);
    let mut r = Vec::with_capacity(n);
    for _ in 0..n {
        let m = tr.recv(2)?;
        tr.check_grind(g)?;
        let rv = tr.challenge();
        claim = compressed_eval(m[0], &m[1..], claim, rv);
        r.push(rv);
    }
    let v = tr.recv(1)?[0];
    let e = eq_table_par(&r);
    let u_at = u.par_iter().zip(e.par_iter()).with_min_len(1 << 14).map(|(&a, &b)| a * b).reduce(zero, |a, b| a + b);
    if u_at * v != claim {
        return Err(Error::Reject("mldsa reshape over K: final evaluation"));
    }
    Ok((r, v))
}

/// Verify the F2 lane for 2^b calls; returns the claim on W to open.
pub fn verify<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], circ: &Circuit, b: usize) -> Result<WEval> {
    let m = circ.log_rows().max(6);
    let l = m + b;
    bind(tr, commitment, m, b);
    tr.check_grind(g_tau(l))?;
    let tau = tr.challenges(l);
    verify_layer(tr, circ, 1 << CALL_LOG, WEval { point: tau, value: zero() })
}

pub(super) fn verify_layer<V: VerifierTr + ?Sized>(
    tr: &mut V, circ: &Circuit, width: usize, output: WEval,
) -> Result<WEval> {
    let m = circ.log_rows().max(6);
    let WEval { point: tau, value: mut claim } = output;
    let l = tau.len();
    let g3 = grind_bits(3);
    let mut r = Vec::with_capacity(l);
    for _ in 0..l {
        let msg = tr.recv(3)?;
        tr.check_grind(g3)?;
        let rv = tr.challenge();
        claim = compressed_eval(msg[0], &msg[1..], claim, rv);
        r.push(rv);
    }
    let v = tr.recv(3)?;
    let eqv = tau.iter().zip(&r).fold(one(), |acc, (&t, &x)| acc * eq1(t, x));
    if eqv * (v[0] * v[1] + v[2]) != claim {
        return Err(Error::Reject("mldsa F2 lane: zerocheck final evaluation"));
    }
    tr.check_grind(grind_bits(2))?;
    let gamma = tr.challenge();
    let (r_row, r_call) = r.split_at(m);
    let (u, kappa) = layer_weights(circ, r_row, gamma, width);
    let target = v[0] + gamma * v[1] + gamma * gamma * v[2] + kappa;
    let (r_star, val) = reshape_verify(tr, &u, target)?;
    Ok(WEval { point: r_star.into_iter().chain(r_call.iter().copied()).collect(), value: val })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::f2::{set, Builder};
    use nullstar_transcript::{jt, mle, TestRng};

    /// A toy uniform circuit: z_k = x_k·y_k and the linear check x_0 ⊕ y_0 ⊕ s = 1 on a few F2-region bits.
    fn toy() -> (Circuit, Vec<usize>) {
        let mut bld = Builder::new();
        let base = bld.alloc(3 * 100 + 1);
        for k in 0..100 {
            let (x, y, z) = (base + 3 * k, base + 3 * k + 1, base + 3 * k + 2);
            bld.row(Lin::bit(x), Lin::bit(y), Lin::bit(z));
        }
        let s = base + 300;
        bld.eq(Lin::bit(base).xor(&Lin::bit(base + 1)).xor(&Lin::bit(s)), &Lin::one());
        (bld.circuit, vec![base, s])
    }

    fn call(rng: &mut TestRng, base: usize, s: usize) -> Vec<u64> {
        let mut w = vec![0u64; (1 << CALL_LOG) / 64];
        for k in 0..100 {
            let (x, y) = (rng.next_u64() & 1 == 1, rng.next_u64() & 1 == 1);
            set(&mut w, base + 3 * k, x);
            set(&mut w, base + 3 * k + 1, y);
            set(&mut w, base + 3 * k + 2, x & y);
        }
        let v = !(super::super::f2::get(&w, base) ^ super::super::f2::get(&w, base + 1));
        set(&mut w, s, v);
        // Unconstrained noise elsewhere (prime region) must not matter.
        w[3] = rng.next_u64();
        w
    }

    fn w_eval(calls: &[Vec<u64>], point: &[K]) -> K {
        let mut t = Vec::with_capacity(calls.len() << CALL_LOG);
        for c in calls {
            for x in 0..1usize << CALL_LOG {
                t.push(kb(super::super::f2::get(c, x)));
            }
        }
        mle(&t, point)
    }

    #[test]
    fn toy_circuit_proves_and_binds() {
        let (circ, v) = toy();
        let mut rng = TestRng(0xf2);
        let calls: Vec<Vec<u64>> = (0..2).map(|_| call(&mut rng, v[0], v[1])).collect();
        for c in &calls {
            assert!(circ.check(c).is_ok());
        }
        let com = b"toy commitment".to_vec();
        let mut tr = jt::prover(&com);
        let out = prove(&mut tr, &com, &circ, &calls).expect("honest");
        let narg = tr.narg().to_vec();
        let mut vt = jt::verifier(&com, &narg);
        let got = verify(&mut vt, &com, &circ, 1).expect("verifies");
        vt.finish().expect("consumed");
        assert_eq!(got, out);
        assert_eq!(w_eval(&calls, &out.point), out.value, "the claim is W's evaluation");
        // A violated row is refused by the honest prover.
        let mut bad = calls.clone();
        let flipped = !super::super::f2::get(&bad[1], v[0] + 2);
        set(&mut bad[1], v[0] + 2, flipped);
        assert!(prove(&mut jt::prover(&com), &com, &circ, &bad).is_err());
    }

    /// The fast prover (bit-packed small rounds, split eq) sends exactly the reference prover's messages.
    #[test]
    fn fast_prover_matches_the_reference_byte_for_byte() {
        let (circ, v) = toy();
        let mut rng = TestRng(0xf2f2);
        for n in [1usize, 2, 4] {
            let calls: Vec<Vec<u64>> = (0..n).map(|_| call(&mut rng, v[0], v[1])).collect();
            let com = b"toy commitment".to_vec();
            let mut fast = jt::prover(&com);
            let out = prove_with(&mut fast, &com, &circ, &calls, Prover::Fast).expect("honest");
            let mut slow = jt::prover(&com);
            let out_ref = prove_with(&mut slow, &com, &circ, &calls, Prover::Reference).expect("honest");
            assert_eq!(out, out_ref);
            assert_eq!(fast.narg(), slow.narg(), "{n} calls");
        }
    }

    /// The zerocheck alone on random dense tables with a nonzero claim, every small/large round split.
    #[test]
    fn zerocheck_fast_matches_reference_on_random_tables() {
        let mut rng = TestRng(0x2c);
        for l in [1usize, 3, 5, 6, 7, 9, 12, 16, 17, 18, 19] {
            let words = (1usize << l).div_ceil(64);
            let mask = if l >= 6 { u64::MAX } else { (1u64 << (1 << l)) - 1 };
            let tabs: [Vec<u64>; 3] = std::array::from_fn(|_| (0..words).map(|_| rng.next_u64() & mask).collect());
            let mut tau: Vec<K> = (0..l).map(|_| K::from_raw(rng.next_u64() as u128 | (rng.next_u64() as u128) << 64)).collect();
            if l == 19 { tau[0] = zero(); }
            let claim = {
                let e = eq_table_par(&tau);
                (0..1usize << l).fold(zero(), |acc, x| if (bit(&tabs[0], x) & bit(&tabs[1], x)) ^ bit(&tabs[2], x) { acc + e[x] } else { acc })
            };
            let mut fast = jt::prover(b"zc");
            let a = zerocheck_bits(&mut fast, &tau, tabs.clone(), claim, Prover::Fast).expect("true claim");
            let mut slow = jt::prover(b"zc");
            let b = zerocheck_bits(&mut slow, &tau, tabs.clone(), claim, Prover::Reference).expect("true claim");
            assert_eq!(a, b, "l = {l}");
            assert_eq!(fast.narg(), slow.narg(), "l = {l}");
            assert!(zerocheck_bits(&mut jt::prover(b"zc"), &tau, tabs, claim + one(), Prover::Fast).is_err());
        }
    }
}
