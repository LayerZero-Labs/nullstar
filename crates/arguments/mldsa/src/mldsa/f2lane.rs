// SPDX-License-Identifier: MIT OR Apache-2.0
//! Separate the canonical 1·L = 0 rows from the products. Only products
//! need a cubic sumcheck. Its call coordinates also fold the linear checks,
//! so each call round costs 3 + 1 (the same two grind bits as degree 3).
//! After the three terminal claims, draw γ, δ and an independent linear
//! row point s. Add δ Σ eq(s,i) L_i to A + γB + γ²C, including constants.
//! The joint loss is max(2, 1 + |s|). One reshape still opens all checks
//! against W at the same call point.

use crate::BitRow;
use super::f2::{Circuit, Lin, Row, CALL_LOG};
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

/// Preserve canonical row order in each group. Only split the precise
/// encoding emitted by Cx::zero. Other rows retain all three forms.
pub(super) struct Rows<'a> {
    pub products: Vec<&'a Row>,
    linear: Vec<&'a Lin>,
}

impl<'a> Rows<'a> {
    pub fn new(circ: &'a Circuit) -> Self {
        let mut products = Vec::new();
        let mut linear = Vec::new();
        for row in &circ.rows {
            if row.a.one && row.a.bits.is_empty() && !row.c.one && row.c.bits.is_empty() {
                linear.push(&row.b);
            } else {
                products.push(row);
            }
        }
        Self { products, linear }
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.products.len().next_power_of_two().ilog2().max(6) as usize,
         self.linear.len().next_power_of_two().ilog2() as usize)
    }
}

fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], m: usize, linear_log: usize, b: usize) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [CALL_LOG, m, linear_log, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// Bit tables of A·z, B·z, C·z over x = i + 2^m·c (packed u64).
fn bit_tables(products: &[&Row], m: usize, calls: &[impl BitRow]) -> [Vec<u64>; 3] {
    let rows = 1usize << m;
    let _span = nullstar_runtime::measure::span("binary.apply_rows");
    if calls.len() >= 64 && calls.len().is_multiple_of(64) && rows >= calls[0].len() {
        return crate::binary::apply_rows(calls, products.len(), rows / 64, |i, wires| {
            let form = |l: &Lin| l.bits.iter().fold(if l.one { u64::MAX } else { 0 }, |x, &j| x ^ wires[j as usize]);
            let row = products[i];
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
                    if i < products.len() && sel(products[i]).eval(w) {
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

/// Accumulate the transpose directly into one witness-sized buffer.
/// The affine offsets belong on the target side of the reshape.
pub(super) fn weights(rows: &Rows<'_>, r_row: &[K], mix: &[K]) -> (Vec<K>, K) {
    let (gamma, delta) = (mix[0], mix[1]);
    let g2 = gamma * gamma;
    let mut u = vec![zero(); 1 << CALL_LOG];
    let mut kappa = zero();
    let mut add = |form: &Lin, weight: K| {
        if form.one {
            kappa += weight;
        }
        for &j in &form.bits {
            u[j as usize] += weight;
        }
    };
    for (row, e) in rows.products.iter().zip(eq_table_par(r_row)) {
        add(&row.a, e);
        add(&row.b, gamma * e);
        add(&row.c, g2 * e);
    }
    for (form, e) in rows.linear.iter().zip(eq_table_par(&mix[2..])) {
        add(form, delta * e);
    }
    (u, kappa)
}

fn g_tau(l: usize) -> u32 {
    grind_bits(l as u64)
}

/// Prove the circuit on every call (2^b calls, each 2^21 bits), W committed as `commitment`.
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], circ: &Circuit, calls: &[impl BitRow]) -> Result<WEval> {
    prove_with(tr, commitment, circ, calls, Prover::Fast)
}

pub(crate) fn prove_with<T: ProverTr + Labeled + ?Sized>(
    tr: &mut T,
    commitment: &[u8],
    circ: &Circuit,
    calls: &[impl BitRow],
    how: Prover,
) -> Result<WEval> {
    assert!(calls.len().is_power_of_two());
    let b = calls.len().trailing_zeros() as usize;
    let rows = Rows::new(circ);
    let (m, linear_log) = rows.dimensions();
    let l = m + b;
    bind(tr, commitment, m, linear_log, b);
    tr.grind(g_tau(l));
    let tau = tr.challenges(l);
    let tables = bit_tables(&rows.products, m, calls);
    // Honest check: every product row holds on every call (padding rows are 0·0 = 0).
    let [ta, tb, tc] = &tables;
    if ta.par_iter().zip(tb.par_iter()).zip(tc.par_iter()).any(|((&a, &b), &c)| (a & b) ^ c != 0) {
        return Err(Error::Witness("mldsa F2 lane: a row is violated"));
    }
    let (r, [va, vb, vc]) = zerocheck_bits(tr, &tau, tables, zero(), how)?;
    tr.send(&[va, vb, vc]);
    tr.grind(grind_bits((linear_log + 1).max(2) as u64));
    let mix = tr.challenges(linear_log + 2);
    let gamma = mix[0];
    // Reshape: Σ_x u(x)·Wc(x) with Wc = W~(·, r_call).
    let (r_row, r_call) = r.split_at(m);
    let _span = nullstar_runtime::measure::span("binary.weights_and_fold");
    let ((u, kappa), wc) = rayon::join(|| weights(&rows, r_row, &mix), || fold_calls_k(calls, r_call));
    drop(_span);
    let target = va + gamma * vb + gamma * gamma * vc + kappa;
    let (r_star, v) = reshape_prove(tr, u, wc, target)?;
    Ok(WEval { point: r_star.into_iter().chain(r_call.iter().copied()).collect(), value: v })
}

pub(crate) use nullstar_sumcheck::bits::{zerocheck_bits, Prover};
#[cfg(test)]
use nullstar_sumcheck::bits::{kb, bit};

/// Wc(x) = Σ_c eq(r_call, c)·W(x, c) over K.
pub fn fold_calls_k(calls: &[impl BitRow], r_call: &[K]) -> Vec<K> {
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
    let rows = Rows::new(circ);
    let (m, linear_log) = rows.dimensions();
    let l = m + b;
    bind(tr, commitment, m, linear_log, b);
    tr.check_grind(g_tau(l))?;
    let tau = tr.challenges(l);
    let g3 = grind_bits(3);
    let mut claim = zero();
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
    tr.check_grind(grind_bits((linear_log + 1).max(2) as u64))?;
    let mix = tr.challenges(linear_log + 2);
    let gamma = mix[0];
    let (r_row, r_call) = r.split_at(m);
    let (u, kappa) = weights(&rows, r_row, &mix);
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
        // This bit participates only in the affine equation.
        let mut bad = calls.clone();
        let flipped = !super::super::f2::get(&bad[1], v[1]);
        set(&mut bad[1], v[1], flipped);
        assert!(prove(&mut jt::prover(&com), &com, &circ, &bad).is_err());
        // A violated product row is also refused.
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
