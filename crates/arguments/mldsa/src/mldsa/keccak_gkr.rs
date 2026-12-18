// SPDX-License-Identifier: MIT OR Apache-2.0
//! Data-parallel GKR for Keccak-f[1600] (specs/nullstar/mldsa.md V4.1, open question O1): proves out = Keccak-f(in)
//! for every permutation slot of every call, with only the input and output states committed in W
//! ([`super::f2`]: KECCAK_IN_BASE, KECCAK_OUT_BASE; 2^PERMS_LOG slots of 2^STATE_LOG bits per call).
//!
//! The generic reduction returns two claims. The adapter maps both to W,
//! covers each used slot, and binds the unused regions separately.
use crate::BitRow;
use super::f2::{CALL_LOG, KECCAK_IN_BASE, KECCAK_OUT_BASE, PERMS_LOG, STATE_LOG};
use super::params::{KECCAK_GKR, KECCAK_ZERO};
use super::f2lane::Prover;
use nullstar_keccak::keccak_gkr::Chi;
use nullstar_transcript::{grind_bits, one, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use nullstar_keccak::keccak_gkr::{self as gkr, States};
use nullstar_sumcheck::cycle::Plan;
use rayon::prelude::*;

const _: () = assert!(STATE_LOG == gkr::STATE_LOG);

pub const LABEL: &[u8] = super::params::KECCAK_LABEL;
/// The label before the zero claims' point (V16).
pub const ZERO_LABEL: &[u8] = b"magnetar/mldsa/keccak-zero-slots/v1";
/// log2 of the first instance's slots (the one [`prove`]'s main claims are of).
pub const LOG0: usize = KECCAK_GKR[0].1;
/// The slots the instances cover, [0, KECCAK_COVER): every used permutation's.
pub const KECCAK_COVER: usize = {
    let (s, l) = KECCAK_GKR[KECCAK_GKR.len() - 1];
    s + (1 << l)
};
const _: () = {
    // The instances tile [0, KECCAK_COVER) and the zero blocks [KECCAK_COVER, 2^PERMS_LOG), each block aligned.
    let mut at = 0;
    let mut i = 0;
    while i < KECCAK_GKR.len() {
        let (s, l) = KECCAK_GKR[i];
        assert!(s == at && s % (1 << l) == 0);
        at = s + (1 << l);
        i += 1;
    }
    assert!(at >= super::circuit::USED_PERMS);
    let mut i = 0;
    while i < KECCAK_ZERO.len() {
        let (s, l) = KECCAK_ZERO[i];
        assert!(s == at && s % (1 << l) == 0);
        at = s + (1 << l);
        i += 1;
    }
    assert!(at == 1 << PERMS_LOG);
};
const WORDS: usize = 1 << (STATE_LOG - 6); // 32 u64 words per state

/// The lane's two claims on W: the outputs at the top point and the inputs at the bottom point (W coordinates).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakClaims {
    pub out_point: Vec<K>,
    pub out_value: K,
    pub in_point: Vec<K>,
    pub in_value: K,
    /// The other instances' (out, in) claims, then the zero claims (V16), in order: (point, value).
    pub more: Vec<(Vec<K>, K)>,
}

/// W's point of a claim on the first instance's block of a state region (`base` its region) at (z_g ‖ z_k ‖ z_c).
pub fn w_point(base: usize, z: &[K], b: usize) -> Vec<K> {
    w_point_at(base + (KECCAK_GKR[0].0 << STATE_LOG), LOG0, z, b)
}

/// W's point of a claim on the 2^log-slot block at bit `base` (aligned) at (z_g ‖ z_k ‖ z_c).
pub fn w_point_at(base: usize, log: usize, z: &[K], b: usize) -> Vec<K> {
    let lo = STATE_LOG + log;
    assert_eq!(z.len(), lo + b);
    let mut p = z[..lo].to_vec();
    for bit in lo..CALL_LOG {
        p.push(if (base >> bit) & 1 == 1 { one() } else { zero() });
    }
    p.extend_from_slice(&z[lo..]);
    p
}

fn states(calls: &[impl BitRow], slot0: usize, log: usize) -> States {
    let slots = 1usize << log;
    // Compare all 1600 bits of every trailing input. Equality implies
    // equality after each deterministic round, including during reconstruction.
    // Arbitrary nonmatching inputs take the uncompressed path.
    let used = super::circuit::USED_PERMS.saturating_sub(slot0).min(slots);
    let base = KECCAK_IN_BASE / 64 + (slot0 + used) * WORDS;
    let repeated = used < slots && calls.par_iter().all(|call| {
        (0..slots - used).all(|k| call[base + k * WORDS..][..25] == calls[0][base..][..25])
    });
    let plan = Plan::new(slots, if repeated { used } else { slots }, calls.len());
    States::new(plan, |ci| {
        let (k, c) = (ci % slots, ci / slots);
        let base = (KECCAK_IN_BASE + ((slot0 + k) << STATE_LOG)) / 64;
        std::array::from_fn(|l| calls[c][base + l])
    })
}

/// Deterministic work for the first instance. Keep the source by reference
/// so a prepared layer cannot accidentally be used with a different W.
pub(super) struct Prepared<'a, R> {
    calls: &'a [R],
    first: States,
}

pub(super) fn prepare<R: BitRow>(calls: &[R]) -> Prepared<'_, R> {
    let (slot0, log) = KECCAK_GKR[0];
    Prepared { calls, first: states(calls, slot0, log) }
}

use crate::mldsa::lane::{reduction_suffix, use_rmfe as packed};

fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], b: usize, slot0: usize, log: usize, chi: Chi) {
    let mut v = LABEL.to_vec();
    v.extend_from_slice(reduction_suffix(chi, b));
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [STATE_LOG, log, b] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    if (slot0, log) != (0, PERMS_LOG) {
        v.extend_from_slice(&(slot0 as u64).to_le_bytes());
    }
    tr.label(&v);
}

/// Prove every used slot of every call (2^b calls' 2^CALL_LOG-bit vectors): each instance in turn, then the zero
/// claims on the unused blocks (V16).
pub fn prove<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>]) -> Result<KeccakClaims> {
    prove_with(tr, commitment, calls, Prover::Fast)
}

pub(crate) fn prove_with<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], how: Prover) -> Result<KeccakClaims> {
    prove_prepared(tr, commitment, prepare(calls), how, Chi::Ordinary)
}

pub(super) fn prove_prepared<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], prepared: Prepared<'_, impl BitRow>, how: Prover, chi: Chi) -> Result<KeccakClaims> {
    let Prepared { calls, first } = prepared;
    let (slot0, log) = KECCAK_GKR[0];
    let mut first = prove_instance(tr, commitment, calls, how, slot0, log, true, first, chi)?;
    first.more = prove_rest_with_chi(tr, commitment, calls, how, true, chi)?;
    Ok(first)
}

/// The instances after the first and the zero claims, as [`KeccakClaims::more`]. `check`: refuse a W whose outputs are
/// not Keccak-f of its inputs or whose unused blocks are not zero (off for the attack tests' cheating prover, which
/// continues with this after its first instance and lets the verifier find the false claims).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn prove_rest<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[Vec<u64>], how: Prover, check: bool) -> Result<Vec<(Vec<K>, K)>> {
    prove_rest_with_chi(tr, commitment, calls, how, check, Chi::Ordinary)
}

fn prove_rest_with_chi<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[impl BitRow], how: Prover, check: bool, chi: Chi) -> Result<Vec<(Vec<K>, K)>> {
    let mut more = Vec::new();
    for &(slot0, log) in &KECCAK_GKR[1..] {
        let c = prove_instance(tr, commitment, calls, how, slot0, log, check, states(calls, slot0, log), chi)?;
        more.extend([(c.out_point, c.out_value), (c.in_point, c.in_value)]);
    }
    let b = calls.len().trailing_zeros() as usize;
    for &(slot0, log) in KECCAK_ZERO {
        for region in [KECCAK_OUT_BASE, KECCAK_IN_BASE] {
            let lo = (region + (slot0 << STATE_LOG)) / 64;
            if check && calls.iter().any(|w| w[lo..lo + ((1 << log) << STATE_LOG) / 64].iter().any(|&x| x != 0)) {
                return Err(Error::Witness("keccak GKR: an unused slot is not zero"));
            }
        }
    }
    if !KECCAK_ZERO.is_empty() {
        tr.label(ZERO_LABEL);
        tr.grind(grind_bits(zero_loss(b)));
        more.extend(zero_claims(&tr.challenges(zero_vars(b)), b));
    }
    if packed(chi, b) {
        tr.label(PADDING);
        tr.grind(grind_bits(padding_loss(b)));
        more.extend(padding_claims(&tr.challenges(STATE_LOG + PERMS_LOG + b), b));
    }
    Ok(more)
}

// The F2 rows constrain input padding on every covered permutation.
// Spare slots below KECCAK_COVER have no F2 output padding rows.
// Open all three aligned subcubes of output lanes 25..32 over every copy.
const PADDING: &[u8] = b"magnetar/mldsa/rmfe-output-padding/v1";
fn padding_loss(b: usize) -> u64 {
    (3 * (6 + PERMS_LOG + b) + 3) as u64
}

fn padding_claims(z: &[K], b: usize) -> Vec<(Vec<K>, K)> {
    [(25, 0), (26, 1), (28, 2)].map(|(lane, free)| {
        let mut p = w_point_at(KECCAK_OUT_BASE, PERMS_LOG, &z[..STATE_LOG + PERMS_LOG + b], b);
        p[6 + free..11].copy_from_slice(&nullstar_transcript::bits_point(lane >> free, 5 - free));
        (p, zero())
    }).into()
}

/// The zero claims' point size: the largest unused block's state and slot variables, then the calls'.
fn zero_vars(b: usize) -> usize {
    STATE_LOG + KECCAK_ZERO.iter().map(|&(_, l)| l).max().unwrap_or(0) + b
}

/// The zero claims' loss: a nonzero block's polynomial vanishes at the point with probability at most its variables
/// over |K|, summed over both regions' blocks.
fn zero_loss(b: usize) -> u64 {
    KECCAK_ZERO.iter().map(|&(_, l)| 2 * (STATE_LOG + l + b) as u64).sum()
}

/// The zero claims (V16) at the point z (drawn after the label and the grinding for [`zero_loss`]): each unused block
/// of both regions is claimed 0 at z's restriction (its state and slot coordinates, then the calls').
fn zero_claims(z: &[K], b: usize) -> Vec<(Vec<K>, K)> {
    let max = KECCAK_ZERO.iter().map(|&(_, l)| l).max().unwrap_or(0);
    let mut out = Vec::new();
    for &(slot0, log) in KECCAK_ZERO {
        let zl: Vec<K> = z[..STATE_LOG + log].iter().chain(&z[STATE_LOG + max..]).copied().collect();
        for region in [KECCAK_OUT_BASE, KECCAK_IN_BASE] {
            out.push((w_point_at(region + (slot0 << STATE_LOG), log, &zl, b), zero()));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn prove_instance<T: ProverTr + Labeled + ?Sized>(tr: &mut T, commitment: &[u8], calls: &[impl BitRow], how: Prover, slot0: usize, log: usize, check: bool, st: States, chi: Chi) -> Result<KeccakClaims> {
    let b = calls.len().trailing_zeros() as usize;
    let lc = log + b; // copy variables
    bind(tr, commitment, b, slot0, log, chi);
    // The committed outputs must be Keccak-f of the committed inputs.
    let slots = 1usize << log;
    let plan = st.plan;
    // Compare every committed output including all duplicate slots.
    if check && (0..calls.len() * slots).into_par_iter().any(|ci| {
        let (k, c) = (ci % slots, ci / slots);
        let base = (KECCAK_OUT_BASE + ((slot0 + k) << STATE_LOG)) / 64;
        calls[c][base..base+25] != st.at(plan.index(ci))[..] || calls[c][base+25..base+WORDS].iter().any(|&w| w != 0)
    }) {
        return Err(Error::Witness("keccak GKR: an output slot is not Keccak-f of its input"));
    }
    let ep = if packed(chi, b) {
        nullstar_keccak::packed_keccak::prove(tr, lc, st, |i| {
            let offset = KECCAK_IN_BASE / 64 + (slot0 + i % slots) * WORDS;
            calls[i / slots][offset..offset+25].try_into().unwrap()
        })?
    } else {
        gkr::prove_with_chi(tr, lc, st, how, chi)?
    };
    let gkr::Endpoints { out_point: top, out_value, in_point: z, in_value: claim } = ep;
    let (ob, ib) = (KECCAK_OUT_BASE + (slot0 << STATE_LOG), KECCAK_IN_BASE + (slot0 << STATE_LOG));
    Ok(KeccakClaims { out_point: w_point_at(ob, log, &top, b), out_value, in_point: w_point_at(ib, log, &z, b), in_value: claim, more: Vec::new() })
}

/// Verify the Keccak GKR for 2^b calls: each instance in turn, then the zero claims (V16).
pub fn verify<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize) -> Result<KeccakClaims> {
    verify_with_chi(tr, commitment, b, Chi::Ordinary)
}

pub(super) fn verify_with_chi<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize, chi: Chi) -> Result<KeccakClaims> {
    let (slot0, log) = KECCAK_GKR[0];
    let mut first = verify_instance(tr, commitment, b, slot0, log, chi)?;
    for &(slot0, log) in &KECCAK_GKR[1..] {
        let c = verify_instance(tr, commitment, b, slot0, log, chi)?;
        first.more.extend([(c.out_point, c.out_value), (c.in_point, c.in_value)]);
    }
    if !KECCAK_ZERO.is_empty() {
        tr.label(ZERO_LABEL);
        tr.check_grind(grind_bits(zero_loss(b)))?;
        first.more.extend(zero_claims(&tr.challenges(zero_vars(b)), b));
    }
    if packed(chi, b) {
        tr.label(PADDING);
        tr.check_grind(grind_bits(padding_loss(b)))?;
        first.more.extend(padding_claims(&tr.challenges(STATE_LOG + PERMS_LOG + b), b));
    }
    Ok(first)
}

fn verify_instance<V: VerifierTr + Labeled + ?Sized>(tr: &mut V, commitment: &[u8], b: usize, slot0: usize, log: usize, chi: Chi) -> Result<KeccakClaims> {
    bind(tr, commitment, b, slot0, log, chi);
    let ep = if packed(chi, b) {
        nullstar_keccak::packed_keccak::verify(tr, log + b)?
    } else {
        gkr::verify_with_chi(tr, log + b, chi)?
    };
    let gkr::Endpoints { out_point: top, out_value, in_point: z, in_value: claim } = ep;
    let (ob, ib) = (KECCAK_OUT_BASE + (slot0 << STATE_LOG), KECCAK_IN_BASE + (slot0 << STATE_LOG));
    Ok(KeccakClaims { out_point: w_point_at(ob, log, &top, b), out_value, in_point: w_point_at(ib, log, &z, b), in_value: claim, more: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::f2::set;
    use nullstar_transcript::{jt, TestRng};
    use nullstar_polynomial::eq::eq_table_par;
    use gkr::{State, RC, fold_copies};

    /// Calls whose state slots hold random inputs and their Keccak-f outputs (nothing else).
    fn calls(n: usize, seed: u64) -> Vec<Vec<u64>> {
        let mut rng = TestRng(seed);
        (0..n)
            .map(|_| {
                let mut w = vec![0u64; (1 << CALL_LOG) / 64];
                for k in 0..KECCAK_COVER {
                    let mut a: [u64; 25] = std::array::from_fn(|_| if k < super::super::circuit::USED_PERMS { rng.next_u64() } else { 0 });
                    let (ib, ob) = ((KECCAK_IN_BASE + (k << STATE_LOG)) / 64, (KECCAK_OUT_BASE + (k << STATE_LOG)) / 64);
                    w[ib..ib + 25].copy_from_slice(&a);
                    super::super::keccak::f1600(&mut a);
                    w[ob..ob + 25].copy_from_slice(&a);
                }
                w
            })
            .collect()
    }

    fn w_eval(calls: &[Vec<u64>], p: &[K]) -> K {
        // Split at a word boundary to avoid a 2^25-entry table for eight calls.
        let hi = eq_table_par(&p[6..]);
        let lo = eq_table_par(&p[..6]);
        assert_eq!(hi.len(), calls.len() << (CALL_LOG - 6));
        let mut got = zero();
        for (&word, h) in calls.iter().flatten().zip(hi) {
            if h == zero() { continue; }
            let mut x = word;
            while x != 0 {
                got += h * lo[x.trailing_zeros() as usize];
                x &= x - 1;
            }
        }
        got
    }

    #[test]
    fn trailing_states_match_literal_replay() {
        let mut cs = calls(2, 0xb134);
        let &(base, log) = KECCAK_GKR.last().unwrap();
        let slots = 1usize << log;
        let used = super::super::circuit::USED_PERMS - base;
        assert!(used < slots);
        let mut st = states(&cs, base, log);
        assert_eq!(st.plan.count(), 2 * used + 1);
        let inputs: Vec<State> = cs.iter().flat_map(|call| {
            call[KECCAK_IN_BASE / 64 + base * WORDS..].chunks_exact(WORDS).take(slots)
                .map(|w| w[..25].try_into().unwrap())
        }).collect();
        let point = TestRng(1712).ks(log + 1);
        let weights = eq_table_par(&point);
        let mut literal = inputs.clone();
        for r in (0..=24).rev() {
            if r < 24 {
                st.rewind(r);
                st.finish_rewind();
            }
            literal.copy_from_slice(&inputs);
            for &rc in &RC[..r] {
                for state in &mut literal {
                    super::super::keccak::round(state, rc);
                }
            }
            for (i, state) in literal.iter().enumerate() {
                assert_eq!(state, st.at(st.plan.index(i)));
            }
            if r == 11 {
                let values = fold_copies(&st, &point);
                for (i, &v) in values.iter().take(1600).enumerate() {
                    let sum = literal.iter().zip(&weights).fold(zero(), |a, (s, &w)| {
                        if s[i / 64] >> (i % 64) & 1 != 0 { a + w } else { a }
                    });
                    assert_eq!(v, sum);
                }
            }
        }
        let last = (base + slots - 1) * WORDS + 24;
        cs[1][KECCAK_IN_BASE / 64 + last] ^= 1 << 63;
        assert_eq!(states(&cs, base, log).plan.count(), 2 * slots);
        cs[1][KECCAK_IN_BASE / 64 + last] ^= 1 << 63;
        cs[1][KECCAK_OUT_BASE / 64 + last] ^= 1 << 63;
        assert!(prove(&mut jt::prover(b"duplicate"), b"duplicate", &cs).is_err());
    }

    #[test]
    fn gkr_proves_and_binds() {
        let cs = calls(2, 0x6b7);
        let com = b"keccak gkr test".to_vec();
        let mut tr = jt::prover(&com);
        let out = prove(&mut tr, &com, &cs).expect("honest");
        let narg = tr.narg().to_vec();
        eprintln!("keccak GKR proof bytes (2 calls): {}", narg.len());
        let mut v = jt::verifier(&com, &narg);
        let got = verify(&mut v, &com, 1).expect("verifies");
        v.finish().expect("consumed");
        assert_eq!(got, out);
        assert_eq!(w_eval(&cs, &out.out_point), out.out_value, "output claim is W's");
        assert_eq!(w_eval(&cs, &out.in_point), out.in_value, "input claim is W's");
        assert_eq!(out.more.len(), 2 * (KECCAK_GKR.len() - 1) + 2 * KECCAK_ZERO.len());
        for (i, (p, v)) in out.more.iter().enumerate() {
            assert_eq!(w_eval(&cs, p), *v, "claim {i} of the other instances and the zero blocks is W's");
        }
        // A nonzero bit in an unused block (V16): the honest prover refuses, and the zero claim is false.
        if let Some(&(slot0, _)) = KECCAK_ZERO.first() {
            let mut bad = cs.clone();
            set(&mut bad[0], KECCAK_IN_BASE + ((slot0 + 1) << STATE_LOG) + 5, true);
            assert!(prove(&mut jt::prover(&com), &com, &bad).is_err());
            let (p, v) = &out.more[2 * (KECCAK_GKR.len() - 1) + 1];
            assert_ne!(w_eval(&bad, p), *v, "the zero claim on the input block sees the bit");
        }
        // A wrong output bit is refused by the honest prover.
        let mut bad = cs.clone();
        let at = KECCAK_OUT_BASE + (5 << STATE_LOG) + 77;
        let f = !super::super::f2::get(&bad[1], at);
        set(&mut bad[1], at, f);
        assert!(prove(&mut jt::prover(&com), &com, &bad).is_err());
    }

    #[test]
    fn paired_chi_binds_both_endpoints_and_the_protocol() {
        let cs = calls(1, 0x6b9);
        let com = b"paired GKR";
        let mut tr = jt::prover(com);
        let out = prove_prepared(&mut tr, com, prepare(&cs), Prover::Fast, Chi::Paired).unwrap();
        let mut proof = tr.narg().to_vec();
        let mut verifier = jt::verifier(com, &proof);
        assert_eq!(verify_with_chi(&mut verifier, com, 0, Chi::Paired).unwrap(), out);
        verifier.finish().unwrap();
        assert_eq!(w_eval(&cs, &out.out_point), out.out_value);
        assert_eq!(w_eval(&cs, &out.in_point), out.in_value);
        for (point, value) in &out.more {
            assert_eq!(w_eval(&cs, point), *value);
        }
        assert!(verify(&mut jt::verifier(com, &proof), com, 0).is_err());
        proof[0] ^= 1;
        assert!(verify_with_chi(&mut jt::verifier(com, &proof), com, 0, Chi::Paired).is_err());
    }

    #[test]
    fn linked_output_must_match_the_committed_bits() {
        if super::super::params::SET_ID != 87 || super::super::params::MSG_BYTES != 512 { return; }
        let com = b"linked output binding";
        for b in [2, 3] {
            let mut cs = calls(1 << b, 0x87);
            let mut tr = jt::prover(com);
            prove_prepared(&mut tr, com, prepare(&cs), Prover::Fast, Chi::Paired).unwrap();
            let mut v = jt::verifier(com, tr.narg());
            let claims = verify_with_chi(&mut v, com, b, Chi::Paired).unwrap();
            v.finish().unwrap();
            assert_eq!(w_eval(&cs, &claims.out_point), claims.out_value);
            cs[0][KECCAK_OUT_BASE / 64] ^= 1;
            assert_ne!(w_eval(&cs, &claims.out_point), claims.out_value);
            assert!(prove_prepared(&mut jt::prover(com), com, prepare(&cs), Prover::Fast, Chi::Paired).is_err());
            let mut wrong_shape = jt::verifier(com, tr.narg());
            assert!(verify_with_chi(&mut wrong_shape, com, 5 - b, Chi::Paired).is_err());
        }
    }

    #[test]
    fn packed_endpoints_match_committed_bits() {
        if super::super::params::SET_ID != 87 || super::super::params::MSG_BYTES != 512 { return; }
        let cs = calls(8, 0xe871);
        let com = b"depth-24";
        let mut tr = jt::prover(com);
        let out = prove_prepared(&mut tr, com, prepare(&cs), Prover::Fast, Chi::Paired).unwrap();
        let mut proof = tr.narg().to_vec();
        let mut v = jt::verifier(com, &proof);
        assert_eq!(verify_with_chi(&mut v, com, 3, Chi::Paired).unwrap(), out);
        v.finish().unwrap();
        assert_eq!(w_eval(&cs, &out.out_point), out.out_value);
        assert_eq!(w_eval(&cs, &out.in_point), out.in_value);
        for (p, value) in &out.more {
            assert_eq!(w_eval(&cs, p), *value);
        }
        let pad = 2 * (KECCAK_GKR.len() - 1 + KECCAK_ZERO.len());
        assert_eq!(out.more.len(), pad + 3);
        // Flip one bit in each unused lane in the last call. Exactly one
        // of the verifier's three padding openings must see it.
        let mut changed = cs.clone();
        for (lane, block) in (25..32).zip([0, 1, 1, 2, 2, 2, 2]) {
            let word = KECCAK_OUT_BASE / 64 + lane;
            changed[7][word] ^= 1 << 63;
            for (i, (point, value)) in out.more[pad..].iter().enumerate() {
                assert_eq!(w_eval(&changed, point) != *value, i == block, "padding lane {lane}");
            }
            changed[7][word] ^= 1 << 63;
        }
        assert!(verify(&mut jt::verifier(com, &proof), com, 3).is_err());
        for i in [0, 79, proof.len() / 2, proof.len() - 1] {
            proof[i] ^= 1;
            let mut v = jt::verifier(com, &proof);
            assert!(verify_with_chi(&mut v, com, 3, Chi::Paired).is_err() || v.finish().is_err());
            proof[i] ^= 1;
        }
        assert!(verify_with_chi(&mut jt::verifier(com, &proof[..proof.len()-1]), com, 3, Chi::Paired).is_err());
    }

    /// The fast zerocheck prover sends exactly the reference prover's messages through all 24 layers.
    #[test]
    fn fast_prover_matches_the_reference_byte_for_byte() {
        let cs = calls(2, 0x6b8);
        let com = b"keccak gkr test".to_vec();
        let mut fast = jt::prover(&com);
        let a = prove_with(&mut fast, &com, &cs, Prover::Fast).expect("honest");
        let mut slow = jt::prover(&com);
        let b = prove_with(&mut slow, &com, &cs, Prover::Reference).expect("honest");
        assert_eq!(a, b);
        assert_eq!(fast.narg(), slow.narg());
    }
}
