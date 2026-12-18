// SPDX-License-Identifier: MIT OR Apache-2.0
//! The end-to-end batch proof (specs/nullstar/mldsa.md V5, V7): one commitment to W, the F2 lane, the Keccak GKR,
//! the prime lane, the statement binding, and one batched opening of W for all 9 or 15 claims.
//!
//! **W.** 2^b calls × 2^CALL_LOG bits ([`super::f2`]'s call layout), flat index x + 2^CALL_LOG·c. Calls beyond the statement's N′
//! repeat call 0, in the statement as well (both sides pad the same way).
//!
//! The transcript binds the statement and W commitment, then runs F2, Keccak GKR, the ExpandA filter
//! and the prime lane. It samples ρ after grinding for loss STMT_LOG + b. The final opening includes the
//! shared claims of [`verify_lanes`] and the statement claim at ρ, computed from public records. The backend
//! checks the end of the proof.
//!
//! The intended relation is the bounded-stream verification of V1 with V15's tr check. The fixed-length
//! variant also checks μ from the message (V17). In the default variant μ is supplied by the caller.

use crate::BitRow;
use super::f2::{Circuit, CALL_LOG, STMT_BASE, STMT_BYTES, STMT_LOG, STMT_MU, STMT_OUT, STMT_PK, STMT_SIG, STMT_TR, STMT_MSG};
use super::params::*;
use super::prime;
use super::pcs::{self, WCommitter};
use nullstar_polynomial::eq::eq_table_par;
use nullstar_pcs::Pcs;
use nullstar_transcript::{grind_bits, jt, one, zero, Error, ProverTr, Result, VerifierTr, K};
use nullstar_bitz as bitz;
use rayon::prelude::*;
use nullstar_keccak::keccak_gkr::Chi;
use sha3::Digest;

/// One call of the statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub pk: [u8; PK_BYTES],
    pub mu: [u8; 64],
    /// The record's tr; the verdict requires tr = SHAKE256(pk, 64) (V15).
    pub tr: [u8; 64],
    /// The fixed-length variant's message (V17; empty in the default variant): the verdict requires μ to be its μ.
    pub msg: [u8; MSG_BYTES],
    pub sig: [u8; SIG_BYTES],
    /// The claimed verdict.
    pub out: bool,
}

impl Call {
    /// A call whose record holds the honest tr = SHAKE256(pk, 64).
    pub fn new(pk: [u8; PK_BYTES], mu: [u8; 64], sig: [u8; SIG_BYTES], out: bool) -> Self {
        Call { pk, mu, tr: super::reference::tr_of(&pk).0, msg: [0; MSG_BYTES], sig, out }
    }

    /// The lane's verdict on this call's record.
    pub fn verdict(&self) -> bool {
        super::reference::verify_record(&self.pk, &self.mu, &self.tr, &self.msg, &self.sig).expect("the fixed streams suffice").out
    }

    /// The statement region's bytes.
    pub fn stmt_bytes(&self) -> Vec<u8> {
        let mut v = vec![0u8; STMT_BYTES];
        v[STMT_PK..STMT_PK + PK_BYTES].copy_from_slice(&self.pk);
        v[STMT_SIG..STMT_SIG + SIG_BYTES].copy_from_slice(&self.sig);
        v[STMT_MU..STMT_MU + 64].copy_from_slice(&self.mu);
        v[STMT_TR..STMT_TR + 64].copy_from_slice(&self.tr);
        v[STMT_MSG..STMT_MSG + MSG_BYTES].copy_from_slice(&self.msg);
        v[STMT_OUT] = self.out as u8;
        v
    }
}

/// log₂ of the padded call count.
pub fn log_calls(n: usize) -> usize {
    n.max(1).next_power_of_two().trailing_zeros() as usize
}

/// The padded statement: N′ calls then copies of call 0 up to 2^b.
pub fn padded(calls: &[Call]) -> Vec<Call> {
    assert!(!calls.is_empty());
    let mut v = calls.to_vec();
    v.resize(1 << log_calls(calls.len()), calls[0].clone());
    v
}

/// The digest both parties start from: label, N′ and the N′ calls of the statement (before padding), so statements
/// that pad to the same 2^b calls stay distinct.
pub fn statement_digest(calls: &[Call]) -> Vec<u8> {
    let mut h = sha3::Sha3_256::new();
    h.update(BATCH_LABEL);
    h.update((calls.len() as u64).to_le_bytes());
    for c in calls {
        h.update(c.stmt_bytes());
    }
    h.finalize().to_vec()
}

/// S~(ρ_y, ρ_c): the statement region's multilinear extension (bits of the padded statement).
pub(crate) fn statement_eval(calls: &[Call], rho_y: &[K], rho_c: &[K]) -> K {
    let ey = eq_table_par(rho_y);
    let ec = eq_table_par(rho_c);
    calls
        .par_iter()
        .zip(ec.par_iter())
        .map(|(c, &e)| {
            let mut acc = zero();
            for (i, &byte) in c.stmt_bytes().iter().enumerate() {
                for j in 0..8 {
                    if (byte >> j) & 1 == 1 {
                        acc += ey[8 * i + j];
                    }
                }
            }
            acc * e
        })
        .reduce(zero, |a, b| a + b)
}

/// The full-W point of the statement claim.
pub(crate) fn statement_point(rho_y: &[K], rho_c: &[K]) -> Vec<K> {
    let mut p = rho_y.to_vec();
    for bit in STMT_LOG..CALL_LOG {
        p.push(if (STMT_BASE >> bit) & 1 == 1 { one() } else { zero() });
    }
    p.extend_from_slice(rho_c);
    p
}

/// The full-W point of a prime-lane claim (its point is over x + 2^19·c).
fn prime_point(p: &[K]) -> Vec<K> {
    let mut v = p[..prime::LOG_LOCAL].to_vec();
    v.extend(std::iter::repeat_n(zero(), CALL_LOG - prime::LOG_LOCAL));
    v.extend_from_slice(&p[prime::LOG_LOCAL..]);
    v
}

fn g_rho(b: usize) -> u32 {
    grind_bits((STMT_LOG + b) as u64)
}

pub use crate::mldsa::lane::Report;

/// W's commitment and the claims every mode opens it at: the F2 lane's, the prime lane's (full-W point) and the
/// first Keccak GKR's output and input, followed by the filter and any remaining Keccak claims.
pub(crate) struct Core<B: Pcs> {
    pub committer: WCommitter<B>,
    pub data: pcs::WProverData<B>,
    pub points: Vec<Vec<K>>,
    pub values: Vec<K>,
}

/// The verifier's [`Core`].
pub(crate) struct VCore<B: Pcs> {
    pub committer: WCommitter<B>,
    pub vc: pcs::WVerifierCommitment<B>,
    pub points: Vec<Vec<K>>,
    pub values: Vec<K>,
}

/// W's commitment, the F2 lane, the Keccak GKR and the prime lane on `tr`, for 2^b calls.
pub(crate) fn prove_core<B: Pcs>(
    tr: &mut nullstar_pcs::ProverChannel,
    b: usize,
    circ: &Circuit,
    bits: &[Vec<u64>],
    words: &[prime::Words],
    rep: &mut Report,
) -> Result<Core<B>> {
    assert!(bits.len() == 1 << b && words.len() == 1 << b);
    let committer = WCommitter::<B>::new(CALL_LOG + b).map_err(|_| Error::Witness("mldsa batch: no PCS row"))?;
    let t0 = std::time::Instant::now();
    let flat: Vec<u64> = bits.concat();
    let (com, data) = pcs::commit(&committer, tr, &flat).map_err(|_| Error::Witness("mldsa batch: commit"))?;
    drop(flat);
    rep.commit = t0.elapsed().as_secs_f64();
    let (points, values) = prove_lanes(tr, &com, bitz::Profile::SHIPPED.r1, circ, bits, words, rep, Chi::Ordinary)?;
    Ok(Core { committer, data, points, values })
}

/// The part of [`prove_core`] after W's commitment `com` (bound by its bytes, or by the label of a W committed
/// elsewhere): the F2 lane, the Keccak GKR and the prime lane. Returns the shared W claims, as [`verify_lanes`].
pub(crate) fn prove_lanes(
    tr: &mut nullstar_pcs::ProverChannel,
    com: &[u8],
    r1: usize,
    circ: &Circuit,
    bits: &[impl BitRow],
    words: &[prime::Words],
    rep: &mut Report,
    chi: Chi,
) -> Result<(Vec<Vec<K>>, Vec<K>)> {
    // Measurement scopes (`nullstar_runtime::measure`, off unless enabled): the lane's phases, by time and memory.
    let t0 = std::time::Instant::now();
    let m = nullstar_runtime::measure::scope("mldsa.f2", None);
    // Only this branch has a channel. The other can read W, but
    // cannot draw challenges or affect which instances get verified.
    // Limit the overlapping scratch to the first 2^17 permutations.
    let mut prove_f2 = || super::f2lane::prove(tr, com, circ, bits);
    let (f2c, prepared) = if bits.len() <= (1 << 17) >> super::keccak_gkr::LOG0 {
        rayon::join(prove_f2, || Some(super::keccak_gkr::prepare(bits)))
    } else {
        ((prove_f2)(), None)
    };
    let f2c = f2c?;
    m.end(None);
    rep.f2 = t0.elapsed().as_secs_f64();
    nullstar_runtime::measure::note(|| format!("phase=mldsa.f2 secs={:.6}", rep.f2));
    let t0 = std::time::Instant::now();
    let m = nullstar_runtime::measure::scope("mldsa.keccak_gkr", None);
    let prepared = prepared.unwrap_or_else(|| super::keccak_gkr::prepare(bits));
    let kc = super::keccak_gkr::prove_prepared(tr, com, prepared, super::f2lane::Prover::Fast, chi)?;
    m.end(None);
    let m = nullstar_runtime::measure::scope("mldsa.expand_filter", None);
    let (fp, fv) = super::expand_filter::prove(tr, com, bits)?;
    m.end(None);
    rep.keccak = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let m = nullstar_runtime::measure::scope("mldsa.prime", None);
    let shape = prime::Shape { b: words.len().trailing_zeros() as usize, r1 };
    let pc = prime::prove_with_region_shaped(tr, com, &prime::Layout::new(), words, bits, shape)?.0;
    m.end(None);
    rep.prime = t0.elapsed().as_secs_f64();
    let mut points = vec![f2c.point, prime_point(&pc.point), kc.out_point, kc.in_point];
    let mut values = vec![f2c.value, pc.value, kc.out_value, kc.in_value];
    points.extend(fp);
    values.extend(fv);
    let (mp, mv): (Vec<_>, Vec<_>) = kc.more.into_iter().unzip();
    points.extend(mp);
    values.extend(mv);
    Ok((points, values))
}

/// The verifier's side of [`prove_core`].
pub(crate) fn verify_core<B: Pcs>(tr: &mut nullstar_pcs::VerifierChannel<'_>, b: usize, circ: &Circuit) -> Result<VCore<B>> {
    let committer = WCommitter::<B>::new(CALL_LOG + b).map_err(|_| Error::Reject("mldsa batch: no PCS row"))?;
    let vc = pcs::receive(&committer, tr).map_err(|_| Error::Reject("mldsa batch: commitment"))?;
    let com = vc.bytes().map_err(|_| Error::Reject("mldsa batch: commitment bytes"))?;
    let (points, values) = verify_lanes(tr, &com, b, bitz::Profile::SHIPPED.r1, circ, Chi::Ordinary)?;
    Ok(VCore { committer, vc, points, values })
}

/// The part of [`verify_core`] after W's commitment `com`, on any transcript: the F2 lane, the Keccak GKR and the
/// prime lane. Returns 8 or 14 W claims including the filter and every Keccak region.
pub(crate) fn verify_lanes<V>(tr: &mut V, com: &[u8], b: usize, r1: usize, circ: &Circuit, chi: Chi) -> Result<(Vec<Vec<K>>, Vec<K>)>
where
    V: nullstar_transcript::VerifierTr + nullstar_transcript::Labeled,
{
    let f2c = super::f2lane::verify(tr, com, circ, b)?;
    let kc = super::keccak_gkr::verify_with_chi(tr, com, b, chi)?;
    let (fp, fv) = super::expand_filter::verify(tr, com, b)?;
    let pc = prime::verify(tr, com, &prime::Layout::new(), prime::Shape { b, r1 })?;
    let mut points = vec![f2c.point, prime_point(&pc.point), kc.out_point, kc.in_point];
    let mut values = vec![f2c.value, pc.value, kc.out_value, kc.in_value];
    points.extend(fp);
    values.extend(fv);
    let (mp, mv): (Vec<_>, Vec<_>) = kc.more.into_iter().unzip();
    points.extend(mp);
    values.extend(mv);
    Ok((points, values))
}

/// Prove a padded statement from its witness: `bits[c]` is call c's 2^21 bits (prime region, statement region and F2
/// region), `words[c]` its prime-lane words.
pub fn prove<B: Pcs>(calls: &[Call], circ: &Circuit, bits: &[Vec<u64>], words: &[prime::Words]) -> Result<(Vec<u8>, Report)> {
    if calls.is_empty() {
        return Err(Error::Witness("mldsa batch: empty statement"));
    }
    let b = log_calls(calls.len());
    let digest = statement_digest(calls);
    let calls = padded(calls);
    assert!(bits.len() == 1 << b && words.len() == 1 << b);
    let mut rep = Report::default();
    let mut tr = jt::prover(&digest);
    let core = prove_core::<B>(&mut tr, b, circ, bits, words, &mut rep)?;
    tr.grind(g_rho(b));
    let rho = tr.challenges(STMT_LOG + b);
    let (rho_y, rho_c) = rho.split_at(STMT_LOG);
    let sv = statement_eval(&calls, rho_y, rho_c);
    let Core { committer, data, mut points, mut values } = core;
    points.insert(2, statement_point(rho_y, rho_c));
    values.insert(2, sv);
    let t0 = std::time::Instant::now();
    pcs::open(&committer, &mut tr, data, &points, &values).map_err(|_| Error::Witness("mldsa batch: opening"))?;
    rep.open = t0.elapsed().as_secs_f64();
    let narg = tr.narg().to_vec();
    rep.proof_bytes = narg.len();
    Ok((narg, rep))
}

/// Verify a proof for `calls` (N′ calls; padded here) against the canonical circuit ([`circuit::canonical`]). Ok
/// means every call's `out` is FIPS 204's verdict.
///
/// [`circuit::canonical`]: super::circuit::canonical
pub fn verify<B: Pcs>(calls: &[Call], narg: &[u8]) -> Result<()> {
    verify_with::<B>(calls, super::circuit::canonical(), narg)
}

/// [`verify`] against `circ`: for tests whose circuit is not the canonical one (the plumbing test's empty circuit).
pub(crate) fn verify_with<B: Pcs>(calls: &[Call], circ: &Circuit, narg: &[u8]) -> Result<()> {
    if calls.is_empty() {
        return Err(Error::Reject("mldsa batch: empty statement"));
    }
    let b = log_calls(calls.len());
    let digest = statement_digest(calls);
    let calls = padded(calls);
    let mut tr = jt::verifier(&digest, narg);
    let core = verify_core::<B>(&mut tr, b, circ)?;
    tr.check_grind(g_rho(b))?;
    let rho = tr.challenges(STMT_LOG + b);
    let (rho_y, rho_c) = rho.split_at(STMT_LOG);
    let sv = statement_eval(&calls, rho_y, rho_c);
    let VCore { committer, vc, mut points, mut values } = core;
    points.insert(2, statement_point(rho_y, rho_c));
    values.insert(2, sv);
    pcs::verify_open(&committer, tr, vc, &points, &values).map_err(|_| Error::Reject("mldsa batch: opening"))
}

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use super::super::f2::{set, Circuit};
    use super::super::{reference, tests::signed};
    use nullstar_pcs_whir::hash::DefaultHash;

    /// Call bits without an F2 witness: the prime region and the statement region (the plumbing test; the real
    /// circuit's bits come from `circuit`).
    fn plumbing_bits(c: &Call, w: &prime::Words) -> Vec<u64> {
        let mut bits = vec![0u64; (1 << CALL_LOG) / 64];
        let pb = w.bits(&prime::Layout::new());
        bits[..pb.len()].copy_from_slice(&pb);
        for (i, &byte) in c.stmt_bytes().iter().enumerate() {
            for j in 0..8 {
                set(&mut bits, STMT_BASE + 8 * i + j, (byte >> j) & 1 == 1);
            }
        }
        // Every Keccak slot: input 0, output Keccak-f(0) (the GKR checks every slot).
        let mut z = [0u64; 25];
        super::super::keccak::f1600(&mut z);
        for k in 0..1usize << super::super::f2::PERMS_LOG {
            let o = (super::super::f2::KECCAK_OUT_BASE + (k << super::super::f2::STATE_LOG)) / 64;
            bits[o..o + 25].copy_from_slice(&z);
        }
        bits
    }

    #[test]
    fn plumbing_end_to_end_with_an_empty_circuit() {
        let calls: Vec<Call> = (0..3u64)
            .map(|i| {
                let (pk, mu, sig) = signed(2 * i + 0x3b1);
                let out = reference::verify(&pk, &mu, &sig).expect("streams").out;
                Call::new(pk, mu, sig, out)
            })
            .collect();
        let pad = padded(&calls);
        let words: Vec<prime::Words> = pad.iter().map(|c| prime::witness(&reference::verify_record(&c.pk, &c.mu, &c.tr, &c.msg, &c.sig).unwrap())).collect();
        // The plumbing bits plus what the ExpandA filter reads (V14): the honest witness's Keccak states (its
        // samples) and its filter columns.
        let honest = witness(&calls).0;
        let bits: Vec<Vec<u64>> = pad
            .iter()
            .zip(&words)
            .zip(&honest)
            .map(|((c, w), h)| {
                let mut b = plumbing_bits(c, w);
                use super::super::f2::{ACC_BASE, KECCAK_IN_BASE, STMT_BASE};
                b[ACC_BASE / 64..].copy_from_slice(&h[ACC_BASE / 64..]);
                b[KECCAK_IN_BASE / 64..STMT_BASE / 64].copy_from_slice(&h[KECCAK_IN_BASE / 64..STMT_BASE / 64]);
                b
            })
            .collect();
        let circ = Circuit::default();
        let (narg, rep) = prove::<DefaultHash>(&calls, &circ, &bits, &words).expect("honest");
        eprintln!("plumbing: {rep:?}");
        // The public verifier takes no circuit: it runs the canonical one, so this proof (whose F2 lane has the empty
        // circuit's 6 rounds, not the canonical 21) is rejected. A verifier handed the empty circuit would accept any
        // verdict.
        assert!(verify::<DefaultHash>(&calls, &narg).is_err(), "the canonical verifier refuses an empty-circuit proof");
        assert_eq!(verify_with::<DefaultHash>(&calls, &circ, &narg), Ok(()));
        // A statement whose out differs from W's statement region is rejected (the statement claim).
        let mut forged = calls.clone();
        forged[1].out = !forged[1].out;
        assert!(verify_with::<DefaultHash>(&forged, &circ, &narg).is_err());
        // A proof of W whose statement region disagrees with the statement: the prover's own claim is false, so the
        // opening refuses (or the verifier rejects).
        let mut bad = bits.clone();
        let at = STMT_BASE + 8 * STMT_SIG + 3;
        let flipped = !super::super::f2::get(&bad[2], at);
        set(&mut bad[2], at, flipped);
        match prove::<DefaultHash>(&calls, &circ, &bad, &words) {
            Err(_) => {}
            Ok((n2, _)) => assert!(verify_with::<DefaultHash>(&calls, &circ, &n2).is_err()),
        }
    }
}

/// The honest witness of a padded statement: every call's 2^21 bits (circuit::call_bits) and prime words.
pub fn witness(calls: &[Call]) -> (Vec<Vec<u64>>, Vec<prime::Words>) {
    witness_padded(&mut padded(calls), false).expect("the fixed streams suffice")
}

/// For linked records, derive the verdict and the witness from the same reference
/// execution. Standalone callers keep their supplied verdict, including false claims.
pub(super) fn witness_padded(pad: &mut [Call], derive_verdict: bool) -> Result<(Vec<Vec<u64>>, Vec<prime::Words>)> {
    assert!(pad.len().is_power_of_two());
    let tiled = pad.len() >= 256;
    let prepared = pad.par_iter_mut().map(|c| {
        let t = super::reference::verify_record(&c.pk, &c.mu, &c.tr, &c.msg, &c.sig)
            .ok_or(Error::Witness("mldsa link: the fixed streams do not suffice"))?;
        if derive_verdict {
            c.out = t.out;
        }
        let w = prime::witness(&t);
        let (bits, inputs) = if tiled {
            (super::circuit::initial_bits(&c.pk, &c.mu, &c.sig, Some(&t), &w, c.out), t.perms)
        } else {
            (super::circuit::call_bits(&c.pk, &c.mu, &c.sig, &t, &w, c.out), Vec::new())
        };
        Ok(((bits, inputs), w))
    }).collect::<Result<Vec<_>>>()?;
    let ((mut bits, inputs), words): ((Vec<_>, Vec<_>), Vec<_>) = prepared.into_iter().unzip();
    if tiled {
        bits.par_chunks_mut(64).zip_eq(inputs.par_chunks(64)).for_each(|(tile, trace)| {
            super::circuit::replay::generate64(tile, trace)
        });
    }
    Ok((bits, words))
}

#[cfg(all(test, feature = "pcs-whir"))]
mod e2e {
    use super::*;
    use super::super::{reference, tests::signed};
    use nullstar_pcs_whir::hash::DefaultHash;

    fn mixed(n: usize, seed: u64) -> Vec<Call> {
        (0..n as u64)
            .map(|i| {
                let (pk, mu, mut sig) = signed(2 * i + seed);
                if i % 3 == 2 {
                    sig[0] ^= 1; // an invalid signature (wrong c̃)
                }
                let out = reference::verify(&pk, &mu, &sig).expect("streams").out;
                Call::new(pk, mu, sig, out)
            })
            .collect()
    }

    /// The full lane on valid and invalid signatures: honest proofs verify with the true verdicts; a flipped verdict
    /// is rejected; a proof cannot be made for a false verdict.
    #[test]
    fn end_to_end_valid_and_invalid_signatures() {
        let calls = mixed(3, 0xe2e1);
        assert_eq!(calls.iter().map(|c| c.out).collect::<Vec<_>>(), vec![true, true, false]);
        let (circ, _) = super::super::circuit::build();
        let (bits, words) = witness(&calls);
        for b in &bits {
            assert!(circ.check(b).is_ok());
        }
        let (narg, rep) = prove::<DefaultHash>(&calls, &circ, &bits, &words).expect("honest");
        eprintln!("e2e (3 calls, padded to 4): {rep:?}");
        let t0 = std::time::Instant::now();
        assert_eq!(verify::<DefaultHash>(&calls, &narg), Ok(()));
        eprintln!("e2e verify: {:.3} s", t0.elapsed().as_secs_f64());
        // Claiming the invalid signature valid: the verifier rejects the honest proof against the forged statement...
        let mut forged = calls.clone();
        forged[2].out = true;
        assert!(verify::<DefaultHash>(&forged, &narg).is_err());
        // ...and no witness satisfies it: the honest prover's circuit check fails on the forged verdict.
        let (fbits, fwords) = witness(&forged);
        assert!(circ.check(&fbits[2]).is_err());
        assert!(prove::<DefaultHash>(&forged, &circ, &fbits, &fwords).is_err());
    }

    /// `MLDSA_E2E_LOGS="0 1 2 3" MLDSA_PCS=whir|flock|flock-slim cargo test --release --lib mldsa::batch::e2e::bench
    /// -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn bench() {
        match std::env::var("MLDSA_PCS").as_deref() {
            #[cfg(feature = "pcs-flock")]
            Ok("flock-slim") => bench_with::<nullstar_pcs_flock::flock::FlockSlim>("flock (Ligerito, slim)"),
            #[cfg(feature = "pcs-flock")]
            Ok("flock" | "flock-fast") | Err(_) => bench_with::<nullstar_pcs_flock::flock::DefaultFlock>("flock (Ligerito, fast)"),
            _ => bench_with::<DefaultHash>("WHIR rate 1/4"),
        }
    }

    fn bench_with<B: Pcs>(name: &str) {
        eprintln!("PCS: {name}");
        let logs: Vec<usize> = std::env::var("MLDSA_E2E_LOGS").unwrap_or_else(|_| "0 1 2".into()).split_whitespace().filter_map(|x| x.parse().ok()).collect();
        let t0 = std::time::Instant::now();
        let (circ, _) = super::super::circuit::build();
        eprintln!("circuit build: {:.2} s, {} rows", t0.elapsed().as_secs_f64(), circ.rows.len());
        eprintln!("| sigs | witness s | commit s | F2 lane s | Keccak GKR s | prime lane s | open s | prove total s | verify s | proof KB |");
        eprintln!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        for b in logs {
            let n = 1usize << b;
            let calls: Vec<Call> = (0..n as u64)
                .map(|i| {
                    let (pk, mu, sig) = signed(2 * i + 0xbe11);
                    Call::new(pk, mu, sig, true)
                })
                .collect();
            let t0 = std::time::Instant::now();
            let (bits, words) = witness(&calls);
            let tw = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            let (narg, rep) = prove::<B>(&calls, &circ, &bits, &words).expect("honest");
            let tp = t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            verify::<B>(&calls, &narg).expect("verifies");
            let tv = t0.elapsed().as_secs_f64();
            eprintln!(
                "| {n} | {tw:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {tp:.2} | {tv:.2} | {:.1} |",
                rep.commit, rep.f2, rep.keccak, rep.prime, rep.open, rep.proof_bytes as f64 / 1024.0
            );
        }
    }
}
