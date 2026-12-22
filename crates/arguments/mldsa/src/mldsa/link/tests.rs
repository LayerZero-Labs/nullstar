// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linked mode on its own: the lane on a lane transcript, the digest step, W's opening, then the two claims checked
//! against T and U computed directly (what the main proof's openings certify).

use super::*;
use super::super::tests::signed;
use nullstar_transcript::{jt, Labeled};
/// The shipped BitZ r₁: the ledger's census cases and the pinned proofs are for it.
const R1: usize = nullstar_bitz::Profile::SHIPPED.r1;

/// Three records (valid, valid, invalid) in T; slot 3 is left zero.
fn advice() -> Vec<u8> {
    let calls: Vec<Call> = (0..3u64)
        .map(|i| {
            let (pk, mu, mut sig) = signed(2 * i + 0x11a);
            if i == 2 {
                sig[5] ^= 0x10;
            }
            Call::new(pk, mu, sig, false)
        })
        .collect();
    trusted_advice(&calls)
}

const DIGEST: &[u8] = b"test/mldsa-link/digest";

/// W's bits as bytes (bit 64w + o of W is bit o of LE word w): what W's slot commits.
fn w_bytes(bits: &[Vec<u64>]) -> Vec<u8> {
    bits.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
}

/// A lane proof: its NARG string, the prover's claims, its digest and W's bytes.
type Proved = (Vec<u8>, Claims, Vec<K>, Vec<u8>);

/// Prove from T.
fn prove_from(t: &[u8], b: usize, circ: &Circuit, force_out: Option<(usize, bool)>) -> Result<Proved> {
    let mut calls = calls_from_advice(t, b)?;
    if let Some((j, v)) = force_out {
        calls[j].out = v;
    }
    let (bits, words) = witness(&calls);
    let mut tr = jt::prover(b"test/mldsa-link");
    let mut rep = Report::default();
    let claims = prove(&mut tr, b, R1, circ, &calls, &bits, &words, &mut rep)?;
    tr.label(DIGEST);
    let digest = tr.challenges(4);
    Ok((tr.narg().to_vec(), claims, digest, w_bytes(&bits)))
}

/// The verifier: the lane, the digest (compared to the prover's, as the main chain's join does), the end of the
/// string, then the claims against W's, T's and U's bytes (what the main proof's openings certify).
#[allow(clippy::too_many_arguments)]
fn verify_with(narg: &[u8], b: usize, digest: &[K], w: &[u8], t: &[u8], u: &[u8], n_t: usize, n_u: usize) -> Result<()> {
    let mut tr = jt::verifier(b"test/mldsa-link", narg);
    let claims = verify(&mut tr, b, R1)?;
    tr.label(DIGEST);
    if tr.challenges(4) != digest {
        return Err(Error::Reject("digest"));
    }
    tr.finish()?;
    for c in &claims.w {
        if bytes_mle(w, &c.lifted(n_w(b))?) != c.value {
            return Err(Error::Reject("W's claim"));
        }
    }
    if bytes_mle(t, &claims.trusted.lifted(n_t)?) != claims.trusted.value {
        return Err(Error::Reject("T's claim"));
    }
    if bytes_mle(u, &claims.untrusted.lifted(n_u)?) != claims.untrusted.value {
        return Err(Error::Reject("U's claim"));
    }
    Ok(())
}

#[test]
fn linked_lane_binds_trusted_records_and_untrusted_verdicts() {
    let b = 2;
    let (circ, _) = super::super::circuit::build();
    let t = advice();
    let calls = calls_from_advice(&t, b).expect("records");
    assert_eq!(calls.iter().map(|c| c.out).collect::<Vec<_>>(), vec![true, true, false, false]);
    let u = verdict_words(&calls);
    // T's slot is larger than the batch (n_T = 18 bits here: 32 KiB) and U's too (n_U = 10: 128 bytes).
    let (n_t, n_u) = (STMT_LOG + b + 1, WORD_LOG + b + 2);
    let (narg, _, digest, w) = prove_from(&t, b, &circ, None).expect("honest");
    assert_eq!(verify_with(&narg, b, &digest, &w, &t, &u, n_t, n_u), Ok(()));

    // A verdict word flipped in U: U's claim fails.
    let mut u2 = u.clone();
    u2[8 * 2] = 1;
    assert_eq!(verify_with(&narg, b, &digest, &w, &t, &u2, n_t, n_u), Err(Error::Reject("U's claim")));
    // A word whose high bits are set: U's claim fails (the whole word is bound, not its low bit).
    let mut u3 = u.clone();
    u3[8 + 3] = 1;
    assert_eq!(verify_with(&narg, b, &digest, &w, &t, &u3, n_t, n_u), Err(Error::Reject("U's claim")));
    // A different T (one signature byte): T's claim fails.
    let mut t2 = t.clone();
    t2[RECORD_BYTES + STMT_SIG + 100] ^= 4;
    assert_eq!(verify_with(&narg, b, &digest, &w, &t2, &u, n_t, n_u), Err(Error::Reject("T's claim")));
    // Data in T above the batch is not the lane's concern.
    let mut t3 = t.clone();
    t3.resize(RECORD_BYTES << (b + 1), 0);
    t3[RECORD_BYTES << b] = 7;
    assert_eq!(verify_with(&narg, b, &digest, &w, &t3, &u, n_t, n_u), Ok(()));
    // A tampered proof: rejected.
    let mut bad = narg.clone();
    let k = bad.len() / 3;
    bad[k] ^= 1;
    assert!(verify_with(&bad, b, &digest, &w, &t, &u, n_t, n_u).is_err());
    // A false verdict: the prover fails, or a claim on W, T or U is false (the circuit fixes out).
    match prove_from(&t, b, &circ, Some((2, true))) {
        Err(_) => {}
        Ok((narg, _, digest, w)) => assert!(verify_with(&narg, b, &digest, &w, &t, &u, n_t, n_u).is_err()),
    }
    // Another W (one bit of call 1's F2 region): a claim on W is false.
    let mut w2 = w.clone();
    let k = (1usize << (super::super::f2::CALL_LOG - 3)) + w.len() / 8 - 3;
    w2[k] ^= 0x20;
    assert_eq!(verify_with(&narg, b, &digest, &w2, &t, &u, n_t, n_u), Err(Error::Reject("W's claim")));
    // A record with a nonzero reserved byte is refused.
    let mut t4 = t.clone();
    t4[STMT_OUT] = 1;
    assert!(calls_from_advice(&t4, b).is_err());
}

/// T's record layout is W's statement layout: T̃ at (ρ_y, ρ_c) equals the statement evaluation with every out 0.
#[test]
fn records_are_the_statement_region_without_the_verdict() {
    let t = advice();
    let calls = calls_from_advice(&t, 2).unwrap();
    let pt: Vec<K> = (0..STMT_LOG + 2).map(|i| K::from_raw(0x9e37_79b9_7f4a_7c15u128.wrapping_mul(i as u128 + 3) ^ (1u128 << 100))).collect();
    let unsigned: Vec<Call> = calls.iter().map(|c| Call { out: false, ..c.clone() }).collect();
    assert_eq!(bytes_mle(&t, &pt), statement_eval(&unsigned, &pt[..STMT_LOG], &pt[STMT_LOG..]));
}

/// One case of `docs/security/artifacts/ledger-mldsa-census.json` (`ledger_mldsa.py --linked --census`).
#[derive(serde::Deserialize)]
struct LaneCase {
    b: usize,
    m: usize,
    linked: bool,
    draws: usize,
    sigma_l: u64,
    sites: Vec<nullstar_transcript::sites::Site>,
}

/// The live census of the lane instance (V12.5; the zkVM census's method, J13.3): the implemented verifier of an
/// honest linked lane, recorded draw by draw (`record_draws`: every draw but the backend's own), equals the ledger's
/// sites for b = 0, 1, 2 and the packed threshold b = 3 for V17 set 87 — elements, grinding, freshness, challenge set and each round's message width — and every
/// squeeze run formed from the recording's own boundaries is within 2^-128 per query with the ledger's losses.
#[test]
fn the_lane_transcript_is_the_ledgers_census() {
    census_at(R1, super::super::params::CENSUS_FILE);
}

/// The same census for a lane that declares BitZ r₁ = 12 (spec V19): BitZ's (t, s), the seed's lowered grinding and
/// every other draw against `ledger_mldsa.py --linked --b 0,1,2 --r1 12 --census` (the set's file with `-r1-12`).
#[test]
fn the_lane_transcript_is_the_ledgers_census_at_r1_12() {
    census_at(12, &super::super::params::CENSUS_FILE.replace(".json", "-r1-12.json"));
}

fn census_at(r1: usize, file: &str) {
    use nullstar_transcript::sites::{check_runs, compare};
    let path = format!("{}{}{}", env!("CARGO_MANIFEST_DIR"), "/../../../docs/security/artifacts/", file);
    #[derive(serde::Deserialize)]
    struct Data {
        cases: Vec<LaneCase>,
    }
    let data: Data = serde_json::from_str(&std::fs::read_to_string(path).expect("the census file")).expect("the census schema");
    let circ = super::super::circuit::canonical();
    let t = advice();
    let max_b = if DEFAULT_CHI == Chi::Paired { 3 } else { 2 };
    for b in 0..=max_b {
        let case = data.cases.iter().find(|c| c.b == b && c.linked).unwrap_or_else(|| panic!("no census case b = {b}"));
        assert_eq!((case.m, case.m), super::super::f2lane::Rows::new(circ).dimensions());
        let wit = LaneWitness::from_advice(&t, b).unwrap();
        let seed = [b as u8 ^ 0x3c; 64];
        let proof = prove_lane(b, r1, &wit, &seed).unwrap();
        let (claims, draws) = record_lane(b, r1, &seed, &proof.narg).expect("the honest lane verifies");
        assert_eq!(claims, proof.claims);
        assert_eq!(draws.len(), case.draws, "b = {b}: the draw count");
        compare(&draws, &case.sites).unwrap_or_else(|e| panic!("b = {b}: {e}"));
        let runs = check_runs(&draws, &case.sites).unwrap_or_else(|e| panic!("b = {b}: {e}"));
        let sum: u64 = case.sites.iter().filter(|s| s.kind != "seed" && s.field == nullstar_transcript::sites::Field::K).map(|s| s.loss * s.multiplicity as u64).sum();
        assert_eq!(sum, case.sigma_l, "b = {b}: the ledger's sum of K losses");
        // Each packed segment draws a five-coordinate lane point and a
        // six-coordinate slice point. Each point has one nonce for its run.
        let continuations = if crate::mldsa::lane::use_rmfe(DEFAULT_CHI, b) {
            super::super::params::KECCAK_GKR.len() * ((5 - 1) + (6 - 1))
        } else {
            0
        };
        assert_eq!(runs.len() + continuations, draws.len(), "b = {b}: unexpected squeeze boundaries");
    }
}

#[test]
#[ignore = "profile"]
fn profile_lane_verify() {
    let circ = super::super::circuit::canonical();
    for b in [0usize, 2, 5] {
        let calls: Vec<Call> = (0..1u64 << b).map(|i| { let (pk, mu, sig) = signed(i + 1); Call::new(pk, mu, sig, false) }).collect();
        let t = trusted_advice(&calls);
        let wit = LaneWitness::from_advice(&t, b).unwrap();
        let seed = [9u8; 64];
        let proof = prove_lane(b, R1, &wit, &seed).unwrap();
        for _ in 0..2 {
            let mut tr = jt::mldsa_lane_verifier(&seed, &proof.narg);
            let t0 = std::time::Instant::now();
            let _ = super::super::f2lane::verify(&mut tr, W_IN_MAIN, circ, b).unwrap();
            let f2 = t0.elapsed();
            let t0 = std::time::Instant::now();
            let _ = super::super::keccak_gkr::verify_with_chi(&mut tr, W_IN_MAIN, b, DEFAULT_CHI).unwrap();
            let k = t0.elapsed();
            let _ = super::super::expand_filter::verify(&mut tr, W_IN_MAIN, b).unwrap();
            let t0 = std::time::Instant::now();
            let _ = super::super::prime::verify(&mut tr, W_IN_MAIN, &super::super::prime::Layout::new(), super::super::prime::Shape::new(b)).unwrap();
            let p = t0.elapsed();
            let t0 = std::time::Instant::now();
            verify_lane(b, R1, &seed, &proof.narg).unwrap();
            let all = t0.elapsed();
            eprintln!("PROFILE b={b}: f2 {f2:?} keccak {k:?} prime {p:?} whole {all:?} narg {} B", proof.narg.len());
        }
    }
}

/// A lane proved at one r₁ verifies only at that r₁: the verifier takes r₁ from its own lane, and the prime lane binds
/// it with t and s before any challenge.
#[test]
fn the_lane_binds_bitz_r1() {
    let t = advice();
    let b = 2;
    let wit = LaneWitness::from_advice(&t, b).unwrap();
    let seed = [0x5au8; 64];
    let low = prove_lane(b, 12, &wit, &seed).unwrap();
    let (claims, digest) = verify_lane(b, 12, &seed, &low.narg).expect("the honest lane verifies at its r1");
    assert_eq!(claims, low.claims);
    assert_eq!(digest, low.digest);
    assert!(verify_lane(b, R1, &seed, &low.narg).is_err(), "a proof at r1 = 12 verifies under the shipped r1");
    let shipped = prove_lane(b, R1, &wit, &seed).unwrap();
    assert!(verify_lane(b, 12, &seed, &shipped.narg).is_err(), "a shipped proof verifies under r1 = 12");
    assert_ne!(low.narg, shipped.narg);
}
