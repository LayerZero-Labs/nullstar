// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone public-input aggregation. Only the prover receives signatures.
//! The verifier recomputes the public columns at the terminal sumcheck point.
//! This is a research profile, outside the linked verifier and its security ledger.
use super::super::quotient_akita;
use super::sampler;
use super::{circuit, f2, f2lane, keccak_gkr, params::*, pcs, prime, reference};
use nullstar_field::prime::{self as field, Acc, Fp};
use nullstar_pcs::Pcs;
use nullstar_polynomial::eq::{eq_table, ByteTables};
use nullstar_runtime::workers;
use nullstar_transcript::{
    grind_bits, jt, one, zero, Error, ProverTr, Result, VerifierTr, K as Binary,
};
use rayon::prelude::*;
use sha3::{Digest, Sha3_256};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct Public {
    pub pk: [u8; PK_BYTES],
    pub message: [u8; MSG_BYTES],
}

pub type Signature = [u8; SIG_BYTES];
pub const PRIME_BITS: usize = 1 << PRIME_LOG;

pub fn prime_used_bits() -> usize {
    prime::Layout::new().used
}

pub const TRACE_BYTES: usize = 1 << (CALL_LOG - 3);

#[derive(Default, Debug)]
pub struct ProveTimes {
    pub sampler: Duration,
    pub witness: Duration,
    pub akita_setup: Duration,
    pub akita_commit: Duration,
    pub akita_open: Duration,
    pub akita_vars: usize,
    pub akita_bytes: usize,
    pub commit: Duration,
    pub boolean: Duration,
    pub keccak: Duration,
    pub prime: Duration,
    pub zerocheck: Duration,
    pub coefficients: Duration,
    pub lookup_grind: Duration,
    pub reshape: Duration,
    pub bitz: Duration,
    pub bitz_grind: Duration,
    pub bitz_gkr: Duration,
    pub open: Duration,
}

#[derive(Default, Debug)]
pub struct VerifyTimes {
    pub sampler: Duration,
    pub akita: Duration,
    pub statement: Duration,
    pub public_columns: Duration,
    pub mu: Duration,
}

fn shape(n: usize) -> Result<usize> {
    // The largest joint schedule covers 2^25 coefficient rows.
    if n == 0 || n > 1 << (25 - prime::LOG_ROWS) {
        return Err(Error::Reject("aggregate batch size"));
    }
    Ok(n.next_power_of_two().ilog2() as usize)
}

// A fixed-width leaf per live key-message pair. The count excludes deterministic
// copies of the first pair. Ordered collection is independent of thread count.
fn digest(public: &[Public]) -> [u8; 32] {
    let leaves: Vec<_> = public
        .par_iter()
        .map(|p| {
            Sha3_256::new()
                .chain_update([0])
                .chain_update(p.pk)
                .chain_update(p.message)
                .finalize()
        })
        .collect();
    let mut h = Sha3_256::new();
    h.update(BATCH_LABEL);
    h.update((public.len() as u64).to_le_bytes());
    for leaf in leaves {
        h.update(leaf);
    }
    h.finalize().into()
}

fn record(public: &[Public], i: usize) -> &Public {
    public.get(i).unwrap_or(&public[0])
}

fn mu(p: &Public) -> [u8; 64] {
    reference::mu_of(&reference::tr_of(&p.pk).0, &p.message).0
}

// Evaluate each public column over (coefficient, polynomial, record).
// Stream a key at a time so the verifier never stores the batch of matrices.
fn check_columns(public: &[Public], r: &[Fp], evals: &[Fp]) -> Result<()> {
    let local = field::eq_table(&r[..prime::LOG_ROWS]);
    let calls = field::eq_table(&r[prime::LOG_ROWS..]);
    let values = calls
        .par_iter()
        .enumerate()
        .map(|(c, &weight)| {
            let pk = &record(public, c).pk;
            let rho = pk[..32].try_into().unwrap();
            let t1 = reference::unpack(&pk[32..], 10, K * N);
            let mut sums = [Acc::default(); L + 1];
            for i in 0..K {
                let e = &local[i * N..(i + 1) * N];
                for (j, acc) in sums[..L].iter_mut().enumerate() {
                    let entry = reference::rej_ntt_poly(rho, j as u8, i as u8)
                        .ok_or(Error::Reject("aggregate ExpandA exhausted"))?;
                    for (&w, a) in e.iter().zip(entry.coeffs) {
                        acc.fmadd_u64(w, u64::from(a));
                    }
                }
                let th = reference::ntt(&std::array::from_fn(|s| {
                    reference::mulq(t1[i * N + s], 1 << D)
                }));
                for (&w, a) in e.iter().zip(th) {
                    sums[L].fmadd_u64(w, u64::from(a));
                }
            }
            Ok(sums.map(|x| x.reduce() * weight))
        })
        .try_reduce(
            || [field::zero(); L + 1],
            |a, b| Ok(std::array::from_fn(|j| a[j] + b[j])),
        )?;
    for (input, &v) in prime::inputs().iter().zip(evals) {
        let expected = match input.g {
            prime::Grp::Ah => values[input.off / N],
            prime::Grp::Th => values[L],
            _ => continue,
        };
        if v != expected {
            return Err(Error::Reject("aggregate public column"));
        }
    }
    Ok(())
}

const MU_LOG: usize = 9;
const _: () = assert!(f2::STMT_MU == 0 && f2::STMT_BASE.is_multiple_of(1 << MU_LOG));

fn mu_eval(b: usize, r: &[Binary], get: impl Fn(usize) -> [u8; 64] + Sync) -> Binary {
    let table = ByteTables::new(&eq_table(&r[..MU_LOG]));
    let calls = eq_table(&r[MU_LOG..]);
    (0..1usize << b)
        .into_par_iter()
        .map(|i| {
            let bytes = get(i);
            let words: [u64; 8] = std::array::from_fn(|j| {
                u64::from_le_bytes(bytes[8 * j..8 * j + 8].try_into().unwrap())
            });
            calls[i] * table.sum_bits(&words)
        })
        .reduce(zero, |a, b| a + b)
}

fn embed(mut point: Vec<Binary>, local: usize, base: usize) -> Vec<Binary> {
    point.splice(
        local..local,
        (local..CALL_LOG).map(|j| if base >> j & 1 == 1 { one() } else { zero() }),
    );
    point
}

fn claims(
    f: f2lane::WEval,
    k: keccak_gkr::KeccakClaims,
    p: prime::WClaim,
    r: Vec<Binary>,
    m: Binary,
) -> (Vec<Vec<Binary>>, Vec<Binary>) {
    let mut points = vec![
        f.point,
        embed(p.point, PRIME_LOG, 0),
        k.out_point,
        k.in_point,
        embed(r, MU_LOG, f2::STMT_BASE),
    ];
    let mut values = vec![f.value, p.value, k.out_value, k.in_value, m];
    for (point, value) in k.more {
        points.push(point);
        values.push(value);
    }
    (points, values)
}

/// Prove that all ordered public pairs have valid signatures with empty context.
pub fn prove<B: Pcs>(public: &[Public], signatures: &[Signature]) -> Result<(Vec<u8>, ProveTimes)> {
    workers::install("mldsa.aggregate.prove", || {
        prove_inner::<B>(public, signatures, FoldMode::FuseBoth)
    })
}

use super::super::FoldMode;

#[cfg(all(test, feature = "pcs-flock"))]
fn prove_streamed<B: Pcs>(
    public: &[Public],
    signatures: &[Signature],
) -> Result<(Vec<u8>, ProveTimes)> {
    workers::install("mldsa.aggregate.prove", || {
        prove_inner::<B>(public, signatures, FoldMode::Streamed)
    })
}

fn prove_inner<B: Pcs>(
    public: &[Public],
    signatures: &[Signature],
    mode: FoldMode,
) -> Result<(Vec<u8>, ProveTimes)> {
    let b = shape(public.len())?;
    if signatures.len() != public.len() {
        return Err(Error::Witness("aggregate signature count"));
    }
    let start = Instant::now();
    let mut times = ProveTimes::default();
    let mut tr = jt::prover(&digest(public));
    let circ = circuit::canonical();
    let tiled = b >= 6;
    let rows = (0..1usize << b)
        .into_par_iter()
        .map(|i| {
            let p = record(public, i);
            let sig = signatures.get(i).unwrap_or(&signatures[0]);
            let tr = reference::tr_of(&p.pk).0;
            let m = reference::mu_of(&tr, &p.message).0;
            let mut trace = reference::verify_record(&p.pk, &m, &tr, &p.message, sig)
                .filter(|t| t.out)
                .ok_or(Error::Witness(
                    "aggregate invalid signature or exhausted stream",
                ))?;
            let words = prime::witness(&trace);
            // V17's native trace starts with ExpandA and ends with the two public hashes.
            let first = K * L * EXPANDA_BLOCKS;
            trace.perms = trace.perms[first..first + circuit::USED_PERMS].to_vec();
            let bits = if tiled {
                circuit::initial_bits(&p.pk, &m, sig, Some(&trace), &words, true)
            } else {
                circuit::call_bits(&p.pk, &m, sig, &trace, &words, true)
            };
            Ok(((bits, trace.perms), (words, m)))
        })
        .collect::<Result<Vec<_>>>()?;
    let ((mut bits, inputs), (words, mus)): ((Vec<_>, Vec<_>), (Vec<_>, Vec<_>)) =
        rows.into_iter().unzip();
    if tiled {
        bits.par_chunks_mut(64)
            .zip_eq(inputs.par_chunks(64))
            .for_each(|(w, t)| circuit::replay::generate64(w, t));
    }
    drop(inputs);
    bits.par_iter_mut().try_for_each(|w| sampler::fill(w))?;
    times.witness = start.elapsed();
    let start = Instant::now();
    let rows = prime::LOG_ROWS + b;
    let k = quotient_akita::joint::keys(rows)?;
    times.akita_vars = k.nv;
    times.akita_setup = start.elapsed();
    let start = Instant::now();
    let at = tr.narg().len();
    let j = quotient_akita::joint::commit(
        &mut tr,
        k,
        rows,
        |i| words[i >> prime::LOG_ROWS].get(prime::Grp::G)[i % (K * N)],
        |i| words[i >> prime::LOG_ROWS].range_pair(i % (K * N)),
    )?;
    times.akita_bytes = tr.narg().len() - at;
    times.akita_commit = start.elapsed();
    let start = Instant::now();
    let committer =
        pcs::WCommitter::<B>::new(CALL_LOG + b).map_err(|_| Error::Witness("aggregate PCS row"))?;
    let (com, data) = pcs::commit(&committer, &mut tr, &bits.concat())
        .map_err(|_| Error::Witness("aggregate commitment"))?;
    times.commit = start.elapsed();
    let start = Instant::now();
    let f = f2lane::prove(&mut tr, &com, circ, &bits)?;
    times.boolean = start.elapsed();
    let start = Instant::now();
    let mut k = keccak_gkr::prove(&mut tr, &com, &bits)?;
    times.keccak = start.elapsed();
    let start = Instant::now();
    k.more.push(sampler::prove(&mut tr, &bits)?);
    times.sampler = start.elapsed();
    let start = Instant::now();
    let (p, detail) =
        prime::prove_scheduled(&mut tr, &com, &prime::Layout::new(), &words, &bits, mode)?;
    times.prime = start.elapsed();
    times.coefficients = Duration::from_secs_f64(detail.coefficients);
    times.zerocheck = Duration::from_secs_f64(detail.zerocheck);
    times.reshape = Duration::from_secs_f64(detail.reshape);
    times.bitz = Duration::from_secs_f64(detail.bitz_total);
    times.bitz_grind = Duration::from_secs_f64(detail.bitz.grind);
    times.bitz_gkr = Duration::from_secs_f64(detail.bitz.gkr);
    let start = Instant::now();
    let at = tr.narg().len();
    let g = detail
        .quotient
        .ok_or(Error::Witness("missing quotient claim"))?;
    let out = detail
        .openings
        .ok_or(Error::Witness("missing coefficient claims"))?;
    times.lookup_grind = Duration::from_secs_f64(out.grind);
    j.open(&mut tr, g, out)?;
    times.akita_open = start.elapsed();
    times.akita_bytes += tr.narg().len() - at;
    drop((words, bits));
    tr.grind(grind_bits((MU_LOG + b) as u64));
    let r = tr.challenges(MU_LOG + b);
    let m = mu_eval(b, &r, |i| mus[i]);
    let (points, values) = claims(f, k, p, r, m);
    let start = Instant::now();
    pcs::open(&committer, &mut tr, data, &points, &values)
        .map_err(|_| Error::Witness("aggregate opening"))?;
    times.open = start.elapsed();
    Ok((tr.narg().to_vec(), times))
}

/// Verify with fresh keys. Public derivation, including the message hashes, is
/// repeated for each proof. Neither signatures nor a trusted digest are inputs.
pub fn verify<B: Pcs>(public: &[Public], proof: &[u8]) -> Result<VerifyTimes> {
    workers::install("mldsa.aggregate.verify", || {
        verify_inner::<B>(public, proof)
    })
}

fn verify_inner<B: Pcs>(public: &[Public], proof: &[u8]) -> Result<VerifyTimes> {
    let b = shape(public.len())?;
    let start = Instant::now();
    let mut tr = jt::verifier(&digest(public), proof);
    let mut times = VerifyTimes {
        statement: start.elapsed(),
        ..Default::default()
    };
    let committer =
        pcs::WCommitter::<B>::new(CALL_LOG + b).map_err(|_| Error::Reject("aggregate PCS row"))?;
    let start = Instant::now();
    let j = quotient_akita::joint::receive(&mut tr, prime::LOG_ROWS + b)?;
    times.akita = start.elapsed();
    let vc =
        pcs::receive(&committer, &mut tr).map_err(|_| Error::Reject("aggregate commitment"))?;
    let com = vc
        .bytes()
        .map_err(|_| Error::Reject("aggregate commitment bytes"))?;
    let f = f2lane::verify(&mut tr, &com, circuit::canonical(), b)?;
    let mut k = keccak_gkr::verify(&mut tr, &com, b)?;
    let start = Instant::now();
    k.more.push(sampler::verify(&mut tr, b)?);
    times.sampler = start.elapsed();
    let mut opening = None;
    let (p, coefficients) = prime::verify_with_inputs(
        &mut tr,
        &com,
        &prime::Layout::new(),
        prime::Shape::new(b),
        |r, evals| {
            let start = Instant::now();
            check_columns(public, r, evals)?;
            opening = Some((r.to_vec(), evals[prime::I_G]));
            times.public_columns = start.elapsed();
            Ok(())
        },
    )?;
    let start = Instant::now();
    let g = opening.ok_or(Error::Reject("missing quotient claim"))?;
    let out = coefficients.ok_or(Error::Reject("missing coefficient claims"))?;
    j.verify(&mut tr, g, out)?;
    times.akita += start.elapsed();
    tr.check_grind(grind_bits((MU_LOG + b) as u64))?;
    let r = tr.challenges(MU_LOG + b);
    let start = Instant::now();
    let m = mu_eval(b, &r, |i| mu(record(public, i)));
    times.mu = start.elapsed();
    let (points, values) = claims(f, k, p, r, m);
    pcs::verify_open(&committer, tr, vc, &points, &values)
        .map_err(|_| Error::Reject("aggregate opening"))?;
    Ok(times)
}

#[cfg(all(test, feature = "pcs-flock"))]
mod tests {
    use super::*;
    type Backend = nullstar_pcs_flock::FlockFast;

    fn inputs() -> (Vec<Public>, Vec<Signature>) {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tests/fixtures/mldsa-linked-guests/mldsa-linked-m512-4/fixture/trusted_advice.bin"
        );
        std::fs::read(file)
            .unwrap()
            .chunks_exact(8192)
            .take(3)
            .map(|r| {
                let msg = PK_BYTES + SIG_BYTES + 128;
                (
                    Public {
                        pk: r[..PK_BYTES].try_into().unwrap(),
                        message: r[msg..msg + MSG_BYTES].try_into().unwrap(),
                    },
                    Signature::try_from(&r[PK_BYTES..PK_BYTES + SIG_BYTES]).unwrap(),
                )
            })
            .unzip()
    }

    #[test]
    fn layout() {
        assert_eq!(shape(32768).unwrap(), 15);
        assert!(shape(32769).is_err());
        assert!(prime::ranges_fit());
        assert_eq!(prime_used_bits(), 7680);
        assert_eq!(PRIME_BITS, 8192);
        let (circ, lay) = circuit::build();
        assert_eq!(TRACE_BYTES, 8192);
        assert_eq!(lay.bits, 16615 + 1968);
        assert_eq!(lay.keccak_in.len(), 9);
        let mut slots = lay.keccak_in.clone();
        slots.extend_from_slice(&lay.keccak_out);
        slots.sort_unstable();
        for (j, start) in slots.iter().enumerate() {
            assert_eq!(*start, f2::KECCAK_IN_BASE + (j << f2::STATE_LOG));
        }
        let end = lay.f2.last().unwrap().end;
        assert_eq!(
            end,
            prime_used_bits() + lay.bits + 18 * 2048 + (1 << STMT_LOG)
        );
        assert!(end <= 8 * TRACE_BYTES);
        eprintln!(
            "set {SET_ID} rows {} bits {} prime {} slots {}",
            circ.rows.len(),
            lay.bits,
            prime::Layout::new().used,
            circuit::USED_PERMS
        );
    }

    #[test]
    fn hint_weight_includes_final_carry() {
        for n in [0, 1, OMEGA, OMEGA + 1, K * N - 1, K * N] {
            assert_eq!(circuit::check_aggregate_weight(n), n <= OMEGA);
        }
    }

    #[test]
    fn public_column_openings() {
        // Select row (coefficient 13, last polynomial, padded copy of record zero).
        let (p, s) = inputs();
        let key = &p[0].pk;
        let t = reference::verify_record(
            key,
            &mu(&p[0]),
            &reference::tr_of(key).0,
            &p[0].message,
            &s[0],
        )
        .unwrap();
        let row = 13 + N * (K - 1) + 3 * K * N;
        let point: Vec<_> = (0..prime::LOG_ROWS + 2)
            .map(|i| field::fp(((row >> i) & 1) as u64))
            .collect();
        let mut values = vec![field::zero(); prime::INPUTS];
        for (j, input) in prime::inputs().iter().enumerate() {
            let v = match input.g {
                prime::Grp::Ah => t.a_hat[K - 1][input.off / N][13],
                prime::Grp::Th => t.t1_hat[K - 1][13],
                _ => continue,
            };
            values[j] = field::fp(u64::from(v));
        }
        check_columns(&p, &point, &values).unwrap();
        for (j, input) in prime::inputs().iter().enumerate() {
            if matches!(input.g, prime::Grp::Ah | prime::Grp::Th) {
                let mut changed = values.clone();
                changed[j] += field::one();
                assert!(check_columns(&p, &point, &changed).is_err());
            }
        }
    }

    #[test]
    fn compact_transform_binding() {
        use prime::Grp;
        let (p, s) = inputs();
        let key = &p[0].pk;
        let t = reference::verify_record(
            key,
            &mu(&p[0]),
            &reference::tr_of(key).0,
            &p[0].message,
            &s[0],
        )
        .unwrap();
        let words = prime::witness(&t);
        for (g, polys) in [(Grp::Wh, K), (Grp::Zh, L), (Grp::Ch, 1)] {
            for i in 0..polys {
                for m in 0..N {
                    let expected = match g {
                        Grp::Wh => t.w_hat[i][m],
                        Grp::Zh => t.z_hat[i][m],
                        _ => t.c_hat[m],
                    };
                    assert_eq!(words.get(g)[i * N + m] % Q as u64, expected as u64);
                }
            }
        }
        let layout = prime::Layout::new();
        let bits = words.bits(&layout);
        // Keep every scratch column unchanged and alter only the packed region.
        // Each change must break the rank-one claim before BitZ.
        for g in [Grp::Cp, Grp::Cn, Grp::U, Grp::Positive] {
            let bit = layout.bit(g, prime::Layout::count(g) - 1) + prime::Layout::width(g) - 1;
            let mut changed = bits.clone();
            changed[bit / 64] ^= 1 << (bit % 64);
            let result = prime::prove_with_region(
                &mut jt::prover(b"compact regression"),
                b"test",
                &layout,
                std::slice::from_ref(&words),
                &[changed],
            );
            assert!(
                matches!(result, Err(Error::Witness("reshape: the claim is false"))),
                "{g:?}"
            );
        }
    }

    #[test]
    fn compact_decomposition() {
        // Exhaust the accepted (u,low) domain, including both encodings
        // of residues just below q. UseHint depends on high and sign only.
        let gamma = GAMMA2 as i32;
        for u in 0..=W1_MOD {
            for low in 1 - gamma..=if u == W1_MOD { 0 } else { gamma } {
                let w = (2 * gamma * u as i32 + low).rem_euclid(Q as i32) as u32;
                let (hi, lo) = reference::decompose(w);
                assert_eq!((hi, lo > 0), (u % W1_MOD, low > 0));
            }
        }
        circuit::check_fast_hint();
    }

    #[test]
    fn aggregate_roundtrip() {
        let (mut p, mut s) = inputs();
        assert!(prove::<Backend>(&[], &[]).is_err());
        assert!(prove::<Backend>(&p, &s[..2]).is_err());
        // For compact ML-DSA-44 a single record gives BitZ just one column.
        let (single, _) = prove::<Backend>(&p[..1], &s[..1]).unwrap();
        verify::<Backend>(&p[..1], &single).unwrap();
        let (mut proof, _) = prove::<Backend>(&p, &s).unwrap();
        let (streamed, _) = prove_streamed::<Backend>(&p, &s).unwrap();
        assert_eq!(proof, streamed);
        verify::<Backend>(&p, &proof).unwrap();
        assert!(verify::<Backend>(&p[..2], &proof).is_err());
        p.swap(1, 2);
        assert!(verify::<Backend>(&p, &proof).is_err());
        p.swap(1, 2);
        p[1].message[3] ^= 1;
        assert!(verify::<Backend>(&p, &proof).is_err());
        p[1].message[3] ^= 1;
        p[0].pk[0] ^= 1;
        assert!(verify::<Backend>(&p, &proof).is_err());
        p[0].pk[0] ^= 1;
        s[1][0] ^= 1;
        assert!(prove::<Backend>(&p, &s).is_err());
        proof.push(0);
        assert!(verify::<Backend>(&p, &proof).is_err());
        proof.pop();
        proof[10] ^= 1;
        assert!(verify::<Backend>(&p, &proof).is_err());
    }
}
