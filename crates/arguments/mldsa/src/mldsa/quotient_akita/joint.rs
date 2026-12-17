// SPDX-License-Identifier: MIT OR Apache-2.0
//! Open the quotient, interleaved range pair and lookup frequencies together.
use super::*;
use crate::mldsa::{arithmetic::Output, lookup};
use akita_params::{PrecommittedGroupProfiles, ScheduleLookupKey};
use nullstar_field::prime as field;
use nullstar_transcript::{FpProver, FpVerifier, ProverTr, VerifierTr};
use rayon::prelude::*;

const LABEL: &[u8] = b"magnetar/aggregate44m512/joint/g-zm-count/v1";
const COUNT_NV: usize = 24;
type Fallible<T> = std::result::Result<T, Failure>;
pub(in crate::mldsa) struct Keys {
    pub(in crate::mldsa) nv: usize,
    pair_nv: usize,
    single: &'static super::Keys,
    scheme: AkitaCommitmentScheme<DenseBounded>,
    setup: AkitaProverSetup<Fp>,
    profiles: CommittedGroupBatchProfile,
}

fn plan(single: &'static super::Keys, pair_nv: usize, bytes: &[u8]) -> Fallible<Keys> {
    let catalog = akita_config::TrustedScheduleCatalog::<DenseBounded>::from_artifact_bytes(
        bytes,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let profiles = catalog
        .catalog()
        .rows()
        .next()
        .ok_or("empty joint schedule")?
        .profiles()
        .clone();
    let nv = single.nv;
    let profile = |n| {
        single
            .scheme
            .schedules()
            .catalog()
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(n, 1)))
            .map(|row| row.profiles().final_group)
    };
    let q = profile(nv)?;
    if profiles.precommitteds != [q, profile(pair_nv)?]
        || profiles.final_group.group != PolynomialGroupLayout::new(COUNT_NV, 1)
        || q.inner.digits.num_digits * q.inner.digits.log_basis as usize > 80
    {
        return Err("unexpected joint profile or quotient envelope".into());
    }
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(pair_nv.max(COUNT_NV), 3)?;
    Ok(Keys {
        nv,
        pair_nv,
        single,
        scheme,
        setup,
        profiles,
    })
}

pub(in crate::mldsa) fn keys(log: usize) -> Result<&'static Keys> {
    static CACHE: [OnceLock<Keys>; 5] = [const { OnceLock::new() }; 5];
    let (i, bytes): (usize, &[u8]) = match log {
        0..=13 => (0, include_bytes!("catalog/joint-14-14.aks")),
        14 => (1, include_bytes!("catalog/joint-14-24.aks")),
        15..=23 => (2, include_bytes!("catalog/joint-24-24.aks")),
        24 => (3, include_bytes!("catalog/joint-24-26.aks")),
        25 => (4, include_bytes!("catalog/joint-26-26.aks")),
        _ => return Err(Error::Reject("unsupported joint batch")),
    };
    if let Some(k) = CACHE[i].get() {
        return Ok(k);
    }
    let k = plan(super::keys(log)?, super::prepare(log + 1)?, bytes)
        .map_err(|_| Error::Reject("joint Akita setup"))?;
    Ok(CACHE[i].get_or_init(|| k))
}

pub(in crate::mldsa) struct Prover {
    k: &'static Keys,
    backend: CpuBackend<Fp, Fp>,
    data: [CommitOutput<Fp, Fp>; 3],
}

pub(in crate::mldsa) fn commit(
    tr: &mut ProverChannel,
    k: &'static Keys,
    log: usize,
    g: impl Fn(usize) -> u64 + Sync,
    pair: impl Fn(usize) -> [u32; 2] + Sync,
) -> Result<Prover> {
    let n = 1usize << log;
    let make = || -> Fallible<Prover> {
        let backend = CpuBackend::new(k.setup.expanded.clone())?;
        let single = GroupContext::scheduler_without_precommitted_groups;
        let values = (0..n).into_par_iter().map(|i| fp(g(i))).collect();
        let q = backend.commit(
            k.single.scheme.schedules(),
            &backend.import_source(vec![DensePoly::from_field_prefix(k.nv, values)?])?,
            single(),
        )?;
        let values: Vec<[Fp; 2]> = (0..n)
            .into_par_iter()
            .map(|i| pair(i).map(|x| fp(x.into())))
            .collect();
        let p = backend.commit(
            k.single.scheme.schedules(),
            &backend.import_source(vec![DensePoly::from_field_prefix(
                k.pair_nv,
                values.into_flattened(),
            )?])?,
            single(),
        )?;
        let counts = lookup::fast::histogram(n, pair)
            .into_iter()
            .map(|x| fp(x.into()))
            .collect();
        let pre = PrecommittedGroupProfiles::from_profiles(vec![
            *q.committed_group.profile(),
            *p.committed_group.profile(),
        ])?;
        let c = backend.commit(
            k.scheme.schedules(),
            &backend.import_source(vec![DensePoly::from_field_prefix(COUNT_NV, counts)?])?,
            GroupContext::scheduler_with_precommitted_groups(&pre),
        )?;
        let data = [q, p, c];
        for d in &data {
            let mut bytes = Vec::new();
            d.committed_group.serialize_compressed(&mut bytes)?;
            let _ = tr.send_bytes(&bytes);
        }
        Ok(Prover { k, backend, data })
    };
    make().map_err(|_| Error::Witness("joint Akita commitment"))
}

fn claims<'a, C>(
    k: &Keys,
    x: Fp,
    [q, p, c]: [C; 3],
    (mut r, g): (Vec<Fp>, Fp),
    mut out: Output,
) -> Fallible<OpeningClaims<'a, Fp, C>> {
    let (mut u, h) = out.counts.ok_or("missing count")?;
    if r.len() > k.nv
        || r.len() + 1 > k.pair_nv
        || out.point.len() != r.len()
        || u.len() != lookup::TABLE_LOG
        || out.values.len() != 4
    {
        return Err("invalid joint openings".into());
    }
    // The low bit selects the column. Fix every padded high variable to zero.
    r.resize(k.nv, zero());
    u.resize(COUNT_NV, zero());
    out.point.insert(0, x);
    out.point.resize(k.pair_nv, zero());
    let pair = out.values[0] + x * (out.values[1] - out.values[0]);
    Ok(OpeningClaims::from_groups(vec![
        PolynomialGroupClaims::new(r, vec![g], q)?,
        PolynomialGroupClaims::new(out.point, vec![pair], p)?,
        PolynomialGroupClaims::new(u, vec![h], c)?,
    ])?)
}

impl Prover {
    pub(in crate::mldsa) fn open(
        self,
        tr: &mut ProverChannel,
        g: (Vec<Fp>, Fp),
        out: Output,
    ) -> Result<()> {
        ProverTr::grind(tr, field::grind_bits_fp(2));
        let x = tr.challenges_fp(1)[0];
        let prove = || -> Fallible<Vec<u8>> {
            let k = self.k;
            let [q, p, c] = self.data;
            let groups = [q.committed_group, p.committed_group, c.committed_group];
            let handles = vec![q.private_handle, p.private_handle, c.private_handle];
            let claims = claims(k, x, groups, g, out)?;
            let data = SelectedProverOpeningData::from_committed_claims::<DenseBounded>(
                claims,
                handles,
                k.scheme.schedules(),
            )?;
            Ok(k.scheme
                .batched_prove(&k.setup, data, &self.backend, LABEL, BasisMode::Lagrange)?)
        };
        let bytes = prove().map_err(|_| Error::Witness("joint Akita opening"))?;
        let _ = tr.send_bytes(&bytes);
        Ok(())
    }
}

pub(in crate::mldsa) struct Verifier {
    k: &'static Keys,
    groups: [CommittedGroup<Fp>; 3],
}
pub(in crate::mldsa) fn receive(tr: &mut VerifierChannel<'_>, log: usize) -> Result<Verifier> {
    let k = keys(log)?;
    let mut recv = |expected| {
        let (bytes, _) = tr
            .recv_bytes()
            .map_err(|_| Error::Decode("joint commitment"))?;
        let group = CommittedGroup::<Fp>::deserialize_compressed_exact(&bytes, &())
            .map_err(|_| Error::Decode("joint group"))?;
        if !matches!(group.kind(), CommittedGroupKind::Ordinary) || *group.profile() != expected {
            return Err(Error::Reject("joint profile"));
        }
        Ok(group)
    };
    let pre = &k.profiles.precommitteds;
    Ok(Verifier {
        k,
        groups: [recv(pre[0])?, recv(pre[1])?, recv(k.profiles.final_group)?],
    })
}
impl Verifier {
    pub(in crate::mldsa) fn verify(
        self,
        tr: &mut VerifierChannel<'_>,
        g: (Vec<Fp>, Fp),
        out: Output,
    ) -> Result<()> {
        VerifierTr::check_grind(tr, field::grind_bits_fp(2))?;
        let x = tr.challenges_fp(1)[0];
        let (proof, _) = tr
            .recv_bytes()
            .map_err(|_| Error::Decode("joint opening"))?;
        let check = || -> Fallible<()> {
            let k = self.k;
            let selection = k
                .scheme
                .schedules()
                .resolve_profiles(&k.profiles, 0)?
                .selection();
            let claims = claims(k, x, self.groups.each_ref(), g, out)?;
            let statement = GroupBatchStatement::new(selection, claims)?;
            k.scheme
                .verifier(k.scheme.setup_verifier(&k.setup)?)?
                .batched_verify(
                    &proof,
                    LABEL,
                    statement,
                    BasisMode::Lagrange,
                    akita_verifier::SetupPolicy::Check(None),
                )?;
            Ok(())
        };
        check().map_err(|_| Error::Reject("joint Akita verification"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::jt;

    #[test]
    fn joint_opening_binds_every_column() {
        nullstar_runtime::workers::install("mldsa.joint.test", || {
            let mut tr = jt::prover(LABEL);
            let k = keys(10).unwrap();
            let prover = commit(&mut tr, k, 10, |i| i as u64, |i| [i as u32, 7]).unwrap();
            // G at index 1023, the count of z=0, and (z,m) at index zero.
            let claims = |v: [u64; 4]| {
                let g = (vec![fp(1); 10], fp(v[0]));
                let out = Output {
                    point: vec![zero(); 10],
                    values: vec![fp(v[2]), fp(v[3]), zero(), zero()],
                    counts: Some((vec![zero(); lookup::TABLE_LOG], fp(v[1]))),
                    grind: 0.,
                };
                (g, out)
            };
            let valid = [1023, 1, 0, 7];
            let (g, out) = claims(valid);
            let offset = tr.narg().len();
            prover.open(&mut tr, g, out).unwrap();
            let check = |bytes: &[u8], v| {
                let mut verifier = jt::verifier(LABEL, bytes);
                let (g, out) = claims(v);
                receive(&mut verifier, 10)?.verify(&mut verifier, g, out)?;
                verifier.finish()
            };
            check(tr.narg(), valid).unwrap();
            for i in 0..4 {
                let mut bad = valid;
                bad[i] += 1;
                assert!(check(tr.narg(), bad).is_err());
            }
            let mut bad = tr.narg().to_vec();
            bad[offset + 15] ^= 1;
            assert!(check(&bad, valid).is_err());
        })
    }

    #[test]
    fn bound_and_schedule_selection() {
        assert!(keys(26).is_err());
        for log in [10, 14, 20, 24, 25] {
            let k = keys(log).unwrap();
            assert_eq!(k.nv, super::super::prepare(log).unwrap());
            assert_eq!(k.pair_nv, super::super::prepare(log + 1).unwrap());
        }
    }
}
