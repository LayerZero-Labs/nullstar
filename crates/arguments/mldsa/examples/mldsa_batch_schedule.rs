// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline schedule for one dense opening of G, the interleaved pair and counts.
use akita_config::{
    policy_of, proof_optimized::fp128::DenseBounded as Dense, CommitmentConfig,
    TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chunking = ChunkedWitnessCfg::default_non_chunked();
    let catalog = akita_config::test_support::workspace_schedule_catalog::<Dense>(chunking)?;
    let policy = policy_of::<Dense>(chunking);
    let contract = Dense::committed_source_contract()?;
    let single = |nv| {
        catalog
            .catalog()
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
                nv, 1,
            )))
            .unwrap()
            .profiles()
            .final_group
    };
    let write = std::env::args().nth(1).as_deref() == Some("--write");
    for (g, p) in [(26, 26), (24, 26), (24, 24), (14, 14), (14, 24)] {
        let mut key = ScheduleLookupKey::single(PolynomialGroupLayout::new(24, 1));
        key.precommitteds = vec![single(g), single(p)];
        eprintln!("planning {g}/{p}/24");
        let schedule = akita_planner::find_schedule(
            &key,
            contract,
            &[contract, contract],
            &policy,
            Dense::ring_challenge_config,
        )?
        .schedule;
        let group =
            GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
        eprintln!("same count profile: {}", group == single(24));
        let profiles = CommittedGroupBatchProfile {
            final_group: group,
            precommitteds: key.precommitteds,
        };
        let rows = ValidatedScheduleCatalog::try_new(
            Dense::schedule_family_name(),
            [(profiles, schedule)],
            &policy,
            Dense::ring_challenge_config,
        )?;
        let checked = TrustedScheduleCatalog::<Dense>::new(rows, chunking)?;
        let bytes = checked.catalog().to_artifact_bytes()?;
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/mldsa/quotient_akita/catalog")
            .join(format!("joint-{g}-{p}.aks"));
        if write {
            std::fs::write(&path, &bytes)?;
        }
        if std::fs::read(&path)? != bytes {
            return Err("schedule mismatch".into());
        }
        eprintln!("{} bytes {}", bytes.len(), path.display());
    }
    Ok(())
}
