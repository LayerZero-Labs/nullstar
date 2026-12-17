// SPDX-License-Identifier: MIT OR Apache-2.0
//! Precommitted dense rows for the joint opening.
pub(super) mod joint;
use akita_config::proof_optimized::fp128::DenseBounded;
use akita_cpu_backend::{AkitaProverSetup, CommitOutput, CpuBackend, DensePoly, GroupContext};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, PolynomialGroupLayout,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::{
    proof::commitment::CommittedGroupKind, CommittedGroup, GroupBatchStatement, OpeningClaims,
    PolynomialGroupClaims,
};
use nullstar_field::prime::{fp, zero, Fp};
use nullstar_pcs::{
    channel::{ProverChannelExt, VerifierChannelExt},
    ProverChannel, VerifierChannel,
};
use nullstar_transcript::{Error, Result};
use std::sync::OnceLock;

struct Keys {
    scheme: AkitaCommitmentScheme<DenseBounded>,
    nv: usize,
}

type Failure = Box<dyn std::error::Error>;
fn setup(nv: usize) -> std::result::Result<Keys, Failure> {
    let catalog = akita_config::test_support::workspace_schedule_catalog::<DenseBounded>(
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let scheme = AkitaCommitmentScheme::new(catalog);
    Ok(Keys { scheme, nv })
}

// Exact one-polynomial rows in the pinned schedule. Embed a shorter table
// in the low subcube, fixing each added high coordinate to zero.
fn keys(log: usize) -> Result<&'static Keys> {
    static KEYS: [OnceLock<Keys>; 3] = [const { OnceLock::new() }; 3];
    let (idx, nv) = [14, 24, 26]
        .into_iter()
        .enumerate()
        .find(|&(_, n)| n >= log)
        .ok_or(Error::Reject("no Akita quotient row"))?;
    let slot = &KEYS[idx];
    if let Some(k) = slot.get() {
        return Ok(k);
    }
    let k = setup(nv).map_err(|_| Error::Reject("Akita quotient setup"))?;
    Ok(slot.get_or_init(|| k))
}

pub(super) fn prepare(log: usize) -> Result<usize> {
    Ok(keys(log)?.nv)
}
