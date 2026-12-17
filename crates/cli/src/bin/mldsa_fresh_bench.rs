// SPDX-License-Identifier: MIT OR Apache-2.0
//! Measure one verified V17 proof for the fresh-key guest, including zero-padded batches.
use magnetar::{
    pcs::{self, BackendId, Pcs},
    runtime::measure,
    zkvm::prover::{e2e, inputs::guest_parts_trusted},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path, time::Instant};

#[cfg(feature = "mldsa-prime-akita")]
#[path = "mldsa_fresh_bench/aggregate.rs"]
mod aggregate;
#[path = "mldsa_fresh_bench/public_work.rs"]
mod public_work;

#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn main() -> pcs::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [option, set, file] = args.as_slice() {
        if option == "--public-work-only" {
            return public_work::run(set.parse()?, &std::fs::read(file)?);
        }
    }
    if let [flag, dir, live] = args.as_slice() {
        #[cfg(feature = "mldsa-prime-akita")]
        if flag == "--aggregate-sample-joint" {
            return aggregate::run(Path::new(dir), live.parse()?);
        }
        if flag == "--flock-fast" {
            return run::<pcs::flock::FlockFast>(Path::new(dir), live.parse()?, true);
        }
    }
    let [dir, live] = args.as_slice() else {
        return Err("usage: mldsa_fresh_bench [--flock-fast] GUEST LIVE_COUNT".into());
    };
    // Preserve the original Slim control when MAGNETAR_PCS is unset.
    let fallback = std::env::var_os(pcs::DEFAULT_ENV)
        .is_none()
        .then_some(BackendId::Ligerito);
    pcs::dispatch(
        pcs::choose(fallback)?,
        Batch {
            dir: Path::new(dir),
            live: live.parse()?,
        },
    )
}

struct Batch<'a> {
    dir: &'a Path,
    live: usize,
}

impl pcs::WithBackend for Batch<'_> {
    type Output = pcs::Result<()>;
    fn run<B: Pcs>(self) -> Self::Output {
        run::<B>(self.dir, self.live, false)
    }
}

fn run<B: Pcs>(dir: &Path, live: usize, fast: bool) -> pcs::Result<()> {
    let slots = live.checked_next_power_of_two().ok_or("count overflow")?;
    let scratch = tempfile::tempdir()?;
    let env = pcs::KeyEnv {
        scratch: scratch.path(),
    };
    measure::set_enabled(true);
    let start = Instant::now();
    let (mut parts, commitment) = guest_parts_trusted::<B>(dir, None, &env)?;
    let lane = parts.key.mldsa_lane().ok_or("missing linked ML-DSA lane")?;
    if live == 0 || lane.set.message_bytes() != 512 || slots.ilog2() != u32::from(lane.b) {
        return Err("expected V17 and the smallest power of two covering the batch".into());
    }
    // The pinned guest compares *every* verdict with (index < live) and reports (all_match, live).
    let mut expected = [0u8; 64];
    expected[0] = 1;
    expected[8..16].copy_from_slice(&(live as u64).to_le_bytes());
    if parts.statement.panic || parts.statement.outputs != expected {
        return Err("wrong live count, bad signature or nonzero padding verdict".into());
    }
    let pre = vec![commitment.pre(&env)?];
    let params = B::params(&parts.slots.pcs)?;
    let pk = B::prover_key(&params, &env)?;
    let vk = B::verifier_key(&params, &env)?;
    parts.cpu.allow_release();
    let g = parts.take_g();
    let trace_bytes = g.len() * 16;
    let t = Instant::now();
    let (proof, _) = e2e::prove::<B>(&pk, &parts.public(), &parts.witness(), g, pre)?;
    let prove = t.elapsed();
    let t = Instant::now();
    e2e::verify_unadmitted::<B>(&vk, &parts.public(), Some(&commitment.encoding), &proof)?;
    let verify = t.elapsed();
    let total = start.elapsed();

    // Corpus checks are benchmark invariants. They are not part of the verification relation.
    let records = &parts.advice_w.trusted;
    let stride = lane.set.record_bytes();
    if records.len() != slots * stride || records[live * stride..].iter().any(|&x| x != 0) {
        return Err("wrong advice length or nonzero padding record".into());
    }
    let mut seeds = HashSet::new();
    for record in records.chunks_exact(stride).take(live) {
        if !seeds.insert(&record[..32]) {
            return Err("repeated ML-DSA matrix seed in benchmark".into());
        }
    }
    let report = json!({
        "trace_layout": if lane.shared_trace { "shared-v1" } else { "legacy" },
        "set": lane.set.id(), "live": live, "slots": slots, "message_bytes": lane.set.message_bytes(),
        "backend": if fast { "flock-fast" } else if B::ID == BackendId::Ligerito { "flock-slim" } else { B::ID.name() }, "trace_bytes": trace_bytes,
        "prove_s": prove.as_secs_f64(), "verify_s": verify.as_secs_f64(),
        "end_to_end_s": total.as_secs_f64(), "proof_bytes": proof.len(),
        "proof_sha256": sha256(&proof),
        "records_sha256": sha256(records),
        "phases": measure::json(&measure::take()),
    });
    println!("{report}");
    Ok(())
}
