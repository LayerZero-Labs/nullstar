// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prove and verify an aggregate from a fresh-key fixture.
use super::{sha256, HashSet, Instant, Path};
use magnetar::mldsa::{aggregate44_sample_joint as agg, v44m::params::*};
use magnetar::pcs::{self, flock::FlockFast};
use serde_json::json;

pub fn run(dir: &Path, live: usize) -> pcs::Result<()> {
    const RECORD: usize = 8192;
    if !(1..=32768).contains(&live) {
        return Err("expected 1 to 32768 signatures".into());
    }
    let slots = live.next_power_of_two();
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("program.json"))?)?;
    let lane = &cfg["mldsa_lane"];
    if lane["set"] != SET_ID || lane["message_bytes"] != MSG_BYTES || lane["b"] != slots.ilog2() {
        return Err("expected a matching ML-DSA-44 fresh-key fixture".into());
    }
    let records = std::fs::read(dir.join("trusted_advice.bin"))?;
    if records.len() != RECORD * slots || records[live * RECORD..].iter().any(|&x| x != 0) {
        return Err("wrong input size or padding".into());
    }
    let mut seen = HashSet::new();
    let mut public = Vec::with_capacity(live);
    let mut signatures = Vec::with_capacity(live);
    for r in records.chunks_exact(RECORD).take(live) {
        if !seen.insert(&r[..32]) {
            return Err("repeated seed".into());
        }
        // Skip cached mu and tr. The verifier derives both from the statement.
        let off = PK_BYTES + SIG_BYTES;
        let end = off + 128 + MSG_BYTES;
        if r[end..].iter().any(|&x| x != 0) {
            return Err("nonzero record tail".into());
        }
        public.push(agg::Public {
            pk: r[..PK_BYTES].try_into()?,
            message: r[off + 128..end].try_into()?,
        });
        signatures.push(r[PK_BYTES..off].try_into()?);
    }

    let start = Instant::now();
    let (proof, t) = agg::prove::<FlockFast>(&public, &signatures).map_err(|e| format!("{e:?}"))?;
    let prover = start.elapsed();
    let start = Instant::now();
    let v = agg::verify::<FlockFast>(&public, &proof).map_err(|e| format!("{e:?}"))?;
    let verify = start.elapsed();
    println!(
        "{}",
        json!({
            "variant":"aggregate-sample-joint", "set":SET_ID, "live":live, "slots":slots,
            "backend":"flock-fast", "message_bytes":MSG_BYTES, "records_sha256":sha256(&records),
            "proof_sha256":sha256(&proof), "proof_bytes":proof.len(), "trace_bytes":slots * agg::TRACE_BYTES,
            "bitz_bits_per_slot":agg::PRIME_BITS, "prime_used_bits_per_slot":agg::prime_used_bits(),
            "prime_akita":{"vars":t.akita_vars,"bytes":t.akita_bytes},
            "prover_s":prover.as_secs_f64(), "prove_s":(prover-t.witness).as_secs_f64(),
            "verify_s":verify.as_secs_f64(), "end_to_end_s":(prover+verify).as_secs_f64(),
            "phases_s":{
                "witness":t.witness.as_secs_f64(), "commit":t.commit.as_secs_f64(),
                "akita_setup":t.akita_setup.as_secs_f64(), "akita_commit":t.akita_commit.as_secs_f64(),
                "akita_open":t.akita_open.as_secs_f64(), "boolean":t.boolean.as_secs_f64(),
                "sampler":t.sampler.as_secs_f64(), "keccak":t.keccak.as_secs_f64(),
                "prime":t.prime.as_secs_f64(), "coefficients":t.coefficients.as_secs_f64(),
                "lookup_grind":t.lookup_grind.as_secs_f64(), "zerocheck":t.zerocheck.as_secs_f64(),
                "reshape":t.reshape.as_secs_f64(), "bitz_in_prime":t.bitz.as_secs_f64(),
                "bitz_grind":t.bitz_grind.as_secs_f64(), "bitz_gkr":t.bitz_gkr.as_secs_f64(),
                "open":t.open.as_secs_f64()
            },
            "verify_phases_s":{
                "sampler":v.sampler.as_secs_f64(), "akita":v.akita.as_secs_f64(),
                "statement":v.statement.as_secs_f64(), "public_columns":v.public_columns.as_secs_f64(),
                "mu":v.mu.as_secs_f64()
            }
        })
    );
    Ok(())
}
