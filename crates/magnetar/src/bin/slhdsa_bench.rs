// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prove pure SLH-DSA-SHAKE-128s with compact or endpoint Keccak tables.
use magnetar::{
    pcs::{self, Pcs, WithBackend},
    runtime::measure,
    zkvm::prover::{assemble, e2e, inputs::load_guest, keccak_shout, templates},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};

#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

const RECORD_BYTES: usize = 32 + 512 + 7856;
// 5 H_msg, 14 FORS paths, 3 FORS compression blocks and 7 hypertree layers.
// The WOTS+ chains add up to 15 calls per digit, including the checksum.
const FIXED_CALLS: usize = 5 + 14 * 13 + 3 + 7 * (5 + 9);
const MAX_CALLS: usize = FIXED_CALLS + 7 * 35 * 15;

struct Bench {
    dir: PathBuf,
    trace_only: bool,
    checked: bool,
    gkr: bool,
    shake: bool,
    fast: bool,
    test_binding: bool,
}

fn main() -> pcs::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage =
        "usage: slhdsa_bench GUEST [--trace-only] [--checked-stores] [--gkr|--shake] [--flock-fast] [--test-binding]";
    let mut bench = Bench {
        dir: args.next().ok_or(usage)?.into(),
        trace_only: false,
        checked: false,
        gkr: false,
        shake: false,
        fast: false,
        test_binding: false,
    };
    for flag in args {
        match flag.to_str() {
            Some("--trace-only") => bench.trace_only = true,
            Some("--shake") => bench.shake = true,
            Some("--gkr") => bench.gkr = true,
            Some("--checked-stores") => bench.checked = true,
            Some("--flock-fast") => bench.fast = true,
            Some("--test-binding") => bench.test_binding = true,
            _ => return Err(format!("unknown flag {flag:?}").into()),
        }
    }
    if bench.shake && (bench.checked || bench.gkr) {
        return Err("--shake selects its own endpoint Shout profile".into());
    }
    if bench.test_binding && bench.trace_only {
        return Err("--test-binding needs a proof".into());
    }
    if bench.fast {
        bench.run::<pcs::flock::FlockFast>()
    } else {
        pcs::dispatch(pcs::choose(None)?, bench)
    }
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn peak_rss() -> u64 {
    // macOS reports bytes and Linux reports KiB.
    let mut usage = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes usage on success.
    let bytes = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0 {
            usage.assume_init().ru_maxrss as u64
        } else {
            0
        }
    };
    measure::process_peak(if cfg!(target_os = "macos") {
        bytes
    } else {
        bytes * 1024
    })
}

impl WithBackend for Bench {
    type Output = pcs::Result<()>;

    fn run<B: Pcs>(self) -> Self::Output {
        let (elf, config, mut fixture) = load_guest(&self.dir, None)?;
        // Fixed-message ML-DSA records and verdicts occupy the two advice prefixes.
        // The program key below must declare precisely this lane and batch size.
        let ml_count = fixture.untrusted_advice.len() / 8;
        let ml_bytes = ml_count.checked_mul(8192).ok_or("ML-DSA size overflow")?;
        let records = fixture
            .trusted_advice
            .get(ml_bytes..)
            .ok_or("short trusted advice")?;
        let count = records.len() / RECORD_BYTES;
        let total_count = count + ml_count;
        if count == 0
            || records.len() != count * RECORD_BYTES
            || config.max_output_size != (total_count * 8) as u64
            || !fixture.input.is_empty()
            || fixture.untrusted_advice.len() != ml_count * 8
            || fixture.advice_tape.is_some()
        {
            return Err("expected one committed 8400-byte record per output word".into());
        }
        let scratch = tempfile::tempdir()?;
        let env = pcs::KeyEnv {
            scratch: scratch.path(),
        };
        let corpus = sha256(records);
        let ml_digest = sha256(&fixture.trusted_advice[..ml_bytes]);
        let offset = if ml_count == 0 {
            0
        } else {
            config.max_untrusted_advice_size as usize / 2
        };
        let metadata = std::fs::read(self.dir.join("program.json"))?;
        let start = Instant::now();
        let capacity = (config.max_untrusted_advice_size as usize - offset) / 512;
        let (provider, calls) = if self.shake || self.gkr {
            keccak_shout::prepare_reserved(&elf, &config, &mut fixture, offset, 1 << 30, capacity)?
        } else {
            keccak_shout::prepare(&elf, &config, &mut fixture, offset, 1 << 30)?
        };
        let discovery_s = start.elapsed().as_secs_f64();
        let provider = if self.checked {
            provider.checked_stores()
        } else {
            provider
        };
        let provider = if self.shake {
            provider.shake_blocks()
        } else if self.gkr {
            provider.endpoint_gkr()
        } else {
            provider
        };
        let providers: &[&dyn templates::TemplateProvider] = &[
            &provider,
            &templates::virt::Virtual,
            &templates::system::System,
            &templates::traps::Traps,
            &templates::atomic::Atomics,
        ];
        let commitment =
            assemble::TrustedCommitment::<B>::new(&config, &fixture.trusted_advice, &env)?;
        let program = assemble::Preprocessed::<B>::full_from_json(&elf, &metadata, providers)?;
        let (mut parts, facts, _) = program.parts_trusted(&fixture, &commitment)?;
        let ml = parts.key.mldsa_lane();
        match ml {
            None if ml_count == 0 => {}
            Some(lane)
                if lane.set.message_bytes() == 512
                    && ml_count.checked_ilog2() == Some(u32::from(lane.b))
                    && ml_count.is_power_of_two()
                    && lane.set.record_bytes() * ml_count == ml_bytes => {}
            _ => {
                return Err("expected the fixed-message ML-DSA lane for the verdict prefix".into())
            }
        }
        drop(fixture);
        if parts.statement.panic || parts.statement.outputs.len() != 8 * total_count {
            return Err("guest panic or wrong verdict count".into());
        }
        let verdicts: Vec<_> = parts
            .statement
            .outputs
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect();
        if verdicts.iter().any(|&x| x > 1)
            || !(FIXED_CALLS * count..=MAX_CALLS * count).contains(&calls)
        {
            return Err("invalid verdict or permutation count".into());
        }
        let mut report = json!({
            "backend": if self.fast { "flock-fast" } else { B::ID.name() },
            "keccak_profile": if self.shake { "shake-v1" } else if self.gkr { "endpoint-v1" } else { "compact-v1" },
            "binding": if self.checked { "checked-stores" } else { "shout" },
            "m_table_log": facts.l, "count": count, "message_bytes": 512,
            "records_sha256": corpus, "elf_sha256": sha256(&elf),
            "calls": calls, "padded_calls": if self.shake || self.gkr { capacity } else { calls.next_power_of_two() },
            "active_rows": facts.halt_cycle + 1, "padded_rows": 1usize << facts.n,
            "ram_words": 1usize << facts.l_ram, "trace_bytes": parts.slots_w.words.len() * 16,
            "discovery_s": discovery_s,
        });
        if let Some(lane) = ml {
            report["ml_dsa"] = json!({"set": lane.set.id(), "count": ml_count,
                "message_bytes": lane.set.message_bytes(), "records_sha256": ml_digest});
        }
        if self.trace_only {
            report["verdicts"] = json!(verdicts);
            println!("{report}");
            return Ok(());
        }
        if verdicts.iter().any(|&x| x != 1) {
            return Err("a signature failed guest verification".into());
        }
        let pre = vec![commitment.pre(&env)?];
        let params = B::params(&parts.slots.pcs)?;
        let pk = B::prover_key(&params, &env)?;
        let vk = B::verifier_key(&params, &env)?;
        parts.cpu.allow_release();
        let g = parts.take_g();
        let t = Instant::now();
        let (proof, sizes) = e2e::prove::<B>(&pk, &parts.public(), &parts.witness(), g, pre)?;
        let proving = t.elapsed().as_secs_f64();
        let t = Instant::now();
        e2e::verify_unadmitted::<B>(&vk, &parts.public(), Some(&commitment.encoding), &proof)?;
        let verification = t.elapsed().as_secs_f64();
        let total = start.elapsed().as_secs_f64();
        if sizes.keccak_lane == 0 {
            return Err("missing Keccak proof section".into());
        }
        if self.test_binding {
            // Rebuild the public data for each alternative statement, so an
            // inconsistent digest or RAM descriptor cannot explain rejection.
            use magnetar::zkvm::{
                prover::ram::final_ram::OutputBlock, statement::trusted_advice_digest,
            };
            let mut other = parts.advice_w.trusted.clone();
            other[ml_bytes + 32] ^= 1;
            let wrong = assemble::TrustedCommitment::<B>::new(&config, &other, &env)?;
            let original = parts.statement.trusted_advice;
            parts.statement.trusted_advice =
                Some(trusted_advice_digest(B::ID as u8, &wrong.encoding));
            if e2e::verify_unadmitted::<B>(&vk, &parts.public(), Some(&wrong.encoding), &proof)
                .is_ok()
            {
                return Err("accepted a different trusted commitment".into());
            }
            parts.statement.trusted_advice = original;
            parts.statement.outputs[8 * ml_count] ^= 1;
            parts.ram.output = OutputBlock::new(&parts.ram.window, &parts.statement)?;
            if e2e::verify_unadmitted::<B>(&vk, &parts.public(), Some(&commitment.encoding), &proof)
                .is_ok()
            {
                return Err("accepted an altered verdict".into());
            }
        }
        report["keccak_proof_bytes"] = json!(sizes.keccak_lane);
        report["prove_s"] = json!(proving);
        report["prove_ms_per_signature"] = json!(1000.0 * proving / total_count as f64);
        report["verify_s"] = json!(verification);
        report["end_to_end_s"] = json!(total);
        report["peak_rss_bytes"] = json!(peak_rss());
        report["proof_bytes"] = json!(proof.len());
        report["proof_sha256"] = json!(sha256(&proof));
        if measure::enabled() {
            report["phases"] = measure::json(&measure::take());
        }
        println!("{report}");
        Ok(())
    }
}
