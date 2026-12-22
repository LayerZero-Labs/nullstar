//! Prove and verify a checked Keccak chain, a Reth block, or a linked ML-DSA batch.
use magnetar::{
    pcs::{self, flock::FlockFast, BackendId, Pcs},
    zkvm::prover::{assemble, e2e, inputs::load_guest, keccak_shout, templates},
};
use sha3::{Digest, Keccak256, Sha3_256};
use std::{path::Path, time::Instant};

#[path = "../../../magnetar/tools/bench_rss.rs"]
mod bench_rss;

#[global_allocator]
static ALLOCATOR: magnetar::runtime::pool::RoomAllocator = magnetar::runtime::pool::RoomAllocator;

fn main() -> pcs::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [directory, arg, mode] = args.as_slice() else {
        return Err("usage: module_bench GUEST (CALLS --checked-stores|CALLS --shout|FIXTURE --reth|COUNT --linked)".into());
    };
    let dir = Path::new(directory);
    let backend = pcs::default_backend()?;
    match backend {
        #[cfg(feature = "pcs-whir")]
        BackendId::BinaryWhir => run::<pcs::hash::DefaultHash>(dir, arg, mode),
        #[cfg(feature = "pcs-akita")]
        BackendId::Akita => run::<pcs::Akita>(dir, arg, mode),
        // CI copies this driver to the base revision. Pin both sides to Fast.
        BackendId::Ligerito => run::<FlockFast>(dir, arg, mode),
        #[cfg(not(all(feature = "pcs-whir", feature = "pcs-akita")))]
        _ => Err("requested backend was not built".into()),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02x}")).collect()
}

fn run<B: Pcs>(dir: &Path, arg: &str, mode: &str) -> pcs::Result<()> {
    let input = (mode == "--reth").then(|| Path::new(arg));
    let rss = cfg!(target_os = "linux") && std::env::var_os("MAGNETAR_BENCH_RSS").is_some();
    let (elf, config, mut fixture) = load_guest(dir, input)?;
    let env = pcs::KeyEnv {
        scratch: &std::env::temp_dir(),
    };
    let mut pre = Vec::new();
    let mut trusted = None;
    let mut details = String::new();
    let mut expected = [0u8; 32];
    if matches!(mode, "--checked-stores" | "--shout") {
        for _ in 0..arg.parse::<usize>()? {
            expected = Keccak256::digest(expected).into();
        }
    }
    let start = Instant::now();
    let (mut parts, facts) = match mode {
        "--reth" => {
            let (parts, facts, program) = assemble::parts_from_elf_committed::<B>(
                &elf,
                config,
                &fixture,
                templates::STANDARD_PROVIDERS,
                &env,
            )?;
            pre.push(program.precommitment);
            (parts, facts)
        }
        "--linked" => {
            let commitment =
                assemble::TrustedCommitment::<B>::new(&config, &fixture.trusted_advice, &env)?;
            let program = assemble::Preprocessed::<B>::full_from_json(
                &elf,
                &std::fs::read(dir.join("program.json"))?,
                templates::STANDARD_PROVIDERS,
            )?;
            let (parts, facts, _) = program.parts_trusted(&fixture, &commitment)?;
            let lane = parts.key.mldsa_lane().ok_or("missing ML-DSA lane")?;
            let (_, witness) = parts.mldsa.as_ref().ok_or("missing ML-DSA witness")?;
            let count = 1usize << lane.b;
            if count != arg.parse::<usize>()? || witness.verdict_words() != fixture.untrusted_advice
            {
                return Err("unexpected ML-DSA batch or verdicts".into());
            }
            pre.push(commitment.pre(&env)?);
            trusted = Some(commitment.encoding);
            // BitZ's r1 as the key's lane carries it (mldsa.md V19): its identity ends in "/bitz-r1-v1" and r1 when
            // r1 is not the shipped 17. CI also builds this driver against the target revision, so use only the
            // identity, which every revision has.
            let id = lane.digest_bytes();
            let tag = b"/bitz-r1-v1";
            let bitz_r1 = id
                .windows(tag.len())
                .position(|w| w == tag)
                .and_then(|i| id.get(i + tag.len()).copied())
                .unwrap_or(17);
            details = format!(
                "set={} count={count} message_bytes={} bitz_r1={bitz_r1}",
                lane.set.id(),
                lane.set.message_bytes()
            );
            (parts, facts)
        }
        "--checked-stores" | "--shout" => {
            let (provider, calls) = keccak_shout::prepare(&elf, &config, &mut fixture, 0, 1 << 30)?;
            let provider = if mode == "--checked-stores" {
                provider.checked_stores()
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
            let (parts, facts) = assemble::parts_from_elf::<B>(&elf, config, &fixture, providers)?;
            if calls != arg.parse::<usize>()? || parts.statement.outputs != expected {
                return Err("incorrect Keccak call count or guest digest".into());
            }
            details = format!("calls={calls} digest={}", hex(&expected));
            (parts, facts)
        }
        _ => return Err("unknown workload".into()),
    };
    drop(fixture);
    if parts.statement.panic {
        return Err("guest panicked".into());
    }
    // Count real fetches before proving can release the CPU trace. Exclude
    // this diagnostic pass from both the prover and end-to-end timers.
    let census = Instant::now();
    if mode == "--reth" {
        details = reth_profile(&parts, facts.halt_cycle + 1);
    }
    if matches!(mode, "--checked-stores" | "--shout") {
        let mut inputs = Sha3_256::new();
        for entry in parts
            .advice_w
            .untrusted
            .chunks_exact(512)
            .take(arg.parse()?)
        {
            inputs.update(&entry[..200]);
        }
        details.push_str(&format!(" inputs_sha3_256={}", hex(&inputs.finalize())));
    }
    let census_time = census.elapsed();
    let params = B::params(&parts.slots.pcs)?;
    let pk = B::prover_key(&params, &env)?;
    let vk = B::verifier_key(&params, &env)?;
    parts.cpu.allow_release();
    let g = parts.take_g();
    let setup = start.elapsed() - census_time;
    if rss {
        bench_rss::reset_peak_rss()?;
    }
    let t = Instant::now();
    let (proof, _) = e2e::prove::<B>(&pk, &parts.public(), &parts.witness(), g, pre)?;
    let proving = t.elapsed();
    #[cfg(target_os = "macos")]
    if std::env::var_os("MAGNETAR_BENCH_RSS").is_some() {
        // Darwin reports bytes. This high-water mark includes setup and excludes verification.
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the output structure on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let peak = unsafe { usage.assume_init() }.ru_maxrss;
        details.push_str(&format!(" setup_prove_peak_bytes={peak}"));
    }
    let (verification, total, outputs) = if rss {
        let prove_peak = bench_rss::peak_rss()?;
        drop((pk, params, elf));
        let outputs = hex(&parts.statement.outputs);
        let (elapsed, verify_peak) =
            bench_rss::verify_without_witness::<B>(parts, &vk, trusted.as_deref(), &proof)?;
        details.push_str(&format!(
            " prove_peak_bytes={prove_peak} verify_peak_bytes={verify_peak}"
        ));
        // Exclude RSS bookkeeping and allocator cleanup from end-to-end time.
        (elapsed, setup + proving + elapsed, outputs)
    } else {
        let t = Instant::now();
        e2e::verify_unadmitted::<B>(&vk, &parts.public(), trusted.as_deref(), &proof)?;
        let elapsed = t.elapsed();
        let total = start.elapsed() - census_time;
        (elapsed, total, hex(&parts.statement.outputs))
    };
    if let Some(path) = std::env::var_os("MAGNETAR_BENCH_PROOF_OUT") {
        std::fs::write(path, &proof)?;
    }
    println!("backend={:?} steps={} active_rows={} padded_rows={} proof_bytes={} prove_s={:.6} verify_s={:.6} end_to_end_s={:.6} outputs={outputs} {details}",
        B::ID, facts.steps, facts.halt_cycle + 1, 1usize << facts.n, proof.len(),
        proving.as_secs_f64(), verification.as_secs_f64(), total.as_secs_f64());
    Ok(())
}

fn reth_profile(parts: &magnetar::zkvm::prover::inputs::ProverInputs, active: usize) -> String {
    use magnetar::zkvm::{prover::table::wvec::kflag, rom::MOp};
    let (mut loads, mut stores, mut branches, mut mult, mut div_rem) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for &pc in &parts.cpu.trace.fetch.read()[..active] {
        let row = parts.table.fetch(u64::from(pc));
        loads += usize::from(row.flags & kflag::LD != 0);
        stores += usize::from(row.flags & kflag::STORE != 0);
        branches += usize::from(row.flags & (kflag::BR_EQ | kflag::BR_LT) != 0);
        match MOp::from_mop(row.mop) {
            Some(MOp::Mul | MOp::Mulhu | MOp::Mulh | MOp::Mulhsu | MOp::Mulw) => mult += 1,
            Some(_) => div_rem += 1,
            None => {}
        }
    }
    // Unpaired M cycles are in the single table. Its padding points at the stall row.
    let stall = (1usize << parts.params.n) - 1;
    let singles = parts.tau.iter().filter(|&&t| t as usize != stall).count();
    let paired = mult + div_rem - singles;
    format!("loads={loads} stores={stores} branches={branches} mul={mult} div_rem={div_rem} paired_cycles={paired}")
}
