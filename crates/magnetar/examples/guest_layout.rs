//! Inspect the layouts used by docs/security/artifacts/ledger_workloads.py.
//! This assembles a witness with Flock Fast. It never proves or admits a guest.
use magnetar::{
    pcs::{self, flock::FlockFast},
    zkvm::prover::{
        assemble,
        inputs::{guest_parts_trusted, load_guest},
        keccak_shout, templates,
    },
};
use std::path::Path;

fn main() -> pcs::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.as_slice(), [mode, _] if mode == "ml" || mode == "slh" || mode == "shake")
        && !matches!(args.as_slice(), [mode, _, _] if mode == "reth")
    {
        return Err(
            "usage: guest_layout (ml|slh|shake) GUEST or guest_layout reth PROGRAM FIXTURE".into(),
        );
    }
    let dir = Path::new(&args[1]);
    let scratch = tempfile::tempdir()?;
    let env = pcs::KeyEnv {
        scratch: scratch.path(),
    };
    let parts = match args[0].as_str() {
        "reth" => {
            let (elf, config, fixture) = load_guest(dir, Some(Path::new(&args[2])))?;
            assemble::parts_from_elf_committed::<FlockFast>(
                &elf,
                config,
                &fixture,
                templates::STANDARD_PROVIDERS,
                &env,
            )?
            .0
        }
        "ml" => guest_parts_trusted::<FlockFast>(dir, None, &env)?.0,
        "slh" | "shake" => {
            let (elf, config, mut fixture) = load_guest(dir, None)?;
            let provider = if args[0] == "shake" {
                let capacity = config.max_untrusted_advice_size as usize / 512;
                keccak_shout::prepare_reserved(&elf, &config, &mut fixture, 0, 1 << 30, capacity)?
                    .0
                    .shake_blocks()
            } else {
                keccak_shout::prepare(&elf, &config, &mut fixture, 0, 1 << 30)?.0
            };
            let providers: &[&dyn templates::TemplateProvider] = &[
                &provider,
                &templates::virt::Virtual,
                &templates::system::System,
                &templates::traps::Traps,
                &templates::atomic::Atomics,
            ];
            let commitment = assemble::TrustedCommitment::<FlockFast>::new(
                &config,
                &fixture.trusted_advice,
                &env,
            )?;
            let program = assemble::Preprocessed::<FlockFast>::full_from_json(
                &elf,
                &std::fs::read(dir.join("program.json"))?,
                providers,
            )?;
            program.parts_trusted(&fixture, &commitment)?.0
        }
        _ => return Err("expected reth, ml, slh or shake".into()),
    };
    let p = &parts.params;
    let output = magnetar::zkvm::prover::ram::final_ram::OutputBlock::new(
        &parts.ram.window,
        &parts.statement,
    )
    .map_err(|e| format!("output window: {e:?}"))?;
    let slots: Vec<_> = parts.slots.pcs.slots().iter()
        .map(|s| serde_json::json!({"role": format!("{:?}", s.role), "log_carriers": s.log_carriers}))
        .collect();
    let mut result = serde_json::json!({
            "n":p.n, "L":p.l_ram, "v":output.v, "l":p.l, "lp":p.lp, "l_g":p.l_g, "w":parts.key.w_f,
            "ops":parts.key.ops, "u":parts.statement.d_u, "n_g":parts.slots.g.n_g, "n_t":parts.slots.n_t,
            "n_p":parts.slots.n_p, "slots":slots, "r1":p.bitz.r1, "b":p.mldsa.map(|l| l.b),
            "h":parts.public().modules.first().map(|t| t.log_entries),
    });
    if args[0] == "shake" {
        result["shake"] = serde_json::json!(true);
    }
    if let Some(coordinates) = parts.slots.g.shared_coordinates() {
        result["shared_v1"] = serde_json::json!(coordinates);
    }
    println!("{result}");
    Ok(())
}
