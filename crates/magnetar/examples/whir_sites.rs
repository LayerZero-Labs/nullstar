//! Export WHIR challenge sites for comparison with docs/security/artifacts.
//! Inspect each role separately, matching the one-slot inventory in ledger_jolt.
use magnetar::pcs::{
    self,
    hash::whir::{BinaryWhir, PerRole, Quarter, Sixteenth},
    KeyEnv, Layout, Lifetime, Pcs, Role, SlotId, SlotSpec,
};
use serde_json::{json, Value};

fn sites<B: Pcs>(env: &KeyEnv) -> pcs::Result<Value> {
    let mut out = json!({});
    for log in 15..=32 {
        for (label, role, lifetime, id) in [
            ("trace", Role::Trace, Lifetime::Proof, pcs::TRACE),
            ("program", Role::Program, Lifetime::Preprocessed, SlotId(2)),
            ("trusted", Role::TrustedAdvice, Lifetime::Trusted, SlotId(1)),
        ] {
            let layout = Layout::new(vec![SlotSpec {
                id,
                role,
                lifetime,
                log_carriers: log,
                live_carriers: None,
            }])?;
            let params = B::params(&layout)?;
            let sites = B::sites(&params, env)?;
            out[label][log.to_string()] = pcs::sites_json(&sites);
        }
    }
    Ok(out)
}

fn main() -> pcs::Result<()> {
    let scratch = tempfile::tempdir()?;
    let env = KeyEnv {
        scratch: scratch.path(),
    };
    let all = json!({
        "whir-r2": sites::<BinaryWhir<Quarter>>(&env)?,
        "whir-r4": sites::<BinaryWhir<Sixteenth>>(&env)?,
        "whir-R": sites::<BinaryWhir<PerRole>>(&env)?,
    });
    println!("{}", serde_json::to_string(&all)?);
    Ok(())
}
