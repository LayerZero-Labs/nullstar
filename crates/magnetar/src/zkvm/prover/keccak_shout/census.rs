//! Check live challenge draws at the two Keccak boundaries independently of PCS.
use super::*;
use crate::pcs::flock::FlockFast;
use crate::zkvm::prover::{
    assemble,
    sites::{self, Recorder},
    stage::spartan,
    templates,
    types::Pool,
};

#[derive(serde::Deserialize)]
struct Census {
    n: usize,
    h: u8,
    w_f: u32,
    compact: Vec<sites::Site>,
    lookup: Vec<sites::Site>,
    endpoint: Vec<sites::Site>,
    shake: Vec<sites::Site>,
}

fn check(draws: &[sites::Draw], sites: &[sites::Site]) {
    sites::compare(draws, sites).unwrap();
    let runs = sites::check_runs(draws, sites).unwrap();
    let mut pos = 0;
    for site in sites {
        let run = |i: usize| {
            runs.iter()
                .position(|r| i >= r.first && i < r.first + r.draws)
                .unwrap()
        };
        assert_eq!(site.runs, [run(pos), run(pos + site.multiplicity - 1)]);
        pos += site.multiplicity;
    }
}

#[test]
fn live_compact_and_input_lookup_match_ledger() {
    live(false);
}

#[test]
fn live_endpoints_and_shake_lookup_match_ledger() {
    live(true);
}

fn live(shake: bool) {
    let dir = tempfile::tempdir().unwrap();
    let (elf, config, mut fixture) =
        super::tests::duplicate_with_suffix(dir.path(), if shake { 8 } else { 0 });
    let (provider, _) = prepare(&elf, &config, &mut fixture, 0, 10000).unwrap();
    let provider = if shake {
        provider.shake_blocks()
    } else {
        provider
    };
    let providers: &[&dyn TemplateProvider] = &[
        &provider,
        &templates::virt::Virtual,
        &templates::system::System,
        &templates::traps::Traps,
        &templates::atomic::Atomics,
    ];
    let (guest, _) =
        assemble::parts_from_elf::<FlockFast>(&elf, config, &fixture, providers).unwrap();
    let public = guest.public();
    let t = provider.0;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/security/artifacts/ledger-keccak-census.json"
    );
    let census: Census = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        (public.params.n, t.log_entries, public.key.w_f),
        (census.n, census.h, census.w_f)
    );

    let mut p = jt::lane_prover(&[1; 32], &[0; 64]);
    let claims = prove_table(&mut p, &public, t, &guest.slots_w.words).unwrap();
    p.label(b"nullstar/compact-keccak/digest/v1");
    let digest = p.challenges(jt::M_LANE_ELEMENTS);
    let mut v = Recorder::new(jt::lane_verifier(&[1; 32], &[0; 64], p.narg()));
    let actual = verify_table(&mut v, t, public.statement.d_u.unwrap() as usize).unwrap();
    assert_eq!(claims, actual);
    assert_eq!(actual.len(), if shake { 5 } else { 3 });
    v.label(b"nullstar/compact-keccak/digest/v1");
    assert_eq!(v.challenges(jt::M_LANE_ELEMENTS), digest);
    let (inner, draws) = v.into_parts();
    inner.finish().unwrap();
    check(
        &draws,
        if shake {
            &census.endpoint
        } else {
            &census.compact
        },
    );

    // Supply real Spartan register claims. Store claims are passed through unchanged.
    let mut p = jt::lane_prover(&[2; 32], &[0; 64]);
    let mut pool = Pool::default();
    spartan::prove(&mut p, &public, &guest.witness(), &mut pool).unwrap();
    lookup::prove(&mut p, &public, &guest.witness(), &mut pool, t).unwrap();
    let mut inner = jt::lane_verifier(&[2; 32], &[0; 64], p.narg());
    let mut verified = Pool::default();
    spartan::verify(&mut inner, &public, &mut verified).unwrap();
    let mut v = Recorder::new(inner);
    lookup::verify(&mut v, &public, &mut verified, t).unwrap();
    let (inner, draws) = v.into_parts();
    inner.finish().unwrap();
    assert_eq!(pool, verified);
    check(&draws, if shake { &census.shake } else { &census.lookup });
}
