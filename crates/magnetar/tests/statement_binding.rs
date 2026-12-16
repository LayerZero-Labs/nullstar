//! The Jolt instance binds the PCS identity, circuit, program and public I/O.

use magnetar::zkvm::prover::{
    assemble::Preprocessed, e2e, frontend,
    inputs::{guest_parts, load_guest, ProverInputs},
    params::{GateMode, Refusal},
    templates::STANDARD_PROVIDERS,
    types::PublicJ,
};
use magnetar::pcs::{Layout, Pcs, PcsIdentity, PcsKey};
use magnetar::protocol::jt;

struct Key(Layout, PcsIdentity);
impl PcsKey for Key {
    fn layout(&self) -> Layout {
        self.0.clone()
    }
    fn identity(&self) -> PcsIdentity {
        self.1
    }
}

fn accepts(public: &PublicJ, key: &Key, narg: &[u8], lanes: frontend::LaneSections<'_>) -> bool {
    let instance = e2e::instance(key, public).unwrap();
    let mut v = jt::verifier(&instance, narg);
    frontend::verify(&mut v, public, lanes).is_ok() && v.finish().is_ok()
}

#[test]
fn every_statement_field_is_bound_before_the_first_challenge() {
    magnetar::with_default_pcs!(bound);
}

fn bound<B: Pcs>() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests/fibonacci");
    let parts = guest_parts::<B>(&dir, None).unwrap();
    assert_eq!(parts.key.gates.mode(), GateMode::Alu);
    check_binding(parts);

    // Keep testing transcript binding for keys without gate checks.
    let (elf, config, input) = load_guest(&dir, None).unwrap();
    let original = Preprocessed::<B>::full(&elf, config, STANDARD_PROVIDERS)
        .unwrap()
        .with_gates(GateMode::Original)
        .unwrap();
    check_binding(original.parts(&input).unwrap().0);
}

fn check_binding(mut parts: ProverInputs) {
    let id = PcsIdentity {
        protocol: [1; 32],
        geometry: [2; 32],
        setup: [3; 32],
    };
    let key = Key(parts.slots.pcs.clone(), id);
    let mut p = jt::prover(&e2e::instance(&key, &parts.public()).unwrap());
    let proof = frontend::prove(&mut p, &parts.public(), &parts.witness()).unwrap();
    let (narg, lane) = (p.narg(), proof.lane_sections());
    assert!(accepts(&parts.public(), &key, narg, lane));

    for i in 0..3 {
        let mut changed = id;
        [
            &mut changed.protocol,
            &mut changed.geometry,
            &mut changed.setup,
        ][i][0] ^= 1;
        assert!(!accepts(&parts.public(), &Key(key.layout(), changed), narg, lane));
    }
    parts.params.bitz.r1 = 12;
    assert!(!accepts(&parts.public(), &key, narg, lane));
    parts.params.bitz = magnetar::subprotocols::bitz::Profile::SHIPPED;
    parts.circuits.manifest[0] ^= 1;
    assert!(!accepts(&parts.public(), &key, narg, lane));
    parts.circuits.manifest[0] ^= 1;
    // A changed program invalidates the gate checks before the first challenge.
    // With the original relation, the changed digest must invalidate the proof.
    let reject_changed_key = |public: &PublicJ| {
        if public.key.gates.mode() == GateMode::Original {
            assert!(!accepts(public, &key, narg, lane));
        } else {
            let err = e2e::instance(&key, public).unwrap_err();
            assert_eq!(err.downcast_ref::<Refusal>().unwrap().row, "gate.key");
        }
    };
    parts.key.image_digest.as_mut().unwrap()[0] ^= 1;
    reject_changed_key(&parts.public());
    parts.key.image_digest.as_mut().unwrap()[0] ^= 1;
    // The proof has no ML-DSA lane (specs/nullstar/mldsa.md V12.5).
    parts.key.mldsa = Some(magnetar::mldsa::lane::Lane::new(magnetar::mldsa::lane::Set::Mldsa44, 0));
    reject_changed_key(&parts.public());
    parts.key.mldsa = None;

    let mutations: [fn(&mut magnetar::zkvm::statement::JoltStatement); 5] = [
        |s: &mut magnetar::zkvm::statement::JoltStatement| s.inputs.push(1),
        |s| s.outputs.push(1),
        |s| s.panic = !s.panic,
        |s| s.trusted_advice = Some([3; 32]),
        |s| s.d_u = Some(8),
    ];
    for mutate in mutations {
        let mut statement = parts.statement.clone();
        mutate(&mut statement);
        assert!(!accepts(
            &PublicJ {
                statement: &statement,
                ..parts.public()
            },
            &key,
            narg,
            lane
        ));
    }
}
