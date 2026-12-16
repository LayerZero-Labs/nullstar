//! Check the new CPU and RAM relations independently of PCS authentication.
//! Run with cargo test --test custom_gates.
#![cfg(feature = "pcs-whir")]
use magnetar::pcs::hash::DefaultHash;
use magnetar::protocol::{jt, one, Segment};
use magnetar::zkvm::prover::{
    inputs::{guest_parts, ProverInputs},
    stage::{definition_layers, spartan},
    types::{tag, Claims, Pool},
};
use std::path::PathBuf;

// Gate selection is process-wide. Isolate it from the test runner's environment.
fn run_in_alu_mode(test: &str) {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env("NULLSTAR_GATES", "alu")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
}

fn parts() -> ProverInputs {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests/sha2-chain");
    guest_parts::<DefaultHash>(&root, Some(&root.join("fixture"))).unwrap()
}

fn row_proof(parts: &ProverInputs) -> bool {
    let pub_ = parts.public();
    let mut p = jt::prover(b"test/gate-spartan");
    if spartan::prove(&mut p, &pub_, &parts.witness(), &mut Pool::default()).is_err() {
        return false;
    }
    let mut v = jt::verifier(b"test/gate-spartan", p.narg());
    spartan::verify(&mut v, &pub_, &mut Pool::default()).is_ok() && v.finish().is_ok()
}

#[test]
fn altered_logic_carry_and_control_are_rejected() {
    if std::env::var("NULLSTAR_GATES").as_deref() != Ok("alu") {
        return run_in_alu_mode("altered_logic_carry_and_control_are_rejected");
    }
    let mut parts = parts();
    let dense = parts.cpu.planes().to_dense();
    assert_eq!(
        magnetar::zkvm::witness::check_f2(&parts.circuits.cpu, &dense),
        0
    );
    assert_eq!(
        magnetar::zkvm::prover::trace::check_f128(&parts.circuits.cpu, &dense),
        0
    );
    let s = &parts.circuits.cpu.segments;
    let mode = &s["c0.rom.mode"];
    let (w, g) = (0..dense.words)
        .find_map(|w| {
            let g = dense.word(mode[3], w) | dense.word(mode[4], w) | dense.word(mode[13], w);
            (g != 0).then_some((w, g))
        })
        .expect("guest exercises logic modes");
    let columns = [s["c0.carry[17]"][0], s["c0.control"][0]];
    *parts.cpu.planes_mut() = dense;
    assert!(row_proof(&parts));
    for col in columns {
        let mask = 1u64 << g.trailing_zeros();
        *parts.cpu.planes_mut().dense_word_mut(col, w) ^= mask;
        assert!(!row_proof(&parts), "bad column {col}");
        *parts.cpu.planes_mut().dense_word_mut(col, w) ^= mask;
    }
}

#[test]
fn altered_ram_claim_is_rejected_inside_operands() {
    if !matches!(
        std::env::var("NULLSTAR_GATES").as_deref(),
        Ok("ram" | "alu")
    ) {
        return run_in_alu_mode("altered_ram_claim_is_rejected_inside_operands");
    }
    let parts = parts();
    let mut pool = Pool::default();
    let mut p = jt::prover(b"test/gate-inputs");
    spartan::prove(&mut p, &parts.public(), &parts.witness(), &mut pool).unwrap();
    let mut ram = pool.take_one(Segment::RamAddr).unwrap();
    for bad in [false, true] {
        if bad {
            ram.value += one();
        }
        let mut initial = pool.clone();
        initial.push(
            tag::SPARTAN,
            Claims {
                claims: vec![ram.clone()],
                ..Default::default()
            },
        );
        let mut p = jt::prover(b"test/gate-ram");
        let proved = definition_layers::prove_operands(
            &mut p,
            &parts.public(),
            &parts.witness(),
            &mut initial.clone(),
        )
        .is_ok();
        let mut v = jt::verifier(b"test/gate-ram", p.narg());
        let accepted = proved
            && definition_layers::verify_operands(&mut v, &parts.public(), &mut initial).is_ok()
            && v.finish().is_ok();
        assert_eq!(accepted, !bad);
    }
}
