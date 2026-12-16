//! Gate-specific checks, including both program modes and the full WHIR verifier.
#![cfg(feature = "pcs-whir")]
use magnetar::pcs::{hash::DefaultHash, KeyEnv, Pcs};
use magnetar::protocol::{jt, one, zero, Labeled, Segment, VerifierTr, K};
use magnetar::zkvm::prover::{
    assemble::Preprocessed,
    circuit::CircuitsJ,
    e2e,
    inputs::{load_guest, ProverInputs},
    params::GateMode,
    stage::{definition_layers, spartan},
    table::wvec::kmode,
    templates::STANDARD_PROVIDERS,
    types::{tag, Claims, Pool},
};
use std::path::PathBuf;

fn guest(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/jolt-guests")
        .join(name)
}
fn parts(name: &str, mode: GateMode) -> ProverInputs {
    let (elf, config, input) = load_guest(&guest(name), None).unwrap();
    Preprocessed::<DefaultHash>::full(&elf, config, STANDARD_PROVIDERS)
        .unwrap()
        .with_gates(mode)
        .unwrap()
        .parts(&input)
        .unwrap()
        .0
}

#[test]
fn default_key_uses_checked_alu_gates() {
    let (elf, config, input) = load_guest(&guest("fibonacci"), None).unwrap();
    let (parts, _) = magnetar::zkvm::prover::assemble::parts_from_elf::<DefaultHash>(
        &elf,
        config,
        &input,
        STANDARD_PROVIDERS,
    )
    .unwrap();
    assert_eq!(parts.key.gates.mode(), GateMode::Alu);
    assert!(row_proof(&parts));
}

fn row_proof(parts: &ProverInputs) -> bool {
    let mut p = jt::prover(b"test/gate-spartan");
    if spartan::prove(
        &mut p,
        &parts.public(),
        &parts.witness(),
        &mut Pool::default(),
    )
    .is_err()
    {
        return false;
    }
    let mut v = jt::verifier(b"test/gate-spartan", p.narg());
    spartan::verify(&mut v, &parts.public(), &mut Pool::default()).is_ok() && v.finish().is_ok()
}

#[test]
fn ordinary_addition_on_a_logic_cycle_is_rejected() {
    let mut parts = parts("sha2-chain", GateMode::Alu);
    let c = &parts.circuits.cpu;
    let mut dense = parts.cpu.planes().to_dense();
    assert_eq!(magnetar::zkvm::witness::check_f2(c, &dense), 0);
    assert_eq!(magnetar::zkvm::prover::trace::check_f128(c, &dense), 0);
    let s = &c.segments;
    let mode = &s["c0.rom.mode"];
    let carry: Vec<_> = (1..=64).map(|i| s[&format!("c0.carry[{i}]")][0]).collect();
    // Find a logic row where an ordinary addition would propagate a carry.
    let (w, bit) = (0..dense.words)
        .find_map(|w| {
            let logic = dense.word(mode[kmode::AND as usize], w)
                | dense.word(mode[kmode::OR as usize], w)
                | dense.word(mode[kmode::ANDN as usize], w);
            let propagates = (1..64).fold(0, |mask, i| {
                mask | (dense.word(carry[i - 1], w)
                    & (dense.word(s["c0.xa"][i], w) ^ dense.word(s["c0.b"][i], w)))
            });
            let candidates = logic & propagates;
            (candidates != 0).then(|| (w, 1u64 << candidates.trailing_zeros()))
        })
        .expect("fixture exercises carry propagation on logic rows");
    let control = s["c0.control"][0];
    *parts.cpu.planes_mut() = dense.clone();
    assert!(row_proof(&parts));
    for col in [carry[16], control] {
        *parts.cpu.planes_mut().dense_word_mut(col, w) ^= bit;
        assert!(!row_proof(&parts));
        *parts.cpu.planes_mut().dense_word_mut(col, w) ^= bit;
    }
    let mut incoming = 0;
    for (i, &col) in carry.iter().enumerate() {
        let a = dense.word(s["c0.xa"][i], w) & bit;
        let b = dense.word(s["c0.b"][i], w) & bit;
        // Keep the offset and selected write-back consistent with the forged
        // carry word. Only the g*U correction can expose this to CPU Spartan.
        if i < 3 {
            let offset = dense.dense_word_mut(s["c0.offset"][i], w);
            *offset = (*offset & !bit) | (a ^ b ^ incoming);
        }
        incoming = (a & b) ^ ((a ^ b) & incoming);
        let result = if dense.word(mode[kmode::AND as usize], w) & bit != 0 {
            incoming
        } else if dense.word(mode[kmode::OR as usize], w) & bit != 0 {
            a ^ b ^ incoming
        } else {
            a ^ incoming
        };
        let write = dense.dense_word_mut(s["c0.wv"][i], w);
        *write = (*write & !bit) | result;
        let dst = dense.dense_word_mut(col, w);
        *dst = (*dst & !bit) | incoming;
        // Pretend g*carry was zero, as it would be for an arithmetic row.
        *dense.dense_word_mut(s["c0.and"][i], w) &= !bit;
    }
    // Every ordinary matrix row holds even on this dishonest assignment.
    assert_eq!(magnetar::zkvm::prover::trace::check_f128(c, &dense), 0);
    for [a, b, d] in &c.f2 {
        let eval = |xs: &[usize]| xs.iter().fold(0, |x, &y| x ^ dense.word(y, w)) & bit;
        assert_eq!(eval(a) & eval(b), eval(d));
    }
    assert_ne!(magnetar::zkvm::witness::check_f2(c, &dense), 0);
    let mut old = jt::prover(b"old-path");
    assert!(magnetar::subprotocols::spartan::prove(&mut old, c, &dense, parts.params.n).is_err());
    let mut v = jt::verifier(b"old-path", &[]);
    assert!(matches!(
        magnetar::subprotocols::spartan::verify_k1(&mut v, c, parts.params.n),
        Err(magnetar::protocol::Error::Reject(
            "ALU gates require the joint row proof"
        ))
    ));
    *parts.cpu.planes_mut() = dense;
    let mut p = jt::prover(b"forged-logic");
    spartan::prove(
        &mut p,
        &parts.public(),
        &parts.witness(),
        &mut Pool::default(),
    )
    .unwrap();
    let mut v = jt::verifier(b"forged-logic", p.narg());
    assert!(spartan::verify(&mut v, &parts.public(), &mut Pool::default()).is_err());
}

// Record the message boundaries from the real verifier, then mutate the proof bytes.
struct Messages<V>(V, Vec<Vec<K>>);
impl<V: VerifierTr> VerifierTr for Messages<V> {
    fn recv(&mut self, n: usize) -> magnetar::protocol::Result<Vec<K>> {
        let msg = self.0.recv(n)?;
        self.1.push(msg.clone());
        Ok(msg)
    }
    fn challenge(&mut self) -> K {
        self.0.challenge()
    }
    fn challenges(&mut self, n: usize) -> Vec<K> {
        self.0.challenges(n)
    }
    fn check_grind(&mut self, bits: u32) -> magnetar::protocol::Result<()> {
        self.0.check_grind(bits)
    }
}
impl<V: Labeled> Labeled for Messages<V> {
    fn label(&mut self, b: &[u8]) {
        self.0.label(b)
    }
}

#[test]
fn quartic_rounds_and_both_terminal_forms_are_bound() {
    let parts = parts("fibonacci", GateMode::Alu);
    let mut p = jt::prover(b"gate-binding");
    spartan::prove(
        &mut p,
        &parts.public(),
        &parts.witness(),
        &mut Pool::default(),
    )
    .unwrap();
    let mut v = Messages(jt::verifier(b"gate-binding", p.narg()), Vec::new());
    spartan::verify(&mut v, &parts.public(), &mut Pool::default()).unwrap();
    v.0.finish().unwrap();
    let cycles: Vec<_> = v.1.iter().filter(|m| m.len() == 3).collect();
    assert_eq!(cycles.len(), parts.params.n);
    let terminal = v.1.iter().find(|m| m.len() == 8).unwrap();
    for (msg, i) in [
        (cycles[0], 0),
        (cycles[0], 1),
        (cycles[0], 2),
        (cycles[cycles.len() - 1], 2),
        (terminal, 6),
        (terminal, 7),
    ] {
        let bytes: Vec<_> = msg.iter().flat_map(|x| x.to_raw().to_le_bytes()).collect();
        let mut bad = p.narg().to_vec();
        let at = bad.windows(bytes.len()).position(|b| b == bytes).unwrap();
        bad[at + 16 * i] ^= 1;
        let mut v = jt::verifier(b"gate-binding", &bad);
        assert!(spartan::verify(&mut v, &parts.public(), &mut Pool::default()).is_err());
    }
}

#[test]
fn ram_intake_checks_count_sources_order_and_values() {
    let parts = parts("fibonacci", GateMode::Alu);
    let mut pool = Pool::default();
    let mut tr = jt::prover(b"ram-input");
    spartan::prove(&mut tr, &parts.public(), &parts.witness(), &mut pool).unwrap();
    let mut address = pool.take_one(Segment::RamAddr).unwrap();
    let u = vec![K::from_raw(17); parts.params.n];
    let eq = magnetar::field::eq::eq_table(&u);
    let planes = parts.cpu.planes().to_dense();
    let leaves: Vec<_> = parts.circuits.cpu.segments["c0.ramaddr"]
        .iter()
        .map(|&col| {
            let value = eq
                .iter()
                .enumerate()
                .filter(|(i, _)| planes.word(col, *i / 64) >> (*i % 64) & 1 != 0)
                .fold(zero(), |a, (_, &w)| a + w);
            parts.circuits.map.column_claim(col, &u, value)
        })
        .collect();
    let input = |address, by, leaves| {
        let mut p = pool.clone();
        p.push(
            tag::SPARTAN,
            Claims {
                claims: vec![address],
                ..Default::default()
            },
        );
        p.push(
            by,
            Claims {
                claims: leaves,
                ..Default::default()
            },
        );
        p
    };
    let mut proof = jt::prover(b"ram-proof");
    let honest = input(address.clone(), tag::TREES_A, leaves.clone());
    definition_layers::prove_operands(
        &mut proof,
        &parts.public(),
        &parts.witness(),
        &mut honest.clone(),
    )
    .unwrap();
    let verify = |mut p| {
        let mut v = jt::verifier(b"ram-proof", proof.narg());
        definition_layers::verify_operands(&mut v, &parts.public(), &mut p).is_ok()
            && v.finish().is_ok()
    };
    assert!(verify(honest));
    for by in [tag::SPARTAN, tag::ROUTERS, tag::DL_A] {
        assert!(!verify(input(address.clone(), by, leaves.clone())));
    }
    let mut wrong = leaves.clone();
    wrong.swap(0, 1);
    assert!(!verify(input(address.clone(), tag::TREES_A, wrong)));
    assert!(!verify(input(
        address.clone(),
        tag::TREES_A,
        leaves[1..].to_vec()
    )));
    let mut wrong = leaves.clone();
    *wrong[1].point.last_mut().unwrap() += one();
    assert!(!verify(input(address.clone(), tag::TREES_A, wrong)));
    let mut wrong = leaves.clone();
    wrong[0].point.pop();
    assert!(!verify(input(address.clone(), tag::TREES_A, wrong)));
    let mut extra = leaves.clone();
    extra.push(leaves[0].clone());
    assert!(!verify(input(address.clone(), tag::TREES_A, extra)));
    address.value += one();
    assert!(!verify(input(address, tag::TREES_A, leaves)));
}

#[test]
fn full_and_committed_proofs_bind_the_checked_program_and_mode() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let env = KeyEnv { scratch: &path };
    for (name, committed) in [("fibonacci", false), ("muldiv", true)] {
        let (elf, config, input) = load_guest(&guest(name), None).unwrap();
        let mut proofs: Vec<Vec<u8>> = Vec::new();
        for mode in [
            GateMode::Original,
            GateMode::Control,
            GateMode::Ram,
            GateMode::Alu,
        ] {
            let pre = if committed {
                Preprocessed::<DefaultHash>::committed(&elf, config, STANDARD_PROVIDERS, &env)
            } else {
                Preprocessed::full(&elf, config, STANDARD_PROVIDERS)
            }
            .unwrap()
            .with_gates(mode)
            .unwrap();
            let (mut parts, _, cp) = pre.parts(&input).unwrap();
            // External callers can reconstruct the same circuits from the key.
            let circuits = CircuitsJ::with_gates(
                parts.params.n,
                parts.params.l_ram,
                parts.key.w_f + 1,
                parts.key.ops,
                parts.params.l != magnetar::subprotocols::mtable::NO_TABLE,
                parts.key.gates.mode(),
            )
            .unwrap();
            assert_eq!(circuits.manifest, parts.circuits.manifest);
            parts.circuits = circuits;
            let params = DefaultHash::params(&parts.slots.pcs).unwrap();
            let pk = DefaultHash::prover_key(&params, &env).unwrap();
            let vk = DefaultHash::verifier_key(&params, &env).unwrap();
            let g = parts.take_g();
            let public = parts.public();
            let (proof, _) = e2e::prove::<DefaultHash>(
                &pk,
                &public,
                &parts.witness(),
                g,
                cp.into_iter().map(|p| p.precommitment).collect(),
            )
            .unwrap();
            let verify =
                |proof: &[u8]| e2e::verify_unadmitted::<DefaultHash>(&vk, &public, None, proof);
            verify(&proof).unwrap();
            for old in &proofs {
                assert!(verify(old).is_err());
            }
            proofs.push(proof);
            if mode != GateMode::Original {
                let mut wrong = parts.key.clone();
                wrong.n_max -= 1;
                assert_eq!(wrong.check().unwrap_err().row, "gate.key");
                let mut stripped = parts.key.clone();
                stripped.gates = Default::default();
                let mut p = parts.public();
                p.key = &stripped;
                assert!(e2e::verify_unadmitted::<DefaultHash>(
                    &vk,
                    &p,
                    None,
                    proofs.last().unwrap()
                )
                .is_err());
            }
        }
    }
}

/// Recompute every run. At the smallest executable trace size, also compare
/// every draw and absorb boundary with the real verifier on honest proofs.
#[test]
fn gate_census() {
    check_gate_census(17);
}

#[test]
#[ignore = "36 frontend proofs at 2^20 cycles"]
fn gate_census_n20() {
    check_gate_census(20);
}

fn check_gate_census(live_n: usize) {
    use magnetar::zkvm::prover::{
        sites::{self, CensusData, Transcript},
        testkit::census,
    };
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    let original = include_str!("../../../docs/security/artifacts/ledger-jolt-census.json");
    let ledger: Value = serde_json::from_str(include_str!(
        "../../../docs/security/artifacts/ledger-custom-gates.json"
    ))
    .unwrap();
    assert_eq!(
        ledger["base_sha256"],
        Sha256::digest(original.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let cases = CensusData::parse(original).unwrap().cases;
    let raw: Value = serde_json::from_str(original).unwrap();
    assert_eq!(cases.len(), ledger["cases"].as_array().unwrap().len());
    for (i, case) in cases.iter().enumerate() {
        let changes = &ledger["cases"][i];
        assert_eq!(changes["base"], i);
        for (mode, name) in [
            (GateMode::Control, "control"),
            (GateMode::Ram, "ram"),
            (GateMode::Alu, "alu"),
        ] {
            let patch = &changes[name];
            let mut schedule = Vec::<sites::Site>::new();
            for (j, s) in raw["cases"][i]["sites"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
            {
                if patch["remove"].as_array().unwrap().contains(&json!(j)) {
                    continue;
                }
                let mut entry = s.clone();
                if let Some(edit) = patch["edit"].get(j.to_string()) {
                    entry
                        .as_object_mut()
                        .unwrap()
                        .extend(edit.as_object().unwrap().clone());
                }
                schedule.push(serde_json::from_value(entry).unwrap());
            }
            let sigma: u64 = sites::expand(&schedule)
                .filter(|(s, _)| s.kind != "seed")
                .map(|(s, _)| s.loss)
                .sum();
            assert_eq!(patch["sigma_L"], sigma);
            let recording = (case.n == live_n).then(|| {
                let plan = census::Plan::of(case);
                let parts = census::parts_with_gates::<DefaultHash>(&plan, mode).unwrap();
                census::check_shape(&parts, case).unwrap();
                let manifest = &parts.circuits.claims;
                let shout = manifest.list("shout").unwrap();
                let slot = manifest.list("program_slot").unwrap();
                for (stage, n) in [
                    ("5.8 Shout", shout.len()),
                    ("7.4 program slot Mosaic", slot.len()),
                ] {
                    if let Some(site) = schedule.iter().find(|s| s.stage == stage) {
                        assert_eq!(site.elements, n, "case {i} {mode:?} {stage}");
                    }
                }
                for (k, id) in shout
                    .iter()
                    .enumerate()
                    .filter(|(_, id)| id.by != tag::REGISTER)
                {
                    let v = k + 1;
                    assert!(slot[k + 2]
                        .on
                        .contains(&format!("eta_{v} || r_k) = V_{v}: {}", id.on)));
                }
                assert!(manifest.list("dl_c").unwrap().is_empty());
                if mode >= GateMode::Ram {
                    assert_eq!(
                        manifest.list("dl_b_ram").unwrap().len(),
                        plan.l_ram as usize + 1
                    );
                    assert!(manifest.list("dl_a").unwrap().is_empty());
                }
                census::record(&parts).unwrap()
            });
            let mut count = 0;
            for t in Transcript::ALL {
                let expected: Vec<_> = schedule
                    .iter()
                    .filter(|s| s.transcript == t)
                    .cloned()
                    .collect();
                let runs = sites::runs_of(
                    sites::expand(&expected).map(|(s, _)| (s.fresh, s.grind_bits, s.loss, s.field)),
                )
                .unwrap();
                assert!(runs
                    .iter()
                    .all(|r| sites::within_target(r.loss, r.gate_bits, r.field)));
                count += runs.len();
                if let Some(rec) = &recording {
                    let Some(got) = rec.of(t) else {
                        assert!(expected.is_empty());
                        continue;
                    };
                    sites::compare(got, &expected)
                        .unwrap_or_else(|e| panic!("case {i} {mode:?} {t:?}: {e}"));
                    assert_eq!(sites::check_runs(got, &expected).unwrap().len(), runs.len());
                }
            }
            assert_eq!(patch["runs"], count);
        }
    }
}
