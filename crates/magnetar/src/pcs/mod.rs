pub use nullstar_pcs_registry::*;
#[cfg(all(test, feature = "pcs-whir", feature = "pcs-flock"))]
use nullstar_transcript::K;
/// Known answers for the commitment headers: the bytes before each backend's root or cap, per lifetime and role. A
/// precommitment names its role (so one serves every layout), a per-proof commitment its slot.
#[cfg(all(test, feature = "pcs-whir", feature = "pcs-flock"))]
mod header_kats {
    use super::flock::{FlockCommitment, Ood as FlockOod};
    use super::hash::whir::{Ood as WhirOod, WhirCommitment};
    use super::*;

    fn whir(slot: u8, role: Role, precommitted: bool, log: u8, log_inv_rate: u8) -> Vec<u8> {
        let ood = precommitted.then(|| WhirOod { z: Vec::new(), answer: hash::whir::transport::ef_from_32([0; 32]) });
        let c = WhirCommitment { slot: SlotId(slot), role, log, log_inv_rate, root: [0xAA; 32], precommitted, ood };
        hash::DefaultHash::encode(&c).unwrap()
    }

    fn flock(slot: u8, role: Role, precommitted: bool, log: u32, ood: bool) -> Vec<u8> {
        let ood = ood.then(|| FlockOod { points: [Vec::new(), Vec::new()], values: [K::from_raw(1), K::from_raw(2)] });
        let c = FlockCommitment { slot: SlotId(slot), log_carriers: log, cap: vec![[0xBB; 32]; 2], ood, precommitted, role };
        flock::DefaultFlock::encode(&c).unwrap()
    }

    #[test]
    fn whir_headers() {
        let cases: [(Vec<u8>, [u8; 4], usize); 5] = [
            (whir(0, Role::Trace, false, 23, 2), [0x57, 0, 23, 2], 36),
            (whir(4, Role::UntrustedAdvice, false, 18, 2), [0x57, 4, 18, 2], 36),
            (whir(2, Role::Program, true, 15, 4), [0x58, 3, 15, 4], 68),
            (whir(1, Role::TrustedAdvice, true, 19, 2), [0x58, 2, 19, 2], 68),
            (whir(9, Role::Precompile(5), true, 20, 4), [0x58, 0x85, 20, 4], 68),
        ];
        for (bytes, header, len) in cases {
            assert_eq!((&bytes[..4], bytes.len()), (&header[..], len));
            assert_eq!(bytes[4..36], [0xAA; 32]);
        }
    }

    #[test]
    fn flock_headers() {
        let mut answers = vec![1u8];
        answers.resize(16, 0);
        answers.push(2);
        answers.resize(32, 0);
        let cases: [(Vec<u8>, Vec<u8>, Vec<u8>); 4] = [
            (flock(0, Role::Trace, false, 18, false), vec![0, 18], vec![]),
            (flock(3, Role::UntrustedAdvice, false, 16, true), vec![3, 16], vec![]),
            (flock(2, Role::Program, true, 15, false), vec![0xF7, 3, 15], vec![]),
            (flock(1, Role::TrustedAdvice, true, 17, true), vec![0xF7, 2, 17], answers),
        ];
        for (bytes, header, tail) in cases {
            assert_eq!(bytes[..header.len()], header[..]);
            assert_eq!(bytes[header.len()..header.len() + 64], [0xBB; 64]);
            assert_eq!(bytes[header.len() + 64..], tail[..]);
        }
    }
}

#[cfg(test)]
/// Every registered backend passes the suite on its smallest certified trace-only layout.
#[test]
fn every_registered_backend_passes_the_suite() {
    use conformance::{Keys, suite};
    struct Suite;
    impl WithBackend for Suite {
        type Output = ();
        fn run<B: Pcs>(self) {
            let log = (1..=MAX_LOG_CARRIERS).find(|&log| B::params(&Layout::trace(log)).is_ok()).expect("a trace row");
            suite(&Keys::<B>::new(Layout::trace(log), &std::env::temp_dir()));
        }
    }
    for id in BackendId::built() {
        dispatch(id, Suite);
    }
}

pub use nullstar_composition::zkvm::prover::encoding::Sizes;

#[cfg(test)]
mod selection_tests {
    use super::conformance::Keys;
    /// A Jolt guest that fits every registered backend's trace slot.
    fn frontend_fixture<B: Pcs>() -> crate::zkvm::prover::inputs::ProverInputs {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests/fibonacci");
        crate::zkvm::prover::inputs::guest_parts::<B>(&guest, None).expect("assemble fibonacci")
    }

    use super::*;

    /// The WHIR rate set is parsed fail-closed and selects the backend type binary WHIR's id runs.
    #[test]
    #[cfg(all_pcs)]
    fn whir_rates_select_the_rate_set_binary_whir_runs() {
        struct Name;
        impl WithBackend for Name {
            type Output = &'static str;
            fn run<B: Pcs>(self) -> &'static str {
                std::any::type_name::<B>()
            }
        }
        assert_eq!(WhirRates::from_name(None).unwrap(), WhirRates::Quarter);
        assert_eq!(WhirRates::from_name(Some("quarter")).unwrap(), WhirRates::Quarter);
        assert_eq!(WhirRates::from_name(Some("per-role")).unwrap(), WhirRates::PerRole);
        assert!(WhirRates::from_name(Some("sixteenth")).is_err());
        let whir = |rates| dispatch_with(BackendId::BinaryWhir, rates, Name);
        assert_eq!(whir(WhirRates::Quarter), std::any::type_name::<super::hash::DefaultHash>());
        assert_eq!(whir(WhirRates::PerRole), std::any::type_name::<super::hash::PerRoleHash>());
        assert_eq!(dispatch_with(BackendId::Akita, WhirRates::PerRole, Name), std::any::type_name::<Akita>());
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("magnetar-pcs-select-{name}-{}", std::process::id()))
    }

    /// An end-to-end proof of the Fibonacci guest through the seam with backend `B`, verified: its NARG
    /// string.
    struct EndToEnd<'a>(&'a std::path::Path);

    impl WithBackend for EndToEnd<'_> {
        type Output = Vec<u8>;
        fn run<B: Pcs>(self) -> Vec<u8> {
            let mut parts = frontend_fixture::<B>();
            let keys = Keys::<B>::new(parts.slots.pcs.clone(), self.0);
            let g = parts.take_g();
            let narg = crate::runtime::workers::pins::on_the_pool(&["prover::e2e::prove"], || {
                crate::zkvm::prover::e2e::prove::<B>(&keys.pk, &parts.public(), &parts.witness(), g, vec![]).map(|(narg, _)| narg)
            }).expect("prove");
            crate::runtime::workers::pins::on_the_pool(&["prover::e2e::verify_unadmitted"], || {
                crate::zkvm::prover::e2e::verify_unadmitted::<B>(&keys.vk, &parts.public(), None, &narg)
            }).expect("verify");
            narg
        }
    }

    /// Every backend a proof names proves and verifies end to end, each with its own proof bytes.
    #[test]
    fn every_backend_proves_end_to_end() {
        let dir = scratch("e2e");
        let mut proofs = Vec::new();
        for id in BackendId::ALL {
            let choice = choose(Some(id));
            if id.is_built() {
                let proof = dispatch(choice.unwrap(), EndToEnd(&dir));
                assert!(!proofs.contains(&proof), "{id}");
                proofs.push(proof);
            } else {
                assert!(choice.is_err(), "{id}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
