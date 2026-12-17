use super::*;
use conformance::Keys;

/// Every registered backend passes the suite on its smallest certified trace-only layout.
#[test]
fn every_registered_backend_passes_the_suite() {
    struct Suite;
    impl WithBackend for Suite {
        type Output = ();
        fn run<B: Pcs>(self) {
            let log = (1..=MAX_LOG_CARRIERS).find(|&log| B::params(&Layout::trace(log)).is_ok()).expect("a trace row");
            conformance::suite(&Keys::<B>::new(Layout::trace(log), &std::env::temp_dir()));
        }
    }
    for id in BackendId::built() {
        dispatch(id, Suite);
    }
}

/// A Jolt guest that fits every registered backend's trace slot.
fn frontend_fixture<B: Pcs>() -> crate::zkvm::prover::inputs::ProverInputs {
    let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/jolt-guests/fibonacci");
    crate::zkvm::prover::inputs::guest_parts::<B>(&guest, None).expect("assemble fibonacci")
}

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
