pub use nullstar_pcs::*;
#[cfg(feature = "pcs-akita")]
pub use nullstar_pcs_akita::akita::*;
#[cfg(feature = "pcs-flock")]
pub use nullstar_pcs_flock::flock;
#[cfg(feature = "pcs-whir")]
pub use nullstar_pcs_whir::hash;
pub mod select;
pub use select::*;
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
