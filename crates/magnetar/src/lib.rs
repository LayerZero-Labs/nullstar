//! Public API and backend selection for the Nullstar zkVM.
pub use nullstar_composition::{field, pow, protocol, runtime, subprotocols, zkvm};
#[cfg(feature = "keccak")]
pub use nullstar_composition::keccak;
pub mod pcs;
pub use zkvm::prover::{e2e, e2e::{prove, verify}, inputs, keygen, plan::ProofPlan};

/// Retain the SDK's WHIR aliases without binding the ML-DSA argument to a backend.
pub mod mldsa {
    #[cfg(feature = "mldsa-prime-akita")]
    pub use nullstar_composition::mldsa::aggregate44_sample_joint;
    pub use nullstar_composition::mldsa::{keccak, lane, Set};
    macro_rules! expose_set {
        ($set:ident) => {
            pub mod $set {
                pub use nullstar_composition::mldsa::$set::*;
                pub mod pcs {
                    pub use nullstar_composition::mldsa::$set::pcs::*;
                    #[cfg(feature = "pcs-whir")]
                    pub type WhirCommitter = WCommitter<crate::pcs::hash::DefaultHash>;
                }
            }
        };
    }
    expose_set!(v44);
    expose_set!(v44m);
    expose_set!(v87);
    expose_set!(v87m);
}

pub use nullstar_pcs_registry::with_default_pcs;
