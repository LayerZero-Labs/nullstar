//! Which backend proves: every backend is built; the default is chosen at run time ([`default_backend`]: the
//! environment variable [`DEFAULT_ENV`], Flock Fast when available), and a proof may name another ([`choose`]).
//!
//! - **Per proof.** The prover's parameter set carries the backend byte, so a verifier runs the backend the proof
//!   names, and a prover may override the default: [`choose`] picks the backend of a proof, [`dispatch`] runs a
//!   [`WithBackend`] job with it, and [`BackendId::from_name`] reads a command-line choice. The prover maps this byte
//!   to [`BackendId`] in `prover::params`.
//! - **Registration.** Backend byte 0 runs [`Akita`], 1 binary WHIR ([`super::hash::DefaultHash`] at rate 1/4, or
//!   [`super::hash::PerRoleHash`] when [`WHIR_RATES_ENV`] is `per-role`), 2 flock's fast profile
//!   ([`flock::DefaultFlock`]). WHIR's rate-1/16 set and flock's slim and P-UD profiles are reached by naming their
//!   types, not by id. Registering a backend is its module in the registry and its arm in [`dispatch`].

use super::*;

/// The environment variable that names the default backend: `akita`, `whir` or `flock`.
pub const DEFAULT_ENV: &str = "MAGNETAR_PCS";

/// The environment variable that selects binary WHIR's rate set: `quarter` (rate 1/4 for every slot, the default) or
/// `per-role` (the program and trusted advice at rate 1/16, the trace at rate 1/4: [`super::hash::PerRoleHash`]).
/// Prover and verifier must use the same set: it enters the PCS identity, so a mismatch is rejected. Trace-only proofs
/// are the same under both.
pub const WHIR_RATES_ENV: &str = "MAGNETAR_WHIR_RATES";

/// Binary WHIR's rate set ([`WHIR_RATES_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhirRates {
    Quarter,
    PerRole,
}

impl WhirRates {
    /// The set a value of [`WHIR_RATES_ENV`] names (`None`: unset).
    pub fn from_name(name: Option<&str>) -> Result<WhirRates> {
        match name {
            None | Some("quarter") => Ok(WhirRates::Quarter),
            Some("per-role") => Ok(WhirRates::PerRole),
            Some(other) => Err(format!("{WHIR_RATES_ENV}: unknown rate set `{other}` (quarter or per-role)").into()),
        }
    }
}

/// The rate set [`WHIR_RATES_ENV`] selects.
pub fn whir_rates() -> Result<WhirRates> {
    match std::env::var(WHIR_RATES_ENV) {
        Ok(name) => WhirRates::from_name(Some(&name)),
        Err(std::env::VarError::NotPresent) => WhirRates::from_name(None),
        Err(e) => Err(format!("{WHIR_RATES_ENV}: {e}").into()),
    }
}

/// The default backend: the one [`DEFAULT_ENV`] names, else Flock Fast, else WHIR, else the first backend this build has
/// ([`BackendId::built`]). An error for an unknown name, a backend this build leaves out, or a build with none.
pub fn default_backend() -> Result<BackendId> {
    match std::env::var(DEFAULT_ENV) {
        Ok(name) => BackendId::from_name(&name)?.require_built(),
        Err(std::env::VarError::NotPresent) => BackendId::built()
            .find(|&id| id == BackendId::Ligerito)
            .or_else(|| BackendId::built().find(|&id| id == BackendId::BinaryWhir))
            .or_else(|| BackendId::built().next())
            .ok_or_else(|| "this build has no PCS backend (features pcs-akita, pcs-whir, pcs-flock)".into()),
        Err(e) => Err(format!("{DEFAULT_ENV}: {e}").into()),
    }
}

/// The backend of one proof: the caller's explicit choice (a command-line flag, an API argument), else the default.
/// Also checks [`WHIR_RATES_ENV`], so an unknown rate set is an error here rather than a panic in [`dispatch`].
pub fn choose(choice: Option<BackendId>) -> Result<BackendId> {
    whir_rates()?;
    choice.map_or_else(default_backend, BackendId::require_built)
}

/// A computation over one backend, which [`dispatch`] runs with the backend a proof names: generic code over [`Pcs`],
/// as a type with a method generic over the backend.
pub trait WithBackend {
    type Output;
    fn run<B: Pcs>(self) -> Self::Output;
}

// Each arm of `dispatch` runs the backend its id names.
#[cfg(feature = "pcs-akita")]
const _: () = assert!(Akita::ID as u8 == BackendId::Akita as u8);
#[cfg(feature = "pcs-whir")]
const _: () = assert!(
    <super::hash::DefaultHash as Pcs>::ID as u8 == BackendId::BinaryWhir as u8
        && <super::hash::PerRoleHash as Pcs>::ID as u8 == BackendId::BinaryWhir as u8
);
#[cfg(feature = "pcs-flock")]
const _: () = assert!(<flock::DefaultFlock as Pcs>::ID as u8 == BackendId::Ligerito as u8);

/// Runs `job` with the backend `id` names, binary WHIR under the rate set of [`WHIR_RATES_ENV`]. Panics on an unknown
/// rate set or a backend this build leaves out ([`choose`] reports both as errors first).
pub fn dispatch<J: WithBackend>(id: BackendId, job: J) -> J::Output {
    dispatch_with(id, whir_rates().unwrap_or_else(|e| panic!("{e}")), job)
}

/// [`dispatch`] with an explicit WHIR rate set.
// A build without any backend never runs the job.
#[cfg_attr(not(any(feature = "pcs-akita", feature = "pcs-whir", feature = "pcs-flock")), allow(unused_variables))]
pub fn dispatch_with<J: WithBackend>(id: BackendId, rates: WhirRates, job: J) -> J::Output {
    match (id, rates) {
        #[cfg(feature = "pcs-akita")]
        (BackendId::Akita, _) => job.run::<Akita>(),
        #[cfg(feature = "pcs-whir")]
        (BackendId::BinaryWhir, WhirRates::Quarter) => job.run::<super::hash::DefaultHash>(),
        #[cfg(feature = "pcs-whir")]
        (BackendId::BinaryWhir, WhirRates::PerRole) => job.run::<super::hash::PerRoleHash>(),
        #[cfg(feature = "pcs-flock")]
        (BackendId::Ligerito, _) => job.run::<flock::DefaultFlock>(),
        #[allow(unreachable_patterns)]
        _ => panic!("PCS backend {id} is not in this build"),
    }
}

/// Runs the generic function `$f::<B>()` with the default backend B ([`default_backend`]), when `$when(id)` holds
/// for its id (always, without `$when`): the default-backend tests.
#[macro_export]
macro_rules! with_default_pcs {
    ($f:ident) => {
        $crate::with_default_pcs!($f, |_| true)
    };
    ($f:ident, $when:expr) => {{
        struct Job;
        impl $crate::WithBackend for Job {
            type Output = ();
            fn run<B: $crate::Pcs>(self) {
                $f::<B>()
            }
        }
        let id = $crate::default_backend().expect("the default PCS backend");
        let when: fn($crate::BackendId) -> bool = $when;
        if when(id) {
            $crate::dispatch(id, Job)
        }
    }};
}
