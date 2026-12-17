//! The proof layout and schedule are derived from the public inputs, before reading proof bytes.
use super::{frontend, slots::SlotLayout, types::PublicJ};
use nullstar_pcs::{Pcs, Result};

/// The two multiplication sections always occur together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lanes {
    pub multiplication: bool,
    pub keccak: bool,
    pub mldsa: bool,
}

impl Lanes {
    pub fn for_guest(public: &PublicJ) -> Self {
        Self {
            multiplication: frontend::has_m_lane(public.params),
            keccak: !public.modules.is_empty(),
            mldsa: public.params.mldsa.is_some(),
        }
    }
}

/// The prover and verifier derive their own plans from the same statement and key.
pub struct ProofPlan {
    pub slots: SlotLayout,
    pub(crate) lanes: Lanes,
}

impl ProofPlan {
    pub fn derive<B: Pcs>(public: &PublicJ) -> Result<Self> {
        check_parameters(public)?;
        if public.params.mldsa != public.mldsa.map(|p| p.lane) {
            return Err("ML-DSA lane does not match the proof parameters".into());
        }
        let slots = SlotLayout::for_program::<B>(public.key, public.params, public.statement)?;
        #[cfg(feature = "keccak")]
        let slots = super::modules::layout::<B>(public, slots)?;
        Ok(Self {
            slots,
            lanes: Lanes::for_guest(public),
        })
    }
}

/// The refusals of the program key and the parameter set, before anything is derived from them: the key's own ranges
/// (J14.1), the per-proof ranges against the key (J14.2) and the M block's parameters against the key's operation set
/// (ℓ, ℓ′ and the BitZ profile, J4.1 items 3-5). The slot layout's arithmetic (`SlotLayout::for_program`, `GLayout::new`)
/// assumes them, so they come first: a key or parameter set outside them is a typed refusal, never a panic, and never
/// a rejection after the transcript has started.
fn check_parameters(pub_: &PublicJ) -> Result<()> {
    super::modules::validate(pub_).map_err(|e| format!("module table: {e:?}"))?;
    pub_.key.check()?;
    pub_.key.check_proof(pub_.params, pub_.statement)?;
    super::stage::multiplication::check(pub_)
        .map_err(|e| format!("the M block's parameters: {e:?}"))?;
    Ok(())
}

/// The stages before Mosaic, in transcript order: `$stage!(name, prover, verifier [, release witness.columns])`, the M
/// lane's three steps `$lane!(fork)`, `$lane!(mblock)` (the M block's serial place) and `$lane!(join)`, and the Trees M
/// lane's two, `$lane!(trees_m_fork)` (the trees' serial place) and `$lane!(trees_m_join)`. The prover measures each
/// stage under `frontend.<name>` and then releases the named witness columns, which no later stage reads (neither lane
/// reads any of them).
macro_rules! stages {
    ($stage:ident, $lane:ident, $input_shout:expr, $mode:expr) => {
        $lane!(fork);
        $lane!(mldsa_fork);
        $stage!("spartan", spartan::prove, spartan::verify);
        $stage!("next", next::prove, next::verify);
        $stage!("routers_shift_load", routers::prove_shift_load, routers::verify_shift_load);
        $lane!(mblock);
        if $input_shout {
            $stage!("routers_store", routers::prove_store, routers::verify_store);
            $stage!("keccak_lookup", keccak_lookup::prove, keccak_lookup::verify, release cpu.trace.release_routers);
        } else {
            $stage!("routers_store", routers::prove_store, routers::verify_store, release cpu.trace.release_routers);
        }
        $stage!("ram", ram::prove, ram::verify);
        $stage!("trees_a", memory_address_trees::prove, memory_address_trees::verify);
        if !($mode).alu() {
            $stage!("dl_a", definition_layers::prove_memory, definition_layers::verify_memory);
        }
        $lane!(join);
        $stage!("dl_b", definition_layers::prove_operands, definition_layers::verify_operands);
        $lane!(trees_m_fork);
        $stage!("register", register::prove, register::verify, release cpu.trace.release_registers);
        if !($mode).control() {
            $stage!(
                "dl_c",
                definition_layers::prove_registers_and_control,
                definition_layers::verify_registers_and_control
            );
        }
        // Mosaic and the openings read G and the slots' carriers, not the CPU planes.
        $stage!("shout", shout::prove, shout::verify, release cpu.release);
        $lane!(trees_m_join);
        $lane!(mldsa_join);
    };
}
pub(super) use stages;
