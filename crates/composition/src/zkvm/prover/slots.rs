//! The Jolt slot layout (specs/nullstar/jolt/J10-slots.md J10.1, J10.2, J10.5): [program],
//! [trusted advice], trace, in absorption order; the Jolt G layout (227 + w_hi bits per cycle, U, no PI); each
//! slot's logical size and its committed size c_S = max(n_S − 7, c_min(B)); `NotAdmitted` outside a backend's rows.

use super::params::{Backend, ProgramKey, ProgramMode, ProofParams, Refusal};
use crate::zkvm::columns::GLayout;
use crate::pcs::{Layout, Lifetime, Pcs, PcsError, PcsResult, Role, SlotId, SlotSpec, TRACE};
use crate::zkvm::statement::JoltStatement;

/// J10.1's slot ids: the program slot and the trusted-advice slot (the trace is J1's [`TRACE`], id 0).
pub const PROGRAM: SlotId = SlotId(2);
pub const TRUSTED: SlotId = SlotId(1);

/// log2 of w_hi, D.pc_hi's width (J9.1): none when w_pc <= 16, else w_hi = 2^ceil(log2(w_pc - 16)), at most 16.
pub fn log_w_hi(w_pc: u32) -> Option<u8> {
    (w_pc > 16).then(|| (w_pc - 16).next_power_of_two().trailing_zeros() as u8)
}

/// The one-slot layout of a slot alone: what a backend's rows for that slot are certified on (J10.5), and what a
/// precommitment is made under (slot-local, J10.3).
fn alone(id: SlotId, role: Role, lifetime: Lifetime, log_carriers: u32) -> PcsResult<Layout> {
    Layout::new(vec![SlotSpec { id, role, lifetime, log_carriers, live_carriers: None }])
}

/// J10.5: the committed size of a slot of 2^n_s bits, c_S = max(n_S - 7, c_min(B)) log carriers, where c_min(B) is
/// the smallest row backend `B` admits for a slot of this role and lifetime alone; `NotAdmitted` when `B` has no
/// row for it (above c_max(B), or no row for such a slot at all).
pub fn committed_log<B: Pcs>(id: SlotId, role: Role, lifetime: Lifetime, n_s: u32) -> PcsResult<u32> {
    let admitted = |log: u32| alone(id, role, lifetime, log).and_then(|layout| B::params(&layout)).is_ok();
    let c_min = (0..=crate::pcs::MAX_LOG_CARRIERS)
        .find(|&log| admitted(log))
        .ok_or_else(|| PcsError::NotAdmitted(format!("no certified row for a {role:?} slot ({lifetime:?})")))?;
    let c = n_s.saturating_sub(7).max(c_min);
    if !admitted(c) {
        return Err(PcsError::NotAdmitted(format!("a {role:?} slot of 2^{n_s} bits needs 2^{c} carriers, not a certified row")));
    }
    Ok(c)
}

/// The slots of a Jolt parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    /// The PCS layout (J1), with every slot's committed carrier count.
    pub pcs: crate::pcs::Layout,
    /// G's layout (the trace slot's logical size n_G).
    pub g: GLayout,
    /// The logical sizes of the program and trusted-advice slots, when present.
    pub n_p: Option<u32>,
    pub n_t: Option<u32>,
}

impl SlotLayout {
    /// J10.1's layout under backend `B`, in absorption order: the program slot (committed program mode, logical n_P
    /// of the key), the trusted-advice slot (when the statement carries C_T; 8·s_T bits, s_T the key's
    /// `max_trusted_advice_size`), then the trace (G of J10.2: w_hi from the key's w_pc = w_f + 1, U from the
    /// statement's d_U). Each slot's committed size is J10.5's [`committed_log`]. Refused before the transcript when
    /// the parameter set names another backend, or a slot has no certified row of `B` (S9, J10.5).
    pub fn for_program<B: Pcs>(key: &ProgramKey, params: &ProofParams, s: &JoltStatement) -> Result<SlotLayout, Refusal> {
        if Backend::of(B::ID) != params.backend {
            let why = format!("the parameter set's backend is {:?}, not {:?}", params.backend, B::ID);
            return Err(Refusal { row: "S9", why });
        }
        let refuse = |row: &'static str, why: String| Refusal { row, why };
        // J7.2, J14.2 S7: d_U is none or 3 <= d_U <= log2 s_U, s_U a power of two (J7.1), refused before the
        // transcript (and before G's layout, which places U at 2^(d_U + 3) bits).
        // The capacities are the 8-rounded maxima s_U, s_T of Jolt's layout (J5.3, J14.4 D1), not the raw maxima: a raw
        // maximum need not be a multiple of 8 (security review D, V3).
        let regions = crate::zkvm::prover::params::RegionSizes::of(&key.config);
        if let Some(d) = s.d_u {
            let s_u = regions.s_u;
            if s_u == 0 || !s_u.is_power_of_two() || d < 3 || u32::from(d) > s_u.trailing_zeros() {
                return Err(refuse("S7", format!("d_U = {d} with s_U = {s_u} (J7.2: 3 <= d_U <= log2 s_U)")));
            }
        }
        let not_admitted = |e: PcsError| refuse("J14.4", e.to_string());
        let mut slots = Vec::with_capacity(3);
        let n_p = (key.mode == ProgramMode::Committed).then_some(key.n_p);
        if let Some(n_p) = n_p {
            let c = committed_log::<B>(PROGRAM, Role::Program, Lifetime::Preprocessed, n_p).map_err(not_admitted)?;
            slots.push(SlotSpec { id: PROGRAM, role: Role::Program, lifetime: Lifetime::Preprocessed, log_carriers: c, live_carriers: None });
        }
        let s_t = regions.s_t;
        let n_t = match s.trusted_advice {
            Some(_) if s_t == 0 || !s_t.is_power_of_two() => {
                return Err(refuse("J7.3", format!("C_T present with s_T = {s_t} (J7.3: s_T > 0, a power of two)")));
            }
            Some(_) => Some((8 * s_t).trailing_zeros()),
            None => None,
        };
        if let Some(n_t) = n_t {
            let c = committed_log::<B>(TRUSTED, Role::TrustedAdvice, Lifetime::Trusted, n_t).map_err(not_admitted)?;
            slots.push(SlotSpec { id: TRUSTED, role: Role::TrustedAdvice, lifetime: Lifetime::Trusted, log_carriers: c, live_carriers: None });
        }
        // The ML-DSA lane's W (specs/nullstar/mldsa.md V12.5) is G's component W: 2^(CALL_LOG + b) bits.
        let n_w = params.mldsa.map(|l| l.set.n_w(l.b as usize));
        let mut g = GLayout::new(params.n, params.l, params.lp, params.l_g, log_w_hi(key.w_f + 1), s.d_u, n_w);
        if let Some(block) = params.mldsa.and_then(|lane| lane.shared_block()) {
            g.share(block).ok_or_else(|| refuse("V12", "trace columns exceed the reserved subcube".into()))?;
        }
        let n_g = u32::try_from(g.n_g).map_err(|_| refuse("J14.4", format!("n_G = {}", g.n_g)))?;
        let c = committed_log::<B>(TRACE, Role::Trace, Lifetime::Proof, n_g).map_err(not_admitted)?;
        slots.push(SlotSpec { id: TRACE, role: Role::Trace, lifetime: Lifetime::Proof, log_carriers: c, live_carriers: None });
        let pcs = Layout::new(slots).map_err(not_admitted)?;
        // The whole layout too: a backend may admit each slot alone and not their combination.
        B::params(&pcs).map_err(not_admitted)?;
        Ok(SlotLayout { pcs, g, n_p, n_t })
    }
}

/// J10.4's PCS claim of a slot from its Mosaic's (r_S, v_S) over its logical n_S variables, raised to the committed
/// 2^log_carriers carriers by zero padding: the point is r_S, then zeros for the bit variables S lacks (n_S < 7: the
/// smallest trusted advice, 64 bits, has 6) and for the carrier variables above its logical size; the value is v_S
/// (S~′(r_S ‖ 0…0) = S~(r_S) exactly). The J1-owner request "the raised claim helper".
/// `None` when the slot's logical size is above its committed carriers (n_S > 7 + log_carriers: a layout that
/// [`committed_log`] did not make).
pub fn raised_claim(slot: SlotId, r_s: &[crate::protocol::K], v_s: crate::protocol::K, log_carriers: u32) -> Option<crate::pcs::BitClaim> {
    let committed_vars = 7 + log_carriers as usize;
    if r_s.len() > committed_vars {
        return None;
    }
    let mut point = r_s.to_vec();
    point.resize(committed_vars, crate::protocol::zero());
    Some(crate::pcs::BitClaim { slot, point, value: v_s })
}

/// The slots part of [`crate::zkvm::prover::types::WitnessJ`]: P (G's packed bits) and the precommitted slots' carriers, as
/// committed (J4m extends it).
pub struct SlotWitness {
    pub words: Vec<u128>,
    pub program: Option<Vec<u128>>,
    pub trusted: Option<Vec<u128>>,
}

impl SlotWitness {
    /// The trace slot's bits P for Jolt: G packed in `g`'s order (J10.2,
    /// [`crate::subprotocols::mosaic::pack`]) from the Jolt CPU planes and increments, the M (and pair) tables, and the
    /// untrusted-advice words `u` when the statement declares d_U; the precommitted slots' carriers are their
    /// committers' (Prog, trusted string), `None` here.
    pub fn for_program(
        g: &GLayout,
        circuits: &crate::zkvm::prover::circuit::CircuitsJ,
        cpu: &crate::zkvm::prover::trace::CpuWitness,
        m: &crate::zkvm::prover::types::MWitness,
        u: Option<&[u64]>,
        w: Option<&[u64]>,
    ) -> SlotWitness {
        Self::from_rows(g, circuits, cpu, m, u, w.map(crate::subprotocols::mosaic::packing::Rows::Flat))
    }

    pub(crate) fn from_rows(
        g: &GLayout,
        circuits: &crate::zkvm::prover::circuit::CircuitsJ,
        cpu: &crate::zkvm::prover::trace::CpuWitness,
        m: &crate::zkvm::prover::types::MWitness,
        u: Option<&[u64]>,
        w: Option<crate::subprotocols::mosaic::packing::Rows<'_>>,
    ) -> SlotWitness {
        let pairs = m.pair.as_ref().map(|p| p.planes);
        let words = crate::subprotocols::mosaic::packing::pack_rows(
            g,
            &circuits.cpu,
            &cpu.planes(),
            &cpu.trace.inc_reg.read(),
            &cpu.trace.inc_ram.read(),
            &circuits.m,
            m.mplanes,
            pairs,
            u,
            w,
        );
        SlotWitness { words, program: None, trusted: None }
    }
}

pub use nullstar_pcs::{precommit, PrecommitmentCache};

#[cfg(all(test, feature = "pcs-whir"))]
mod tests {
    use super::*;
    use crate::zkvm::jolt_eei::layout::MemConfig;
    use crate::subprotocols::mtable::NO_TABLE;

    fn key(mode: ProgramMode, n_p: u32, w_f: u32, s_t: u64) -> ProgramKey {
        let config = MemConfig {
            max_input_size: 4096,
            max_trusted_advice_size: s_t,
            max_untrusted_advice_size: 4096,
            max_output_size: 4096,
            stack_size: 4096,
            heap_size: 4096,
            program_size: 4096,
        };
        ProgramKey {
            gates: Default::default(),
            mode,
            image_digest: None,
            program_commitment: None,
            text_start: 0x8000_0000,
            text_end: 0x8000_1000,
            entry: 0x8000_0000,
            config,
            n_max: 20,
            w_f,
            j_g: 0,
            r_pool: 0,
            n_p,
            ops: 0,
            mldsa: None,
        }
    }

    fn params(n: usize, backend: Backend) -> ProofParams {
        ProofParams { n, l_ram: 20, l: NO_TABLE, lp: NO_TABLE, l_g: NO_TABLE, bitz: crate::subprotocols::bitz::Profile::SHIPPED, a_mode: 1, backend, mldsa: None }
    }

    fn statement(c_t: bool, d_u: Option<u8>) -> JoltStatement {
        JoltStatement { inputs: Vec::new(), outputs: Vec::new(), panic: false, trusted_advice: c_t.then_some([7; 32]), d_u }
    }

    /// Security review D, V3: the advice capacities are Jolt's 8-rounded s_U and s_T (J5.3, J14.4 D1), not the raw
    /// maxima. Before the fix, a raw untrusted maximum of 4 (s_U = 8) refused d_U = 3, and a raw trusted maximum of 9
    /// (s_T = 16) refused C_T.
    #[test]
    fn advice_capacities_are_rounded() {
        let mut k = key(ProgramMode::Full, 0, 9, 9);
        k.config.max_untrusted_advice_size = 4;
        let backend = Backend::of(<crate::pcs::hash::DefaultHash as Pcs>::ID);
        let layout = SlotLayout::for_program::<crate::pcs::hash::DefaultHash>(&k, &params(20, backend), &statement(true, Some(3))).unwrap();
        assert_eq!(layout.n_t, Some(7), "s_T = 16 bytes: 2^7 bits");
        assert!(SlotLayout::for_program::<crate::pcs::hash::DefaultHash>(&k, &params(20, backend), &statement(false, Some(4))).is_err(), "d_U above log2 s_U = 3");
    }
}
