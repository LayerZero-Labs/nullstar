// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linked mode for either parameter set (specs/nullstar/mldsa.md V12, V13): what the zkVM sees of the ML-DSA lane.
//!
//! The verifier states the lane as a [`Lane`] (parameter set and b) in `JoltStatement::mldsa`; the proof's parameter
//! set carries the same value. Everything set-specific (circuit, layout, record size, labels) lives in the set's
//! instance ([`super::v44`], [`super::v87`]); this module only dispatches, and holds the types both instances share.

use nullstar_transcript::{Error, Result, K};
use nullstar_keccak::keccak_gkr::Chi;

// The smaller group has 64 slots per call. Eight calls fill one 512-state block.
pub(crate) fn use_rmfe(chi: Chi, b: usize) -> bool {
    chi == Chi::Paired && b >= 3
}

pub(crate) fn reduction_suffix(chi: Chi, b: usize) -> &'static [u8] {
    if use_rmfe(chi, b) {
        b"/rmfe16-depth24-v1"
    } else if chi == Chi::Paired {
        b"/paired-chi-v1"
    } else {
        b""
    }
}

/// An ML-DSA parameter set (FIPS 204 Table 1) the lane implements, in one of its two message variants (V17): the
/// default, where the guest hashes each message at its own length, or the fixed-length variant, where the lane hashes a
/// 512-byte message into μ itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Set {
    Mldsa44,
    Mldsa87,
    /// ML-DSA-44 with 512-byte messages hashed in the lane.
    Mldsa44Msg,
    /// ML-DSA-87 with 512-byte messages hashed in the lane.
    Mldsa87Msg,
}

/// `$e` with `$v` the set's instance module.
macro_rules! of_set {
    ($set:expr, $v:ident => $e:expr) => {
        match $set {
            Set::Mldsa44 => { #[allow(unused_imports)] use super::v44 as $v; $e }
            Set::Mldsa87 => { #[allow(unused_imports)] use super::v87 as $v; $e }
            Set::Mldsa44Msg => { #[allow(unused_imports)] use super::v44m as $v; $e }
            Set::Mldsa87Msg => { #[allow(unused_imports)] use super::v87m as $v; $e }
        }
    };
}

impl Set {
    /// Every set and variant.
    pub const ALL: [Set; 4] = [Set::Mldsa44, Set::Mldsa87, Set::Mldsa44Msg, Set::Mldsa87Msg];

    /// The FIPS 204 parameter set's byte in the statement and parameter-set digests: 44 or 87.
    pub fn id(self) -> u8 {
        of_set!(self, v => v::params::SET_ID)
    }

    /// The bytes of the message the lane hashes into μ (V17): 0 in the default variant.
    pub fn message_bytes(self) -> usize {
        of_set!(self, v => v::params::MSG_BYTES)
    }

    /// The default variant of FIPS set `id`.
    pub fn from_id(id: u8) -> Option<Set> {
        Set::from_parts(id, 0)
    }

    /// The set of FIPS id `id` with `message_bytes` hashed in the lane (0: the default variant).
    pub fn from_parts(id: u8, message_bytes: usize) -> Option<Set> {
        Set::ALL.into_iter().find(|s| s.id() == id && s.message_bytes() == message_bytes)
    }

    /// log₂ of the bits per call in W.
    pub fn call_log(self) -> usize {
        of_set!(self, v => v::f2::CALL_LOG)
    }

    /// log₂ of the bits of one record (the statement region).
    pub fn record_log(self) -> usize {
        of_set!(self, v => v::f2::STMT_LOG)
    }

    /// Bytes per record of trusted advice.
    pub fn record_bytes(self) -> usize {
        1 << (self.record_log() - 3)
    }

    /// The most calls a proof takes, log₂ (BitZ's prime-stream analysis).
    pub fn b_max(self) -> usize {
        of_set!(self, v => v::prime::B_MAX)
    }

    /// W's logical size n_W for 2^b calls.
    pub fn n_w(self, b: usize) -> usize {
        self.call_log() + b
    }

    /// The statement byte offsets (pk, σ, μ, out) and the pk and σ lengths: (STMT_PK, STMT_SIG, STMT_MU, STMT_OUT,
    /// PK_BYTES, SIG_BYTES).
    pub fn record_layout(self) -> [usize; 6] {
        of_set!(self, v => [v::f2::STMT_PK, v::f2::STMT_SIG, v::f2::STMT_MU, v::f2::STMT_OUT, v::params::PK_BYTES, v::params::SIG_BYTES])
    }
}

impl std::fmt::Display for Set {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.message_bytes() {
            0 => write!(f, "ML-DSA-{}", self.id()),
            m => write!(f, "ML-DSA-{} ({m}-byte messages in the lane)", self.id()),
        }
    }
}

/// The lane as the verifier states it: the parameter set and b (2^b records).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lane {
    pub set: Set,
    pub b: u8,
    /// Experimental placement chosen by the program, never the proof.
    pub shared_trace: bool,
    /// BitZ's r₁ for the prime lane, chosen by the program, never the proof. `None` is the shipped profile
    /// (`bitz::Profile::SHIPPED`); [`Lane::with_bitz_r1`] maps the shipped value to `None`, so one choice has one
    /// identity.
    pub bitz_r1: Option<u8>,
}

impl Lane {
    pub fn new(set: Set, b: u8) -> Self {
        Lane { set, b, shared_trace: false, bitz_r1: None }
    }

    /// The lane with BitZ's r₁ = `r1` in the prime lane. Refuses an r₁ outside `bitz::Profile::R1_RANGE`.
    pub fn with_bitz_r1(mut self, r1: u8) -> Result<Self> {
        use nullstar_bitz::Profile;
        Profile { r1: r1 as usize }.check()?;
        self.bitz_r1 = (r1 as usize != Profile::SHIPPED.r1).then_some(r1);
        Ok(self)
    }

    /// BitZ's r₁ in the prime lane.
    pub fn r1(self) -> usize {
        self.bitz_r1.map_or(nullstar_bitz::Profile::SHIPPED.r1, usize::from)
    }

    pub fn with_shared_trace(mut self) -> Self {
        self.shared_trace = true;
        self
    }

    /// A free aligned block strictly between the Boolean scratch and the
    /// filter's accepted column. Tests check every canonical matrix entry.
    pub fn shared_block(self) -> Option<nullstar_circuit::columns::SharedBlock> {
        use nullstar_circuit::columns::{Component, SharedBlock};
        let (block_log, index) = match self.set {
            Set::Mldsa44 | Set::Mldsa44Msg => (18, 6),
            Set::Mldsa87 | Set::Mldsa87Msg => (16, 60),
        };
        self.shared_trace.then(|| SharedBlock { owner: Component::W, row_log: self.set.call_log(), block_log, index })
    }

    fn chi(self) -> Chi {
        if self.set == Set::Mldsa87Msg && !self.shared_trace { Chi::Paired } else { Chi::Ordinary }
    }

    /// The bytes after the digest tag: the set's id, then b, then (only in the fixed-length variant, V17) the message
    /// length as u16 LE. The layout or paired reduction suffix follows the length.
    pub fn digest_bytes(self) -> Vec<u8> {
        let mut v = vec![self.set.id(), self.b];
        if self.set.message_bytes() > 0 {
            v.extend_from_slice(&(self.set.message_bytes() as u16).to_le_bytes());
        }
        v.extend_from_slice(reduction_suffix(self.chi(), self.b as usize));
        if self.shared_trace {
            v.extend_from_slice(b"/shared-v1");
        }
        if let Some(r1) = self.bitz_r1 {
            v.extend_from_slice(b"/bitz-r1-v1");
            v.push(r1);
        }
        v
    }
}

/// An evaluation claim on an advice polynomial at its low coordinates: the full point is `point` then zeros up to the
/// polynomial's variable count ([`Claim::lifted`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub point: Vec<K>,
    pub value: K,
}

impl Claim {
    /// The point over `n` variables (low first), zero above `point`: the claim on the first 2^point.len() bits.
    pub fn lifted(&self, n: usize) -> Result<Vec<K>> {
        if self.point.len() > n {
            return Err(Error::Reject("mldsa link: the advice is smaller than the batch"));
        }
        let mut p = self.point.clone();
        p.resize(n, nullstar_transcript::zero());
        Ok(p)
    }
}

/// The claims linked mode leaves to the main proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claims {
    /// W̃(p) = v over W's n_W = CALL_LOG + b variables: the F2 lane's, the prime lane's, the Keccak GKR's output and
    /// input claims, then the statement region at ρ and at (y_out, ρ_c).
    pub w: Vec<Claim>,
    /// T̃(ρ_y, ρ_c, 0, …): STMT_LOG + b coordinates.
    pub trusted: Claim,
    /// Ũ(ρ_ν, ρ_c, 0, …) = eq(ρ_ν, 0)·o: 6 + b coordinates.
    pub untrusted: Claim,
}

/// Phase times of a proof (seconds) and its size.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub commit: f64,
    pub f2: f64,
    pub keccak: f64,
    pub prime: f64,
    pub open: f64,
    pub proof_bytes: usize,
}

/// The lane's proof: its NARG string (the frame's ML-DSA section), the claims for the main proof, the digest δ_V and
/// the phase times.
pub struct LaneProof {
    pub narg: Vec<u8>,
    pub claims: Claims,
    pub digest: Vec<K>,
    pub report: Report,
}

/// What the zkVM verifier knows of linked mode (its public input, never from the proof): the [`Lane`]. The circuit is
/// the set's canonical one, never the caller's. W is G's component W, so the lane itself needs no backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanePublic {
    pub lane: Lane,
}

/// The prover's part: the 2^b calls of T (verdicts set) and their witness, in the set's instance.
pub enum LaneWitness {
    V44(super::v44::link::LaneWitness),
    V87(super::v87::link::LaneWitness),
    V44Msg(super::v44m::link::LaneWitness),
    V87Msg(super::v87m::link::LaneWitness),
}

/// `$e` with `$w` the witness of whichever instance.
macro_rules! of_witness {
    ($wit:expr, $v:ident, $w:ident => $e:expr) => {
        match $wit {
            LaneWitness::V44($w) => { #[allow(unused_imports)] use super::v44 as $v; $e }
            LaneWitness::V87($w) => { #[allow(unused_imports)] use super::v87 as $v; $e }
            LaneWitness::V44Msg($w) => { #[allow(unused_imports)] use super::v44m as $v; $e }
            LaneWitness::V87Msg($w) => { #[allow(unused_imports)] use super::v87m as $v; $e }
        }
    };
}

impl LaneWitness {
    /// The witness of trusted advice `t`'s first 2^b records under `set`.
    pub fn from_advice(set: Set, t: &[u8], b: usize) -> Result<Self> {
        Ok(match set {
            Set::Mldsa44 => LaneWitness::V44(super::v44::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa87 => LaneWitness::V87(super::v87::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa44Msg => LaneWitness::V44Msg(super::v44m::link::LaneWitness::from_advice(t, b)?),
            Set::Mldsa87Msg => LaneWitness::V87Msg(super::v87m::link::LaneWitness::from_advice(t, b)?),
        })
    }

    pub fn set(&self) -> Set {
        match self {
            LaneWitness::V44(_) => Set::Mldsa44,
            LaneWitness::V87(_) => Set::Mldsa87,
            LaneWitness::V44Msg(_) => Set::Mldsa44Msg,
            LaneWitness::V87Msg(_) => Set::Mldsa87Msg,
        }
    }

    /// The untrusted advice the guest reads: word j = out_j.
    pub fn verdict_words(&self) -> Vec<u8> {
        of_witness!(self, v, w => v::link::verdict_words(&w.calls))
    }

    /// W's words: the calls' bit vectors, call after call (G's component W).
    pub fn w_words(&self) -> Vec<u64> {
        of_witness!(self, _v, w => w.bits.concat())
    }

    pub fn rows_mut(&mut self) -> &mut [Vec<u64>] {
        of_witness!(self, _v, w => &mut w.bits)
    }

    /// The verdicts, one per record.
    pub fn verdicts(&self) -> Vec<bool> {
        of_witness!(self, _v, w => w.calls.iter().map(|c| c.out).collect())
    }
}

impl LanePublic {
    pub fn new(set: Set, b: usize) -> Self {
        assert!(b <= u8::MAX as usize);
        LanePublic { lane: Lane::new(set, b as u8) }
    }

    pub fn set(&self) -> Set {
        self.lane.set
    }

    pub fn b(&self) -> usize {
        self.lane.b as usize
    }

    /// The lane from σ_V on its own transcript, up to its digest δ_V.
    pub fn prove(&self, wit: &LaneWitness, seed: &[u8; 64]) -> Result<LaneProof> {
        if wit.set() != self.lane.set {
            return Err(Error::Witness("mldsa link: the witness is of another parameter set"));
        }
        of_witness!(wit, v, w => v::link::prove_lane_with_chi(self.b(), self.lane.r1(), w, seed, self.lane.chi()))
    }

    /// A compact V17 witness retains the prime words and the calls. Its
    /// Boolean rows are read from the same trace that the PCS commits.
    pub fn prove_with_trace(
        &self, wit: &LaneWitness, seed: &[u8; 64], layout: &nullstar_circuit::columns::GLayout, g: &[u128],
    ) -> Result<LaneProof> {
        use nullstar_circuit::columns::Component;
        let LaneWitness::V87Msg(w) = wit else { return self.prove(wit, seed) };
        if !w.bits.is_empty() {
            return self.prove(wit, seed);
        }
        let invalid = || Error::Witness("mldsa link: missing or invalid packed V17 rows");
        if self.set() != Set::Mldsa87Msg || self.lane.shared_trace || self.b() > self.set().b_max() {
            return Err(invalid());
        }
        let &(_, base, size) = layout.regions().iter().find(|r| r.0 == Component::W).ok_or_else(invalid)?;
        if base % 128 != 0 || size != self.set().n_w(self.b()) {
            return Err(invalid());
        }
        let packed = g.get(base / 128..base / 128 + (1 << (size - 7))).ok_or_else(invalid)?;
        // Packing puts the lower word first. Only little-endian producers
        // drop the original rows. u128 has at least u64 alignment, every
        // bit pattern is valid, and the view borrows the immutable trace.
        #[cfg(target_endian = "little")]
        {
            // SAFETY: the cast preserves the allocation, byte size and lifetime.
            let (prefix, words, suffix) = unsafe { packed.align_to::<u64>() };
            if !prefix.is_empty() || !suffix.is_empty() {
                return Err(invalid());
            }
            let rows: Vec<_> = words.chunks_exact(1 << (self.set().call_log() - 6)).collect();
            super::v87m::link::prove_lane_rows(self.b(), self.lane.r1(), w, &rows, seed, self.lane.chi())
        }
        #[cfg(target_endian = "big")]
        {
            let _ = packed;
            Err(invalid())
        }
    }

    /// The verifier's side of [`LanePublic::prove`] over the lane's NARG string, which must end at the digest: the
    /// claims and δ_V.
    pub fn verify(&self, seed: &[u8; 64], narg: &[u8]) -> Result<(Claims, Vec<K>)> {
        of_set!(self.lane.set, v => v::link::verify_lane_with_chi(self.b(), self.lane.r1(), seed, narg, self.lane.chi()))
    }
}

#[cfg(test)]
#[test]
fn only_v17_87_selects_paired_chi() {
    for set in Set::ALL {
        let lane = Lane::new(set, 11);
        let paired = set == Set::Mldsa87Msg;
        assert_eq!(lane.chi() == Chi::Paired, paired);
        assert_eq!(lane.digest_bytes().ends_with(b"/rmfe16-depth24-v1"), paired);
        assert!(!lane.digest_bytes().ends_with(b"/paired-chi-v1"));
        assert_eq!(Lane::new(set, 2).digest_bytes().ends_with(b"/paired-chi-v1"), paired);
        assert!(!lane.with_shared_trace().digest_bytes().ends_with(b"/rmfe16-depth24-v1"));
        assert_eq!(lane.with_shared_trace().chi(), Chi::Ordinary);
    }
}

#[cfg(test)]
#[test]
fn shared_trace_is_outside_all_canonical_relations() {
    for set in Set::ALL {
        let lane = Lane::new(set, 7);
        let shared = lane.with_shared_trace();
        assert_ne!(lane.digest_bytes(), shared.digest_bytes());
        let block = shared.shared_block().unwrap();
        let free = (block.index << block.block_log)..((block.index + 1) << block.block_log);
        of_set!(set, v => {
            // Prime, Keccak, statement, acc and rank are accessed by separate subprotocols.
            assert!(free.start >= v::f2::F2_REST_BASE && free.end <= v::f2::ACC_BASE);
            let (circuit, layout) = v::circuit::build();
            assert!(layout.f2.iter().all(|r| r.end <= free.start));
            for row in circuit.rows {
                for form in [row.a, row.b, row.c] {
                    assert!(form.bits.iter().all(|&i| !free.contains(&(i as usize))));
                }
            }
        });
    }
}

#[cfg(test)]
#[test]
fn bitz_r1_is_the_programs_and_has_one_identity() {
    use nullstar_bitz::Profile;
    for set in Set::ALL {
        let lane = Lane::new(set, 3);
        assert_eq!(lane.r1(), Profile::SHIPPED.r1);
        // The shipped value is the default: same lane, same identity.
        assert_eq!(lane.with_bitz_r1(Profile::SHIPPED.r1 as u8).unwrap(), lane);
        let mut seen = vec![lane.digest_bytes()];
        for r1 in Profile::R1_RANGE.filter(|&r| r != Profile::SHIPPED.r1) {
            let chosen = lane.with_bitz_r1(r1 as u8).unwrap();
            assert_eq!(chosen.r1(), r1);
            let id = chosen.digest_bytes();
            assert!(!seen.contains(&id), "r1 = {r1} shares an identity");
            seen.push(id);
            assert_ne!(chosen.with_shared_trace().digest_bytes(), chosen.digest_bytes());
        }
        for r1 in [0u8, 11, 21, 255] {
            assert!(lane.with_bitz_r1(r1).is_err(), "r1 = {r1} is outside the admitted range");
        }
    }
}
