// SPDX-License-Identifier: MIT OR Apache-2.0
//! The prime lane (specs/nullstar/mldsa.md V4.2, V5): the mod-q arithmetic of every call as exact integer relations
//! on committed bits, proved over F_p and handed to BitZ as one linear claim on the same bit matrix W.
//!
//! **Words.** Each call owns 2^[`LOG_LOCAL`] bits of W (the BitZ rows); the calls are the columns. The [`Layout`]
//! places fixed-width unsigned words in a call's bits (word n of group g at bits base_g + n·width_g, little-endian).
//! Signed quantities are offset so every word is a natural number.
//!
//! **Relations.** For every call:
//! - *zerocheck rows* (i < 4 polynomials, s < 256 slots), degree 2:
//!   - pointwise: ŵ_is − Σ_j Â_ijs·ẑ_js + ĉ_s·t̂1_is − q·(G_is − 2^26) = 0;
//!   - Decompose: w_is − 2γ₂·u_is − r0_is + (γ₂ − 1) = 0;
//! - *linear families*, each X_pk − c_k − Σ_m M_km·Y_pm + q·(F_pk − 1) = 0 with public M (entries in [0, q)):
//!   ẑ = NTT(γ₁ − ze), ĉ = NTT(c⁺ − c⁻), t̂1 = NTT(2^d·t1), w = NTT⁻¹(ŵ).
//!
//! The compact aggregate substitutes forward transforms of z, c and the decomposed w directly into the
//! pointwise equation. See compact for the single quotient and the transposed linear claim.
//!
//! Every relation's integer range is below p/2 ([`ranges_fit`]), so a relation holds over Z iff it holds mod p.
//! The comparisons against constants (w < q, r0 < 2γ₂, u ≤ 44, ‖z‖∞) and UseHint's logic are the F2 lane's.
//!
//! **Protocol.** After W is bound (its commitment is the statement):
//! 1. zerocheck over the 2^(10+b) rows (low variables: slot, polynomial, then call): one β ‖ τ site, 10 + b cubic
//!    rounds, then the 15 input values at r = (r_loc ‖ r_call);
//! 2. one site draws τ_lin ∈ F_p^10 (slot and polynomial) and ρ (one per zerocheck input and per linear family);
//! 3. the inputs' claims and the linear families at eq(τ_lin, ·) ⊗ eq(r_call, ·) combine into
//!    Σ_{b,c} u1[b]·eq(r_call, c)·W(b, c) = µ: BitZ's rank-one claim, rows = local bits, columns = calls;
//! 4. BitZ Round 1 on W ([`nullstar_bitz`], unchanged) returns one claim on W's multilinear extension
//!    over K, which the caller opens with W's commitment.
//!
//! Sharing r_call between the zerocheck and the linear families is what keeps the claim rank-one, hence one BitZ
//! instance and one κ₀ for the whole batch. The call rounds' challenges also serve the linear families'
//! Schwartz–Zippel term (degree 1 per variable), so those rounds are priced at loss 4 (`g_round`).
//!
//! **Reshape.** Before BitZ, [`super::reshape`] reduces the rank-one claim to one evaluation W~_p(r* ‖ r_call), so
//! BitZ takes the protocol's t rule over the flat index (bit x of call c at x + 2^19·c) instead of t = 19.
//!
//! **Binding.** The caller passes W's commitment; [`bind`] absorbs it with the shape before any challenge.

use super::params::*;
use super::super::{arithmetic, fused, lookup, FoldMode};
use super::PUBLIC_INPUTS;
#[path = "prime/compact.rs"]
mod compact;
use super::reference::{intt, modq, ntt, Trace};
use nullstar_transcript::{Error, FpProver, FpVerifier, Labeled, Result, VerifierTr};
use nullstar_transcript::pow::ParGrind;
use nullstar_bitz as bitz;
use nullstar_field::prime::{canon, eq_eval, eq_table, fp, grind_bits_fp, inv, one, zero, Fp};
use rayon::prelude::*;

/// log₂ of the prime region per call.
pub const LOG_LOCAL: usize = super::params::PRIME_LOG;
const _: () = assert!(!PUBLIC_INPUTS || (LOG_LOCAL == 13 && SET_ID == 44 && K == L));
/// log₂ of the zerocheck rows per call (K polynomials × 256 slots: 10 for ML-DSA-44, 11 for ML-DSA-87).
pub const LOG_ROWS: usize = (K * N).trailing_zeros() as usize;
const _: () = assert!((K * N).is_power_of_two());
/// log₂ N: the slot coordinates, below the polynomial's.
const LOG_N: usize = N.trailing_zeros() as usize;
/// The lane's label.
pub const LABEL: &[u8] = super::params::PRIME_LABEL;
/// Offset binary, with enough room for the unreduced NTT products in compact mode.
const G_BITS: usize = if PUBLIC_INPUTS { compact::QUOTIENT_BITS } else { 27 };
pub const G_OFF: u64 = 1 << (G_BITS - 1);

/// Word groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Grp {
    /// z encodings γ₁ − z, [j·256 + m].
    Ze,
    /// t1, [i·256 + m].
    T1,
    /// c⁺ and c⁻ (c = c⁺ − c⁻), [m].
    Cp,
    Cn,
    /// Â, [(i·4 + j)·256 + k].
    Ah,
    /// ẑ [j·256 + k], ĉ [k], t̂1 = NTT(2^d·t1) [i·256 + k], ŵ [i·256 + k], w [i·256 + m].
    Zh,
    Ch,
    Th,
    Wh,
    W,
    /// The linear families' quotients F (offset by 1).
    Fz,
    Fc,
    Ft,
    Fw,
    /// The pointwise quotient G (offset by G_OFF), [i·256 + k].
    G,
    /// Decompose: u [i·256 + m] and r0 + γ₂ − 1 [i·256 + m].
    U,
    R0,
    Positive,
}

pub const GROUPS: usize = 18;
const ALL: [Grp; GROUPS] =
    [Grp::Ze, Grp::T1, Grp::Cp, Grp::Cn, Grp::Ah, Grp::Zh, Grp::Ch, Grp::Th, Grp::Wh, Grp::W, Grp::Fz, Grp::Fc, Grp::Ft, Grp::Fw, Grp::G, Grp::U, Grp::R0, Grp::Positive];

/// (count, width) of every group, in [`Grp`] order. The F widths are the linear families' quotient widths
/// ([`Family::f_width`]).
const SHAPE: [(usize, usize); GROUPS] = [
    (L * N, Z_BITS),
    (K * N, 10),
    (N, 1),
    (N, 1),
    (K * L * N, 23),
    (L * N, 23),
    (N, 23),
    (K * N, 23),
    (K * N, 23),
    (K * N, 23),
    (L * N, Z_BITS + 9),
    (N, 1 + 9 + 1),
    (K * N, 10 + 9),
    (K * N, 23 + 9),
    (K * N, G_BITS),
    (K * N, U_BITS),
    (K * N, R0_BITS),
    (if PUBLIC_INPUTS { K * N } else { 0 }, 1),
];

// Public matrix and transformed key are evaluated directly by the verifier.
// The t1 transform and its quotient are then unnecessary.
fn committed(g: Grp) -> bool {
    if PUBLIC_INPUTS {
        matches!(g, Grp::Cp | Grp::Cn | Grp::U | Grp::Positive)
    } else {
        g != Grp::Positive
    }
}

/// Where each group lives in a call's bits.
#[derive(Clone, Debug)]
pub struct Layout {
    pub base: [usize; GROUPS],
    pub used: usize,
}

impl Layout {
    pub fn new() -> Self {
        let mut base = [0; GROUPS];
        let mut at = 0;
        for (g, &(n, w)) in SHAPE.iter().enumerate() {
            base[g] = at;
            if committed(ALL[g]) {
                at += n * w;
            }
        }
        assert!(at <= 1 << LOG_LOCAL, "the prime lane's words exceed 2^{LOG_LOCAL} bits");
        Layout { base, used: at }
    }
    pub fn width(g: Grp) -> usize {
        SHAPE[g as usize].1
    }
    pub fn count(g: Grp) -> usize {
        SHAPE[g as usize].0
    }
    /// First bit of word n of group g.
    pub fn bit(&self, g: Grp, n: usize) -> usize {
        debug_assert!(committed(g));
        self.base[g as usize] + n * Self::width(g)
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self::new()
    }
}

/// One call's words, per group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Words(pub Vec<Vec<u64>>);

impl Words {
    pub fn get(&self, g: Grp) -> &[u64] {
        &self.0[g as usize]
    }
    pub fn get_mut(&mut self, g: Grp) -> &mut Vec<u64> {
        &mut self.0[g as usize]
    }
    pub(super) fn range_pair(&self, i: usize) -> [u32; 2] {
        [(self.get(Grp::Ze)[i] - BETA as u64 - 1) as u32,
         (self.get(Grp::R0)[i] & ((1 << (R0_BITS-1))-1)) as u32]
    }
    /// The call's 2^LOG_LOCAL bits as u64 words (bit b of the call at word b/64, bit b%64).
    pub fn bits(&self, lay: &Layout) -> Vec<u64> {
        let mut out = vec![0u64; (1 << LOG_LOCAL) / 64];
        for g in ALL {
            if !committed(g) { continue; }
            let w = Layout::width(g);
            for (n, &v) in self.get(g).iter().enumerate() {
                assert!(w == 64 || v >> w == 0, "word {n} of {g:?} exceeds {w} bits");
                let b = lay.bit(g, n);
                let shift = b % 64;
                out[b / 64] |= v << shift;
                if shift + w > 64 {
                    out[b / 64 + 1] |= v >> (64 - shift);
                }
            }
        }
        out
    }
}

/// The NTT as a matrix: Ω[k][m] = NTT(e_m)[k], and NTT⁻¹ likewise, canonical.
pub fn matrices() -> (Vec<[u32; N]>, Vec<[u32; N]>) {
    let mut fwd = vec![[0u32; N]; N];
    let mut inv_m = vec![[0u32; N]; N];
    for m in 0..N {
        let mut e = [0u32; N];
        e[m] = 1;
        let (a, b) = (ntt(&e), intt(&e));
        for k in 0..N {
            fwd[k][m] = a[k];
            inv_m[k][m] = b[k];
        }
    }
    (fwd, inv_m)
}

/// A linear family X_pk − c_k − Σ_i Σ_m M_i[k][m]·Y_i[p, m] + q·(F_pk − 1) = 0 for p < polys, k < 256.
pub struct Family {
    pub out: Grp,
    pub inputs: Vec<(Grp, Vec<[u32; N]>)>,
    pub cst: [u32; N],
    pub f: Grp,
    pub polys: usize,
}

impl Family {
    /// The quotient's width: F ≤ 1 + (q − 1 + #inputs·256·(q − 1)·(2^w − 1))/q < #inputs·256·2^w + 2.
    pub fn f_width(&self) -> usize {
        let w = self.inputs.iter().map(|(g, _)| Layout::width(*g)).max().unwrap_or(0);
        w + 9 + self.inputs.len().next_power_of_two().trailing_zeros() as usize
    }
}

/// The four linear families, in transcript order (ẑ, ĉ, t̂1, w).
pub fn families() -> Vec<Family> {
    if PUBLIC_INPUTS { return Vec::new(); }
    let (fwd, inv_m) = matrices();
    let neg = |m: &Vec<[u32; N]>| m.iter().map(|r| r.map(|x| (Q - x) % Q)).collect::<Vec<_>>();
    let scaled = |m: &Vec<[u32; N]>, s: u32| m.iter().map(|r| r.map(|x| super::reference::mulq(x, s))).collect::<Vec<_>>();
    let gamma1_rows: [u32; N] = std::array::from_fn(|k| modq(fwd[k].iter().map(|&x| x as i64).sum::<i64>() * GAMMA1 as i64));
    let mut families = vec![
        Family { out: Grp::Zh, inputs: vec![(Grp::Ze, neg(&fwd))], cst: gamma1_rows, f: Grp::Fz, polys: L },
        Family { out: Grp::Ch, inputs: vec![(Grp::Cp, fwd.clone()), (Grp::Cn, neg(&fwd))], cst: [0; N], f: Grp::Fc, polys: 1 },
        Family { out: Grp::Th, inputs: vec![(Grp::T1, scaled(&fwd, 1 << D))], cst: [0; N], f: Grp::Ft, polys: K },
        Family { out: Grp::W, inputs: vec![(Grp::Wh, inv_m)], cst: [0; N], f: Grp::Fw, polys: K },
    ];
    families.retain(|f| committed(f.out));
    families
}

// Only the public transform matrices are cached. All inputs and all quotients
// are computed anew even when a caller submits the same key twice.
fn transforms() -> &'static [Family] {
    static MATRICES: std::sync::OnceLock<Vec<Family>> = std::sync::OnceLock::new();
    MATRICES.get_or_init(families)
}

/// The quotient F_pk + 1 of a family on given words (None if out of its width: not a valid witness).
fn family_quotients(fam: &Family, w: &Words) -> Option<Vec<u64>> {
    let mut f = Vec::with_capacity(fam.polys * N);
    // Each dot product uses 256 coefficients below 2^23 and checked
    // inputs of at most 23 bits. Even the two-input family fits in 55 bits.
    let width = fam.f_width();
    let output = w.get(fam.out);
    if fam.inputs.len() > 2 || output.iter().any(|&x| x >= 1 << 23) {
        return None;
    }
    for p in 0..fam.polys {
        let mut sums = [0u64; N];
        for (g, matrix) in &fam.inputs {
            let mut input = [0u32; N];
            for (a, &x) in input.iter_mut().zip(&w.get(*g)[p * N..][..N]) {
                if x >= 1 << 23 {
                    return None;
                }
                *a = x as u32;
            }
            for (sum, row) in sums.iter_mut().zip(matrix) {
                *sum += row.iter().zip(&input).map(|(&c, &x)| c as u64 * x as u64).sum::<u64>();
            }
        }
        for k in 0..N {
            let acc = sums[k] as i64 + fam.cst[k] as i64 - output[p * N + k] as i64;
            if acc % Q as i64 != 0 {
                return None;
            }
            let v = acc / Q as i64 + 1;
            if v < 0 || v >> width != 0 {
                return None;
            }
            f.push(v as u64);
        }
    }
    Some(f)
}

/// The honest words of one call from its reference trace.
pub fn witness(t: &Trace) -> Words {
    let mut w = Words(ALL.iter().map(|&g| {
        if PUBLIC_INPUTS && matches!(g, Grp::T1 | Grp::W | Grp::Fz | Grp::Fc | Grp::Ft | Grp::Fw) {
            Vec::new()
        } else {
            vec![0u64; Layout::count(g)]
        }
    }).collect());
    for j in 0..L {
        for m in 0..N {
            w.get_mut(Grp::Ze)[j * N + m] = t.z_enc[j][m] as u64;
            if !PUBLIC_INPUTS { w.get_mut(Grp::Zh)[j * N + m] = t.z_hat[j][m] as u64; }
        }
    }
    for m in 0..N {
        w.get_mut(Grp::Cp)[m] = (t.c[m] == 1) as u64;
        w.get_mut(Grp::Cn)[m] = (t.c[m] == -1) as u64;
        if !PUBLIC_INPUTS { w.get_mut(Grp::Ch)[m] = t.c_hat[m] as u64; }
    }
    for i in 0..K {
        for m in 0..N {
            let x = i * N + m;
            if !PUBLIC_INPUTS { w.get_mut(Grp::T1)[x] = t.t1[i][m] as u64; }
            w.get_mut(Grp::Th)[x] = t.t1_hat[i][m] as u64;
            if !PUBLIC_INPUTS { w.get_mut(Grp::Wh)[x] = t.w_hat[i][m] as u64; }
            if !PUBLIC_INPUTS { w.get_mut(Grp::W)[x] = t.w[i][m] as u64; }
            for j in 0..L {
                w.get_mut(Grp::Ah)[(i * L + j) * N + m] = t.a_hat[i][j][m] as u64;
            }
            // Decompose before FIPS 204's corner adjustment: w = 2γ₂·u + r0, r0 ∈ (−γ₂, γ₂].
            let a = 2 * GAMMA2 as i64;
            let wv = t.w[i][m] as i64;
            let mut r0 = wv % a;
            if r0 > a / 2 {
                r0 -= a;
            }
            w.get_mut(Grp::U)[x] = ((wv - r0) / a) as u64;
            let encoded = (r0 + GAMMA2 as i64 - 1) as u64;
            w.get_mut(Grp::R0)[x] = if PUBLIC_INPUTS && r0 > 0 {
                (1 << (R0_BITS - 1)) + encoded - GAMMA2 as u64
            } else { encoded };
            if PUBLIC_INPUTS {
                w.get_mut(Grp::Positive)[x] = (r0 > 0) as u64;
            }
            if PUBLIC_INPUTS { continue; }
            // Pointwise quotient.
            let mut acc: i128 = t.w_hat[i][m] as i128 + t.c_hat[m] as i128 * t.t1_hat[i][m] as i128;
            for j in 0..L {
                acc -= t.a_hat[i][j][m] as i128 * t.z_hat[j][m] as i128;
            }
            assert_eq!(acc.rem_euclid(Q as i128), 0, "pointwise relation");
            w.get_mut(Grp::G)[x] = (acc / Q as i128 + G_OFF as i128) as u64;
        }
    }
    if PUBLIC_INPUTS { compact::fill(t, &mut w); }
    for fam in transforms() {
        assert_eq!(fam.f_width(), Layout::width(fam.f), "{:?}", fam.f);
        *w.get_mut(fam.f) = family_quotients(fam, &w).expect("honest family quotients");
    }
    w
}

/// Every relation's integer range is below p/2 (V4.2 exactness), from the word widths.
pub fn ranges_fit() -> bool {
    if PUBLIC_INPUTS { return compact::ranges_fit(); }
    let wmax = |g: Grp| (1u128 << Layout::width(g)) - 1;
    let q = Q as u128;
    let pointwise = wmax(Grp::Wh) + L as u128 * wmax(Grp::Ah) * wmax(Grp::Zh) + wmax(Grp::Ch) * wmax(Grp::Th) + q * (wmax(Grp::G) + G_OFF as u128);
    let decompose = wmax(Grp::W) + 2 * GAMMA2 as u128 * wmax(Grp::U) + wmax(Grp::R0) + GAMMA2 as u128;
    let fams = families().iter().map(|f| {
        wmax(f.out) + q + f.inputs.iter().map(|(g, _)| N as u128 * (q - 1) * wmax(*g)).sum::<u128>() + q * (wmax(f.f) + 1)
    }).max().unwrap_or(0);
    let canonical = families().iter().all(|f| f.cst.iter().all(|&c| c < Q) && f.inputs.iter().all(|(_, m)| m.iter().flatten().all(|&c| c < Q)));
    let p_half = nullstar_fpcheck::P / 2;
    canonical && pointwise < p_half && decompose < p_half && fams < p_half
}

// ---------------------------------------------------------------------------------------------------------------
// The zerocheck's inputs and constraint.
// ---------------------------------------------------------------------------------------------------------------

/// Zerocheck input k on row (i, s) reads word index(i, s) of its group.
#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub g: Grp,
    /// (stride over i, stride over s, offset): word = i·si + s·ss + off.
    pub si: usize,
    pub ss: usize,
    pub off: usize,
}

/// Zerocheck columns are ŵ, Â_0..L−1, ẑ_0..L−1, ĉ, t̂1, G and, only for a separate Decompose equation, w, u, r0.
pub fn inputs() -> Vec<Input> {
    let row = |g| Input { g, si: N, ss: 1, off: 0 };
    let mut v = vec![row(Grp::Wh)];
    for j in 0..L {
        v.push(Input { g: Grp::Ah, si: L * N, ss: 1, off: j * N });
    }
    for j in 0..L {
        v.push(Input { g: Grp::Zh, si: 0, ss: 1, off: j * N });
    }
    v.push(Input { g: Grp::Ch, si: 0, ss: 1, off: 0 });
    v.extend([row(Grp::Th), row(Grp::G)]);
    if !PUBLIC_INPUTS { v.extend([row(Grp::W), row(Grp::U), row(Grp::R0)]); }
    v
}
pub const INPUTS: usize = 2 * L + if PUBLIC_INPUTS { 4 } else { 7 };
const I_WH: usize = 0;
const I_AH: usize = 1;
const I_ZH: usize = I_AH + L;
const I_CH: usize = I_ZH + L;
const I_TH: usize = I_CH + 1;
pub(super) const I_G: usize = I_TH + 1;
const I_W: usize = I_G + 1;
const I_U: usize = I_W + 1;
const I_R0: usize = I_U + 1;
const _: () = assert!(if PUBLIC_INPUTS { I_G + 1 == INPUTS } else { I_R0 + 1 == INPUTS });

/// c0 + β·c1 at input values x. Compact mode has just c0.
pub fn constraint(x: &[Fp], beta: Fp) -> Fp {
    let q = fp(Q as u64);
    let mut c0 = x[I_WH] + x[I_CH] * x[I_TH] - q * x[I_G] + q * fp(G_OFF);
    for j in 0..L {
        c0 -= x[I_AH + j] * x[I_ZH + j];
    }
    if PUBLIC_INPUTS { return c0; }
    let c1 = x[I_W] - fp(2 * GAMMA2 as u64) * x[I_U] - x[I_R0] + fp(GAMMA2 as u64 - 1);
    c0 + beta * c1
}

/// Grinding of β ‖ τ (loss ℓ + 1), of each round (loss 3 for the cubic; the call rounds 4, since their challenges
/// also serve the linear families' Schwartz–Zippel term, degree 1 per call variable), and of τ_lin ‖ ρ (loss 10 + 1).
fn g_tau(l: usize) -> u32 {
    grind_bits_fp(l as u64 + 1)
}
fn g_round(v: usize) -> u32 {
    grind_bits_fp(if v < LOG_ROWS { 3 } else { 4 })
}
fn g_lin() -> u32 {
    grind_bits_fp(LOG_ROWS as u64 + 1)
}

/// The most calls a proof takes, log₂: BitZ's prime-stream analysis covers t + s ≤ 39 (bitz.md M9′).
pub const B_MAX: usize = 39 - LOG_LOCAL;

/// Absorb the lane's label, W's commitment and the shape (b, the BitZ shape and method) before any challenge.
pub fn bind<T: Labeled + ?Sized>(tr: &mut T, commitment: &[u8], shape: Shape) -> Result<()> {
    if shape.b > B_MAX {
        return Err(Error::Reject("mldsa prime lane: more than 2^B_MAX calls"));
    }
    bitz::Profile { r1: shape.r1 }.check()?;
    let p = shape.bitz();
    let mut v = LABEL.to_vec();
    v.extend_from_slice(&(commitment.len() as u64).to_le_bytes());
    v.extend_from_slice(commitment);
    for x in [LOG_LOCAL, shape.b, shape.r1, p.t, p.s] {
        v.extend_from_slice(&(x as u64).to_le_bytes());
    }
    v.push(1);
    tr.label(&v);
    Ok(())
}

/// s(r) from s(0), s(1), s(2), s(3).
fn interp3(s: [Fp; 4], r: Fp) -> Fp {
    let (r0, r1, r2, r3) = (r, r - one(), r - fp(2), r - fp(3));
    let i6 = inv(fp(6)).unwrap_or_else(zero);
    let i2 = inv(fp(2)).unwrap_or_else(zero);
    -(s[0] * r1 * r2 * r3) * i6 + s[1] * r0 * r2 * r3 * i2 - s[2] * r0 * r1 * r3 * i2 + s[3] * r0 * r1 * r2 * i6
}

/// The public statement both parties bind, besides W's commitment: the batch size and BitZ's profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// log₂ of the number of calls.
    pub b: usize,
    /// BitZ's r₁ (`bitz::Profile`, 12..=20): the least log₂ rows of its matrix.
    pub r1: usize,
}

impl Shape {
    /// 2^b calls under the shipped profile (r₁ = 17).
    pub fn new(b: usize) -> Self {
        Shape { b, r1: bitz::Profile::SHIPPED.r1 }
    }

    /// BitZ's shape over the flat index (2^(19 + b) bits), by the profile's t rule.
    pub fn bitz(&self) -> bitz::Params {
        let log_bits = LOG_LOCAL + self.b;
        let t = bitz::Profile { r1: self.r1 }.t_for(log_bits);
        bitz::Params::new(t, log_bits - t)
    }
}

/// W as BitZ's matrix over the flat index i = x + 2^19·c (bit x of call c): 2^t rows, 2^s columns ([`Shape::bitz`]).
pub fn bit_matrix(lay: &Layout, calls: &[Words]) -> bitz::BitMatrix {
    assert!(calls.len().is_power_of_two());
    let cols: Vec<Vec<u64>> = calls.par_iter().map(|w| w.bits(lay)).collect();
    flat_matrix(&cols, Shape::new(cols.len().trailing_zeros() as usize))
}

fn flat_matrix(cols: &[Vec<u64>], shape: Shape) -> bitz::BitMatrix {
    let p = shape.bitz();
    let (t, s) = (p.t, p.s);
    let local_words = (1usize << LOG_LOCAL) / 64;
    let row_words = (1usize << t) / 64;
    let mut words = vec![0u64; (1usize << (t + s)) / 64];
    words.par_chunks_mut(1 << s).enumerate().for_each(|(w, out)| {
        for (cp, o) in out.iter_mut().enumerate() {
            let fw = w + cp * row_words;
            *o = cols[fw / local_words][fw % local_words];
        }
    });
    bitz::BitMatrix::from_words(t, s, words)
}

/// The rank-one claim's row weights u1 (one per local bit) and its target, from the zerocheck point, the input values,
/// τ_lin and ρ. Both parties run it; its cost does not depend on the number of calls.
fn combined_claim(lay: &Layout, r_loc: &[Fp], evals: &[Fp], tau_lin: &[Fp], rho: &[Fp]) -> (Vec<Fp>, Fp) {
    let add_word = |u1: &mut [Fp], g: Grp, n: usize, w: Fp| {
        let b = lay.bit(g, n);
        let mut x = w;
        for f in 0..Layout::width(g) {
            u1[b + f] += x;
            x = x + x;
        }
    };
    let mut u1 = vec![zero(); 1 << LOG_LOCAL];
    if PUBLIC_INPUTS {
        let shared = 2;
        let c = evals[shared];
        for (m, a) in eq_table(&r_loc[..LOG_N]).into_iter().enumerate() {
            add_word(&mut u1, Grp::Cp, m, a);
            add_word(&mut u1, Grp::Cn, m, -a);
        }
            // t = 2*u + positive. Both also feed the Boolean UseHint circuit.
            for (i, a) in eq_table(r_loc).into_iter().enumerate() {
                let w = a*rho[1];
                add_word(&mut u1, Grp::U, i, w+w);
                add_word(&mut u1, Grp::Positive, i, w);
            }
            return (u1, c + rho[1]*evals[shared+1]);
    }
    // Zerocheck inputs: in_k~(r_loc ‖ r_call) = Σ_c eq(r_call, c)·Σ_(i,s) eq(r_loc, (s, i))·word(c).
    let e_loc = eq_table(r_loc);
    let mut target = zero();
    for (k, inp) in inputs().iter().enumerate() {
        if !committed(inp.g) { continue; }
        target += rho[k] * evals[k];
        for i in 0..K {
            for s in 0..N {
                let n = i * inp.si + s * inp.ss + inp.off;
                add_word(&mut u1, inp.g, n, rho[k] * e_loc[s + N * i]);
            }
        }
    }
    // Linear families at eq(τ_lin, (k, p)): the bits part X + q·F − Σ M·Y, the constant −(c_k + q) to the target.
    let e_s = eq_table(&tau_lin[..LOG_N]);
    let e_p = eq_table(&tau_lin[LOG_N..LOG_ROWS]);
    let q = fp(Q as u64);
    for (fi, fam) in transforms().iter().enumerate() {
        let r = rho[INPUTS + fi];
        // v_i = M_iᵀ·eq(τ_s, ·): one matrix-vector product per input, shared by every polynomial.
        let vs: Vec<Vec<Fp>> = fam
            .inputs
            .iter()
            .map(|(_, m)| (0..N).into_par_iter().map(|mm| (0..N).fold(zero(), |acc, k| acc + e_s[k] * fp(m[k][mm] as u64))).collect())
            .collect();
        for p in 0..fam.polys {
            let wp = r * e_p[p];
            for k in 0..N {
                let w = wp * e_s[k];
                add_word(&mut u1, fam.out, p * N + k, w);
                add_word(&mut u1, fam.f, p * N + k, w * q);
                target += w * (fp(fam.cst[k] as u64) + q);
            }
            for ((g, _), v) in fam.inputs.iter().zip(&vs) {
                for (mm, &x) in v.iter().enumerate() {
                    add_word(&mut u1, *g, p * N + mm, -(wp * x));
                }
            }
        }
    }
    (u1, target)
}

/// BitZ's claim eq_p(point)·W = v over the flat index, split at t.
fn eq_claim(point: &[Fp], v: Fp, p: &bitz::Params) -> bitz::LinearClaim {
    bitz::LinearClaim {
        rows: eq_table(&point[..p.t]).into_iter().map(canon).collect(),
        cols: eq_table(&point[p.t..]).into_iter().map(canon).collect(),
        target: canon(v),
    }
}

/// Prover phase times (seconds).
#[derive(Clone, Debug, Default)]
pub struct Times {
    pub zerocheck: f64,
    pub combine: f64,
    pub reshape: f64,
    pub bitz: bitz::ProveTimes,
    pub bitz_total: f64,
    pub coefficients: f64,
    pub(super) openings: Option<arithmetic::Output>,
    pub(super) quotient: Option<(Vec<Fp>, Fp)>,
}

/// After the zerocheck: τ_lin ‖ ρ, the rank-one claim, the reshape sumcheck. Returns BitZ's claim and matrix.
pub(crate) fn tail_prove<T: ParGrind>(
    tr: &mut T,
    lay: &Layout,
    calls: &[Words],
    region: Option<&[Vec<u64>]>,
    shape: Shape,
    r: &[Fp],
    evals: &[Fp],
    times: &mut Times,
) -> Result<(bitz::LinearClaim, bitz::BitMatrix)> {
    let t0 = std::time::Instant::now();
    tr.grind(g_lin());
    let lin = tr.challenges_fp(LIN_VARS + INPUTS + transforms().len() - 1);
    let (tau_lin, rho) = split_lin(&lin);
    let (u1, target) = combined_claim(lay, &r[..LOG_ROWS], evals, &tau_lin, &rho);
    times.combine = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let r_call = &r[LOG_ROWS..];
    // W's prime region as committed: the words' bits, plus whatever else W holds there (the F2 witness may use the
    // region's free bits, `f2::Builder`), which the linear claim weighs 0 but BitZ's matrix must hold.
    let owned;
    let cols = match region {
        Some(reg) => reg,
        None => {
            owned = calls.par_iter().map(|w| w.bits(lay)).collect::<Vec<_>>();
            &owned
        }
    };
    let (wc, matrix) = rayon::join(|| super::reshape::fold_calls(cols, r_call, LOG_LOCAL), || flat_matrix(cols, shape));
    let (r_star, v) = super::reshape::prove(tr, u1, wc, target)?;
    times.reshape = t0.elapsed().as_secs_f64();
    let point: Vec<Fp> = r_star.iter().chain(r_call).copied().collect();
    Ok((eq_claim(&point, v, &shape.bitz()), matrix))
}

/// Verifier side of [`tail_prove`].
fn tail_verify<T: VerifierTr + ?Sized>(tr: &mut T, lay: &Layout, shape: Shape, r: &[Fp], evals: &[Fp]) -> Result<bitz::LinearClaim> {
    tr.check_grind(g_lin())?;
    let lin = tr.challenges_fp(LIN_VARS + INPUTS + transforms().len() - 1);
    let (tau_lin, rho) = split_lin(&lin);
    let (u1, target) = combined_claim(lay, &r[..LOG_ROWS], evals, &tau_lin, &rho);
    let r_call = &r[LOG_ROWS..];
    let (r_star, v) = super::reshape::verify(tr, &u1, target)?;
    let point: Vec<Fp> = r_star.iter().chain(r_call).copied().collect();
    Ok(eq_claim(&point, v, &shape.bitz()))
}

/// The lane's proof output: the claim on W that W's commitment must open.
pub type WClaim = bitz::BitClaim;

/// Prove the prime lane on `calls` (2^b calls' words) whose W has the given commitment.
pub fn prove<T>(tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words]) -> Result<WClaim>
where
    T: ParGrind + Labeled,
{
    prove_timed(tr, commitment, lay, calls).map(|(c, _)| c)
}

/// [`prove`] with its phase times, under the shipped profile.
pub fn prove_timed<T>(tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words]) -> Result<(WClaim, Times)>
where
    T: ParGrind + Labeled,
{
    prove_shaped(tr, commitment, lay, calls, Shape::new(calls.len().trailing_zeros() as usize))
}

/// [`prove`] for a W whose prime region (`region[c]`, call c's bits from PRIME_BASE = 0) may hold more than the
/// words: BitZ's matrix is W's region as committed.
pub fn prove_with_region<T>(tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words], region: &[Vec<u64>]) -> Result<(WClaim, Times)>
where
    T: ParGrind + Labeled,
{
    prove_shaped_in(tr, commitment, lay, calls, Some(region), Shape::new(calls.len().trailing_zeros() as usize), FoldMode::Dense)
}

/// [`prove_timed`] under a given shape (its b must be log₂ of the number of calls).
pub fn prove_shaped<T>(tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words], shape: Shape) -> Result<(WClaim, Times)>
where
    T: ParGrind + Labeled,
{
    prove_shaped_in(tr, commitment, lay, calls, None, shape, FoldMode::Dense)
}

// This file is also compiled into the linked lanes, which use prove_with_region.
#[allow(dead_code)]
pub(super) fn prove_scheduled<T: ParGrind + Labeled>(
    tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words], region: &[Vec<u64>], mode: FoldMode
) -> Result<(WClaim, Times)> {
    prove_shaped_in(tr, commitment, lay, calls, Some(region), Shape::new(calls.len().ilog2() as usize), mode)
}

fn prove_shaped_in<T>(tr: &mut T, commitment: &[u8], lay: &Layout, calls: &[Words], region: Option<&[Vec<u64>]>, shape: Shape, mode: FoldMode) -> Result<(WClaim, Times)>
where
    T: ParGrind + Labeled,
{
    assert!(region.is_none_or(|r| r.len() == calls.len()));
    assert!(calls.len() == 1 << shape.b);
    let mut times = Times::default();
    let span = nullstar_runtime::measure::span("prime.zerocheck");
    let t0 = std::time::Instant::now();
    let l = LOG_ROWS + shape.b;
    bind(tr, commitment, shape)?;
    tr.grind(g_tau(l));
    let ch = tr.challenges_fp(1 + l);
    let (beta, tau) = (ch[0], ch[1..].to_vec());

    let mut claim = zero();
    let mut prefix = one();
    let mut r = Vec::with_capacity(l);
    let mut spare = Vec::new();
    let mut rows = if mode != FoldMode::Dense && PUBLIC_INPUTS {
        let s = compact::first_round(calls, &tau)?;
        tr.send_fp(&[s[0], s[2], s[3]]);
        tr.grind(g_round(0));
        let rv = tr.challenge_fp();
        claim = interp3(s, rv);
        prefix = nullstar_field::prime::eq1(tau[0], rv);
        r.push(rv);
        compact::first_fold(calls, rv)
    } else {
        // Input tables, row x = s + 256·i + 2^LOG_ROWS·c.
        let ins = inputs();
        let mut rows = vec![[zero(); INPUTS]; 1 << l];
        rows.par_chunks_mut(1 << LOG_ROWS).zip(calls.par_iter()).for_each(|(chunk, w)| {
            for (k, inp) in ins.iter().enumerate() {
                let col = w.get(inp.g);
                for i in 0..K {
                    for s in 0..N {
                        chunk[s + N * i][k] = fp(col[i * inp.si + s * inp.ss + inp.off]);
                    }
                }
            }
        });
        rows
    };
    while r.len() < l {
        let j = r.len();
        let s = nullstar_fpcheck::quadratic::round(&rows, &tau[j..], prefix, |a, b| {
            // The linear relation and all affine terms of c0 vanish in the leading coefficient.
            let d = |k: usize| b[k] - a[k];
            let mut lead = d(I_CH) * d(I_TH);
            for k in 0..L {
                lead -= d(I_AH + k) * d(I_ZH + k);
            }
            [constraint(a, beta), constraint(b, beta), lead]
        });
        if s[0] + s[1] != claim {
            return Err(Error::Witness("mldsa prime lane: the words violate a relation"));
        }
        tr.send_fp(&[s[0], s[2], s[3]]);
        tr.grind(g_round(r.len()));
        let rv = tr.challenge_fp();
        claim = interp3(s, rv);
        prefix *= nullstar_field::prime::eq1(tau[j], rv);
        r.push(rv);
        if j == 1 && PUBLIC_INPUTS && l >= 16 && mode == FoldMode::FuseBoth {
            rows = fused::Rounds { tau: &tau, point: &mut r, prefix: &mut prefix, target: &mut claim }
                .run(tr, &mut rows, l, g_round, |x| constraint(x, beta), |a, b| {
                    let d = |k: usize| b[k] - a[k];
                    let mut lead = d(I_CH) * d(I_TH);
                    for k in 0..L {
                        lead -= d(I_AH + k) * d(I_ZH + k);
                    }
                    lead
                })?;
        } else {
            rows.par_chunks_exact(2).with_min_len(512)
                .map(|pair| std::array::from_fn(|k| pair[0][k] + rv * (pair[1][k] - pair[0][k])))
                .collect_into_vec(&mut spare);
            std::mem::swap(&mut rows, &mut spare);
        }
    }
    let evals = rows[0];
    drop(spare);
    drop(rows);
    tr.send_fp(&evals);
    if PUBLIC_INPUTS {
        times.quotient = Some((r.clone(), evals[I_G]));
    }
    times.zerocheck = t0.elapsed().as_secs_f64();
    drop(span);
    let openings = if PUBLIC_INPUTS {
        let start = std::time::Instant::now();
        let claims = compact::coefficients(&r, &evals);
        let output = {
            let fuse = mode == FoldMode::FuseBoth;
            lookup::fast::prove_scheduled(tr, claims, fuse, |i| {
                let w = &calls[i >> LOG_ROWS];
                let j = i % (K*N);
                let c = w.get(Grp::Cp)[j%N] as i8 - w.get(Grp::Cn)[j%N] as i8;
                let t = 2*w.get(Grp::U)[j] + w.get(Grp::Positive)[j];
                (w.range_pair(j), c, t)
            })?
        };
        times.coefficients = start.elapsed().as_secs_f64();
        Some(output)
    } else { None };
    let (r, evals) = match &openings {
        Some(output) => (output.point.as_slice(), output.values.as_slice()),
        None => (r.as_slice(), evals.as_slice()),
    };
    let span = nullstar_runtime::measure::span("prime.reshape");
    let (lc, bits) = tail_prove(tr, lay, calls, region, shape, r, evals, &mut times)?;
    times.openings = openings;
    let t0 = std::time::Instant::now();
    drop(span);
    let _span = nullstar_runtime::measure::span("prime.bitz");
    let (out, bt) = bitz::prove(tr, &shape.bitz(), &lc, &bits)?;
    times.bitz = bt;
    times.bitz_total = t0.elapsed().as_secs_f64();
    Ok((out, times))
}

// No independent transform tests in the compact variant. Keep the existing
// grinding budget and bind all non-public evaluations with rho at r itself.
const LIN_VARS: usize = if PUBLIC_INPUTS { 0 } else { LOG_ROWS };

fn split_lin(lin: &[Fp]) -> (Vec<Fp>, Vec<Fp>) {
    let tau_lin = lin[..LIN_VARS].to_vec();
    let mut rho = vec![one()];
    rho.extend_from_slice(&lin[LIN_VARS..]);
    (tau_lin, rho)
}

/// Verify the prime lane for 2^b calls whose W has the given commitment; returns the claim on W that the commitment
/// must open (the lane's checks never read W itself).
pub fn verify<T>(tr: &mut T, commitment: &[u8], lay: &Layout, shape: Shape) -> Result<WClaim>
where
    T: VerifierTr + Labeled,
{
    if PUBLIC_INPUTS {
        return Err(Error::Reject("aggregate requires public key evaluations"));
    }
    verify_with_inputs(tr, commitment, lay, shape, |_, _| Ok(())).map(|(w, _)| w)
}

/// The aggregate checks the uncommitted matrix and key columns at the
/// zerocheck point before reducing the remaining evaluations to BitZ.
pub(super) fn verify_with_inputs<T: VerifierTr + Labeled>(
    tr: &mut T, commitment: &[u8], lay: &Layout, shape: Shape,
    check: impl FnOnce(&[Fp], &[Fp]) -> Result<()>,
) -> Result<(WClaim, Option<arithmetic::Output>)> {
    let l = LOG_ROWS + shape.b;
    bind(tr, commitment, shape)?;
    tr.check_grind(g_tau(l))?;
    let ch = tr.challenges_fp(1 + l);
    let (beta, tau) = (ch[0], ch[1..].to_vec());
    let mut claim = zero();
    let mut r = Vec::with_capacity(l);
    for _ in 0..l {
        let m = tr.recv_fp(3)?;
        tr.check_grind(g_round(r.len()))?;
        let rv = tr.challenge_fp();
        claim = interp3([m[0], claim - m[0], m[1], m[2]], rv);
        r.push(rv);
    }
    let evals = tr.recv_fp(INPUTS)?;
    if eq_eval(&tau, &r) * constraint(&evals, beta) != claim {
        return Err(Error::Reject("mldsa prime lane: zerocheck final evaluation"));
    }
    check(&r, &evals)?;
    let (lc, digits) = if PUBLIC_INPUTS {
        let claims = compact::coefficients(&r, &evals);
        let output = lookup::fast::verify(tr, claims)?;
        let lc = tail_verify(tr, lay, shape, &output.point, &output.values)?;
        (lc, Some(output))
    } else {
        (tail_verify(tr, lay, shape, &r, &evals)?, None)
    };
    Ok((bitz::verify(tr, &shape.bitz(), &lc)?, digits))
}

#[cfg(test)]
record_tests! {
    #[path = "prime/tests.rs"]
    mod tests;
    #[path = "prime/attacks.rs"]
    mod attacks;
}
