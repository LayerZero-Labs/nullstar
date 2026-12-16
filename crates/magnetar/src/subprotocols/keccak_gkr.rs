// SPDX-License-Identifier: MIT OR Apache-2.0
//! Data-parallel Keccak-f[1600] reduction over a power of two copies.
//! The caller domain-separates and binds the layout and commitment first,
//! then authenticates BOTH returned claims against that commitment.
//!
//! **Layers.** V_0 = in, V_24 = out, V_{r+1} = round_r(V_r) on every copy x_c = (slot k, call c). Position
//! g = 64·lane + bit (g < 1600; padding positions are 0 in every V_{r+1}). Let B = ρπθ(V_r) (linear, 11 terms per
//! bit), B1(g) = B(lane x+1), B2(g) = B(lane x+2) (same row y, same bit). Then over K (characteristic 2)
//!   V_{r+1}(g, x_c) = B + B2 + B1·B2 + RC_r(g),
//! since ¬B1·B2 = B2 + B1·B2.
//!
//! **One layer** reduces a claim V_{r+1}~(z_g, z_c) = v to a claim on V_r:
//! 1. sumcheck of Σ_{g,c} eq(z, (g, c))·(B + B2 + B1·B2) = v + RC_r~(z_g) over 11 + lc variables (degree 3);
//!    the prover sends B~, B1~, B2~ at the end point (r_g, r_c) and the verifier checks eq·(b0 + b2 + b1·b2);
//! 2. α, then the sumcheck of Σ_y w(y)·V_r~(y, r_c) = b0 + α·b1 + α²·b2 over the 11 state variables (degree 2),
//!    with w(y) = Σ_g eq(r_g, g)·(L0 + α·L1 + α²·L2)(g, y), the wiring the verifier computes in O(2^11 · 11).
//!    It ends at V_r~(r_y, r_c): the next layer's claim.
//!
//! The layer sumcheck is [`zerocheck_bits`] on the bit tables (a, b, c) = (B1, B2, B + B2): the first
//! rounds run on the packed bits, then K tables of 2^(l − 5) entries, with a split eq table.
//!

use super::sumcheck::bits::{zerocheck_bits, Prover};
use crate::field::{bit_sums::BitSums, eq::eq_table_par};
use crate::protocol::{compressed_eval, eq1, grind_bits, one, zero, Error, ProverTr, Result, VerifierTr, K};
use crate::subprotocols::sumcheck::cycle::Plan;
use crate::zkvm::witness::transpose64;
use rayon::prelude::*;

pub(crate) const STATE_LOG: usize = 11;
const WORDS: usize = 32;

/// Round constants ι_r.
pub const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// ρ rotation offsets, lane index x + 5y.
pub const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// One round on the state (lane x + 5y).
#[inline]
pub fn round(a: &mut [u64; 25], rc: u64) {
    // θ
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    }
    for x in 0..5 {
        let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        for y in 0..5 {
            a[x + 5 * y] ^= d;
        }
    }
    // ρ and π: B[y, 2x + 3y] = rot(A[x, y], r[x, y])
    let mut b = [0u64; 25];
    for x in 0..5 {
        for y in 0..5 {
            b[y + 5 * ((2 * x + 3 * y) % 5)] = a[x + 5 * y].rotate_left(RHO[x + 5 * y]);
        }
    }
    // χ
    for y in 0..5 {
        for x in 0..5 {
            a[x + 5 * y] = b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
        }
    }
    // ι
    a[0] ^= rc;
}

/// Keccak-f[1600].
pub fn f1600(a: &mut [u64; 25]) {
    for &rc in &RC {
        round(a, rc);
    }
}

/// The 11 positions y of V_r that B(g) sums (g in lane X + 5Y, bit z; g < 1600).
#[cfg(test)]
fn l0(g: usize) -> [usize; 11] {
    let (lane, z) = (g / 64, g % 64);
    let (bx, by) = (lane % 5, lane / 5);
    // B[X, Y] = rot(A'[x, y], ρ[x, y]) with X = y, Y = 2x + 3y: y = X, x = 3(Y − 3X) mod 5.
    let y = bx;
    let x = (3 * ((by + 15 - 3 * bx) % 5)) % 5;
    let zp = (z + 64 - RHO[x + 5 * y] as usize % 64) % 64;
    let mut out = [0usize; 11];
    out[0] = 64 * (x + 5 * y) + zp;
    for yy in 0..5 {
        out[1 + yy] = 64 * ((x + 4) % 5 + 5 * yy) + zp;
        out[6 + yy] = 64 * ((x + 1) % 5 + 5 * yy) + (zp + 63) % 64;
    }
    out
}

/// g of lane (x + d, y), same bit.
fn shift(g: usize, d: usize) -> usize {
    let (lane, z) = (g / 64, g % 64);
    64 * ((lane % 5 + d) % 5 + 5 * (lane / 5)) + z
}

/// Apply the transpose of θ, ρ, π after combining the three χ wires.
/// Each shifted wire is just a permutation of the same 25 lanes. Scatter
/// once into the pre-rotation order, then share each column parity.
fn wiring(r_g: &[K], alpha: K) -> Vec<K> {
    let e = eq_table_par(r_g);
    let a2 = alpha * alpha;
    let mut w = vec![zero(); 1 << STATE_LOG];
    let mut parity = [[zero(); 64]; 5];
    for lane in 0..25 {
        let (x, y) = (lane % 5, lane / 5);
        let dst = y + 5 * ((2 * x + 3 * y) % 5);
        let prev = shift(64 * dst, 4);
        let prev2 = shift(64 * dst, 3);
        for z in 0..64 {
            let i = (z + RHO[lane] as usize) % 64;
            let v = e[64 * dst + i] + alpha * e[prev + i] + a2 * e[prev2 + i];
            w[64 * lane + z] = v;
            parity[x][z] += v;
        }
    }
    for lane in 0..25 {
        for z in 0..64 {
            w[64 * lane + z] += parity[(lane + 1) % 5][z] + parity[(lane + 4) % 5][(z + 1) % 64];
        }
    }
    w
}

/// RC_r~(z_g).
fn rc_eval(r: usize, z_g: &[K]) -> K {
    let e = eq_table_par(z_g);
    (0..64)
        .filter(|&j| (RC[r] >> j) & 1 == 1)
        .fold(zero(), |acc, j| acc + e[j])
}

/// The output of the linear part of one round.
fn linear(a: &State) -> State {
    let mut c = [0u64; 5];
    for x in 0..5 {
        c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    }
    let mut ap = *a;
    for x in 0..5 {
        let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        for y in 0..5 {
            ap[x + 5 * y] ^= d;
        }
    }
    let mut b = [0u64; 25];
    for x in 0..5 {
        for y in 0..5 {
            b[y + 5 * ((2 * x + 3 * y) % 5)] = ap[x + 5 * y].rotate_left(RHO[x + 5 * y]);
        }
    }
    b
}

/// B, B1, B2 lanes of one state.
fn b_lanes(a: &State) -> [State; 3] {
    let b = linear(a);
    let sh = |d: usize| -> [u64; 25] { std::array::from_fn(|l| b[(l % 5 + d) % 5 + 5 * (l / 5)]) };
    [b, sh(1), sh(2)]
}

// A tile contains all rounds for up to 64 copies. Within it the
// states for each round are consecutive for the two scans of that layer.
pub(crate) type State = [u64; 25];
pub(crate) const TILE: usize = 64;

pub(crate) struct States {
    pub(crate) plan: Plan,
    saved: Vec<State>,
    // For large batches retain every sixth layer. Both the checkpoints
    // and one reconstructed interval contain five states per copy.
    replay: Option<(usize, Vec<State>)>,
}

impl States {
    pub(crate) fn len(&self) -> usize {
        self.saved.len() / if self.replay.is_some() { 5 } else { 25 }
    }

    pub(crate) fn at(&self, r: usize, copy: usize) -> &State {
        let (data, layers, index) = match &self.replay {
            None => (&self.saved, 25, r),
            Some(_) if r.is_multiple_of(6) => (&self.saved, 5, r / 6),
            Some((interval, scratch)) => {
                assert_eq!(*interval, r / 6);
                (scratch, 5, r % 6 - 1)
            }
        };
        let start = copy / TILE * TILE;
        let count = (self.len() - start).min(TILE);
        &data[start * layers + index * count + copy % TILE]
    }
    /// Reconstruct the whole open interval between adjacent checkpoints
    /// once. Both scans of a layer borrow the same reconstructed states.
    pub(crate) fn prepare_layer(&mut self, r: usize) {
        let Some((interval, scratch)) = &mut self.replay else {
            return;
        };
        let first = r / 6;
        if r.is_multiple_of(6) || first == *interval {
            return;
        }
        scratch.resize(self.saved.len(), [0; 25]);
        scratch
            .par_chunks_mut(TILE * 5)
            .zip_eq(self.saved.par_chunks(TILE * 5))
            .for_each(|(dst, tile)| {
                let n = tile.len() / 5;
                for i in 0..n {
                    let mut a = tile[first * n + i];
                    for step in 0..5 {
                        round(&mut a, RC[first * 6 + step]);
                        dst[step * n + i] = a;
                    }
                }
            });
        *interval = first;
    }

    pub(crate) fn layer(&self, r: usize) -> impl IndexedParallelIterator<Item = &[State]> {
        let (data, layers, index) = match &self.replay {
            None => (&self.saved, 25, r),
            Some(_) if r.is_multiple_of(6) => (&self.saved, 5, r / 6),
            Some((interval, scratch)) => {
                assert_eq!(*interval, r / 6);
                (scratch, 5, r % 6 - 1)
            }
        };
        data.par_chunks(TILE * layers).map(move |tile| {
            let n = tile.len() / layers;
            &tile[index * n..(index + 1) * n]
        })
    }
}

impl States {
    pub(crate) fn new(plan: Plan, checkpoint: bool, input: impl Fn(usize) -> State + Sync) -> Self {
        let (layers, step) = if checkpoint { (5, 6) } else { (25, 1) };
        let mut saved = vec![[0u64; 25]; plan.count() * layers];
        saved
            .par_chunks_mut(TILE * layers)
            .enumerate()
            .for_each(|(block, tile)| {
                let n = tile.len() / layers;
                for i in 0..n {
                    let ci = plan.source(block * TILE + i);
                    let mut a = input(ci);
                    tile[i] = a;
                    for (r, &rc) in RC.iter().enumerate() {
                        round(&mut a, rc);
                        if (r + 1) % step == 0 {
                            tile[((r + 1) / step) * n + i] = a;
                        }
                    }
                }
            });
        States {
            plan,
            saved,
            replay: checkpoint.then(|| (usize::MAX, Vec::new())),
        }
    }
}
/// V_r(y, point) for every state bit y. Each column of a 64-copy tile becomes a mask
/// selecting the copy weights for that bit. Positions 1600..2048 stay zero.
pub(crate) fn fold_copies(st: &States, round: usize, point: &[K]) -> Vec<K> {
    let weights = st.plan.weights(point, Vec::new());
    assert_eq!(weights.len(), st.len());
    st.layer(round)
        .zip_eq(weights.par_chunks(64))
        .with_min_len(8)
        .fold(
            || vec![zero(); 1 << STATE_LOG],
            |mut out, (tile, w)| {
                let sums = BitSums::new(w);
                for lane in 0..25 {
                    let mut cols = [0u64; 64];
                    for (word, state) in cols.iter_mut().zip(tile) {
                        *word = state[lane];
                    }
                    transpose64(&mut cols);
                    for (chunk, masks) in cols.as_chunks::<8>().0.iter().enumerate() {
                        let base = 64 * lane + 8 * chunk;
                        for (dst, x) in out[base..base + 8].iter_mut().zip(sums.sums_at(0, masks)) {
                            *dst += x;
                        }
                    }
                }
                out
            },
        )
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
        .expect("at least one permutation")
}

fn fold(t: &mut Vec<K>, r: K) {
    let h = t.len() / 2;
    *t = (0..h)
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|y| t[2 * y] + r * (t[2 * y] + t[2 * y + 1]))
        .collect();
}

pub(crate) struct Endpoints {
    pub(crate) out_point: Vec<K>,
    pub(crate) out_value: K,
    pub(crate) in_point: Vec<K>,
    pub(crate) in_value: K,
}

pub(crate) fn prove<T: ProverTr + ?Sized>(tr: &mut T, lc: usize, mut st: States, how: Prover) -> Result<Endpoints> {
    let l1 = STATE_LOG + lc;
    let plan = st.plan;
    tr.grind(grind_bits(l1 as u64));
    let mut z = tr.challenges(l1);
    // eq(z, (y, c)) factors into state and copy weights. Avoid the full
    // 2^(STATE_LOG + lc) field table, including the 448 padding bits per copy.
    let (z_g, z_c) = z.split_at(STATE_LOG);
    let out_value = fold_copies(&st, 24, z_c)
        .into_iter()
        .zip(eq_table_par(z_g))
        .fold(zero(), |s, (v, e)| s + v * e);
    tr.send(&[out_value]);
    let top = z.clone();
    let mut claim = out_value;
    let g2 = grind_bits(2);
    let mut workspace = crate::subprotocols::sumcheck::cycle::Scratch::default();
    let mut buffer = if matches!(how, Prover::Fast) && lc >= 6 {
        crate::runtime::pool::take::<u64>(plan.count() * 25)
    } else {
        Vec::new()
    };
    for r in (0..24).rev() {
        st.prepare_layer(r);
        let target = claim + rc_eval(r, &z[..STATE_LOG]);
        let (pt, [va, vb, vc]) = if matches!(how, Prover::Fast) && lc >= 6 && !z.contains(&zero()) {
            let states = buffer.as_chunks_mut::<25>().0;
            states.par_chunks_mut(TILE).zip_eq(st.layer(r)).for_each(|(out, tile)| {
                for (dst, src) in out.iter_mut().zip(tile) {
                    *dst = linear(src);
                }
            });
            crate::subprotocols::sumcheck::cycle::prove(tr, &z, states, &plan, &mut workspace, target)?
        } else {
            // Bit tables of the zerocheck's a = B1, b = B2, c = B + B2 from V_r.
            let mut tb = std::array::from_fn(|_| crate::runtime::pool::take::<u64>(WORDS << lc));
            {
                let [t0, t1, t2] = &mut tb;
                let size = TILE * WORDS;
                t0.par_chunks_mut(size)
                    .zip_eq(t1.par_chunks_mut(size))
                    .zip_eq(t2.par_chunks_mut(size))
                    .enumerate()
                    .for_each(|(block, ((a, b), c))| {
                        for i in 0..a.len() / WORDS {
                            let state = st.at(r, plan.index(block * TILE + i));
                            let [b0, b1, b2] = b_lanes(state);
                            let range = i * WORDS..(i + 1) * WORDS;
                            let (o0, o1, o2) = (&mut a[range.clone()], &mut b[range.clone()], &mut c[range]);
                            o0[..25].copy_from_slice(&b1);
                            o1[..25].copy_from_slice(&b2);
                            for l in 0..25 {
                                o2[l] = b0[l] ^ b2[l];
                            }
                            for o in [o0, o1, o2] {
                                o[25..].fill(0);
                            }
                        }
                    });
            }

            // Σ eq(z, ·)·(B1·B2 + B + B2) = target; the zerocheck checks its own last claim.
            zerocheck_bits(tr, &z, tb, target, how).map_err(|_| Error::Witness("keccak GKR: layer sumcheck"))?
        };
        let (v0, v1, v2) = (vc + vb, va, vb);
        tr.send(&[v0, v1, v2]);
        tr.grind(g2);
        let alpha = tr.challenge();
        let (r_g, r_c) = pt.split_at(STATE_LOG);
        // Sumcheck 2 over y: Σ_y w(y)·Vr(y) with Vr(y) = Σ_copies eq(r_c, copy)·V_r(y, copy).
        let mut w = wiring(r_g, alpha);
        let mut vr = fold_copies(&st, r, r_c);
        let mut run2 = v0 + alpha * v1 + alpha * alpha * v2;
        let mut ry = Vec::with_capacity(STATE_LOG);
        for _ in 0..STATE_LOG {
            let h = w.len() / 2;
            let (mut c0, mut c2) = (zero(), zero());
            for y in 0..h {
                let (p0, p1, q0, q1) = (w[2 * y], w[2 * y + 1], vr[2 * y], vr[2 * y + 1]);
                c0 += p0 * q0;
                c2 += (p0 + p1) * (q0 + q1);
            }
            tr.send(&[c0, c2]);
            tr.grind(g2);
            let rv = tr.challenge();
            run2 = compressed_eval(c0, &[c2], run2, rv);
            fold(&mut w, rv);
            fold(&mut vr, rv);
            ry.push(rv);
        }
        if w[0] * vr[0] != run2 {
            return Err(Error::Witness("keccak GKR: wiring sumcheck"));
        }
        tr.send(&[vr[0]]);
        claim = vr[0];
        z = ry.into_iter().chain(r_c.iter().copied()).collect();
    }
    crate::runtime::pool::give(buffer);
    Ok(Endpoints {
        out_point: top,
        out_value,
        in_point: z,
        in_value: claim,
    })
}

pub(crate) fn verify<V: VerifierTr + ?Sized>(tr: &mut V, lc: usize) -> Result<Endpoints> {
    let l1 = STATE_LOG + lc;
    tr.check_grind(grind_bits(l1 as u64))?;
    let mut z = tr.challenges(l1);
    let out_value = tr.recv(1)?[0];
    let top = z.clone();
    let mut claim = out_value;
    let (g3, g2) = (grind_bits(3), grind_bits(2));
    for r in (0..24).rev() {
        let mut run = claim + rc_eval(r, &z[..STATE_LOG]);
        let mut pt = Vec::with_capacity(l1);
        for _ in 0..l1 {
            let m = tr.recv(3)?;
            tr.check_grind(g3)?;
            let rv = tr.challenge();
            run = compressed_eval(m[0], &m[1..], run, rv);
            pt.push(rv);
        }
        let v = tr.recv(3)?;
        let eqv = z.iter().zip(&pt).fold(one(), |acc, (&a, &c)| acc * eq1(a, c));
        if eqv * (v[0] + v[2] + v[1] * v[2]) != run {
            return Err(Error::Reject("keccak GKR: layer final evaluation"));
        }
        tr.check_grind(g2)?;
        let alpha = tr.challenge();
        let (r_g, r_c) = pt.split_at(STATE_LOG);
        let w = wiring(r_g, alpha);
        let mut run2 = v[0] + alpha * v[1] + alpha * alpha * v[2];
        let mut ry = Vec::with_capacity(STATE_LOG);
        for _ in 0..STATE_LOG {
            let m = tr.recv(2)?;
            tr.check_grind(g2)?;
            let rv = tr.challenge();
            run2 = compressed_eval(m[0], &m[1..], run2, rv);
            ry.push(rv);
        }
        let val = tr.recv(1)?[0];
        let e = eq_table_par(&ry);
        let w_at = w.iter().zip(&e).fold(zero(), |acc, (&a, &c)| acc + a * c);
        if w_at * val != run2 {
            return Err(Error::Reject("keccak GKR: wiring final evaluation"));
        }
        claim = val;
        z = ry.into_iter().chain(r_c.iter().copied()).collect();
    }
    Ok(Endpoints {
        out_point: top,
        out_value,
        in_point: z,
        in_value: claim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::TestRng;
    #[test]
    fn copy_fold_matches_individual_bits() {
        let mut rng = TestRng(0x64c0);
        for log in [3, 6, 8] {
            let mut states = States {
                plan: Plan::new(1 << log, 1 << log, 1),
                saved: vec![[0u64; 25]; 25 << log],
                replay: None,
            };
            let point = rng.ks(log);
            for round in [0, 13, 24] {
                let mut reference = vec![[0u64; 25]; 1 << log];
                for (tile, chunk) in states.saved.chunks_mut(25 * TILE).zip(reference.chunks_mut(TILE)) {
                    for i in 0..chunk.len() {
                        chunk[i] = std::array::from_fn(|_| rng.next_u64());
                        tile[chunk.len() * round + i] = chunk[i];
                    }
                }
                let weights = eq_table_par(&point);
                let mut expected = vec![zero(); 1 << STATE_LOG];
                for (state, &weight) in reference.iter().zip(&weights) {
                    for (bit, x) in expected.iter_mut().enumerate().take(1600) {
                        if state[bit / 64] >> (bit % 64) & 1 != 0 {
                            *x += weight;
                        }
                    }
                }
                assert_eq!(fold_copies(&states, round, &point), expected);
            }
        }
    }

    #[test]
    fn transpose_matches_literal_wiring() {
        let mut rng = TestRng(51);
        for alpha in [zero(), one(), rng.ks(1)[0]] {
            let point = rng.ks(STATE_LOG);
            let mut expected = vec![zero(); 1 << STATE_LOG];
            for (g, eg) in eq_table_par(&point).into_iter().take(1600).enumerate() {
                for (d, coef) in [(0, one()), (1, alpha), (2, alpha * alpha)] {
                    for y in l0(shift(g, d)) {
                        expected[y] += eg * coef;
                    }
                }
            }
            assert_eq!(wiring(&point, alpha), expected);
        }
    }

    #[test]
    fn wiring_matches_the_round_function() {
        // L0 applied to a state's bits equals b_lanes' B.
        let mut rng = TestRng(0x1a7e);
        let a: [u64; 25] = std::array::from_fn(|_| rng.next_u64());
        let [b0, b1, b2] = b_lanes(&a);
        let get = |g: usize| (a[g / 64] >> (g % 64)) & 1 == 1;
        for g in 0..1600 {
            for (d, t) in [(0usize, &b0), (1, &b1), (2, &b2)] {
                let want = (t[g / 64] >> (g % 64)) & 1 == 1;
                let got = l0(shift(g, d)).iter().fold(false, |acc, &y| acc ^ get(y));
                assert_eq!(got, want, "g = {g}, d = {d}");
            }
        }
        // And V_{r+1} = B + B2 + B1·B2 + RC.
        let mut nxt = a;
        round(&mut nxt, RC[0]);
        for l in 0..25 {
            assert_eq!(nxt[l], b0[l] ^ (!b1[l] & b2[l]) ^ if l == 0 { RC[0] } else { 0 });
        }
    }
}
