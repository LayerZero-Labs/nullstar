// SPDX-License-Identifier: MIT OR Apache-2.0
//! Parallel SampleInBall for the two-block ML-DSA-44 profile. The checkpoints
//! in W break the counter and swap dependencies. Only the endpoints and
//! checkpoints are committed. All layer tables are temporary prover data.
use super::{
    f2::{self, Circuit, Lin, Row, CALL_LOG, KECCAK_OUT_BASE},
    f2lane::{self, WEval},
    prime::{Grp, Layout},
};
use nullstar_transcript::{grind_bits, zero, Error, Labeled, ProverTr, Result, VerifierTr, K};
use rayon::prelude::*;
use std::sync::OnceLock;

const N: usize = 256;
const T: usize = 39;
const COUNT: usize = 2 * 136 - 8;
const FIRST: usize = 64 - T;
const BASE: usize = 7680;
const PICKS: usize = BASE + 6 * (COUNT - 1);
const OLD: usize = PICKS + T * 8;
pub(in crate::mldsa) const BITS: usize = OLD + T * 2 - BASE;
const WIDTH: usize = 1 << CALL_LOG;
const LABEL: &[u8] = b"magnetar/aggregate44m512/sample-gkr/ball/v1";

fn stream(i: usize) -> usize {
    f2::state_base(KECCAK_OUT_BASE, i / 1088) + i % 1088
}

fn put(w: &mut [u64], off: usize, n: usize, x: usize) {
    for i in 0..n {
        f2::set(w, off + i, x >> i & 1 != 0);
    }
}

// Threshold 217+t is represented by its low six bits, 25+t. Zero
// represents completion. The initial and final counters are constants.
pub(in crate::mldsa) fn fill(w: &mut [u64]) -> Result<()> {
    let mut state = [0usize; N];
    let mut t = 0;
    for p in 0..COUNT {
        let i = N - T + t;
        let start = stream(64 + 8 * p);
        let j = ((w[start / 64] >> (start % 64)) & 255) as usize;
        if t < T && j <= i {
            put(w, PICKS + 8 * t, 8, j);
            put(w, OLD + 2 * t, 2, state[j]);
            state[i] = state[j];
            state[j] = 1 << usize::from(f2::get(w, stream(t)));
            t += 1;
        }
        if p + 1 < COUNT {
            put(w, BASE + 6 * p, 6, FIRST + t);
        }
    }
    if t != T {
        return Err(Error::Witness("SampleInBall exhausted"));
    }
    Ok(())
}

// Number each product after its operands. Delay only wires that cross a
// layer boundary. XOR and complements stay in the affine gate inputs.
#[derive(Default)]
struct Graph {
    products: Vec<(usize, Row)>,
    checks: Vec<Lin>,
}

fn linear(c: Lin) -> Row {
    Row {
        a: Lin::zero(),
        b: Lin::zero(),
        c,
    }
}

impl Graph {
    fn depth(&self, x: &Lin) -> usize {
        x.bits
            .iter()
            .map(|&b| {
                if (b as usize) < WIDTH {
                    0
                } else {
                    self.products[b as usize - WIDTH].0
                }
            })
            .max()
            .unwrap_or(0)
    }
    fn mul(&mut self, a: &Lin, b: &Lin) -> Lin {
        if a.bits.is_empty() {
            return if a.one { b.clone() } else { Lin::zero() };
        }
        if b.bits.is_empty() {
            return if b.one { a.clone() } else { Lin::zero() };
        }
        let id = WIDTH + self.products.len();
        self.products.push((
            1 + self.depth(a).max(self.depth(b)),
            Row {
                a: a.clone(),
                b: b.clone(),
                c: Lin::zero(),
            },
        ));
        Lin::bit(id)
    }
    fn all(&mut self, bits: &[Lin]) -> Lin {
        if bits.len() == 1 {
            return bits[0].clone();
        }
        let (lo, hi) = bits.split_at(bits.len() / 2);
        let a = self.all(lo);
        let b = self.all(hi);
        self.mul(&a, &b)
    }
    // (equal, greater), LSB first. Disjoint terms make XOR exact.
    fn cmp(&mut self, x: &[Lin], y: &[Lin]) -> (Lin, Lin) {
        if x.len() == 1 {
            return (
                x[0].clone().xor(&y[0]).not(),
                self.mul(&x[0], &y[0].clone().not()),
            );
        }
        let k = x.len() / 2;
        let (le, lg) = self.cmp(&x[..k], &y[..k]);
        let (he, hg) = self.cmp(&x[k..], &y[k..]);
        (self.mul(&he, &le), hg.xor(&self.mul(&he, &lg)))
    }
    fn layers(self) -> Vec<Circuit> {
        // Schedule products as late as possible. In particular, avoid
        // forwarding 39*256*2 final writes through the routing layers.
        let d = self.checks.iter().map(|x| self.depth(x)).max().unwrap();
        let mut deadline = vec![d; self.products.len()];
        for (i, (_, row)) in self.products.iter().enumerate().rev() {
            for &bit in row.a.bits.iter().chain(&row.b.bits) {
                if let Some(j) = (bit as usize).checked_sub(WIDTH) {
                    deadline[j] = deadline[j].min(deadline[i] - 1);
                }
            }
        }
        let mut layer = Circuit {
            rows: self.checks.into_iter().map(linear).collect(),
        };
        let mut layers = Vec::new();
        for depth in (1..=d).rev() {
            let mut prev = Circuit::default();
            let mut ids = vec![u32::MAX; WIDTH + self.products.len()];
            for row in &mut layer.rows {
                for v in [&mut row.a, &mut row.b, &mut row.c] {
                    for bit in &mut v.bits {
                        let i = *bit as usize;
                        if ids[i] == u32::MAX {
                            ids[i] = prev.rows.len() as u32;
                            let gate = match i.checked_sub(WIDTH) {
                                Some(k) if deadline[k] == depth => self.products[k].1.clone(),
                                _ => linear(Lin::bit(i)),
                            };
                            prev.rows.push(gate);
                        }
                        *bit = ids[i];
                    }
                }
            }
            layers.push(layer);
            layer = prev;
        }
        layers.push(layer);
        layers.reverse();
        layers
    }
}

fn bits(off: usize, n: usize) -> Vec<Lin> {
    (off..off + n).map(Lin::bit).collect()
}
fn counter(p: usize) -> Vec<Lin> {
    match p {
        0 | COUNT => (0..6)
            .map(|i| {
                if p == 0 && FIRST >> i & 1 != 0 {
                    Lin::one()
                } else {
                    Lin::zero()
                }
            })
            .collect(),
        _ => bits(BASE + 6 * (p - 1), 6),
    }
}

fn selection(g: &mut Graph) {
    let mut items = Vec::new();
    for p in 0..COUNT {
        let x = bits(stream(64 + p * 8), 8);
        let r = counter(p);
        let next = counter(p + 1);
        let done = g.all(&r.iter().cloned().map(Lin::not).collect::<Vec<_>>());
        let (_, gt) = g.cmp(&x[..6], &r);
        let high = g.mul(&x[6], &x[7]);
        let above = g.mul(&gt, &high);
        let valid = g.mul(&done.not(), &above.not());
        // Each transition is checked in parallel. Bit differences are
        // the carries of a conditional increment modulo 64.
        let take = r[0].clone().xor(&next[0]);
        g.checks.push(take.clone().xor(&valid));
        for j in 1..6 {
            let carry = g.mul(&r[j - 1], &r[j - 1].clone().xor(&next[j - 1]));
            g.checks.push(r[j].clone().xor(&next[j]).xor(&carry));
        }
        items.push(
            x.iter()
                .chain(&r)
                .map(|b| g.mul(&take, b))
                .collect::<Vec<_>>(),
        );
    }
    // In a block of 2^k candidates, accepted ranks are consecutive, so
    // their low k bits are unique. Split each child by the next rank bit.
    // Dropped candidates have all-zero payload. At k=6 different blocks
    // also have disjoint ranks because the entire stream takes 39 bytes.
    for k in 0..6 {
        let mut out = vec![vec![Lin::zero(); 13 - k]; COUNT.next_multiple_of(2 << k)];
        for (i, item) in items.into_iter().enumerate() {
            let lo = i & !(1 << k);
            let hi = i | (1 << k);
            for (j, v) in item[..8].iter().chain(&item[9..]).enumerate() {
                let upper = g.mul(&item[8], v);
                out[hi][j] = out[hi][j].clone().xor(&upper);
                out[lo][j] = out[lo][j].clone().xor(v).xor(&upper);
            }
        }
        items = out;
    }
    for t in 0..T {
        for j in 0..8 {
            let pick = items
                .iter()
                .skip(FIRST + t)
                .step_by(64)
                .fold(Lin::bit(PICKS + 8 * t + j), |v, x| v.xor(&x[j]));
            g.checks.push(pick);
        }
    }
}

// A swap adds old[t] at i=217+t and old[t] XOR sign[t] at j[t].
// Recover the old value from earlier writes to the same address. This
// triangular system fixes every read, including repeated j and j=i.
fn swaps(g: &mut Graph) {
    let layout = Layout::new();
    assert_eq!(layout.used, BASE);
    let mut state: Vec<_> = [Grp::Cp, Grp::Cn]
        .map(|grp| {
            (0..N)
                .map(|m| Lin::bit(layout.bit(grp, m)))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .collect();
    let mut writes = Vec::<(Vec<Lin>, [Lin; 2], [Lin; 2])>::new();
    for t in 0..T {
        let j = bits(PICKS + 8 * t, 8);
        let old = [Lin::bit(OLD + 2 * t), Lin::bit(OLD + 2 * t + 1)];
        let sign = Lin::bit(stream(t));
        let delta = [old[0].clone().xor(&sign).not(), old[1].clone().xor(&sign)];
        // Decode two nibbles once and reuse them for both sign channels.
        let mut decode = |v: &[Lin]| {
            (0..16)
                .map(|m| {
                    let mask = v
                        .iter()
                        .enumerate()
                        .map(|(i, b)| {
                            if m >> i & 1 == 1 {
                                b.clone()
                            } else {
                                b.clone().not()
                            }
                        })
                        .collect::<Vec<_>>();
                    g.all(&mask)
                })
                .collect::<Vec<_>>()
        };
        let lo = decode(&j[..4]);
        let hi = decode(&j[4..]);
        let mut read = old.clone();
        for (s, (address, previous, change)) in writes.iter().enumerate() {
            let eq: Vec<_> = j
                .iter()
                .zip(address)
                .map(|(a, b)| a.clone().xor(b).not())
                .collect();
            let same = g.all(&eq);
            let at = N - T + s;
            let moved = g.mul(&hi[at >> 4], &lo[at & 15]);
            for c in 0..2 {
                read[c] = read[c]
                    .clone()
                    .xor(&g.mul(&same, &change[c]))
                    .xor(&g.mul(&moved, &previous[c]));
            }
        }
        g.checks.extend(read);
        for c in 0..2 {
            let at = N - T + t;
            state[c][at] = state[c][at].clone().xor(&old[c]);
            for (h, x) in hi.iter().enumerate() {
                let payload = g.mul(x, &delta[c]);
                for (l, y) in lo.iter().enumerate() {
                    let v = &mut state[c][16 * h + l];
                    v.bits.extend(g.mul(&payload, y).bits);
                }
            }
        }
        writes.push((j, old, delta));
    }
    g.checks.extend(state.into_iter().flatten());
}

fn layers() -> &'static [Circuit] {
    static PLAN: OnceLock<Vec<Circuit>> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut g = Graph::default();
        selection(&mut g);
        swaps(&mut g);
        g.layers()
    })
}

fn log(c: &Circuit) -> usize {
    c.log_rows().max(6)
}

fn bind(tr: &mut (impl Labeled + ?Sized), b: usize) -> usize {
    let mut label = LABEL.to_vec();
    label.extend_from_slice(&(b as u64).to_le_bytes());
    tr.label(&label);
    log(layers().last().unwrap()) + b
}

// Start from the all-zero residual vector at a random point. At each
// level prove the equality-weighted sum of A*B+C, batch the three affine
// evaluations, then reshape to one evaluation on the preceding level.
// The final claim is opened with the other claims on the same Flock W.
pub(in crate::mldsa) fn prove(
    tr: &mut (impl ProverTr + Labeled),
    calls: &[Vec<u64>],
) -> Result<(Vec<K>, K)> {
    let l = bind(tr, calls.len().ilog2() as usize);
    tr.grind(grind_bits(l as u64));
    let mut claim = WEval {
        point: tr.challenges(l),
        value: zero(),
    };
    let mut levels = Vec::new();
    let mut tables = Vec::new();
    for (i, c) in layers().iter().enumerate() {
        let prev = levels.last().map(Vec::as_slice).unwrap_or(calls);
        let m = log(c);
        let abc = f2lane::bit_tables(c, m, prev);
        let [a, b, d] = &abc;
        if i + 1 < layers().len() {
            let words = (1 << m) / 64;
            levels.push(
                a.par_chunks_exact(words)
                    .zip_eq(b.par_chunks_exact(words))
                    .zip_eq(d.par_chunks_exact(words))
                    .map(|((a, b), d)| (0..words).map(|j| a[j] & b[j] ^ d[j]).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            );
        } else if a
            .par_iter()
            .zip_eq(b)
            .zip_eq(d)
            .any(|((&x, &y), &z)| (x & y) ^ z != 0)
        {
            return Err(Error::Witness("SampleInBall residual"));
        }
        tables.push(abc);
    }
    for (c, abc) in layers().iter().rev().zip(tables.into_iter().rev()) {
        let prev = levels.pop();
        claim = f2lane::reduce_layer(
            tr,
            c,
            prev.as_deref().unwrap_or(calls),
            abc,
            claim,
            f2lane::Prover::Fast,
        )?;
    }
    Ok((claim.point, claim.value))
}

pub(in crate::mldsa) fn verify(
    tr: &mut (impl VerifierTr + Labeled),
    b: usize,
) -> Result<(Vec<K>, K)> {
    let l = bind(tr, b);
    tr.check_grind(grind_bits(l as u64))?;
    let mut claim = WEval {
        point: tr.challenges(l),
        value: zero(),
    };
    for (i, c) in layers().iter().enumerate().rev() {
        let width = if i == 0 {
            WIDTH
        } else {
            1 << log(&layers()[i - 1])
        };
        claim = f2lane::verify_layer(tr, c, width, claim)?;
    }
    Ok((claim.point, claim.value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::{jt, mle, one};

    // Force use of the last byte of the second block. Include self-swaps,
    // overwrites and reads from earlier destinations.
    fn fixture() -> Vec<u64> {
        let mut w = vec![0; WIDTH / 64];
        for p in 0..COUNT - T {
            put(&mut w, stream(64 + p * 8), 8, 255);
        }
        let mut c = [0i8; N];
        for t in 0..T {
            let i = N - T + t;
            let j = match t % 4 {
                0 => i,
                1 => i - 1,
                _ => 7,
            };
            put(&mut w, stream(64 + (COUNT - T + t) * 8), 8, j);
            f2::set(&mut w, stream(t), t % 2 == 1);
            c[i] = c[j];
            c[j] = if t % 2 == 1 { -1 } else { 1 };
        }
        let layout = Layout::new();
        for (m, x) in c.into_iter().enumerate() {
            f2::set(&mut w, layout.bit(Grp::Cp, m), x == 1);
            f2::set(&mut w, layout.bit(Grp::Cn, m), x == -1);
        }
        fill(&mut w).unwrap();
        w
    }

    fn valid(w: &[u64]) -> bool {
        let mut v = w.to_vec();
        for layer in layers() {
            let mut out = vec![0; (1 << log(layer)) / 64];
            for (i, r) in layer.rows.iter().enumerate() {
                f2::set(&mut out, i, (r.a.eval(&v) & r.b.eval(&v)) ^ r.c.eval(&v));
            }
            v = out;
        }
        v.iter().all(|&x| x == 0)
    }

    #[test]
    fn checkpoints_and_endpoints() {
        eprintln!(
            "sampler layers {:?}",
            layers().iter().map(|c| c.rows.len()).collect::<Vec<_>>()
        );
        let w = fixture();
        assert!(valid(&w));
        for i in [
            BASE,
            PICKS - 1,
            PICKS,
            OLD - 1,
            OLD,
            BASE + BITS - 1,
            stream(0),
            stream(71),
            stream(2175),
            Layout::new().bit(Grp::Cp, 7),
            Layout::new().bit(Grp::Cn, 250),
        ] {
            let mut bad = w.clone();
            bad[i / 64] ^= 1 << (i % 64);
            assert!(!valid(&bad), "accepted changed bit {i}");
        }
        let mut exhausted = w.clone();
        for p in 0..COUNT {
            put(&mut exhausted, stream(64 + p * 8), 8, 255);
        }
        assert!(fill(&mut exhausted).is_err());
        assert!(!valid(&exhausted));
    }

    #[test]
    fn reduces_to_committed_bits() {
        let w = fixture();
        let mut tr = jt::prover(b"sampler");
        let claim = prove(&mut tr, std::slice::from_ref(&w)).unwrap();
        let dense: Vec<_> = (0..WIDTH)
            .map(|i| if f2::get(&w, i) { one() } else { zero() })
            .collect();
        assert_eq!(claim.1, mle(&dense, &claim.0));
        let mut proof = tr.narg().to_vec();
        let mut vt = jt::verifier(b"sampler", &proof);
        assert_eq!(claim, verify(&mut vt, 0).unwrap());
        vt.finish().unwrap();
        let pos = proof.len() / 2;
        proof[pos] ^= 1;
        assert!(verify(&mut jt::verifier(b"sampler", &proof), 0).is_err());
    }
}
