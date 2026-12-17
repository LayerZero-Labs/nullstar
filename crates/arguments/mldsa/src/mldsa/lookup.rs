// SPDX-License-Identifier: MIT OR Apache-2.0
//! Logarithmic derivative argument for the ML-DSA-44 coefficient bridge.
//! Commit the two queries and counts before sampling the poles.
//! GKR reduces the two sums of fractions to MLE claims, so no inverse
//! polynomial or intermediate product needs a commitment.
use super::{
    arithmetic::{interpolate, Claims, Output},
    v44m::params::{BETA, GAMMA1, GAMMA2},
};
use nullstar_field::prime::{eq1, eq_eval, eq_table, fp, grind_bits_fp, one, zero, Fp};
use nullstar_fpcheck::quadratic;
use nullstar_transcript::pow::ParGrind;
use nullstar_transcript::{Error, FpProver, FpVerifier, Result, VerifierTr};
use rayon::prelude::*;

pub(super) mod fast;
pub(super) const TABLE_LOG: usize = 19;
const BOUND: u32 = GAMMA1 - BETA - 1;
const M: usize = (2 * BOUND + 1) as usize;
const T: usize = M + GAMMA2 as usize;
const _: () = assert!(T <= 1 << TABLE_LOG);
struct Poles([Fp; 2]);
impl Poles {
    fn table(&self, i: usize) -> Fp {
        match i {
            0..M => self.0[0] - fp(i as u64),
            M..T => self.0[1] - fp((i - M) as u64),
            _ => self.0[0],
        }
    }
    fn ranges_eval(&self, point: &[Fp]) -> Fp {
        fn prefix(r: &[Fp], end: usize) -> (Fp, Fp) {
            // sum of eq(i), i*eq(i) over i < end, MSB first.
            let (mut mass, mut moment, mut weight) = (zero(), zero(), one());
            let mut lower = vec![zero()];
            for (i, &x) in r.iter().enumerate() {
                lower.push(lower[i] + x * fp(1 << i));
            }
            for i in (0..r.len()).rev() {
                if (end >> i) & 1 == 1 {
                    let block = weight * (one() - r[i]);
                    mass += block;
                    moment += block * (fp(((end >> (i + 1)) << (i + 1)) as u64) + lower[i]);
                    weight *= r[i];
                } else {
                    weight *= one() - r[i];
                }
            }
            (mass, moment)
        }
        let (mz, iz) = prefix(point, M);
        let (mt, it) = prefix(point, T);
        self.0[0] - iz + (self.0[1] - self.0[0] + fp(M as u64)) * (mt - mz) - (it - iz)
    }
}
type Fraction = [Fp; 2];
type Children = [Fp; 4];
fn parent([a, b, c, d]: Children) -> Fraction {
    [a * d + b * c, b * d]
}
fn mix([n, d]: Fraction, r: Fp) -> Fp {
    n + r * d
}
fn descend([a, b, c, d]: Children, t: Fp) -> Fraction {
    [a + t * (c - a), b + t * (d - b)]
}
fn fold<const N: usize>(rows: &mut Vec<[Fp; N]>, spare: &mut Vec<[Fp; N]>, t: Fp) {
    rows.par_chunks_exact(2)
        .with_min_len(512)
        .map(|pair| std::array::from_fn(|i| pair[0][i] + t * (pair[1][i] - pair[0][i])))
        .collect_into_vec(spare);
    std::mem::swap(rows, spare);
}

fn tree(leaves: Vec<Fraction>) -> Vec<Vec<Fraction>> {
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let next = levels
            .last()
            .unwrap()
            .par_chunks_exact(2)
            .with_min_len(512)
            .map(|p| parent([p[0][0], p[0][1], p[1][0], p[1][1]]))
            .collect();
        levels.push(next);
    }
    levels
}

fn check_roots(a: Fraction, b: Fraction) -> Result<()> {
    if a[1] == zero() || b[1] == zero() || a[0] * b[1] != b[0] * a[1] {
        return Err(Error::Reject("lookup fraction mismatch"));
    }
    Ok(())
}

struct Claim {
    point: Vec<Fp>,
    value: Fraction,
}

// At each layer, prove a random linear combination of numerator and
// denominator. A fresh low coordinate merges both child openings.
#[cfg(test)]
fn prove_tree<T: ParGrind>(tr: &mut T, levels: Vec<Vec<Fraction>>) -> Result<Claim> {
    prove_levels::<false, T>(tr, levels, false)
}

fn prove_levels<const FAST: bool, T: ParGrind>(
    tr: &mut T,
    mut levels: Vec<Vec<Fraction>>,
    fuse: bool,
) -> Result<Claim> {
    let mut value = levels.pop().unwrap()[0];
    let mut point = Vec::new();
    while let Some(mut children) = levels.pop() {
        tr.grind(grind_bits_fp(1));
        let beta = tr.challenge_fp();
        let mut target = mix(value, beta);
        // The fast path reads adjacent numerator/denominator pairs directly.
        let mut prefix = one();
        let mut next = Vec::with_capacity(point.len() + 1);
        let mut buffer: Vec<Children> = Vec::new();
        let mut rows = if fuse && point.len() >= 16 {
            let layer = children.as_flattened_mut().as_chunks_mut::<4>().0;
            let s = fast::tree_round(layer, &point, prefix, beta, target);
            if s[0] + s[1] != target {
                return Err(Error::Witness("lookup tree round"));
            }
            tr.send_fp(&[s[0], s[2], s[3]]);
            tr.grind(grind_bits_fp(4));
            let t = tr.challenge_fp();
            target = interpolate(s, t);
            prefix = eq1(point[0], t);
            next.push(t);
            buffer = super::fused::Rounds {
                tau: &point,
                point: &mut next,
                prefix: &mut prefix,
                target: &mut target,
            }
            .run(
                tr,
                layer,
                point.len(),
                |_| grind_bits_fp(4),
                |x| mix(parent(*x), beta),
                |x, y| mix(parent(std::array::from_fn(|j| y[j] - x[j])), beta),
            )?;
            drop(children);
            &buffer[..]
        } else if FAST {
            children.as_flattened().as_chunks::<4>().0
        } else {
            buffer = children
                .par_chunks_exact(2)
                .with_min_len(512)
                .map(|p| [p[0][0], p[0][1], p[1][0], p[1][1]])
                .collect();
            drop(children);
            &buffer[..]
        };
        let mut spare = Vec::new();
        for i in next.len()..point.len() {
            let s = if FAST {
                fast::tree_round(rows, &point[i..], prefix, beta, target)
            } else {
                quadratic::round(rows, &point[i..], prefix, |a, b| {
                    let q = |r| mix(parent(r), beta);
                    [q(*a), q(*b), q(std::array::from_fn(|j| b[j] - a[j]))]
                })
            };
            if s[0] + s[1] != target {
                return Err(Error::Witness("lookup tree round"));
            }
            tr.send_fp(&[s[0], s[2], s[3]]);
            tr.grind(grind_bits_fp(4));
            let t = tr.challenge_fp();
            target = interpolate(s, t);
            prefix *= eq1(point[i], t);
            rows.par_chunks_exact(2)
                .with_min_len(512)
                .map(|p| std::array::from_fn(|j| p[0][j] + t * (p[1][j] - p[0][j])))
                .collect_into_vec(&mut spare);
            std::mem::swap(&mut buffer, &mut spare);
            rows = &buffer;
            next.push(t);
        }
        let x = rows[0];
        if target != prefix * mix(parent(x), beta) {
            return Err(Error::Witness("lookup tree"));
        }
        tr.send_fp(&x);
        tr.grind(grind_bits_fp(2));
        let t = tr.challenge_fp();
        next.insert(0, t);
        point = next;
        value = descend(x, t);
    }
    Ok(Claim { point, value })
}

fn verify_tree<T: VerifierTr>(tr: &mut T, mut value: Fraction, log: usize) -> Result<Claim> {
    let mut point = Vec::new();
    for i in 0..log {
        tr.check_grind(grind_bits_fp(1))?;
        let beta = tr.challenge_fp();
        let mut target = mix(value, beta);
        let mut next = Vec::with_capacity(i + 1);
        for _ in 0..i {
            let s = tr.recv_fp(3)?;
            tr.check_grind(grind_bits_fp(4))?;
            let t = tr.challenge_fp();
            target = interpolate([s[0], target - s[0], s[1], s[2]], t);
            next.push(t);
        }
        let x: Children = tr.recv_fp(4)?.try_into().unwrap();
        if target != eq_eval(&point, &next) * mix(parent(x), beta) {
            return Err(Error::Reject("lookup tree"));
        }
        tr.check_grind(grind_bits_fp(2))?;
        let t = tr.challenge_fp();
        next.insert(0, t);
        point = next;
        value = descend(x, t);
    }
    Ok(Claim { point, value })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::jt;
    #[test]
    fn fused_tree_matches_streamed_transcript() {
        let data: Vec<_> = (0..1 << 17).map(|i| [fp(i + 1), fp(i * i + 29)]).collect();
        let levels = tree(data);
        let mut a = jt::prover(b"fused tree");
        let mut b = jt::prover(b"fused tree");
        let original = prove_levels::<true, _>(&mut a, levels.clone(), false).unwrap();
        let fused = prove_levels::<true, _>(&mut b, levels, true).unwrap();
        assert_eq!(original.point, fused.point);
        assert_eq!(original.value, fused.value);
        assert_eq!(a.narg(), b.narg());
    }

    #[test]
    fn fraction_tree_binds_leaf_openings() {
        let data: Vec<_> = (0..128).map(|i| [fp(17 + i * i), fp(i + 9)]).collect();
        let levels = tree(data.clone());
        let root = levels.last().unwrap()[0];
        let mut tr = jt::prover(b"lookup-tree");
        let out = prove_tree(&mut tr, levels).unwrap();
        let mut vr = jt::verifier(b"lookup-tree", tr.narg());
        let verified = verify_tree(&mut vr, root, 7).unwrap();
        vr.finish().unwrap();
        assert_eq!(out.point, verified.point);
        let direct = eq_table(&out.point)
            .into_iter()
            .zip(data)
            .fold([zero(); 2], |a, (e, row)| {
                [a[0] + e * row[0], a[1] + e * row[1]]
            });
        assert_eq!(verified.value, direct);
        let mut bad = jt::verifier(b"lookup-tree", tr.narg());
        assert!(verify_tree(&mut bad, [root[0] + one(), root[1]], 7).is_err());
    }
}
