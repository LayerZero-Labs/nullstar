// SPDX-License-Identifier: MIT OR Apache-2.0
//! In-place sumcheck folds for the large early rounds. The low variables
//! disappear first, so each block can shrink independently at its front.
use super::arithmetic::interpolate;
use nullstar_field::prime::{eq1, eq_table, fp, inv, one, zero, Acc, Fp};
use nullstar_transcript::pow::ParGrind;
use nullstar_transcript::{Error, FpProver, Result};
use rayon::prelude::*;

const BLOCKS: usize = 256;
const MIN_LOG: usize = 12;

#[inline(always)]
fn lerp<const N: usize>(a: &[Fp; N], b: &[Fp; N], t: Fp) -> [Fp; N] {
    std::array::from_fn(|j| a[j] + t * (b[j] - a[j]))
}

// Each group of four live rows produces two stored rows and one contribution
// to the next round. The writes only overwrite inputs already consumed.
fn fold_round<const N: usize>(
    rows: &mut [[Fp; N]],
    t: Fp,
    tau: &[Fp],
    prefix: Fp,
    target: Fp,
    value: &(impl Fn(&[Fp; N]) -> Fp + Sync),
    lead: &(impl Fn(&[Fp; N], &[Fp; N]) -> Fp + Sync),
) -> [Fp; 4] {
    let stride = rows.len() / BLOCKS;
    let pairs = (1usize << (tau.len() - 1)) / BLOCKS;
    debug_assert!(4 * pairs <= stride);
    let (lo, hi) = tau[1..].split_at((tau.len() - 1).min(8));
    let local = eq_table(lo);
    let outer = eq_table(hi);
    let e1 = prefix * tau[0];
    let inverse = inv(e1);
    let [q0, mut q1, top] = rows
        .par_chunks_exact_mut(stride)
        .enumerate()
        .map(|(block, chunk)| {
            let mut sums = [zero(); 3];
            for base in (0..pairs).step_by(local.len()) {
                let start = block * pairs + base;
                let weight = outer[start / local.len()];
                let mut acc = [Acc::default(); 3];
                for (j, &w) in local[start % local.len()..].iter().take(pairs).enumerate() {
                    let i = base + j;
                    let x = lerp(&chunk[4 * i], &chunk[4 * i + 1], t);
                    let y = lerp(&chunk[4 * i + 2], &chunk[4 * i + 3], t);
                    acc[0].fmadd(w, value(&x));
                    if inverse.is_none() {
                        acc[1].fmadd(w, value(&y));
                    }
                    acc[2].fmadd(w, lead(&x, &y));
                    chunk[2 * i] = x;
                    chunk[2 * i + 1] = y;
                }
                for j in 0..3 {
                    sums[j] += weight * acc[j].reduce();
                }
            }
            sums
        })
        .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    let e0 = prefix * (one() - tau[0]);
    if let Some(inv) = inverse {
        q1 = (target - e0 * q0) * inv;
    }
    let dd = top + top;
    let q2 = q1 + q1 - q0 + dd;
    let q3 = q2 + q2 - q1 + dd;
    [
        e0 * q0,
        e1 * q1,
        prefix * eq1(tau[0], fp(2)) * q2,
        prefix * eq1(tau[0], fp(3)) * q3,
    ]
}

/// Start with a pending fold by the last challenge. Consume the next large
/// rounds, then fold the live block prefixes into a short contiguous tail.
/// The caller keeps its own transcript and grinding rules.
pub(super) struct Rounds<'a> {
    pub tau: &'a [Fp],
    pub point: &'a mut Vec<Fp>,
    pub prefix: &'a mut Fp,
    pub target: &'a mut Fp,
}
impl Rounds<'_> {
    pub fn run<const N: usize, T: ParGrind>(
        &mut self,
        tr: &mut T,
        rows: &mut [[Fp; N]],
        stop: usize,
        grind: impl Fn(usize) -> u32,
        value: impl Fn(&[Fp; N]) -> Fp + Sync,
        lead: impl Fn(&[Fp; N], &[Fp; N]) -> Fp + Sync,
    ) -> Result<Vec<[Fp; N]>> {
        let start = self.point.len();
        let end = stop.min(start + 8).min(self.tau.len() - MIN_LOG + 1);
        assert!(start > 0 && start < end && rows.len() == 2 << (self.tau.len() - start));
        for i in start..end {
            let s = fold_round(
                rows,
                self.point[i - 1],
                &self.tau[i..],
                *self.prefix,
                *self.target,
                &value,
                &lead,
            );
            if s[0] + s[1] != *self.target {
                return Err(Error::Witness("fused sumcheck round"));
            }
            tr.send_fp(&[s[0], s[2], s[3]]);
            tr.grind(grind(i));
            let r = tr.challenge_fp();
            *self.target = interpolate(s, r);
            *self.prefix *= eq1(self.tau[i], r);
            self.point.push(r);
        }
        let t = self.point[end - 1];
        let n = 1usize << (self.tau.len() - end);
        let stride = rows.len() / BLOCKS;
        let width = n / BLOCKS;
        Ok((0..n)
            .into_par_iter()
            .map(|i| {
                let j = (i / width) * stride + 2 * (i % width);
                lerp(&rows[j], &rows[j + 1], t)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_fpcheck::quadratic;
    #[test]
    fn shrinking_blocks_match_dense_rounds() {
        let value = |x: &[Fp; 2]| x[0] * x[1] + x[0];
        let lead = |a: &[Fp; 2], b: &[Fp; 2]| (b[0] - a[0]) * (b[1] - a[1]);
        for head in [zero(), one(), fp(7)] {
            let mut tau: Vec<_> = (0..18).map(|i| fp(i + 3)).collect();
            tau[0] = head;
            let mut rows: Vec<_> = (0..1 << 19).map(|i| [fp(i * 11), fp(i * i + 97)]).collect();
            let mut compact = rows.clone();
            let mut prefix = one();
            for j in 0..7 {
                let t = fp(137 + j as u64);
                rows = rows
                    .chunks_exact(2)
                    .map(|p| lerp(&p[0], &p[1], t))
                    .collect();
                let s = quadratic::round(&rows, &tau[j..], prefix, |x, y| {
                    [value(x), value(y), lead(x, y)]
                });
                assert_eq!(
                    fold_round(
                        &mut compact,
                        t,
                        &tau[j..],
                        prefix,
                        s[0] + s[1],
                        &value,
                        &lead
                    ),
                    s
                );
                prefix *= eq1(tau[j], t);
            }
        }
    }
}
