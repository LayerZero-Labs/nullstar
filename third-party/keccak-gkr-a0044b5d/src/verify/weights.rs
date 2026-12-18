use crate::{
    keccak::{LANES, PI, RHO, WORD_VARS},
    primitives::multilinear::{dot, eq_table},
    F128,
};
use jolt_field::{One, Zero};
use std::iter::Sum;

const K_BITS: usize = 1 << WORD_VARS;
const WORD_MASK: usize = K_BITS - 1;

/// The output claim uses a power basis along each lane. A later claim is a
/// lane/bit tensor pulled back through the linear part of the round.
pub(super) enum Weights {
    Output([F128; LANES]),
    Layer(LayerWeights),
}

pub(super) struct LayerWeights {
    lanes: [F128; LANES],
    point: [F128; WORD_VARS],
}

impl Weights {
    pub(super) fn after_linear(lanes: &[F128; LANES], point: &[F128; WORD_VARS]) -> Self {
        Self::Layer(LayerWeights {
            lanes: PI.map(|lane| lanes[lane]),
            point: *point,
        })
    }

    pub(super) fn at_point(&self, lanes: &[F128], point: &[F128; WORD_VARS]) -> F128 {
        match self {
            Self::Output(output) => {
                let bits =
                    point
                        .iter()
                        .enumerate()
                        .fold(F128::one(), |acc, (index, &coordinate)| {
                            let basis = F128::from_raw(1 << (1 << index));
                            acc * (F128::one() + (basis + F128::one()) * coordinate)
                        });
                bits * dot(output, &lanes[..LANES])
            }
            Self::Layer(weights) => {
                let correlations = equality_correlations(&weights.point, point);
                weights.contract(lanes, |shift| correlations[shift])
            }
        }
    }

    pub(super) fn at_slices(&self, lanes: &[F128], slices: &[F128]) -> F128 {
        match self {
            Self::Output(output) => {
                let bits = F128::sum(
                    slices
                        .iter()
                        .enumerate()
                        .map(|(bit, &weight)| F128::from_raw(1 << bit) * weight),
                );
                bits * dot(output, &lanes[..LANES])
            }
            Self::Layer(weights) => {
                let bits = eq_table(&weights.point);
                weights.contract(lanes, |shift| {
                    F128::sum(
                        slices
                            .iter()
                            .enumerate()
                            .map(|(z, &weight)| bits[(z + shift) & WORD_MASK] * weight),
                    )
                })
            }
        }
    }

    pub(super) fn iota(&self, masks: impl Clone + Iterator<Item = (F128, u64)>) -> F128 {
        match self {
            Self::Output(output) => {
                output[0]
                    * F128::sum(
                        masks.map(|(weight, mask)| weight * F128::from_raw(u128::from(mask))),
                    )
            }
            Self::Layer(weights) => weights.iota(&masks),
        }
    }
}

impl LayerWeights {
    /// Undo rho on the bit axis, then contract theta's two column terms
    /// against the sums of the target lanes in each column.
    fn contract(&self, lanes: &[F128], mut correlation: impl FnMut(usize) -> F128) -> F128 {
        let columns: [F128; 5] =
            std::array::from_fn(|x| F128::sum(lanes[..LANES].iter().skip(x).step_by(5).copied()));
        F128::sum(RHO.into_iter().enumerate().map(|(lane, rotation)| {
            let x = lane % 5;
            let shift = rotation as usize;
            self.lanes[lane]
                * ((lanes[lane] + columns[(x + 4) % 5]) * correlation(shift)
                    + columns[(x + 1) % 5] * correlation((shift + 1) & WORD_MASK))
        }))
    }

    fn iota(&self, masks: &(impl Clone + Iterator<Item = (F128, u64)>)) -> F128 {
        let bits = eq_table(&self.point);
        // Iota uses only lane 0 at bit positions 2^j-1, j=0..6.
        let coefficients: [F128; WORD_VARS + 1] = std::array::from_fn(|j| {
            let bit = (1 << j) - 1;
            F128::sum(
                masks
                    .clone()
                    .filter_map(|(weight, mask)| (mask >> bit & 1 == 1).then_some(weight)),
            )
        });
        let correlation = |shift| {
            F128::sum(
                coefficients
                    .iter()
                    .enumerate()
                    .map(|(j, &weight)| bits[(((1 << j) - 1) + shift) & WORD_MASK] * weight),
            )
        };
        let direct = self.lanes[0] * correlation(RHO[0] as usize);
        direct
            + F128::sum(
                (1..LANES)
                    .step_by(5)
                    .map(|lane| self.lanes[lane] * correlation(RHO[lane] as usize)),
            )
            + F128::sum(
                (4..LANES).step_by(5).map(|lane| {
                    self.lanes[lane] * correlation((RHO[lane] as usize + 1) & WORD_MASK)
                }),
            )
    }
}

/// Entry `d` is `sum_z eq(source, z + d) eq(target, z)`, with addition modulo 64.
/// An even shift keeps the two low bits equal. An odd shift flips the bit and
/// adds one to the remaining shift only when the target low bit is one.
fn equality_correlations(source: &[F128; WORD_VARS], target: &[F128; WORD_VARS]) -> [F128; K_BITS] {
    let mut table = [F128::zero(); K_BITS];
    table[0] = F128::one();
    let mut span = 1;
    for (&p, &q) in source.iter().zip(target).rev() {
        let same = F128::one() + p + q;
        let cross = p * q;
        let flip_zero = p + cross;
        let flip_one = q + cross;
        let wrap = table[0];
        let mut next = wrap;
        for shift in (0..span).rev() {
            let current = table[shift];
            table[2 * shift] = same * current;
            table[2 * shift + 1] = flip_zero * current + flip_one * next;
            next = current;
        }
        span *= 2;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::{dot, eq_table, One, Weights, Zero, F128, K_BITS, LANES};
    use crate::keccak::{linear, BITS, RC, WORD_VARS};
    use crate::primitives::packed::from_limbs;

    #[test]
    fn factored_weights_pair_with_the_forward_linear_map() {
        let element = |i: usize| {
            from_limbs(
                (i as u64 + 7).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                (i as u64 + 19).wrapping_mul(0xd1b5_4a32_d192_ed03),
            )
        };
        let sources = std::array::from_fn(|i| element(i + 2));
        let targets = std::array::from_fn::<_, LANES, _>(|i| element(i + 43));
        let masks = std::array::from_fn::<_, { RC.len() }, _>(|i| (element(i), RC[i]));
        let arbitrary_bits = std::array::from_fn::<_, K_BITS, _>(|i| element(i + 75));
        let iota_bits: [F128; K_BITS] = std::array::from_fn(|z| {
            masks
                .iter()
                .filter_map(|&(weight, mask)| (mask >> z & 1 != 0).then_some(weight))
                .sum()
        });
        let mut iota_lanes = [F128::zero(); LANES];
        iota_lanes[0] = F128::one();
        let output = Weights::Output(sources);
        let point = std::array::from_fn::<_, WORD_VARS, _>(|i| element(i + 212));
        let power_basis: [F128; K_BITS] = std::array::from_fn(|i| F128::from_raw(1 << i));
        assert_eq!(
            output.at_point(&targets, &point),
            dot(&sources, &targets) * dot(&power_basis, &eq_table(&point))
        );
        for source_point in [
            std::array::from_fn(|i| element(i + 155)),
            [
                F128::one(),
                F128::zero(),
                F128::one(),
                F128::zero(),
                F128::zero(),
                F128::one(),
            ],
        ] {
            let weights = Weights::after_linear(&sources, &source_point);
            let source_bits = eq_table(&source_point);
            let reference = |lanes: &[F128], bits: &[F128]| {
                let dense_in = (0..BITS)
                    .map(|i| lanes[i / K_BITS] * bits[i % K_BITS])
                    .collect::<Vec<_>>();
                let mut dense_out = vec![F128::zero(); BITS];
                linear(&dense_in, &mut dense_out, |a, b| a + b);
                let dense_weights = (0..BITS)
                    .map(|i| sources[i / K_BITS] * source_bits[i % K_BITS])
                    .collect::<Vec<_>>();
                dot(&dense_weights, &dense_out)
            };
            for target_point in [
                std::array::from_fn::<_, WORD_VARS, _>(|i| element(i + 192)),
                [F128::zero(); WORD_VARS],
            ] {
                assert_eq!(
                    weights.at_point(&targets, &target_point),
                    reference(&targets, &eq_table(&target_point))
                );
            }
            assert_eq!(
                weights.at_slices(&targets, &arbitrary_bits),
                reference(&targets, &arbitrary_bits)
            );
            assert_eq!(
                weights.iota(masks.into_iter()),
                reference(&iota_lanes, &iota_bits)
            );
        }
    }
}
