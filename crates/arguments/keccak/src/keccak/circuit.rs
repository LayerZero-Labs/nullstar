//! Three products per five χ outputs after batching. θ, ρ, π, and ι are affine.
use super::State;

// Place paired gates first so the second product stream has no holes.
pub(super) const PAIRS: usize = 24 * 5 * 2;
pub(super) const CHI_ROWS: usize = PAIRS + 24 * 5;
pub(super) const ROW_BITS: usize = 9;
const _: () = assert!(CHI_ROWS.next_power_of_two() == 1 << ROW_BITS);

/// j is 0, 2 or 4 within a five-lane cycle.
pub(super) fn chi_index(round: usize, j: usize) -> usize {
    let cycle = 5 * round + j / 5;
    match j % 5 {
        0 => 2 * cycle,
        2 => 2 * cycle + 1,
        4 => PAIRS + cycle,
        _ => unreachable!(),
    }
}
pub(super) const WORDS: usize = 1024;
pub(super) const LOCAL_BITS: usize = 16; // 64 bits per lane, 1024 lane slots
pub(super) use nullstar_transcript::pow::keccak::{PI, RC, ROT as RHO};

pub(super) fn neighbor(i: usize, dx: usize) -> usize {
    i / 5 * 5 + (i % 5 + dx) % 5
}

pub(super) fn linear(state: &State) -> State {
    let parity: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |v, y| v ^ state[x + 5 * y]));
    let mut b = [0; 25];
    for (i, &s) in state.iter().enumerate() {
        let theta = s ^ parity[(i + 4) % 5] ^ parity[(i + 1) % 5].rotate_left(1);
        b[PI[i]] = theta.rotate_left(RHO[i]);
    }
    b
}

pub(super) fn round(b: &State, rc: u64) -> State {
    let mut state = std::array::from_fn(|j| b[j] ^ (!b[neighbor(j, 1)] & b[neighbor(j, 2)]));
    state[0] ^= rc;
    state
}
