// SPDX-License-Identifier: MIT OR Apache-2.0
//! Authenticate the endpoints of every Keccak-f permutation in U.
//! This reduction has no call list or wiring hints in the verifier.
use super::Table;
use crate::protocol::*;
use crate::subprotocols::{
    keccak_gkr::{self as gkr, Endpoints, State, States, STATE_LOG},
    sumcheck::{bits::Prover, cycle::Plan},
};
use rayon::prelude::*;

const LABEL: &[u8] = b"nullstar/keccak-endpoints/rounds/v1";
const PADDING: &[u8] = b"nullstar/keccak-endpoints/padding/v1";

// Each of the three blocks has 6 bit variables, i free lane bits,
// one bank bit and h copy bits. Charge all three even though points
// share coordinates.
fn padding_loss(h: usize) -> u64 {
    (3 * (7 + h) + 3) as u64
}

fn claims(t: Table, d: usize, endpoints: Endpoints, r: &[K]) -> Vec<Claim> {
    let bank = |mut point: Vec<K>, side, value| {
        point.insert(STATE_LOG, side);
        t.component_claim(d, point, value)
    };
    let mut claims = vec![
        bank(endpoints.out_point, one(), endpoints.out_value),
        bank(endpoints.in_point, zero(), endpoints.in_value),
    ];
    // Cover [25,26), [26,28), [28,32) in BOTH banks. The low
    // coordinates are bit, lane, bank, copy, in that order.
    for (i, start) in [25, 26, 28].into_iter().enumerate() {
        let mut point = r[..6 + i].to_vec();
        point.extend(bits_point(start >> i, 5 - i));
        point.extend_from_slice(&r[8..]);
        claims.push(t.component_claim(d, point, zero()));
    }
    claims
}

fn word(entry: &[u128], i: usize) -> u64 {
    (entry[i / 2] >> (64 * (i % 2))) as u64
}

pub(super) fn prove(
    tr: &mut (impl ProverTr + Labeled),
    t: Table,
    d: usize,
    entries: &[u128],
) -> Result<Vec<Claim>> {
    let h = usize::from(t.log_entries);
    let n = 1usize << h;
    let rows = entries.as_chunks::<32>().0;
    if entries.len() != 32 * n {
        return Err(Error::Witness("Keccak endpoint shape"));
    }
    let input = |i: usize| -> State { std::array::from_fn(|j| word(&rows[i], j)) };
    // Only merge identical trailing inputs. All logical copies retain
    // their original weights and each output is checked independently.
    let last = input(n - 1);
    let used = (0..n - 1)
        .into_par_iter()
        .find_last(|&i| input(i) != last)
        .map_or(0, |i| i + 1);
    let plan = Plan::new(n, if used + 1 == n { n } else { used }, 1);
    let states = States::new(plan, plan.count() > 1 << 21, input);
    if rows.par_iter().enumerate().any(|(i, row)| {
        let expected = states.at(24, plan.index(i));
        (0..25).any(|j| word(row, 32 + j) != expected[j])
            || (25..32).any(|j| word(row, j) != 0 || word(row, 32 + j) != 0)
    }) {
        return Err(Error::Witness(
            "invalid Keccak permutation or nonzero padding",
        ));
    }
    tr.label(LABEL);
    let ends = gkr::prove(tr, h, states, Prover::Fast)?;
    tr.label(PADDING);
    tr.grind(grind_bits(padding_loss(h)));
    Ok(claims(t, d, ends, &tr.challenges(9 + h)))
}

pub(super) fn verify(
    tr: &mut (impl VerifierTr + Labeled),
    t: Table,
    d: usize,
) -> Result<Vec<Claim>> {
    let h = usize::from(t.log_entries);
    tr.label(LABEL);
    let ends = gkr::verify(tr, h)?;
    tr.label(PADDING);
    tr.check_grind(grind_bits(padding_loss(h)))?;
    Ok(claims(t, d, ends, &tr.challenges(9 + h)))
}

#[cfg(test)]
mod tests {
    use super::super::{entry, Module};
    use super::*;

    #[test]
    fn every_bank_and_padding_cube_opens_at_the_advice_offset() {
        for h in [0, 3, 6] {
            let n = 1 << h;
            let t = Table {
                module: Module::KeccakGkrShout,
                byte_offset: 512 * n,
                log_entries: h,
            };
            let d = h as usize + 10;
            let mut words = Vec::new();
            for i in 0..n {
                let mut state = [0; 25];
                if i < n / 2 {
                    state[24] = (i + 1) as u64;
                }
                words.extend(
                    entry(state)
                        .chunks_exact(16)
                        .map(|bytes| u128::from_le_bytes(bytes.try_into().unwrap())),
                );
            }
            let mut p = jt::prover(b"endpoint");
            let opened = prove(&mut p, t, d, &words).unwrap();
            let mut v = jt::verifier(b"endpoint", p.narg());
            assert_eq!(opened, verify(&mut v, t, d).unwrap());
            v.finish().unwrap();
            let mut bits = vec![zero(); 1 << (d + 3)];
            let first = t.byte_offset * 8;
            for (i, x) in bits[first..].iter_mut().enumerate() {
                *x = K::from_raw(words[i / 128] >> (i % 128) & 1);
            }
            for c in &opened {
                assert_eq!(mle(&bits, &c.point), c.value);
            }
            // Evaluate the actual false openings, independent of the
            // honest prover refusing the witness. Include the last copy.
            let start = first + (n - 1) * 4096;
            for side in [0, 1] {
                for (lane, index) in [(24, 1 - side), (25, 2), (26, 3), (27, 3), (28, 4), (31, 4)] {
                    let bit = start + 2048 * side + 64 * lane + 63;
                    let c = &opened[index];
                    bits[bit] += one();
                    assert_ne!(mle(&bits, &c.point), c.value);
                    bits[bit] += one();
                    let word = (bit - first) / 128;
                    let mask = 1 << (bit % 128);
                    words[word] ^= mask;
                    assert!(prove(&mut jt::prover(b"endpoint"), t, d, &words).is_err());
                    words[word] ^= mask;
                }
            }
        }
    }
}
