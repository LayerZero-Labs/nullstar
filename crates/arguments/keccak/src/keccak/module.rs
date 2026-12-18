//! Full-state Keccak-f table. A CPU pointer selects a read-only 8 KiB entry.
//! Words 0..25 are its input, 32..57 its output, and 64..639 its internal states.
use super::{circuit::*, inner::fold_blocks, outer, Packing, State};
use nullstar_polynomial::eq::{eq_table, ByteTables};
use nullstar_transcript::*;
use nullstar_sumcheck::dense_product_rounds;

pub const ENTRY_BYTES: usize = WORDS * 8;

fn offset(r: usize) -> usize {
    match r {
        0 => 0,
        24 => 32,
        _ => 64 + 25 * (r - 1),
    }
}

/// Materialize the entire permutation once for a unique input.
pub fn entry(input: State) -> ([u8; ENTRY_BYTES], State) {
    let mut bytes = [0; ENTRY_BYTES];
    let mut state = input;
    for r in 0..=24 {
        for (k, lane) in state.iter().enumerate() {
            let start = 8 * (offset(r) + k);
            bytes[start..start + 8].copy_from_slice(&lane.to_le_bytes());
        }
        if let Some(&rc) = RC.get(r) {
            state = round(&linear(&state), rc);
        }
    }
    (bytes, state)
}

fn packing(log: usize) -> Packing {
    Packing {
        copies: 1,
        copy_bits: 0,
        tiles_log: log,
        tile_words: WORDS,
        used_words: WORDS,
    }
}

fn word(entry: &[u128], i: usize) -> u64 {
    (entry[i / 2] >> (64 * (i % 2))) as u64
}

// The transpose of the affine map from all 25 committed states to A, B and C.
// r.lane is the skip polynomial's interpolation functional, not a Boolean MLE point.
fn wiring(r: &outer::RowWeights, rho: &[K], offset: fn(usize) -> usize) -> (Vec<K>, K) {
    let weights = eq_table(&r.suffix[..ROW_BITS]);
    let bit = &r.lane;
    let bits = ByteTables::new(bit);
    let mut map = vec![zero(); WORDS * 64];
    let mut constant = zero();
    for (round, rc) in RC.into_iter().enumerate() {
        let mut pre = [zero(); 25];
        let mut post = [zero(); 25];
        for y in 0..5 {
            for x in [0, 2, 4] {
                let j = 5 * y + x;
                let e = weights[chi_index(round, j)];
                // A = b2, B = 1 + b1 + α b3.
                // C = out0 + b0 + ι + α (out1 + b1 + b3).
                // For the singleton (x=4) the α terms are absent.
                pre[neighbor(j, 2)] += rho[0] * e;
                pre[neighbor(j, 1)] += rho[1] * e;
                constant += rho[1] * e;
                pre[j] += rho[2] * e;
                post[j] += rho[2] * e;
                if x != 4 {
                    let f = r.alpha * e;
                    pre[neighbor(j, 3)] += (rho[1] + rho[2]) * f;
                    pre[j + 1] += rho[2] * f;
                    post[j + 1] += rho[2] * f;
                }
            }
        }
        for (j, &e) in post.iter().enumerate() {
            let at = 64 * (offset(round + 1) + j);
            for z in 0..64 {
                map[at + z] += e * bit[z];
            }
        }
        constant += post[0] * bits.sum_bits(&[rc]);
        let theta: [[K; 64]; 25] = std::array::from_fn(|j| {
            std::array::from_fn(|z| pre[PI[j]] * bit[(z + RHO[j] as usize) % 64])
        });
        let parity: [[K; 64]; 5] = std::array::from_fn(|x| {
            std::array::from_fn(|z| (0..5).fold(zero(), |v, y| v + theta[x + 5 * y][z]))
        });
        for j in 0..25 {
            let at = 64 * (offset(round) + j);
            for z in 0..64 {
                map[at + z] +=
                    theta[j][z] + parity[(j + 1) % 5][z] + parity[(j + 4) % 5][(z + 1) % 64];
            }
        }
    }
    (map, constant)
}

fn dot(a: &[K], b: &[K]) -> K {
    a.iter().zip(b).fold(zero(), |v, (&a, &b)| v + a * b)
}

/// Each pass reads the committed round states for one permutation into worker-local storage.
pub(super) struct ChiRows<'a> {
    pub parts: [&'a [u128]; 3],
    pub blocks: usize,
}

impl ChiRows<'_> {
    pub fn visit(&self, i: usize, check: bool, mut emit: impl FnMut(usize, [u64; 3])) -> Result<()> {
        let slices: [&[u128]; 3] = std::array::from_fn(|j| {
            let n = WIDTHS[j] / 2;
            &self.parts[j][i * n..(i + 1) * n]
        });
        let state = |r, k| {
            let at = compact_offset(r) + k;
            match at {
                0..512 => word(slices[0], at),
                512..576 => word(slices[1], at - 512),
                _ => word(slices[2], at - 576),
            }
        };
        for (r, rc) in RC.into_iter().enumerate() {
            let b = linear(&std::array::from_fn(|k| state(r, k)));
            if check && round(&b, rc) != std::array::from_fn(|k| state(r + 1, k)) {
                return Err(Error::Witness("invalid Keccak permutation table"));
            }
            for y in 0..5 {
                let j = 5 * y;
                emit(chi_index(r, j), [b[j + 2], !b[j + 1], b[j + 3]]);
                emit(chi_index(r, j + 2), [b[j + 4], !b[j + 3], b[j]]);
                emit(chi_index(r, j + 4), [b[j + 1], !b[j], 0]);
            }
        }
        Ok(())
    }

    pub fn block(&self, i: usize) -> [[u64; 3]; CHI_ROWS] {
        let mut block = [[0; 3]; CHI_ROWS];
        self.visit(i, false, |j, row| block[j] = row).expect("rounds checked during the skip message");
        block
    }
}

// The virtual 1024-word row contains 575 intermediate words, one pad,
// then the two guest-visible 32-word banks at offsets 576 and 608.
// Its three aligned subcubes open independently in the same trace slot.
fn compact_offset(r: usize) -> usize {
    match r {
        0 => 576,
        24 => 608,
        _ => 25 * (r - 1),
    }
}
const WIDTHS: [usize; 3] = [512, 64, 64];
fn compact_openings(y: &[K], batch: &[K], values: [K; 3]) -> ([(Vec<K>, K); 3], K) {
    let starts = [0, 512, 576];
    let mut whole = zero();
    let claims = std::array::from_fn(|i| {
        let bits = 6 + WIDTHS[i].ilog2() as usize;
        whole += nullstar_polynomial::eq::eq_at(&y[bits..], starts[i] / WIDTHS[i]) * values[i];
        ([&y[..bits], batch].concat(), values[i])
    });
    (claims, whole)
}
pub fn prove_compact(
    tr: &mut impl ProverTr,
    parts: [&[u128]; 3],
    log: usize,
) -> Result<[(Vec<K>, K); 3]> {
    let p = packing(log);
    let rows = ChiRows { parts, blocks: 1 << log };
    let timer = nullstar_runtime::measure::scope("module.keccak_outer", None);
    let (r, v) = outer::prove(tr, rows, p)?;
    drop(timer);
    let _timer = nullstar_runtime::measure::scope("module.keccak_inner", None);
    tr.grind(0);
    let rho = tr.challenges(3);
    let (matrix, constant) = wiring(&r, &rho, compact_offset);
    let batch = &r.suffix[ROW_BITS..];
    let folded: [Vec<K>; 3] = std::array::from_fn(|i| {
        fold_blocks(
            parts[i],
            batch,
            Packing {
                tile_words: WIDTHS[i],
                used_words: WIDTHS[i],
                ..p
            },
        )
    });
    let mut z = folded.concat();
    z.resize(1 << LOCAL_BITS, zero());
    let (y, _, _, _) = dense_product_rounds(tr, matrix, z, dot(&rho, &v) + constant, LOCAL_BITS, 1);
    let values = std::array::from_fn(|i| mle(&folded[i], &y[..folded[i].len().ilog2() as usize]));
    tr.send(&values);
    Ok(compact_openings(&y, batch, values).0)
}
pub fn verify_compact(tr: &mut impl VerifierTr, log: usize) -> Result<[(Vec<K>, K); 3]> {
    let (r, v) = outer::verify(tr, log)?;
    tr.check_grind(0)?;
    let rho = tr.challenges(3);
    let (matrix, constant) = wiring(&r, &rho, compact_offset);
    let (y, terminal) = verify_rounds(tr, dot(&rho, &v) + constant, LOCAL_BITS, 2, 1)?;
    let (claims, value) = compact_openings(&y, &r.suffix[ROW_BITS..], tr.recv(3)?.try_into().unwrap());
    if terminal != dot(&matrix, &eq_table(&y)) * value {
        return Err(Error::Reject("Keccak compact inner sumcheck"));
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::TestRng;

    // Use unrelated states so C cannot be reconstructed from honest products.
    // Check the transpose against the two original χ residuals, including ι.
    #[test]
    fn paired_wiring_matches_individual_outputs() {
        let mut rng = TestRng(0x5ca1);
        let states: [State; 25] = std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
        let mut z = vec![zero(); WORDS * 64];
        for (r, state) in states.iter().enumerate() {
            for (j, &lane) in state.iter().enumerate() {
                for i in 0..64 {
                    if lane >> i & 1 != 0 {
                        z[64 * (compact_offset(r) + j) + i] = one();
                    }
                }
            }
        }
        for alpha in [zero(), one(), rng.k()] {
            let point = outer::RowWeights {
                alpha,
                lane: eq_table(&rng.ks(6)),
                suffix: rng.ks(ROW_BITS),
            };
            let w = eq_table(&point.suffix);
            let bits = ByteTables::new(&point.lane);
            let eval = |lane| bits.sum_bits(&[lane]);
            let mut expected = [zero(); 3];
            for (r, rc) in RC.into_iter().enumerate() {
                let b = linear(&states[r]);
                let mut post = states[r + 1];
                post[0] ^= rc;
                for cycle in 0..5 {
                    for x in [0, 2, 4] {
                        let j = 5 * cycle + x;
                        let e = w[chi_index(r, j)];
                        let f = if x == 4 { zero() } else { e * alpha };
                        let k = neighbor(j, 1);
                        let h = neighbor(j, 3);
                        expected[0] += e * eval(b[neighbor(j, 2)]);
                        expected[1] += e * eval(!b[k]) + f * eval(b[h]);
                        expected[2] += e * eval(post[j] ^ b[j]) + f * eval(post[k] ^ b[k] ^ b[h]);
                    }
                }
            }
            for i in 0..3 {
                let mut rho = [zero(); 3];
                rho[i] = one();
                let (matrix, constant) = wiring(&point, &rho, compact_offset);
                assert_eq!(dot(&matrix, &z) + constant, expected[i]);
            }
        }
    }
}
