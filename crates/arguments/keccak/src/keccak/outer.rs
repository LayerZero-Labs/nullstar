//! A 64-node univariate zerocheck for the lane bits, followed by the
//! equality-weighted sumcheck over lane words and independent hashes.
use super::{circuit::{CHI_ROWS, PAIRS, ROW_BITS}, module::ChiRows, Packing};
use nullstar_polynomial::eq::{eq_eval, eq_table, ByteTables};
use nullstar_field::simd::{mul, Mul, Wide, V};
use nullstar_field::flock::{from_flock, to_flock};
use nullstar_transcript::*;
use nullstar_runtime::measure::span;
use nullstar_spartan::kernels::small_round;
use nullstar_sumcheck::GruenClaim;
use flock_core::field::F8;
use flock_core::ntt::{AdditiveNttGf8, InvNttTableByteSingleGf8};
use flock_core::zerocheck::multilinear::{interpolate_at_z_combined, lagrange_weights_naive};
use flock_core::zerocheck::univariate_skip_optimized::{
    medium_challenges_ghash, try_round1_lane_products, small_challenges_ghash,
};
use rayon::prelude::*;
use std::sync::OnceLock;

const SKIP: usize = 6;
const LANES: usize = 1 << SKIP;
// The interpolant has degree at most 127 over the two 64-node cosets.
const SKIP_GRIND_LOSS: u64 = 2 * LANES as u64 - 1;
type Sides = [K; 3];
// Switch to a streamed first fold above 4 GiB of dense field rows.
const DIRECT_ENTRIES: usize = ((4u64 << 30) / std::mem::size_of::<Sides>() as u64) as usize;

pub(super) struct RowWeights {
    pub alpha: K,
    pub lane: Vec<K>,
    pub suffix: Vec<K>,
}

// The first seven equality coordinates encode a basis of the binary field.
// A nonzero Boolean residual in these 128 rows cannot cancel. The rest of
// the equality point is sampled after the commitment.
fn equality_point(random: Vec<K>) -> Vec<K> {
    small_challenges_ghash()
        .into_iter()
        .chain(medium_challenges_ghash())
        .map(from_flock)
        .chain(random)
        .collect()
}

fn skip_weights(u: K) -> Vec<K> {
    lagrange_weights_naive(SKIP, to_flock(u))
        .into_iter()
        .map(from_flock)
        .collect()
}

fn skip_claim(message: &[K], u: K) -> K {
    let evaluations: Vec<_> = message.iter().copied().map(to_flock).collect();
    from_flock(interpolate_at_z_combined(&evaluations, SKIP, to_flock(u)))
}

fn skip_message(rows: &ChiRows, tau: &[K], batch: &[K], alpha: K) -> Result<Vec<K>> {
    static TABLE: OnceLock<InvNttTableByteSingleGf8> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        InvNttTableByteSingleGf8::new(
            &AdditiveNttGf8::new(SKIP, F8::ZERO),
            &AdditiveNttGf8::new(SKIP, F8(LANES as u8)),
        )
    });
    // The binary skip kernel weights 128-row windows independently.
    // Append the second products on a window boundary. Their low seven
    // equality coordinates match the first products exactly.
    const SECOND: usize = CHI_ROWS.next_multiple_of(128);
    let high = eq_table(&tau[7..ROW_BITS]);
    let windows: Vec<_> = high[..SECOND / 128].iter().copied()
        .chain(high[..PAIRS.div_ceil(128)].iter().map(|&w| alpha * w))
        .map(to_flock).collect();
    let weights: Vec<_> = batch.iter().copied().map(to_flock).collect();
    let sum = try_round1_lane_products(SECOND + PAIRS, &weights, &windows, table, |i, block| {
        block[CHI_ROWS..SECOND].fill([0; 2]);
        rows.visit(i, true, |j, [x, y, z]| {
            block[j] = [x, y];
            if j < PAIRS {
                block[SECOND + j] = [x, z];
            }
        })
    })?;
    Ok(sum.into_iter().map(from_flock).collect())
}
fn moments(l: Sides, h: Sides) -> (K, K) {
    (l[0] * l[1] + l[2], (l[0] + h[0]) * (l[1] + h[1]))
}

fn add((a, b): (K, K), (c, d): (K, K)) -> (K, K) {
    (a + c, b + d)
}

fn lane_grid(block: &[[u64; 3]], bits: &LaneTables, weights: &[Mul]) -> [K; 9] {
    let mut sum = [Wide::zero(); 9];
    for (four, w) in block.chunks(4).zip(weights) {
        let [p, q, r, s] = std::array::from_fn(|i| {
            four.get(i)
                .map_or([zero(); 3], |row| lane_values(row, bits))
        });
        let mut sample = |i: usize, a: K, b: K, c: K| sum[i].madd(w, V::of(a * b + c));
        for (i, [a, b, c]) in [(0, p), (1, q), (3, r), (4, s)] {
            sample(i, a, b, c);
        }
        for (i, l, h) in [(2, p, q), (5, r, s), (6, p, r), (7, q, s)] {
            sample(i, l[0] + h[0], l[1] + h[1], zero());
        }
        sample(
            8,
            p[0] + q[0] + r[0] + s[0],
            p[1] + q[1] + r[1] + s[1],
            zero(),
        );
    }
    sum.map(Wide::get)
}

struct LaneTables {
    base: ByteTables,
    paired: ByteTables,
}

impl LaneTables {
    fn new(weights: &[K], alpha: K) -> Self {
        Self {
            base: ByteTables::new(weights),
            paired: ByteTables::new(&weights.iter().map(|&w| w * alpha).collect::<Vec<_>>()),
        }
    }
}

#[inline]
fn lane_values(&[x, y, z]: &[u64; 3], bits: &LaneTables) -> Sides {
    let sum = |w: u64, table: &ByteTables| {
        (0..8).fold(V::zero(), |s, i| {
            s.add(V::at(&table.tables[i], ((w >> (8 * i)) & 255) as usize))
        })
    };
    let mut b = sum(y, &bits.base);
    let mut c = sum(x & y, &bits.base);
    if z != 0 {
        b = b.add(sum(z, &bits.paired));
        c = c.add(sum(x & z, &bits.paired));
    }
    [sum(x, &bits.base).get(), b.get(), c.get()]
}

/// Bind one axis of a block-diagonal table. Fold each pair while accumulating
/// the next round's message from the newly folded values in registers.
fn bind_axis(
    tr: &mut impl ProverTr,
    g: &mut GruenClaim,
    point: &mut Vec<K>,
    tau: &[K],
    high: &[K],
    mut data: Vec<Sides>,
    mut stride: usize,
) -> Result<Vec<Sides>> {
    // A single long block would leave just one worker for the entire
    // copy axis. Factor the equality tensor once and bind the low bits
    // in parallel. Only the last tile can require extra zero rows.
    if high.len() == 1 && high[0] == one() && stride >= 1 << 12 && tau.len() >= 12 {
        const LOW: usize = 8;
        let tile = 1 << LOW;
        let blocks = stride.div_ceil(tile);
        data.resize(blocks * tile, [zero(); 3]);
        let (lo, hi) = tau.split_at(LOW);
        let weights = eq_table(hi);
        let data = bind_axis(tr, g, point, lo, &weights[..blocks], data, tile)?;
        return bind_axis(tr, g, point, hi, high, data, blocks);
    }
    let pitch = stride;
    let mut previous: Option<K> = None;
    let zeros = [zero(); 3];
    for (k, &t) in tau.iter().enumerate() {
        let low: Vec<_> = eq_table(&tau[k + 1..]).into_iter().map(Mul::new).collect();
        let width = if previous.is_some() {
            stride.div_ceil(2)
        } else {
            stride
        };
        let multiplier = previous.map(Mul::new);
        let (q0, qi) = data
            .par_chunks_mut(pitch)
            .zip(high)
            .map(|(block, &weight)| {
                let mut sums = [Wide::zero(); 2];
                for (pair, w) in low.iter().take(width.div_ceil(2)).enumerate() {
                    let left = 2 * pair;
                    let (l, h) = if let Some(r) = &multiplier {
                        let mut fold = |i: usize| {
                            let a = block[2 * i];
                            let b = if 2 * i + 1 < stride {
                                block[2 * i + 1]
                            } else {
                                zeros
                            };
                            let value = std::array::from_fn(|j| {
                                let x = V::of(a[j]);
                                x.add(r.mul(x.add(V::of(b[j])))).get()
                            });
                            block[i] = value;
                            value
                        };
                        (
                            fold(left),
                            if left + 1 < width {
                                fold(left + 1)
                            } else {
                                zeros
                            },
                        )
                    } else {
                        (
                            block[left],
                            if left + 1 < width {
                                block[left + 1]
                            } else {
                                zeros
                            },
                        )
                    };
                    let [x, y, z] = l.map(V::of);
                    sums[0].madd(w, mul(x, y).add(z));
                    sums[1].madd(w, mul(x.add(V::of(h[0])), y.add(V::of(h[1]))));
                }
                (weight * sums[0].get(), weight * sums[1].get())
            })
            .reduce(|| (zero(), zero()), add);
        stride = width;
        let r = g.round(tr, t, q0, &[qi], 2)?;
        point.push(r);
        previous = Some(r);
    }
    Ok(data
        .par_chunks(pitch)
        .map(|block| match previous {
            Some(r) => {
                let h = if stride == 2 { block[1] } else { zeros };
                std::array::from_fn(|i| block[0][i] + r * (block[0][i] + h[i]))
            }
            None => block[0],
        })
        .collect())
}

pub(super) fn prove(
    tr: &mut impl ProverTr,
    rows: ChiRows,
    packing: Packing,
) -> Result<(RowWeights, Sides)> {
    let stride = CHI_ROWS;
    let n = ROW_BITS + SKIP + packing.batch_bits();
    tr.grind(grind_bits(n as u64));
    let mut random = tr.challenges(n - SKIP - 7 + 1);
    let alpha = random.pop().unwrap();
    let tau = equality_point(random);
    let phase = span("keccak.chi.skip");
    let batch = packing.block_weights(&tau[ROW_BITS..], rows.blocks);
    let message = skip_message(&rows, &tau, &batch, alpha)?;
    tr.send(&message);
    tr.grind(grind_bits(SKIP_GRIND_LOSS));
    let u = tr.challenge();
    let lane = skip_weights(u);
    let mut g = GruenClaim {
        claim: skip_claim(&message, u),
        pi: one(),
    };
    let mut point = Vec::with_capacity(n - SKIP);

    drop(phase);
    let phase = span("keccak.chi.fold");
    let bits = LaneTables::new(&lane, alpha);
    let word_tau = &tau[..ROW_BITS];
    let phase_rows = span("keccak.chi.rows");
    let direct = rows.blocks * stride <= DIRECT_ENTRIES / 2;
    let bound = if direct {
        0
    } else {
        // Reduce the initial field table before materializing it. Two folds
        // keep the largest workload inside the previous prover's memory bound.
        let bound = if rows.blocks * stride <= DIRECT_ENTRIES {
            1
        } else {
            2
        };
        let weights: Vec<_> = eq_table(&word_tau[bound..])
            .into_iter()
            .map(Mul::new)
            .collect();
        if bound == 1 {
            let (a, b) = (0..rows.blocks)
                .into_par_iter()
                .zip(&batch)
                .map(|(i, &e)| {
                    let block = rows.block(i);
                    let mut sums = [Wide::zero(); 2];
                    for (pair, w) in block.chunks(2).zip(&weights) {
                        let l = lane_values(&pair[0], &bits);
                        let h = pair
                            .get(1)
                            .map_or([zero(); 3], |row| lane_values(row, &bits));
                        let (p, q) = moments(l, h);
                        sums[0].madd(w, V::of(p));
                        sums[1].madd(w, V::of(q));
                    }
                    (e * sums[0].get(), e * sums[1].get())
                })
                .reduce(|| (zero(), zero()), add);
            point.push(g.round(tr, word_tau[0], a, &[b], 2)?);
        } else {
            let grid = (0..rows.blocks)
                .into_par_iter()
                .zip(&batch)
                .map(|(i, &e)| lane_grid(&rows.block(i), &bits, &weights).map(|v| v * e))
                .reduce(|| [zero(); 9], |a, b| std::array::from_fn(|i| a[i] + b[i]));
            for k in 0..bound {
                let (a, b) = small_round(&grid, &point, &word_tau[k + 1..bound]);
                point.push(g.round(tr, word_tau[k], a, &[b], 2)?);
            }
        }
        bound
    };
    // Use the indexed writer below also in the direct case. This avoids
    // concatenating independently allocated vectors of full field rows.
    let tables: Vec<_> = if direct {
        vec![bits]
    } else {
        eq_table(&point)
            .into_iter()
            .map(|e| LaneTables::new(&lane.iter().map(|&x| e * x).collect::<Vec<_>>(), alpha))
            .collect()
    };
    let width = tables.len();
    let groups = stride.div_ceil(width);
    let len = groups * rows.blocks;
    let mut data = Vec::<Sides>::with_capacity(len);
    data.spare_capacity_mut()[..len]
        .par_chunks_mut(groups)
        .enumerate()
        .for_each(|(i, out)| {
            let block = rows.block(i);
            if direct {
                for (dst, row) in out.iter_mut().zip(&block) {
                    dst.write(lane_values(row, &tables[0]));
                }
            } else {
                for (dst, lanes) in out.iter_mut().zip(block.chunks(width)) {
                    let mut value = [zero(); 3];
                    for (row, table) in lanes.iter().zip(&tables) {
                        let v = lane_values(row, table);
                        for (x, y) in value.iter_mut().zip(v) {
                            *x += y;
                        }
                    }
                    dst.write(value);
                }
            }
        });
    // SAFETY: each block fills groups slots. In direct mode width is
    // one and groups equals block.len(). Otherwise chunks cover the tail.
    unsafe { data.set_len(len) };
    drop(phase_rows);
    let phase_words = span("keccak.chi.words");
    let data = bind_axis(
        tr,
        &mut g,
        &mut point,
        &word_tau[bound..],
        &batch,
        data,
        groups,
    )?;
    drop(phase_words);
    let phase_copies = span("keccak.chi.copies");
    let data = if packing.copies == 1 {
        data
    } else {
        let mut padded = vec![[zero(); 3]; packing.block_index(data.len() - 1) + 1];
        for (i, v) in data.into_iter().enumerate() {
            padded[packing.block_index(i)] = v;
        }
        padded
    };
    let count = data.len();
    let data = bind_axis(
        tr,
        &mut g,
        &mut point,
        &tau[ROW_BITS..],
        &[one()],
        data,
        count,
    )?;
    drop(phase_copies);
    drop(phase);
    let v = data[0];
    if g.claim != g.pi * (v[0] * v[1] + v[2]) {
        return Err(Error::Witness("Keccak outer sumcheck"));
    }
    tr.send(&v);
    Ok((
        RowWeights {
            alpha,
            lane,
            suffix: point,
        },
        v,
    ))
}

pub(super) fn verify(tr: &mut impl VerifierTr, hash_bits: usize) -> Result<(RowWeights, Sides)> {
    let n = ROW_BITS + SKIP + hash_bits;
    tr.check_grind(grind_bits(n as u64))?;
    let mut random = tr.challenges(n - SKIP - 7 + 1);
    let alpha = random.pop().unwrap();
    let tau = equality_point(random);
    let message = tr.recv(LANES)?;
    tr.check_grind(grind_bits(SKIP_GRIND_LOSS))?;
    let u = tr.challenge();
    let (suffix, claim) = verify_rounds(tr, skip_claim(&message, u), tau.len(), 3, 2)?;
    let v: Sides = tr.recv(3)?.try_into().expect("three elements");
    if claim != eq_eval(&tau, &suffix) * (v[0] * v[1] + v[2]) {
        return Err(Error::Reject("Keccak outer sumcheck"));
    }
    Ok((
        RowWeights {
            alpha,
            lane: skip_weights(u),
            suffix,
        },
        v,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nullstar_transcript::{jt, TestRng};

    #[test]
    fn fixed_equality_coordinates_inject_all_binary_residuals() {
        let mut pivots = [0u128; 128];
        let weights = eq_table(&equality_point(Vec::new()));
        assert_eq!(weights.len(), 128);
        for weight in weights {
            let mut v = weight.to_raw();
            while v != 0 {
                let i = v.trailing_zeros() as usize;
                if pivots[i] == 0 {
                    pivots[i] = v;
                    break;
                }
                v ^= pivots[i];
            }
            assert_ne!(v, 0, "dependent fixed equality weights");
        }
    }

    #[test]
    fn tiled_axis_matches_zero_padded_dense_messages() {
        let mut rng = TestRng(7201);
        for len in [599usize, 4096, 4179, 8191] {
            let tau = rng.ks(len.next_power_of_two().trailing_zeros() as usize);
            let mut data: Vec<Sides> = (0..len).map(|_| [rng.k(),rng.k(),rng.k()]).collect();
            let claim = data.iter().zip(eq_table(&tau)).fold(zero(), |s,(v,w)| s + w * (v[0]*v[1]+v[2]));
            let mut g = GruenClaim { claim, pi: one() };
            let mut reference = g;
            let mut tr = jt::prover(b"chi-axis");
            let mut point = Vec::new();
            let out = bind_axis(&mut tr, &mut g, &mut point, &tau, &[one()], data.clone(), len).unwrap();
            let mut scalar = jt::prover(b"chi-axis");
            data.resize(len.next_power_of_two(), [zero(); 3]);
            for (i, &t) in tau.iter().enumerate() {
                let (mut q0, mut qi) = (zero(), zero());
                for (pair, w) in data.chunks_exact(2).zip(eq_table(&tau[i+1..])) {
                    let (a,b) = moments(pair[0], pair[1]);
                    q0 += w*a;
                    qi += w*b;
                }
                let r = reference.round(&mut scalar, t, q0, &[qi], 2).unwrap();
                assert_eq!(r, point[i]);
                data = data.chunks_exact(2).map(|p| std::array::from_fn(|j| p[0][j]+r*(p[0][j]+p[1][j]))).collect();
            }
            assert_eq!(tr.narg(), scalar.narg());
            assert_eq!(out, data);
            assert_eq!(g.claim, reference.claim);
        }
    }
}
