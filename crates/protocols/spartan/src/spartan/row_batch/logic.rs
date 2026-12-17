//! Quartic cycle sumcheck. On Boolean cycles the row kernels can materialize
//! B + g*U. After binding a cycle variable the factors must fold separately.
use super::*;
use nullstar_circuit::circuit::gates;

pub(super) fn row_view(c: &Circuit) -> Circuit {
    let mut view = c.clone();
    let scratch = &c.segments["c0.and"];
    for (i, &v) in scratch.iter().enumerate().skip(1) {
        view.f2[i][1].push(v);
    }
    view
}

// The first carry uses the usual adder relation. Its incoming carry is
// already zero on every logic instruction. U is zero outside rows 1..63.
pub(super) fn extra(c: &Circuit, weights: &[K], z: &[K]) -> [K; 2] {
    let u = gates::carries(c)
        .into_iter()
        .zip(&weights[1..64])
        .fold(zero(), |a, (y, &w)| a + w * z[y]);
    let g = gates::selector(c).into_iter().fold(zero(), |a, y| a + z[y]);
    [u, g]
}

pub(super) fn add_weights(c: &Circuit, weights: &[K], rho: &[K], out: &mut [K]) {
    for (y, &w) in gates::carries(c).into_iter().zip(&weights[1..64]) {
        out[y] += rho[6] * w;
    }
    for y in gates::selector(c) {
        out[y] += rho[7];
    }
}

pub(super) fn bind(state: &mut GruenClaim, tau: K, msg: &[K], r: K) -> Result<()> {
    let s = gruen_coeffs(state.claim, state.pi, tau, msg[0], &msg[1..])?;
    state.claim = poly_eval(&s, r);
    state.pi *= eq1(tau, r);
    Ok(())
}

type Row = [K; WIDTH];

// Return q0, q2 and q3 of AB + PQ + C + A*G*U. The running claim
// determines q1. B, C and U already include the binary mixing factor.
#[inline(always)]
fn coeffs(a: Row, b: Row) -> [K; 3] {
    let [x, y, p, q, c, u, g] = a;
    let [dx, dy, dp, dq, _, du, dg]: Row = std::array::from_fn(|i| a[i] + b[i]);
    // An interval with no active logic instructions has zero selector
    // on both halves. Its cycle polynomial is only quadratic.
    if g == zero() && dg == zero() {
        return [x * y + p * q + c, dx * dy + dp * dq, zero()];
    }
    let mut linear = Wide::zero();
    linear.madd2(V::of(du), V::of(g));
    linear.madd2(V::of(u), V::of(dg));
    let cross = du * dg;
    let mut quadratic = Wide::zero();
    quadratic.madd2(V::of(dx), V::of(dy).add(linear.reduced()));
    quadratic.madd2(V::of(dp), V::of(dq));
    quadratic.madd2(V::of(x), V::of(cross));
    [x * (y + u * g) + p * q + c, quadratic.get(), dx * cross]
}

// A tile starts with four cycles per record. The existing cache uses 17 words
// (four field columns per cycle plus four packed guard masks). Two more words
// hold four 63-bit carry masks, with the selector in each spare high bit.
// After the first fold, two seven-field rows fit in those same 19 words.
const TILE_BITS: usize = 10;
const RECORD: usize = 19;
const WIDTH: usize = 7;

struct Decoder {
    guards: ByteTables,
    mask: ByteTables,
}

// Guards occupy at most 32 bits and carries exactly 63. Padding the
// weights makes the number of byte lookups static for both forms.
#[inline]
fn lookup<const N: usize>(tables: &ByteTables, bits: u64) -> K {
    let tables = tables
        .tables
        .first_chunk::<N>()
        .expect("padded decoder tables");
    tables
        .iter()
        .zip(bits.to_le_bytes())
        .fold(V::zero(), |sum, (table, byte)| {
            sum.add(V::at(table, byte as usize))
        })
        .get()
}

impl Decoder {
    fn new(weights: &[K], guards: usize, lambda: K, scale: K) -> Self {
        let mut guard_weights = [zero(); 32];
        for (dst, &w) in guard_weights[..guards].iter_mut().zip(weights) {
            *dst = scale * w;
        }
        let mixed = lambda * scale;
        let carry_weights: [K; 63] = std::array::from_fn(|i| mixed * weights[i + 1]);
        Self {
            guards: ByteTables::new(&guard_weights),
            mask: ByteTables::new(&carry_weights),
        }
    }

    // In the first round the cache already holds M = B + U*G at both
    // endpoints. Along the line, B(t) + U(t)*G(t) equals the interpolation
    // of M plus (t + t²)*dU*dG. The selector G is a bit, so dU*dG only
    // needs one mask lookup when the two selector bits differ.
    #[inline(never)]
    fn first_coeffs(&self, raw: &[u128], flags: &[u128], lo: &[K]) -> [Wide; 3] {
        debug_assert_eq!(raw.len(), 17 * (lo.len() / 2));
        debug_assert_eq!(flags.len(), lo.len());
        let mut acc = [Wide::zero(); 3];
        for ((record, flags), weights) in raw
            .chunks_exact(17)
            .zip(flags.chunks_exact(2))
            .zip(lo.chunks_exact(2))
        {
            for side in 0..2 {
                let weight = Mul::new(weights[side]);
                let row = &record[8 * side..8 * side + 8];
                let guards = (record[16] >> (64 * side)) as u64;
                let p = lookup::<4>(&self.guards, guards);
                let dp = lookup::<4>(&self.guards, guards ^ (guards >> 32));
                let x = V::at_raw(row, 0);
                let m = V::at_raw(row, 1);
                let q = V::at_raw(row, 2);
                let x1 = V::at_raw(row, 4);
                let dx = x.add(x1);

                // Reduce each coefficient only once before weighting it.
                let mut q0 = Wide::zero();
                q0.madd2(x, m);
                q0.madd2(V::of(p), q);
                acc[0].madd(&weight, q0.reduced().add(V::at_raw(row, 3)));

                let mut q2 = Wide::zero();
                q2.madd2(dx, m.add(V::at_raw(row, 5)));
                q2.madd2(V::of(dp), q.add(V::at_raw(row, 6)));
                let diff = (flags[side] ^ (flags[side] >> 64)) as u64;
                if diff >> 63 != 0 {
                    // The selector bit has table weight zero.
                    let cross = Mul::new(lookup::<8>(&self.mask, diff));
                    q2.madd(&cross, x1);
                    acc[2].madd(&weight, cross.mul(dx));
                }
                acc[1].madd(&weight, q2.reduced());
            }
        }
        acc
    }

    #[cfg(test)]
    fn unpack(&self, tile: &[u128], groups: usize, j: usize) -> Row {
        let rec = &tile[17 * (j / 4)..];
        let k = j % 4;
        let flags = (tile[17 * groups + j / 2] >> (64 * (j % 2))) as u64;
        let on = flags >> 63 != 0;
        let u = self.mask.sum_bits(&[flags & (u64::MAX >> 1)]);
        let masked = K::from_raw(rec[4 * k + 1]);
        [
            K::from_raw(rec[4 * k]),
            if on { masked + u } else { masked },
            self.guards
                .sum_bits(&[((rec[16] >> (32 * k)) as u32) as u64]),
            K::from_raw(rec[4 * k + 2]),
            K::from_raw(rec[4 * k + 3]),
            u,
            if on { one() } else { zero() },
        ]
    }
}

// Fold packed rows directly. Each decoded lookup includes its endpoint's
// factor (1+r or r), so P, U and G need only additions. Undo the cached
// selector masking of B with the same two scaled U values.
struct FirstFold {
    endpoints: [Decoder; 2],
    factors: [K; 2],
    m: Mul,
}

impl FirstFold {
    fn new(weights: &[K], guards: usize, lambda: K, r: K) -> Self {
        let factors = [one() + r, r];
        Self {
            endpoints: factors.map(|scale| Decoder::new(weights, guards, lambda, scale)),
            factors,
            m: Mul::new(r),
        }
    }

    #[inline(always)]
    fn pair(&self, record: &[u128], flags: u128, side: usize) -> Row {
        let row = &record[8 * side..8 * side + 8];
        let guards = (record[16] >> (64 * side)) as u64;
        let p = lookup::<4>(&self.endpoints[0].guards, guards)
            + lookup::<4>(&self.endpoints[1].guards, guards >> 32);
        let left = flags as u64;
        let right = (flags >> 64) as u64;
        let u0 = lookup::<8>(&self.endpoints[0].mask, left);
        let u1 = lookup::<8>(&self.endpoints[1].mask, right);
        let column = |i| self.m.fold(V::at_raw(row, i), V::at_raw(row, i + 4)).get();
        let mut b = column(1);
        let mut g = zero();
        if left >> 63 != 0 {
            b += u0;
            g += self.factors[0];
        }
        if right >> 63 != 0 {
            b += u1;
            g += self.factors[1];
        }
        [column(0), b, p, column(2), column(3), u0 + u1, g]
    }
}

#[test]
fn first_round_matches_unpacked_coefficients_for_each_selector_pair() {
    let weights: Vec<_> = (0..64).map(|i| K::from_raw(1 << i)).collect();
    let lambda = K::from_raw(0xabcdef0123456789_00eeeeddccbbaa99);
    let r = K::from_raw(0x941d049827865abc_443322110000ffff);
    let decoder = Decoder::new(&weights, 29, lambda, one());
    let first = FirstFold::new(&weights, 29, lambda, r);
    let mut tile: [u128; RECORD] =
        std::array::from_fn(|i| (i as u128 + 1).wrapping_mul(0x9e3779b97f4a7c15_6a09e667f3bcc909));
    for selectors in 0..4u128 {
        for pair in 0..2 {
            let flags = &mut tile[17 + pair];
            *flags &= !((1 << 63) | (1 << 127));
            *flags |= ((selectors & 1) << 63) | ((selectors >> 1) << 127);
            let [a, b] = [0, 1].map(|i| decoder.unpack(&tile, 1, pair * 2 + i));
            let mut lo = [zero(); 2];
            lo[pair] = one();
            let acc = decoder.first_coeffs(&tile[..17], &tile[17..], &lo);
            assert_eq!(acc.map(Wide::get), coeffs(a, b));
            assert_eq!(
                first.pair(&tile, tile[17 + pair], pair),
                fold(&Mul::new(r), a, b)
            );
        }
    }
}

#[inline(always)]
fn load(tile: &[u128], j: usize) -> Row {
    std::array::from_fn(|i| K::from_raw(tile[WIDTH * j + i]))
}

#[inline(always)]
fn fold(m: &Mul, a: Row, b: Row) -> Row {
    std::array::from_fn(|i| m.fold(V::of(a[i]), V::of(b[i])).get())
}

// The packed and dense rounds have distinct load paths. Specialize the
// inner loop for each and read all four input rows before overwriting
// the compacted output prefix. Keep each tile loop separate from the
// Rayon dispatch so the two folded rows stay local to the loop.
#[inline(never)]
fn compact(tile: &mut [u128], lo: &[K], read: impl Fn(&[u128], usize) -> [Row; 2]) -> [Wide; 3] {
    let mut acc = [Wide::zero(); 3];
    for (j, &w) in lo.iter().enumerate() {
        let [a, b] = read(tile, j);
        let out = &mut tile[2 * WIDTH * j..2 * WIDTH * (j + 1)];
        out[..WIDTH].copy_from_slice(&a.map(K::to_raw));
        out[WIDTH..].copy_from_slice(&b.map(K::to_raw));
        let weight = Mul::new(w);
        for (sum, q) in acc.iter_mut().zip(coeffs(a, b)) {
            sum.madd(&weight, V::of(q));
        }
    }
    acc
}

fn send<P: ProverTr>(tr: &mut P, state: &mut GruenClaim, tau: K, msg: [K; 3]) -> Result<K> {
    tr.send(&msg);
    tr.grind(G_CYCLE);
    let r = tr.challenge();
    bind(state, tau, &msg, r)?;
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove<P: ProverTr>(
    tr: &mut P,
    state: &mut GruenClaim,
    tu: &[K],
    weights: &[K],
    c: &Circuit,
    planes: &Planes,
    lambda: K,
    fill: impl Fn(usize, &mut [u128]) + Sync,
) -> Result<Vec<K>> {
    let decoder = Decoder::new(weights, c.f128.len(), lambda, one());
    let carry = gates::carries(c);
    let selector = gates::selector(c);
    let plan = planes.plan(&[&carry[..63], &selector].concat());
    let tile_bits = TILE_BITS.min(tu.len());
    let groups = 1usize << (tile_bits - 2);
    let stride = RECORD * groups;
    let mut hi = eq_table_par(&tu[tile_bits..]);
    // Whole tiles in the constant tail have identical low-round polynomials.
    // Keep one tile with their combined weight. A partial or exceptional
    // last tile still reads its own witness at the original offset.
    let hole = hole_blocks(hi.len(), (1 << tile_bits) / 64, &planes.tail_chunks());
    let skipped = hole.len().saturating_sub(1);
    if skipped != 0 {
        hi[hole.start] = hole_mass(&hi, hole.clone());
        hi.drain(hole.start + 1..hole.end);
    }
    let mut data = nullstar_runtime::pool::take::<u128>(hi.len() * stride);
    let mut point = Vec::with_capacity(tu.len());
    // Split the equality polynomial at the tile boundary. All low rounds
    // reuse the same high weights and need only a tile-sized low table.
    for k in 0..tile_bits {
        let _round = span(match k {
            0 => "row_batch.bind.build",
            1 => "row_batch.bind.first_fold",
            _ => "row_batch.bind.dense_fold",
        });
        let lo = eq_table(&tu[k + 1..tile_bits]);
        let prev = point.last().copied().map(Mul::new);
        let first = (k == 1).then(|| FirstFold::new(weights, c.f128.len(), lambda, point[0]));
        let msg = data
            .par_chunks_mut(stride)
            .enumerate()
            .map_init(
                || (k == 0).then(|| planes.buf()),
                |buf, (block, tile)| {
                    let acc = if let Some(buf) = buf {
                        let source = if block > hole.start {
                            block + skipped
                        } else {
                            block
                        };
                        let start = source << tile_bits;
                        let (raw, flags) = tile.split_at_mut(17 * groups);
                        fill(start, raw);
                        for (w, dst) in flags.chunks_exact_mut(32).enumerate() {
                            let cw = planes.chunk_plan(start / 64 + w, plan.as_ref(), buf);
                            let mut bits = [0u64; 64];
                            for (d, &y) in bits.iter_mut().zip(&carry[..63]) {
                                *d = cw[y];
                            }
                            bits[63] = selector.iter().fold(0, |s, &y| s ^ cw[y]);
                            nullstar_witness::transpose64(&mut bits);
                            for (out, pair) in dst.iter_mut().zip(bits.chunks_exact(2)) {
                                *out = pair[0] as u128 | (pair[1] as u128) << 64;
                            }
                        }
                        decoder.first_coeffs(raw, flags, &lo)
                    } else if let Some(first) = &first {
                        let (packed, flags) = tile.split_at_mut(17 * groups);
                        compact(packed, &lo, |raw, j| {
                            let record = &raw[17 * j..17 * (j + 1)];
                            [
                                first.pair(record, flags[2 * j], 0),
                                first.pair(record, flags[2 * j + 1], 1),
                            ]
                        })
                    } else {
                        let m = prev
                            .as_ref()
                            .expect("dense rounds follow the first binding");
                        compact(tile, &lo, |raw, j| {
                            let i = 4 * j;
                            [
                                fold(m, load(raw, i), load(raw, i + 1)),
                                fold(m, load(raw, i + 2), load(raw, i + 3)),
                            ]
                        })
                    };
                    acc.map(|x| x.get() * hi[block])
                },
            )
            .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        point.push(send(tr, state, tu[k], msg)?);
    }
    let _high = span("row_batch.bind.high");
    // Only one row per tile survives. Release the packed table before the
    // high rounds, which now work on at most 1/1024 of the original rows.
    let m = Mul::new(point[tile_bits - 1]);
    let mut rows: Vec<Row> = data
        .par_chunks(stride)
        .map(|tile| fold(&m, load(tile, 0), load(tile, 1)))
        .collect();
    nullstar_runtime::pool::give(data);
    // Restore every high coordinate before binding any of them.
    if skipped != 0 {
        let row = rows[hole.start];
        rows.splice(hole.start..hole.start, std::iter::repeat_n(row, skipped));
    }
    for (k, &tau) in tu.iter().enumerate().skip(tile_bits) {
        let e = eq_table_par(&tu[k + 1..]);
        let msg = rows
            .par_chunks_exact(2)
            .zip(e.par_iter())
            .with_min_len(1024)
            .fold(
                || [zero(); 3],
                |mut acc, (pair, &w)| {
                    let q = coeffs(pair[0], pair[1]);
                    for i in 0..3 {
                        acc[i] += q[i] * w;
                    }
                    acc
                },
            )
            .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        let r = send(tr, state, tau, msg)?;
        point.push(r);
        if rows.len() > 2 {
            rows = rows
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|v| std::array::from_fn(|i| v[0][i] + r * (v[0][i] + v[1][i])))
                .collect();
        }
    }
    Ok(point)
}
