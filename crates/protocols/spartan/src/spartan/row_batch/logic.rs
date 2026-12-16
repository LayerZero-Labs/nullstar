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
#[inline]
fn coeffs(a: Row, b: Row) -> [K; 3] {
    let [x, y, p, q, c, u, g] = a;
    let [dx, dy, dp, dq, _, du, dg]: Row = std::array::from_fn(|i| a[i] + b[i]);
    let cross = du * dg;
    [
        x * (y + u * g) + p * q + c,
        dx * (dy + du * g + u * dg) + dp * dq + x * cross,
        dx * cross,
    ]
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

impl Decoder {
    #[inline]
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

#[inline]
fn load(tile: &[u128], j: usize) -> Row {
    std::array::from_fn(|i| K::from_raw(tile[WIDTH * j + i]))
}

#[inline]
fn fold(m: &Mul, a: Row, b: Row) -> Row {
    std::array::from_fn(|i| m.fold(V::of(a[i]), V::of(b[i])).get())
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
    let guards = ByteTables::new(&weights[..c.f128.len()]);
    let mask = ByteTables::new(
        &weights[1..64]
            .iter()
            .map(|&v| lambda * v)
            .collect::<Vec<_>>(),
    );
    let carry = gates::carries(c);
    let selector = gates::selector(c);
    let plan = planes.plan(&[&carry[..63], &selector].concat());
    let decoder = Decoder { guards, mask };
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
        let lo = eq_table(&tu[k + 1..tile_bits]);
        let prev = point.last().copied().map(Mul::new);
        let msg = data
            .par_chunks_mut(stride)
            .enumerate()
            .map_init(
                || planes.buf(),
                |buf, (block, tile)| {
                    if k == 0 {
                        let source = if block > hole.start { block + skipped } else { block };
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
                    }
                    let mut acc = [zero(); 3];
                    for (j, &w) in lo.iter().enumerate() {
                        let [a, b] = if let Some(m) = &prev {
                            // Read all four inputs before writing either result.
                            // Forward compaction cannot touch the next group.
                            let read = |i| {
                                if k == 1 {
                                    decoder.unpack(tile, groups, i)
                                } else {
                                    load(tile, i)
                                }
                            };
                            let pair = [0, 1].map(|d| {
                                let i = 4 * j + 2 * d;
                                fold(m, read(i), read(i + 1))
                            });
                            for (dst, row) in
                                tile[2 * WIDTH * j..].chunks_exact_mut(WIDTH).zip(pair)
                            {
                                dst.copy_from_slice(&row.map(K::to_raw));
                            }
                            pair
                        } else {
                            [0, 1].map(|d| decoder.unpack(tile, groups, 2 * j + d))
                        };
                        let q = coeffs(a, b);
                        for i in 0..3 {
                            acc[i] += q[i] * w;
                        }
                    }
                    acc.map(|x| x * hi[block])
                },
            )
            .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        point.push(send(tr, state, tu[k], msg)?);
    }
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
