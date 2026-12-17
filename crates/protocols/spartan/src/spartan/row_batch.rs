//! A common row challenge and a random mixture of the two residual polynomials.
//! Both families are zero padded to the same row domain.
use super::*;
use nullstar_field::simd::{Mul, Wide, V};
use nullstar_polynomial::eq::{eq_table_par, ByteTables};
use nullstar_runtime::measure::span;
use nullstar_sumcheck::tail::{hole_blocks, hole_mass};
use rayon::prelude::*;
mod cache;
mod logic;
pub mod skip;
// Five local challenges reduce 32 binary rows per tile. The transpose
// packs two differences per word and the subset sum uses four bytes.
const LOCAL: usize = 5;
const TILE_ROWS: usize = 1 << LOCAL;
const _: () = assert!(TILE_ROWS == 32 && kernels::MAX_ROWS == 128);
const MAX_TILES: usize = kernels::MAX_ROWS / TILE_ROWS;
const MAX_PAIRS: usize = MAX_TILES * (MAX_TILES - 1) / 2;

// Form the differences with tile zero before transposing. In the usual
// three-tile case the two differences fit in a single 64-bit word per side.
#[inline]
fn cross_chunk<const DIFFS: usize>(
    c: &Circuit,
    cw: &[u64],
    tabs: &[[K; 256]; 4],
    weights: &[K],
    acc: &mut [Wide; MAX_PAIRS],
) {
    let [a, b] = [0, 1].map(|side| {
        let mut rows = [0; kernels::MAX_ROWS];
        kernels::row_words(&c.f2, side, cw, &mut rows);
        let mut diffs = [0; kernels::MAX_ROWS];
        for j in 0..DIFFS {
            for i in 0..TILE_ROWS {
                diffs[j * TILE_ROWS + i] = rows[i] ^ rows[(j + 1) * TILE_ROWS + i];
            }
        }
        kernels::row_vectors(&diffs, DIFFS * TILE_ROWS)
    });

    let sums = |bits: [u64; 2]| -> [V; DIFFS] {
        std::array::from_fn(|j| {
            let word = (bits[j / 2] >> (TILE_ROWS * (j % 2))) as u32;
            let byte = |k: usize| V::at(&tabs[k], (word >> (8 * k)) as u8 as usize);
            byte(0).add3(byte(1), byte(2)).add(byte(3))
        })
    };
    for (t, &weight) in weights.iter().enumerate() {
        let (x, y) = (sums(a[t]), sums(b[t]));
        let factor = Mul::new(weight);
        for j in 0..DIFFS {
            // Pair (0, j+1) first, then (i+1, j+1). The common tile zero
            // cancels when adding two differences in characteristic two.
            let start = j * (j + 1) / 2;
            acc[start].madd(&factor, nullstar_field::simd::mul(x[j], y[j]));
            for i in 0..j {
                let product = nullstar_field::simd::mul(x[i].add(x[j]), y[i].add(y[j]));
                acc[start + i + 1].madd(&factor, product);
            }
        }
    }
}

// Only symmetric cross products survive evaluation against equal A and B row weights.
fn binary_upper(
    c: &Circuit,
    planes: &Planes,
    tu: &[K],
    weights: &[K],
    tail: &Range<usize>,
    diag: &[K],
) -> Vec<Vec<K>> {
    let tiles = diag.len();
    let mut m = vec![vec![zero(); tiles]; tiles];
    for (i, &d) in diag.iter().enumerate() {
        m[i][i] = d;
    }
    if tiles < 2 {
        return m;
    }
    let cols: Vec<_> =
        c.f2.iter()
            .flat_map(|r| r[..2].iter().flatten().copied())
            .collect();
    let plan = planes.plan(&cols);
    let tables = ByteTables::new(weights);
    let tabs = tables
        .tables
        .as_slice()
        .try_into()
        .expect("four bytes per binary tile");
    let split = tu.len().min(12);
    let lo = eq_table(&tu[..split]);
    let hi = eq_table_par(&tu[split..]);
    let per = lo.len() / 64;
    let hole = hole_blocks(hi.len(), per, tail);
    let eval = |w, buf: &mut nullstar_witness::ChunkBuf, acc: &mut [Wide; MAX_PAIRS], e: &[K]| {
        let cw = planes.chunk_plan(w, plan.as_ref(), buf);
        match tiles {
            2 => cross_chunk::<1>(c, cw, tabs, e, acc),
            3 => cross_chunk::<2>(c, cw, tabs, e, acc),
            4 => cross_chunk::<3>(c, cw, tabs, e, acc),
            _ => unreachable!("at most 128 binary rows"),
        }
    };
    let mut products = hi
        .par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        .map(|(h, &eh)| {
            let mut acc = [Wide::zero(); MAX_PAIRS];
            let mut buf = planes.buf();
            for (i, e) in lo.chunks_exact(64).enumerate() {
                eval(h * per + i, &mut buf, &mut acc, e);
            }
            acc.map(|v| eh * v.get())
        })
        .reduce(
            || [zero(); MAX_PAIRS],
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
        );
    if !hole.is_empty() {
        let mut acc = [Wide::zero(); MAX_PAIRS];
        eval(tail.start, &mut planes.buf(), &mut acc, &[one()]);
        let mass = hole_mass(&hi, hole);
        for (x, v) in products.iter_mut().zip(acc) {
            *x += mass * v.get();
        }
    }
    for j in 1..tiles {
        for i in 0..j {
            m[i][j] = products[j * (j - 1) / 2 + i] + diag[i] + diag[j];
        }
    }
    m
}

#[test]
fn symmetric_products_match_direct_tile_evaluation() {
    // A single chunk with distinct columns for each operand. Using basis
    // weights makes a tile evaluation exactly its 32-bit row mask.
    let mut c = Circuit::pair_table();
    c.z_bits = 8;
    let words: Vec<_> = (1..=256u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(i as u32))
        .collect();
    let planes = Planes::dense(256, 1, words.clone());
    let weights: Vec<_> = (0..TILE_ROWS).map(|i| K::from_raw(1 << i)).collect();
    let tu: Vec<_> = (2..8).map(K::from_raw).collect();
    let eq = eq_table(&tu);
    for live in [1usize, 32, 33, 64, 65, 75, 96, 97, 128] {
        c.f2 = (0..live)
            .map(|i| [vec![2 * i], vec![2 * i + 1], vec![]])
            .collect();
        let tiles = live.div_ceil(TILE_ROWS);
        let diag = vec![zero(); tiles];
        let upper = binary_upper(&c, &planes, &tu, &weights, &(0..0), &diag);
        for j in 1..tiles {
            for i in 0..j {
                let mut expected = zero();
                for (t, &e) in eq.iter().enumerate() {
                    let value = |tile: usize, side: usize| {
                        let first = tile * TILE_ROWS;
                        let end = (first + TILE_ROWS).min(live);
                        let mask = (first..end).fold(0, |mask, row| {
                            let bit = (words[2 * row + side] >> t) & 1;
                            mask | (bit << (row - first))
                        });
                        K::from_raw(mask as u128)
                    };
                    expected += e * (value(i, 0) + value(j, 0)) * (value(i, 1) + value(j, 1));
                }
                assert_eq!(upper[i][j], expected, "live={live}, pair=({i}, {j})");
            }
        }
    }
}

pub fn prove<P: ProverTr>(
    tr: &mut P,
    c: &Circuit,
    planes: &Planes,
    n: usize,
) -> Result<Vec<Claim>> {
    assert!(n >= 8 && planes.words * 64 == 1usize << n);
    assert!(c.f2.len() <= kernels::MAX_ROWS && c.f128.len() <= 32);
    let h = f2_row_vars(c).max(f128_row_vars(c));
    assert!(h >= LOCAL);
    tr.grind(grind_bits((n + h - 1) as u64));
    let tau = tr.challenges(n + h - 1);
    let tu = &tau[..n];
    let high = &tau[n..n + h - 2];
    let lambda = tau[n + h - 2];
    let tail = planes.tail_chunks();
    let view = c.gates.alu().then(|| logic::row_view(c));
    let rows = view.as_ref().unwrap_or(c);
    let packed = F128Rows::new(c);
    let row_timer = span("row_batch.rows");
    let timer = span("row_batch.local_moments");
    let grid = Grid::new(h);
    let (mut q, m, l) = f128_rows::row_moments(rows, &packed, planes, tu, &grid, LOCAL, &tail);
    drop(timer);
    // At a Boolean row the honest residual vanishes. Keep its A*B value
    // separately as the linear C moment. Infinity coordinates contain only
    // the product, since C has degree one in each row coordinate.
    let lin: Vec<_> = grid.binary[..c.f2.len()]
        .iter()
        .map(|&i| std::mem::replace(&mut q[i], zero()))
        .collect();
    let quotient = skip::samples(&grid, &q, &m, &l, high, lambda);
    tr.send(&quotient);
    tr.grind(skip::GRIND);
    let x = tr.challenge();
    let mut row = skip::coordinates(x).to_vec();
    let mut g = GruenClaim {
        claim: skip::claim(&quotient, x),
        pi: one(),
    };
    for k in 2..LOCAL {
        let (a, b) = small_round(&q, &row, &high[k - 1..]);
        let (p, v) = f128_round_msg(&m, &l, &high[k - 1..], &row);
        row.push(g.send_factored(tr, high[k - 2], lambda * a + p, lambda * b + v, G_ROW)?);
    }
    let weights = eq_table(&row);
    let width = weights.len();
    let tiles = c.f2.len().div_ceil(width);
    let linear: Vec<_> = lin
        .chunks(width)
        .map(|block| {
            block
                .iter()
                .zip(&weights)
                .fold(zero(), |s, (&x, &w)| s + x * w)
        })
        .collect();
    let w3 = kernels::grid_weights(&row);
    let diag: Vec<_> = (0..tiles)
        .map(|t| {
            linear[t]
                + q[grid.binary[t * width]..]
                    .iter()
                    .zip(&w3)
                    .fold(zero(), |s, (&x, &w)| s + x * w)
        })
        .collect();
    let timer = span("row_batch.binary_cross");
    let upper = binary_upper(rows, planes, tu, &weights, &tail, &diag);
    drop(timer);
    for k in LOCAL..h {
        let (a, b) = f128_round_msg(&upper, &linear, &high[k - 1..], &row[LOCAL..]);
        let (p, v) = f128_round_msg(&m, &l, &high[k - 1..], &row);
        row.push(g.send_factored(tr, high[k - 2], lambda * a + p, lambda * b + v, G_ROW)?);
    }
    drop(row_timer);
    let timer = span("row_batch.bind");
    let weights = eq_table(&row);
    let fill = f128_rows::cycle_cache_fill(rows, &packed, planes, &weights, lambda);
    let ru = if c.gates.alu() {
        let ru = logic::prove(tr, &mut g, tu, &weights, c, planes, lambda, fill)?;
        drop(timer);
        ru
    } else {
        let (mut batch, first) = cache::bind_first(tr, &mut g, tu, &weights, c, &tail, fill)?;
        drop(timer);
        let timer = span("row_batch.cycles");
        let mut ru = vec![first];
        ru.extend(batch.prove_factored(tr, G_CYCLE)?);
        drop(batch);
        drop(timer);
        ru
    };
    // Reconstruct the six matrix evaluations and, in ALU mode, the two additional forms.
    // The five cycle columns contain only the mixed C value.
    let z = z_at(c, planes, &ru, &tail);
    let mut values = [zero(); 6];
    for (i, r) in c.f2.iter().enumerate() {
        for side in 0..3 {
            values[side] += weights[i] * r[side].iter().fold(zero(), |s, &y| s + z[y]);
        }
    }
    for (i, r) in c.f128.iter().enumerate() {
        for side in 0..3 {
            values[3 + side] += weights[i]
                * r[side]
                    .iter()
                    .fold(zero(), |s, &(y, v)| s + K::from_raw(v) * z[y]);
        }
    }
    let mut values = values.to_vec();
    if c.gates.alu() {
        values.extend(logic::extra(c, &weights, &z));
    }
    tr.send(&values);
    tr.grind(0);
    let rho = tr.challenges(values.len());
    let claim = (0..values.len()).fold(zero(), |s, i| s + rho[i] * values[i]);
    let mut inner = inner_weights(c, &row, &row, &rho);
    if c.gates.alu() {
        logic::add_weights(c, &weights, &rho, &mut inner);
    }
    let (ry, ..) = dense_product_rounds(tr, inner, z.clone(), claim, c.z_bits, G_INNER);
    let blocks: Vec<_> = block_order(c)
        .into_iter()
        .map(|i| {
            let b = &c.blocks[i];
            (
                i,
                eq_table(&ry[..b.size.trailing_zeros() as usize])
                    .iter()
                    .zip(&z[b.base..])
                    .fold(zero(), |s, (&a, &v)| s + a * v),
            )
        })
        .collect();
    tr.send(&blocks.iter().map(|v| v.1).collect::<Vec<_>>());
    Ok(route_claims(c, &blocks, &ru, &ry))
}

pub fn verify<V: VerifierTr>(tr: &mut V, c: &Circuit, n: usize) -> Result<Vec<Claim>> {
    let h = f2_row_vars(c).max(f128_row_vars(c));
    tr.check_grind(grind_bits((n + h - 1) as u64))?;
    let tau = tr.challenges(n + h - 1);
    let lambda = tau[n + h - 2];
    let quotient = tr.recv(4)?;
    tr.check_grind(skip::GRIND)?;
    let x = tr.challenge();
    let mut row = skip::coordinates(x).to_vec();
    let mut g = GruenClaim {
        claim: skip::claim(&quotient, x),
        pi: one(),
    };
    let mut read = |point: &[K], grind| -> Result<Vec<K>> {
        let mut r = Vec::with_capacity(point.len());
        for &t in point {
            let q = tr.recv(2)?;
            tr.check_grind(grind)?;
            let x = tr.challenge();
            g.bind_factored(t, q[0], q[1], x)?;
            r.push(x);
        }
        Ok(r)
    };
    row.extend(read(&tau[n..n + h - 2], G_ROW)?);
    let ru = if c.gates.alu() {
        let mut ru = Vec::with_capacity(n);
        for &t in &tau[..n] {
            let msg = tr.recv(3)?;
            tr.check_grind(G_CYCLE)?;
            let r = tr.challenge();
            logic::bind(&mut g, t, &msg, r)?;
            ru.push(r);
        }
        ru
    } else {
        read(&tau[..n], G_CYCLE)?
    };
    let fin = g.claim;
    let v = tr.recv(if c.gates.alu() { 8 } else { 6 })?;
    let b = if c.gates.alu() {
        v[1] + v[6] * v[7]
    } else {
        v[1]
    };
    let eq = eq_eval(&tau[n..n + h - 2], &row[2..]) * eq_eval(&tau[..n], &ru);
    if fin != eq * (lambda * (v[0] * b + v[2]) + v[3] * v[4] + v[5]) {
        return Err(Error::Reject("batched row and cycle final claim"));
    }
    tr.check_grind(0)?;
    let rho = tr.challenges(v.len());
    let claim = (0..v.len()).fold(zero(), |s, i| s + rho[i] * v[i]);
    let (ry, fin) = verify_rounds(tr, claim, c.z_bits, 2, G_INNER)?;
    let order = block_order(c);
    let blocks: Vec<_> = order.iter().copied().zip(tr.recv(order.len())?).collect();
    let mut z = zero();
    for &(i, val) in &blocks {
        let b = &c.blocks[i];
        let k = b.size.trailing_zeros() as usize;
        z += nullstar_polynomial::eq::eq_at(&ry[k..], b.base >> k) * val;
        if b.kind == BlockKind::Const && val != one() {
            return Err(Error::Reject("batched row constant"));
        }
        if b.kind == BlockKind::Public {
            return Err(Error::Reject("unexpected public CPU block"));
        }
    }
    let mut w = inner_weight_eval(c, &row, &row, &rho, &ry);
    if c.gates.alu() {
        let [u, g] = logic::extra(c, &eq_table(&row), &eq_table(&ry));
        w += rho[6] * u + rho[7] * g;
    }
    if fin != w * z {
        return Err(Error::Reject("batched row inner claim"));
    }
    Ok(route_claims(c, &blocks, &ru, &ry))
}
