//! Quartic cycle sumcheck. On Boolean cycles the row kernels can materialize
//! B + g*U. After binding a cycle variable the factors must fold separately.
use super::*;
use crate::zkvm::circuit::gates;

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

type Row = [K; 7];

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
    let mut rows = vec![[zero(); 7]; 1usize << tu.len()];
    rows.par_chunks_mut(1024).enumerate().for_each_init(
        || (planes.buf(), vec![0u128; 17 * 256]),
        |(buf, raw), (block, dst)| {
            let start = 1024 * block;
            fill(start, &mut raw[..dst.len() / 4 * 17]);
            for (j, tile) in dst.chunks_mut(64).enumerate() {
                let cw = planes.chunk_plan(start / 64 + j, plan.as_ref(), buf);
                let mut bits = [0u64; 64];
                for (d, &y) in bits.iter_mut().zip(&carry[..63]) {
                    *d = cw[y];
                }
                crate::zkvm::witness::transpose64(&mut bits);
                let sel = selector.iter().fold(0u64, |a, &y| a ^ cw[y]);
                for (t, out) in tile.iter_mut().enumerate() {
                    let rec = &raw[17 * (16 * j + t / 4)..];
                    let k = t % 4;
                    let a = K::from_raw(rec[4 * k]);
                    let masked = K::from_raw(rec[4 * k + 1]);
                    let p = guards.sum_bits(&[((rec[16] >> (32 * k)) as u32) as u64]);
                    let q = K::from_raw(rec[4 * k + 2]);
                    let sum = K::from_raw(rec[4 * k + 3]);
                    let u = mask.sum_bits(&[bits[t]]);
                    let on = (sel >> t) & 1 != 0;
                    *out = [
                        a,
                        if on { masked + u } else { masked },
                        p,
                        q,
                        sum,
                        u,
                        if on { one() } else { zero() },
                    ];
                }
            }
        },
    );
    let mut point = Vec::with_capacity(tu.len());
    for (k, &tau) in tu.iter().enumerate() {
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
        tr.send(&msg);
        tr.grind(G_CYCLE);
        let r = tr.challenge();
        bind(state, tau, &msg, r)?;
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
