// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fifteen products for five χ rows. The output lane weights are already
//! fixed by the previous GKR layer. Absorb them into one factor, so the
//! four gate-index rounds are unweighted quadratics.
use super::*;
use nullstar_transcript::{compressed_eval, prove_compressed_round};

// Gate k belongs to one five-cycle. Adjacent products share the factor
// at j+2. The last product in each cycle has no partner.
fn positions(k: usize) -> (usize, bool) {
    (5 * (k / 3) + 2 * (k % 3), k % 3 != 2)
}

/// Transpose of the three linear forms. C lives at gate zero only.
/// Return one coefficient per lane of ρπθ, before the bit weights.
pub fn transpose(z: &[K], r: &[K], alpha: K) -> [K; 25] {
    let w = eq_table(z);
    let e = eq_table(r);
    let mut out = [zero(); 25];
    for (k, &h) in e[..15].iter().enumerate() {
        let (i, paired) = positions(k);
        out[second(i)] += h;
        out[next(i)] += alpha * h * w[i];
        if paired {
            out[second(next(i))] += alpha * h * w[next(i)];
        }
    }
    let c = alpha * alpha * e[0];
    for i in 0..25 {
        out[i] += c * w[i];
        out[second(i)] += c * w[i];
    }
    out
}

// Each row contains A,D for 15 gates and one linear value C. Gate 15
// is zero. Folding in place leaves the live pairs packed at the front.
const LINEAR: usize = 2 * 15;
const WIDTH: usize = LINEAR + 1;
fn gates(row: &mut [K], v: &[V; 25], w: &[Mul]) {
    let mut c = Wide::zero();
    for i in 0..25 {
        c.madd(&w[i], v[i].add(v[second(i)]));
    }
    row[LINEAR] = c.get();
    for k in 0..15 {
        let (i, paired) = positions(k);
        let mut d = Wide::zero();
        d.madd(&w[i], v[next(i)]);
        if paired {
            d.madd(&w[next(i)], v[second(next(i))]);
        }
        row[2 * k] = v[second(i)].get();
        row[2 * k + 1] = d.get();
    }
}

// Each pair is (A, D). For two adjacent rounds let H(X,Y) be the
// product on a four-gate group. Store the first message and the
// quadratic coefficients needed to derive the second after X is sampled.
// The transcript still sees two separate messages and two challenges.
type Pair = [V; 2];
type Moments = [K; 8];

#[inline(always)]
fn plus(a: Pair, b: Pair) -> Pair {
    [a[0].add(b[0]), a[1].add(b[1])]
}

#[inline(always)]
fn moments<const N: usize>(row: &[K], h: K) -> Moments {
    let mut acc = [Wide::zero(); 8];
    for i in 0..N.div_ceil(4) {
        let read = |k: usize| {
            if k < N {
                [V::of(row[2 * k]), V::of(row[2 * k + 1])]
            } else {
                [V::zero(); 2]
            }
        };
        let [a, b, c, d] = std::array::from_fn(|j| read(4 * i + j));
        let ab = plus(a, b);
        let cd = plus(c, d);
        // H(0,0), H(1,0), H(∞,0), H(0,∞), H(1,∞), H(∞,∞),
        // H(0,1), H(∞,1). Infinity denotes the degree-two coefficient.
        for (s, [x, y]) in acc.iter_mut().zip([a, b, ab, plus(a, c), plus(b, d), plus(ab, cd), c, cd]) {
            s.madd2(x, y);
        }
    }
    let mut v = acc.map(Wide::get);
    // Only gate zero carries C. It has degree at most one in X and Y.
    v[0] += row[LINEAR];
    v[6] += v[0];
    v[7] += v[2];
    v.map(|x| x * h)
}

fn combine(a: Moments, b: Moments) -> Moments {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn fold_pair(a: Pair, b: Pair, m: &Mul) -> Pair {
    std::array::from_fn(|i| a[i].add(m.mul(a[i].add(b[i]))))
}

#[inline(always)]
fn fold_quad<const N: usize>(row: &[K], j: usize, x: &Mul, y: &Mul) -> Pair {
    let [a, b, c, d] = std::array::from_fn(|i| {
        let k = 4 * j + i;
        if k < N {
            [V::of(row[2 * k]), V::of(row[2 * k + 1])]
        } else {
            [V::zero(); 2]
        }
    });
    fold_pair(fold_pair(a, b, x), fold_pair(c, d, x), y)
}

fn bind_two<P: ProverTr + ?Sized>(tr: &mut P, inst: &mut ProductInst, point: &mut Vec<K>, m: Moments) -> [K; 2] {
    let mut bind = |q: [K; 2]| {
        let msg = q.map(|v| inst.pi * v);
        let r = prove_compressed_round(tr, &msg, grind_bits(2));
        inst.claim = compressed_eval(msg[0], &msg[1..], inst.claim, r);
        point.push(r);
        r
    };
    let x = bind([m[6], m[7]]);
    let eval = |j| m[j] + x * (m[j] + m[j + 1] + (one() + x) * m[j + 2]);
    let y = bind([eval(0), eval(3)]);
    [x, y]
}

pub(super) fn prove<P: ProverTr + ?Sized>(
    tr: &mut P,
    mut inst: ProductInst,
    mut point: Vec<K>,
    rows: Copies<'_>,
    plan: &Plan,
    workspace: &mut Scratch,
    w: &[Mul],
) -> Result<(Vec<K>, Triple)> {
    let _span = nullstar_runtime::measure::span("cycle.lanes");
    let t = Bytes::new(&point);
    // Reuse even the small second instance's buffer across the 24 layers.
    let data = &mut workspace.paired_gates;
    nullstar_runtime::pool::fit(data, rows.states.len() * WIDTH);
    let first = data
        .par_chunks_exact_mut(WIDTH)
        .zip_eq(rows.states)
        .zip_eq(&rows.weights)
        .with_min_len(128)
        .map(|((row, s), &h)| {
            let v = s.map(|x| t.eval::<8>(x));
            gates(row, &v, w);
            moments::<15>(row, h)
        })
        .reduce(|| [zero(); 8], combine);
    let [x, y] = bind_two(tr, &mut inst, &mut point, first);
    let c = (one() + x) * (one() + y);
    let (mx, my) = (Mul::new(x), Mul::new(y));
    let last = data
        .par_chunks_exact_mut(WIDTH)
        .zip_eq(&rows.weights)
        .with_min_len(128)
        .map(|(row, &h)| {
            for j in 0..4 {
                let [a, b] = fold_quad::<15>(row, j, &mx, &my);
                row[2 * j] = a.get();
                row[2 * j + 1] = b.get();
            }
            row[LINEAR] *= c;
            moments::<4>(row, h)
        })
        .reduce(|| [zero(); 8], combine);
    let [x, y] = bind_two(tr, &mut inst, &mut point, last);
    let c = (one() + x) * (one() + y);
    let (mx, my) = (Mul::new(x), Mul::new(y));
    let fill = |start: usize, out: &mut [u128]| {
        for (i, dst) in out.chunks_exact_mut(3).enumerate() {
            let row = &data[plan.index(start + i) * WIDTH..][..WIDTH];
            let [a, b] = fold_quad::<4>(row, 0, &mx, &my);
            dst.copy_from_slice(&[a.get(), b.get(), row[LINEAR] * c].map(|x| x.to_raw()));
        }
    };
    // The original five lane coordinates have been absorbed into w.
    // ProductBatch starts directly at the copy coordinates of tau.
    let mut batch = ProductBatch::produce(
        3,
        inst.tau.len() - 11,
        vec![inst],
        11,
        std::mem::take(&mut workspace.tables),
        fill,
        0..0,
    );
    drop(_span);
    point.extend(batch.prove_rounds(tr, grind_bits(3))?);
    let v = batch.finals();
    let inst = &batch.insts[0];
    if inst.pi * (v[0] * v[1] + v[2]) != inst.claim {
        return Err(Error::Witness("paired chi: false claim"));
    }
    workspace.weights = rows.weights;
    workspace.tables = batch.into_buffers();
    if workspace.tables.1.capacity() > workspace.tables.0.capacity() {
        std::mem::swap(&mut workspace.tables.0, &mut workspace.tables.1);
    }
    Ok((point, [v[0], v[1], v[2]]))
}

// Division-free reference for tests and the exceptional tau=0 case.
// Stream one copy at a time through the first ten rounds, then keep
// only one triple per logical copy. No inverse of an eq weight is needed.
fn literal(s: &State, w: &[K], prefix: &[K]) -> Vec<Triple> {
    let b = prefix.len().min(6);
    let low = eq_table(&prefix[..b]);
    let n = 64 >> b;
    let mut table = vec![[zero(); 3]; 16 * n];
    for bit in 0..n {
        let v: [K; 25] = s.map(|word| {
            low.iter().enumerate().fold(zero(), |a, (j, &weight)| {
                if word >> ((bit << b) + j) & 1 == 1 {
                    a + weight
                } else {
                    a
                }
            })
        });
        for y in 0..5 {
            for x in 0..5 {
                let lane = |d: usize| v[5 * y + (x + d) % 5];
                let k = 3 * y + x / 2;
                let p = w[5 * y + x];
                if x % 2 == 0 {
                    table[k * n + bit][0] = lane(2);
                }
                table[k * n + bit][1] += p * lane(if x % 2 == 0 { 1 } else { 2 });
                table[bit][2] += p * (lane(0) + lane(2));
            }
        }
    }
    for &r in prefix.iter().skip(6) {
        fold_table(&mut table, r);
    }
    table
}

fn fold_table(table: &mut Vec<Triple>, r: K) {
    for i in 0..table.len() / 2 {
        let (a, b) = (table[2 * i], table[2 * i + 1]);
        table[i] = std::array::from_fn(|j| a[j] + r * (a[j] + b[j]));
    }
    table.truncate(table.len() / 2);
}

fn coefficients(table: &[Triple], mass: &[K]) -> Triple {
    let mut p = [zero(); 3];
    for ([a, b], &h) in table.as_chunks::<2>().0.iter().zip(mass) {
        p[0] += h * (a[0] * a[1] + a[2]);
        p[1] += h * (b[0] * b[1] + b[2]);
        p[2] += h * (a[0] + b[0]) * (a[1] + b[1]);
    }
    p
}

pub fn reference<P: ProverTr + ?Sized>(
    tr: &mut P,
    tau: &[K],
    states: &[State],
    plan: &Plan,
    mut claim: K,
) -> Result<(Vec<K>, Triple)> {
    let w = eq_table(&tau[6..11]);
    let copies = eq_table(&tau[11..]);
    let mut point = Vec::new();
    let mut pi = one();
    let mut tail = Vec::new();
    for j in 0..tau.len() - 1 {
        let [a, b, d] = if j < 10 {
            let e = if j < 6 {
                eq_table(&tau[j + 1..6])
            } else {
                vec![one()]
            };
            let mass: Vec<_> = e.iter().copied().cycle().take(512 >> j).collect();
            copies
                .par_iter()
                .enumerate()
                .map(|(i, &h)| {
                    let table = literal(&states[plan.index(i)], &w, &point);
                    coefficients(&table, &mass).map(|x| h * x)
                })
                .reduce(|| [zero(); 3], |x, y| std::array::from_fn(|k| x[k] + y[k]))
        } else {
            if j == 10 {
                tail = (0..copies.len())
                    .into_par_iter()
                    .map(|i| literal(&states[plan.index(i)], &w, &point)[0])
                    .collect();
            }
            coefficients(&tail, &eq_table(&tau[j + 2..]))
        };
        let linear = a + b + d;
        let (msg, weight) = if (6..10).contains(&j) {
            (vec![pi * a, pi * linear, pi * d], None)
        } else {
            let z = tau[if j < 6 { j } else { j + 1 }];
            let u = one() + z;
            (
                vec![
                    pi * u * a,
                    pi * (a + u * linear),
                    pi * (linear + u * d),
                    pi * d,
                ],
                Some(z),
            )
        };
        if msg[1..].iter().copied().fold(zero(), |a, b| a + b) != claim {
            return Err(Error::Witness("paired chi: inconsistent round"));
        }
        let r = nullstar_transcript::prove_round(tr, &msg, grind_bits((msg.len() - 1) as u64));
        claim = nullstar_transcript::poly_eval(&msg, r);
        if let Some(z) = weight {
            pi *= nullstar_transcript::eq1(z, r);
        }
        point.push(r);
        if j >= 10 {
            fold_table(&mut tail, r);
        }
    }
    let v = if tail.is_empty() {
        literal(&states[0], &w, &point)[0]
    } else {
        tail[0]
    };
    if pi * (v[0] * v[1] + v[2]) != claim {
        return Err(Error::Witness("paired chi: final value"));
    }
    Ok((point, v))
}
