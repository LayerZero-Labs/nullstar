// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two range queries per row. The Boolean circuit checks UseHint using
//! t = 2*u + positive, and BitZ opens t and the signed challenge.
use super::*;
use nullstar_field::prime::{inv, Acc};

pub(in crate::mldsa) fn histogram(n: usize, pair: impl Fn(usize) -> [u32; 2] + Sync) -> Vec<u32> {
    let parts = (n >> 16).clamp(1, 16);
    (0..parts)
        .into_par_iter()
        .map(|j| {
            let mut counts = vec![0u32; 1 << TABLE_LOG];
            for i in j * n / parts..(j + 1) * n / parts {
                let [z, m] = pair(i);
                counts[z as usize] += 1;
                counts[M + m as usize] += 1;
            }
            counts
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        })
        .unwrap()
}

// Compute Q(0) and the leading coefficient only. Recover Q(1) from
// the previous claim. Fall back to both endpoints at singular weights.
pub(super) fn tree_round(
    rows: &[Children],
    tau: &[Fp],
    prefix: Fp,
    beta: Fp,
    target: Fp,
) -> [Fp; 4] {
    let e1 = prefix * tau[0];
    let mut s = quadratic::round(rows, tau, prefix, |a, b| {
        let q = |r| mix(parent(r), beta);
        [
            q(*a),
            if e1 == zero() { q(*b) } else { zero() },
            q(std::array::from_fn(|j| b[j] - a[j])),
        ]
    });
    if let Some(inverse) = inv(e1) {
        s[1] = target - s[0];
        let q1 = s[1] * inverse;
        // Before equality weighting, the missing term at x is x*Q(1).
        let twice = q1 + q1;
        s[2] += prefix * eq1(tau[0], fp(2)) * twice;
        s[3] += prefix * eq1(tau[0], fp(3)) * (twice + q1);
    }
    s
}

fn grind(l: usize) -> u32 {
    grind_bits_fp((2 << l) + (1 << TABLE_LOG))
}
fn poles(v: Vec<Fp>) -> Poles {
    Poles([v[0], v[1]])
}

type Row = [Fp; 8]; // z,m,c,t,eq, three NTT weights

// N + D folded with a fresh coefficient k on the numerator:
// ab + k(a+b) = (a+k)(b+k) - k^2. The denominator has coefficient 1.
struct Reduction<'a> {
    transforms: Claims<'a>,
    query: Claim,
    rho: [Fp; 24],
    a: Fp,
    b: Fp,
    k2: Fp,
}
impl<'a> Reduction<'a> {
    fn new(transforms: Claims<'a>, query: Claim, poles: Poles, challenges: Vec<Fp>) -> Self {
        let k = challenges[0];
        let mut rho = [zero(); 24];
        rho[0] = k;
        rho[18..].copy_from_slice(&challenges[1..]);
        Self {
            transforms,
            query,
            rho,
            a: poles.0[0] + k,
            b: poles.0[1] + k,
            k2: k * k,
        }
    }
    fn target(&self) -> Fp {
        self.transforms.target(&self.rho) + self.rho[0] * self.query.value[0] + self.query.value[1]
    }
    #[inline(always)]
    fn relation(&self, x: &Row) -> Fp {
        let [z, m, c, t, eq, az, aw, ac] = *x;
        let w = fp(GAMMA2 as u64) * (t - one()) + m + one();
        eq * ((self.a - z) * (self.b - m) - self.k2) + az * (fp(BOUND as u64) - z) + aw * w + ac * c
    }

    fn check(&self, r: &[Fp], values: &[Fp], target: Fp) -> Result<()> {
        let mut x = [zero(); 8];
        x[..4].copy_from_slice(values);
        x[4] = eq_eval(&self.query.point, r);
        let calls = eq_eval(&self.transforms.r[10..], &r[10..]);
        for (a, w) in eq_table(&r[..10])
            .into_iter()
            .zip(self.transforms.local(&self.rho))
        {
            for j in 0..3 {
                x[5 + j] += calls * a * w[j];
            }
        }
        if self.relation(&x) != target {
            return Err(Error::Reject("paired range coefficients"));
        }
        Ok(())
    }

    // The cubic comes only from eq*(a-z)*(b-m). Sum its coefficients
    // of degree 0, 2 and 3. The target fixes the remaining coefficient.
    fn round(&self, rows: &[Row], target: Fp) -> [Fp; 4] {
        let [s0, c2, c3] = rows
            .par_chunks_exact(2)
            .with_min_len(512)
            .map(|p| {
                let x = p[0];
                let [z, m, c, t, e, az, aw, ac]: Row = std::array::from_fn(|i| p[1][i] - x[i]);
                let zm = z * m;
                let mut second = Acc::default();
                second.fmadd(x[4], zm);
                second.fmadd(e, z * (x[1] - self.b) + m * (x[0] - self.a));
                second.fmadd(az, -z);
                second.fmadd(aw, fp(GAMMA2 as u64) * t + m);
                second.fmadd(ac, c);
                [self.relation(&x), second.reduce(), e * zm]
            })
            .reduce(|| [zero(); 3], |a, b| std::array::from_fn(|j| a[j] + b[j]));
        let s1 = target - s0;
        let dd = c2 + c2 + fp(6) * c3;
        let s2 = s1 + s1 - s0 + dd;
        let s3 = s2 + s2 - s1 + dd + fp(6) * c3;
        [s0, s1, s2, s3]
    }
}

// For the first 10 rounds the NTT part has a common call factor.
// Sum out calls once, leaving 1,024 local products. Only the two
// lookup inputs have to be folded over the full domain.
#[derive(Clone, Copy)]
struct Packed(u32, u32);
impl Packed {
    fn new(([z, m], c, t): ([u32; 2], i8, u64)) -> Self {
        Self(z | (((c + 1) as u32) << 18), m | ((t as u32) << 17))
    }
    fn pair(self) -> [u32; 2] {
        [self.0 & 0x3ffff, self.1 & 0x1ffff]
    }
    fn c(self) -> u64 {
        (self.0 >> 18).into()
    }
    fn t(self) -> u64 {
        (self.1 >> 17).into()
    }
}

fn local_products(data: &[Packed], calls: &[Fp], weights: &[[Fp; 3]]) -> Vec<[Fp; 6]> {
    let chunks = calls.len().min(32);
    let totals = (0..chunks)
        .into_par_iter()
        .map(|part| {
            let mut sums = vec![[Acc::default(); 3]; 1024];
            for i in part * calls.len() / chunks..(part + 1) * calls.len() / chunks {
                let a = calls[i];
                for (x, s) in data[i * 1024..][..1024].iter().zip(&mut sums) {
                    let [z, m] = x.pair();
                    s[0].fmadd_u64(a, z.into());
                    s[1].fmadd_u64(a, u64::from(m) + u64::from(GAMMA2) * x.t());
                    s[2].fmadd_u64(a, x.c());
                }
            }
            sums
        })
        .reduce_with(|mut x, y| {
            for (a, b) in x.iter_mut().zip(y) {
                for i in 0..3 {
                    a[i].merge(&b[i]);
                }
            }
            x
        })
        .unwrap();
    totals
        .into_iter()
        .zip(weights)
        .map(|(s, &[az, aw, ac])| {
            [
                fp(BOUND.into()) - s[0].reduce(),
                s[1].reduce() - fp((GAMMA2 - 1).into()),
                s[2].reduce() - one(),
                az,
                aw,
                ac,
            ]
        })
        .collect()
}

fn linear_round(rows: &[[Fp; 6]]) -> [Fp; 4] {
    let dot = |x: [Fp; 6]| x[0] * x[3] + x[1] * x[4] + x[2] * x[5];
    let (mut a, mut b, mut lead) = (zero(), zero(), zero());
    for p in rows.chunks_exact(2) {
        a += dot(p[0]);
        b += dot(p[1]);
        lead += dot(std::array::from_fn(|i| p[1][i] - p[0][i]));
    }
    let dd = lead + lead;
    let c = b + b - a + dd;
    [a, b, c, c + c - b + dd]
}

fn slot_round<X: Sync>(
    rows: &[X],
    tau: &[Fp],
    prefix: Fp,
    linear: [Fp; 4],
    reduction: &Reduction<'_>,
    read: impl Fn(&X) -> [Fp; 2] + Sync,
) -> [Fp; 4] {
    let q = |[z, m]: [Fp; 2]| (reduction.a - z) * (reduction.b - m) - reduction.k2;
    let s = quadratic::round(rows, tau, prefix, |x, y| {
        let (a, b) = (read(x), read(y));
        [q(a), q(b), (b[0] - a[0]) * (b[1] - a[1])]
    });
    std::array::from_fn(|i| s[i] + linear[i])
}

fn prove_slots<T: ParGrind>(
    tr: &mut T,
    reduction: &Reduction<'_>,
    data: &[Packed],
    target: &mut Fp,
    point: &mut Vec<Fp>,
) -> Result<Vec<Row>> {
    let tau = &reduction.query.point;
    let local = reduction.transforms.local(&reduction.rho);
    let calls = eq_table(&reduction.transforms.r[10..]);
    let mut products = local_products(data, &calls, &local);
    let mut product_scratch = Vec::new();
    let mut rows: Vec<[Fp; 2]> = Vec::new();
    let mut spare = Vec::new();
    let mut prefix = one();
    for i in 0..10 {
        let linear = linear_round(&products);
        let s = if i == 0 {
            slot_round(data, tau, prefix, linear, reduction, |p| {
                p.pair().map(|v| fp(v.into()))
            })
        } else {
            slot_round(&rows, &tau[i..], prefix, linear, reduction, |p| *p)
        };
        if s[0] + s[1] != *target {
            return Err(Error::Witness("local coefficient sum"));
        }
        tr.send_fp(&[s[0], s[2], s[3]]);
        tr.grind(grind_bits_fp(4));
        let t = tr.challenge_fp();
        *target = interpolate(s, t);
        point.push(t);
        prefix *= eq1(tau[i], t);
        fold(&mut products, &mut product_scratch, t);
        if i == 0 {
            rows = data
                .par_chunks_exact(2)
                .with_min_len(512)
                .map(|p| {
                    let [a, b] = [p[0].pair(), p[1].pair()];
                    std::array::from_fn(|j| {
                        let l = fp(a[j].into());
                        l + t * (fp(b[j].into()) - l)
                    })
                })
                .collect();
        } else {
            fold(&mut rows, &mut spare, t);
        }
    }
    let eq = eq_table(&tau[10..]);
    let weights = eq_table(point);
    let [_, _, _, az, aw, ac] = products[0];
    Ok(data
        .par_chunks_exact(1024)
        .enumerate()
        .map(|(i, chunk)| {
            let (mut c, mut t) = (Acc::default(), Acc::default());
            for (&e, x) in weights.iter().zip(chunk) {
                c.fmadd_u64(e, x.c());
                t.fmadd_u64(e, x.t());
            }
            let [z, m] = rows[i];
            let a = calls[i];
            [
                z,
                m,
                c.reduce() - one(),
                t.reduce(),
                prefix * eq[i],
                az * a,
                aw * a,
                ac * a,
            ]
        })
        .collect())
}

pub(in crate::mldsa) fn prove_scheduled<T: ParGrind>(
    tr: &mut T,
    transforms: Claims<'_>,
    fuse: bool,
    row: impl Fn(usize) -> ([u32; 2], i8, u64) + Sync,
) -> Result<Output> {
    let l = transforms.r.len();
    let n = 1usize << l;
    let start = std::time::Instant::now();
    tr.grind(grind(l));
    let grind = start.elapsed().as_secs_f64();
    let poles = poles(tr.challenges_fp(2));
    let data: Vec<_> = (0..n)
        .into_par_iter()
        .map(|i| Packed::new(row(i)))
        .collect();
    let counts = histogram(n, |i| data[i].pair());
    let table = tree(
        counts
            .into_par_iter()
            .enumerate()
            .map(|(i, count)| {
                let d = if i < super::T {
                    poles.table(i)
                } else {
                    poles.0[0]
                };
                [fp(count.into()), d]
            })
            .collect(),
    );
    let query = tree(
        (0..n)
            .into_par_iter()
            .map(|i| {
                let [z, m] = data[i].pair();
                let a = poles.0[0] - fp(z.into());
                let b = poles.0[1] - fp(m.into());
                [a + b, a * b]
            })
            .collect(),
    );
    let a = query.last().unwrap()[0];
    let b = table.last().unwrap()[0];
    check_roots(a, b).map_err(|_| Error::Witness("invalid paired lookup"))?;
    tr.send_fp(&[a[0], a[1], b[0], b[1]]);
    let table = prove_levels::<true, T>(tr, table, fuse)?;
    let query = prove_levels::<true, T>(tr, query, fuse)?;
    tr.grind(grind_bits_fp(1));
    let reduction = Reduction::new(transforms, query, poles, tr.challenges_fp(7));
    let mut target = reduction.target();
    let mut point = Vec::with_capacity(l);
    let mut rows = prove_slots(tr, &reduction, &data, &mut target, &mut point)?;
    drop(data);
    let mut spare = Vec::new();
    for _ in 10..l {
        let s = reduction.round(&rows, target);
        tr.send_fp(&[s[0], s[2], s[3]]);
        tr.grind(grind_bits_fp(4));
        let t = tr.challenge_fp();
        target = interpolate(s, t);
        fold(&mut rows, &mut spare, t);
        point.push(t);
    }
    let values = rows[0][..4].to_vec();
    reduction
        .check(&point, &values, target)
        .map_err(|_| Error::Witness("paired range coefficients"))?;
    tr.send_fp(&values);
    Ok(Output {
        point,
        values,
        counts: Some((table.point, table.value[0])),
        grind,
    })
}

pub(in crate::mldsa) fn verify<T: VerifierTr>(
    tr: &mut T,
    transforms: Claims<'_>,
) -> Result<Output> {
    let l = transforms.r.len();
    tr.check_grind(grind(l))?;
    let poles = poles(tr.challenges_fp(2));
    let roots = tr.recv_fp(4)?;
    let (a, b) = ([roots[0], roots[1]], [roots[2], roots[3]]);
    check_roots(a, b)?;
    let table = verify_tree(tr, b, TABLE_LOG)?;
    if poles.ranges_eval(&table.point) != table.value[1] {
        return Err(Error::Reject("paired range table"));
    }
    let query = verify_tree(tr, a, l)?;
    tr.check_grind(grind_bits_fp(1))?;
    let reduction = Reduction::new(transforms, query, poles, tr.challenges_fp(7));
    let mut target = reduction.target();
    let mut point = Vec::with_capacity(l);
    for _ in 0..l {
        let s = tr.recv_fp(3)?;
        tr.check_grind(grind_bits_fp(4))?;
        let t = tr.challenge_fp();
        target = interpolate([s[0], target - s[0], s[1], s[2]], t);
        point.push(t);
    }
    let values = tr.recv_fp(4)?;
    reduction.check(&point, &values, target)?;
    Ok(Output {
        point,
        values,
        counts: Some((table.point, table.value[0])),
        grind: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovered_round_matches_both_endpoints() {
        let beta = fp(113);
        let rows: Vec<Children> = (0..256)
            .map(|i| std::array::from_fn(|j| fp(43 * i + 17 * j as u64)))
            .collect();
        for prefix in [zero(), fp(41)] {
            for head in [zero(), one(), fp(43)] {
                let mut tau = [fp(13); 8];
                tau[0] = head;
                let s = quadratic::round(&rows, &tau, prefix, |a, b| {
                    let q = |p| mix(parent(p), beta);
                    [q(*a), q(*b), q(std::array::from_fn(|j| b[j] - a[j]))]
                });
                assert_eq!(tree_round(&rows, &tau, prefix, beta, s[0] + s[1]), s);
            }
        }
    }

    #[test]
    fn two_ranges_and_zero_padding() {
        let p = poles(vec![fp(424242), fp(222222)]);
        let point: Vec<_> = (0..TABLE_LOG).map(|j| fp((j * 13 + 29) as u64)).collect();
        let direct = eq_table(&point)
            .into_iter()
            .enumerate()
            .fold(zero(), |a, (i, e)| {
                a + e * if i < T { p.table(i) } else { p.0[0] }
            });
        assert_eq!(p.ranges_eval(&point), direct);
        let counts = histogram(2, |i| {
            if i == 0 {
                [0, 0]
            } else {
                [(M - 1) as u32, GAMMA2 - 1]
            }
        });
        assert_eq!(counts.iter().sum::<u32>(), 4);
        for i in [0, M - 1, M, T - 1] {
            assert_eq!(counts[i], 1);
        }
    }

    #[test]
    fn split_slot_rounds_match_dense_transcript() {
        use nullstar_transcript::{jt, ProverTr};
        let r = std::array::from_fn::<_, 12, _>(|i| fp(5 + i as u64));
        let transforms = Claims {
            v: std::array::from_fn(|i| fp(7 + i as u64)),
            r: &r,
            z: [zero(); 4],
            w: zero(),
            c: zero(),
        };
        let query = Claim {
            point: (0..12).map(|i| fp(3 * i + 1)).collect(),
            value: [zero(); 2],
        };
        let reduction = Reduction::new(
            transforms,
            query,
            poles(vec![fp(99), fp(233)]),
            (1..=7).map(fp).collect(),
        );
        let calls = eq_table(&r[10..]);
        let local = reduction.transforms.local(&reduction.rho);
        let mut data = Vec::new();
        let mut rows = Vec::new();
        for (i, e) in eq_table(&reduction.query.point).into_iter().enumerate() {
            let z = (i as u32 * 129) % M as u32;
            let m = (i as u32 * 83) % GAMMA2;
            let c = (i % 3) as i8 - 1;
            let t = i as u64 % 89;
            data.push(Packed::new(([z, m], c, t)));
            let [az, aw, ac] = local[i % 1024].map(|a| a * calls[i / 1024]);
            rows.push([
                fp(z.into()),
                fp(m.into()),
                fp((c + 1) as u64) - one(),
                fp(t),
                e,
                az,
                aw,
                ac,
            ]);
        }
        let mut target = rows
            .iter()
            .fold(zero(), |sum, x| sum + reduction.relation(x));
        let mut expected = target;
        let mut dense = jt::prover(b"slot rounds");
        let mut spare = Vec::new();
        for _ in 0..10 {
            let s = reduction.round(&rows, expected);
            dense.send_fp(&[s[0], s[2], s[3]]);
            dense.grind(grind_bits_fp(4));
            let t = dense.challenge_fp();
            expected = interpolate(s, t);
            fold(&mut rows, &mut spare, t);
        }
        let mut split = jt::prover(b"slot rounds");
        let actual =
            prove_slots(&mut split, &reduction, &data, &mut target, &mut Vec::new()).unwrap();
        assert_eq!(split.narg(), dense.narg());
        assert_eq!(target, expected);
        assert_eq!(actual, rows);
    }

    #[test]
    fn coefficient_round_matches_dense_cubic() {
        let r = [fp(5); 10];
        let transforms = Claims {
            v: [one(); 256],
            r: &r,
            z: [zero(); 4],
            w: one(),
            c: one(),
        };
        let query = Claim {
            point: r.to_vec(),
            value: [one(), one()],
        };
        let reduction = Reduction::new(
            transforms,
            query,
            poles(vec![fp(99), fp(233)]),
            vec![fp(19); 7],
        );
        let rows: Vec<Row> = (0..64)
            .map(|i| std::array::from_fn(|j| fp((17 * i + 11 * j * j + i * i * j) as u64)))
            .collect();
        let s: [Fp; 4] = std::array::from_fn(|j| {
            rows.chunks_exact(2).fold(zero(), |sum, p| {
                sum + reduction.relation(&std::array::from_fn(|i| {
                    p[0][i] + fp(j as u64) * (p[1][i] - p[0][i])
                }))
            })
        });
        assert_eq!(reduction.round(&rows, s[0] + s[1]), s);
    }
}
