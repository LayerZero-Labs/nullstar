use super::*;
use crate::VAL_LOSS;
use nullstar_transcript::{jt, mle, prove_compressed_round, TestRng};

const N: usize = 8;
const LABEL: &[u8] = b"register twist dense reference";

fn bits() -> [Vec<usize>; PORTS] {
    std::array::from_fn(|p| (p * LOG_CELLS..(p + 1) * LOG_CELLS).collect())
}

// Sum products of three multilinears by directly expanding each pair of rows.
// During the address rounds the first factor is constant, so the degree drops to two.
fn rounds(tr: &mut impl ProverTr, terms: &mut [Vec<[K; 3]>], n: usize, degree: usize, loss: u64) -> Vec<K> {
    let mut point = Vec::new();
    for _ in 0..n {
        let mut msg = [zero(); 3];
        for term in terms.iter() {
            for pair in term.chunks_exact(2) {
                let [a, b, c] = pair[0];
                let [da, db, dc] = std::array::from_fn(|i| pair[0][i] + pair[1][i]);
                msg[0] += a * b * c;
                msg[1] += da * db * c + da * b * dc + a * db * dc;
                msg[2] += da * db * dc;
            }
        }
        let r = prove_compressed_round(tr, &msg[..degree], grind_bits(loss));
        point.push(r);
        for term in terms.iter_mut() {
            for j in 0..term.len() / 2 {
                let (x, y) = (term[2 * j], term[2 * j + 1]);
                term[j] = std::array::from_fn(|i| x[i] + r * (x[i] + y[i]));
            }
            term.truncate(term.len() / 2);
        }
    }
    point
}

struct Cycle {
    before: [u64; CELLS],
    addr: [usize; PORTS],
    inc: u64,
}

// Interleave distinct addresses, a read aliased with a write, and three
// simultaneous accesses to cell 127. Padding continues to read that cell.
fn cycles(n: usize, live: usize) -> Vec<Cycle> {
    let mut rng = TestRng(123);
    let mut regs = [0u64; CELLS];
    let mut rows = Vec::new();
    for t in 0usize..1 << n {
        let mut addr = [127; PORTS];
        if t < live && t % 32 < 8 {
            // Repeat exact sequences with different increments and starting states.
            addr = [t % 8, 127, t % 8];
        } else if t < live && !t.is_multiple_of(5) {
            addr = std::array::from_fn(|_| rng.next_u64() as usize % CELLS);
            if t % 5 == 1 {
                addr[WRITE] = addr[0];
            }
        }
        let inc = if t < live && (t + 1 == live || t % 3 != 2) {
            rng.next_u64()
        } else {
            0
        };
        rows.push(Cycle { before: regs, addr, inc });
        regs[addr[WRITE]] ^= inc;
    }
    rows
}

// Each (point, port) pair is one claim. The fixtures use all three ports and
// list points in order of first appearance, with at most one write per point.
fn check(live: usize, points: &[Vec<K>], claims: &[(usize, usize)]) {
    let n = points[0].len() - WORD_VARS;
    let rows = cycles(n, live);
    let mut dense = jt::prover(LABEL);
    dense.grind(grind_bits(GAMMA_LOSS));
    let gamma = dense.challenges(claims.len());
    let weights: Vec<_> = points.iter().map(|p| eq_table(&p[..WORD_VARS])).collect();
    let fold = |q: usize, w: u64| (0..64).filter(|&i| w >> i & 1 != 0).fold(zero(), |s, i| s + weights[q][i]);
    let incs: Vec<Vec<_>> = (0..points.len())
        .map(|q| rows.iter().map(|row| fold(q, row.inc)).collect())
        .collect();
    let mut inputs = Vec::new();
    let mut terms = Vec::new();
    for (&(q, port), g) in claims.iter().zip(gamma) {
        let point = points[q].clone();
        let eq = eq_table(&point[WORD_VARS..]);
        let mut value = zero();
        let mut term = Vec::with_capacity(CELLS * rows.len());
        // The cycle index varies fastest. For a write, adding Inc at every
        // cell is valid since the write indicators sum to one over the cells.
        for k in 0..CELLS {
            for (row, &e) in rows.iter().zip(&eq) {
                let word = row.before[k] ^ if port == WRITE { row.inc } else { 0 };
                let v = fold(q, word);
                let selected = k == row.addr[port];
                if selected {
                    value += e * v;
                }
                term.push([g * e, K::from_raw(selected as u128), v]);
            }
        }
        let poly = Poly::Virtual([Segment::Rv1, Segment::Rv2, Segment::Wv][port]);
        inputs.push(Claim { poly, point, value });
        terms.push(term);
    }
    let rt = rounds(&mut dense, &mut terms, n, 3, CYCLE_LOSS);
    let rk = rounds(&mut dense, &mut terms, LOG_CELLS, 2, ADDRESS_LOSS);
    let mut vals = vec![zero(); points.len()];
    let mut writes = Vec::new();
    let mut addr = [zero(); PORTS];
    for (&(q, port), term) in claims.iter().zip(terms) {
        addr[port] = term[0][1];
        vals[q] = term[0][2];
        if port == WRITE {
            let x = mle(&incs[q], &rt);
            vals[q] += x;
            writes.push(x);
        }
    }
    dense.send(&vals);
    dense.send(&writes);
    dense.send(&addr);

    // Val evaluation uses the strict suffix sums of eq(rt) as LT(t, rt).
    dense.grind(grind_bits(GAMMA_LOSS));
    let beta = dense.challenges(points.len());
    let (et, ek) = (eq_table(&rt), eq_table(&rk));
    let mut table = Vec::new();
    for (t, row) in rows.iter().enumerate() {
        let lt = et[t + 1..].iter().fold(zero(), |s, &e| s + e);
        let x = beta.iter().zip(&incs).fold(zero(), |s, (&b, v)| s + b * v[t]);
        table.push([lt, ek[row.addr[WRITE]], x]);
    }
    let r = rounds(&mut dense, std::slice::from_mut(&mut table), n, 3, VAL_LOSS);
    dense.send(&[table[0][1]]);
    dense.send(&incs.iter().map(|v| mle(v, &r)).collect::<Vec<_>>());

    let ports: Vec<_> = rows
        .iter()
        .map(|row| {
            let [a, b, w] = row.addr;
            (a | b << 8 | w << 16) as u32
        })
        .collect();
    let inc: Vec<_> = rows.iter().map(|row| row.inc).collect();
    let columns = RegisterColumns {
        ports: &ports,
        inc_reg: &inc,
    };
    let mut p = jt::prover(LABEL);
    let out = prove_bits(&mut p, bits(), columns, &inputs).unwrap();
    assert_eq!(p.narg(), dense.narg(), "live={live}, points={}", points.len());
    let mut v = jt::verifier(LABEL, p.narg());
    assert_eq!(verify_bits(&mut v, bits(), &inputs).unwrap(), out);
    v.finish().unwrap();

    // Exercise grouping on the same small oracle even when the size heuristic
    // would choose streaming. Leave the final incomplete block in its own group.
    if n == N && live > 0 {
        let trace = Trace::of(columns).unwrap();
        let groups = Blocks::partition(&trace, 8, trace.tail.div_ceil(8));
        let blocks = Blocks { depth: 3, groups };
        let mut projected = jt::prover(LABEL);
        let actual = prove_trace(
            &mut projected,
            Bits::of(bits()).unwrap(),
            &trace,
            &blocks,
            &Plan::new(&inputs).unwrap(),
            Phases::new("test"),
        );
        assert_eq!(actual, out);
        assert_eq!(projected.narg(), dense.narg());
    }
}

#[test]
fn two_and_three_points_match_dense_proofs_across_tail_boundaries() {
    let mut rng = TestRng(7);
    let points: Vec<_> = (0..3).map(|_| rng.ks(WORD_VARS + N)).collect();
    let claims = [(0, 0), (0, 1), (0, WRITE), (1, 1), (2, 0), (2, 1)];
    for live in [0, 63, 64, 65, 1 << N] {
        check(live, &points[..2], &claims[..4]);
        check(live, &points, &claims);
    }
}

#[test]
fn shared_cycle_multiple_writes_and_zero_coordinates_match_dense_proof() {
    let mut rng = TestRng(8);
    let mut points: Vec<_> = (0..3).map(|_| rng.ks(WORD_VARS + N)).collect();
    points[0][WORD_VARS..].fill(zero());
    points[1][WORD_VARS..].fill(zero());
    check(137, &points, &[(0, 0), (0, 1), (0, WRITE), (1, WRITE), (2, WRITE)]);
}

#[test]
fn invalid_port_addresses_are_rejected() {
    for bad in [128, 128 << 8, 128 << 16, 1 << 24] {
        assert!(Trace::of(RegisterColumns {
            ports: &[0, bad],
            inc_reg: &[0, 1]
        })
        .is_none());
    }
}

#[test]
fn all_virtual_rounds_match_dense_proofs() {
    let mut rng = TestRng(9);
    for n in [1, 2, 5] {
        let points: Vec<_> = (0..2).map(|_| rng.ks(WORD_VARS + n)).collect();
        check(1 << n, &points, &[(0, 0), (0, 1), (0, WRITE), (1, 1)]);
    }
}

#[test]
fn grouping_compares_the_entire_sequence() {
    const LOG: usize = 14;
    let mut ports = vec![0x7f0101; 1 << LOG];
    let mut inc = vec![0; 1 << LOG];
    // The last block has a single distinct lane. Equal endpoints alone are insufficient.
    ports[256 * 32 + 11] ^= 1 << 8;
    inc[..256 * 32 + 13].fill(1);
    let trace = Trace::of(RegisterColumns {
        ports: &ports,
        inc_reg: &inc,
    })
    .unwrap();
    let blocks = Blocks::new(&trace, LOG);
    assert!(!blocks.groups.is_empty());
    let mut seen = Vec::new();
    for group in blocks.groups {
        if group.contains(&256) {
            assert_eq!(group, [256]);
        }
        seen.extend(group);
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..trace.tail.div_ceil(32)).collect::<Vec<_>>());
}
