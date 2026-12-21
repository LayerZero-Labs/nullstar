use super::super::{form_word, prove_broadcast_on, verify_broadcast_on, Block};
use nullstar_circuit::circuit::Circuit;
use nullstar_circuit::claims::{Claim, Poly, Segment};
use nullstar_circuit::columns::ColumnMap;
use nullstar_polynomial::eq::eq_table;
use nullstar_testkit::prove_verify;
use nullstar_transcript::{mle, zero, TestRng, K};
use nullstar_witness::Planes;

// Evaluate the definition at Boolean cycles before interpolating its bits and cycles.
fn claim(block: &Block, planes: &Planes, mut rho: Vec<K>, r: &[K]) -> Claim {
    let weights = eq_table(&rho);
    let mut values = vec![zero(); planes.words * 64];
    for (cw, cycles) in planes.dense_words().chunks_exact(planes.z_cols).zip(values.chunks_exact_mut(64)) {
        for (k, linear) in block.linear.iter().enumerate() {
            let mut bits = form_word(cw, linear);
            for (guard, source) in &block.terms {
                bits ^= form_word(cw, guard) & form_word(cw, &source[k]);
            }
            while bits != 0 {
                cycles[bits.trailing_zeros() as usize] += weights[k];
                bits &= bits - 1;
            }
        }
    }
    rho.extend_from_slice(r);
    Claim {
        poly: Poly::Virtual(block.seg),
        point: rho,
        value: mle(&values, r),
    }
}

#[test]
fn paired_operands_match_generic_broadcast_bytes_and_claims() {
    let c = Circuit::jolt(24, 22).unwrap();
    let map = ColumnMap::new(&c);
    let (x, y) = (&c.segments["c0.rv1"], &c.segments["c0.rv2"]);
    let (g, h) = (c.segments["c0.rom.xr"][0], c.segments["c0.rom.use_imm"][0]);
    let mut rng = TestRng(0x5ea1);
    let cols = 1 << c.z_bits;
    let chunks = 256;
    let mut data: Vec<_> = (0..chunks * cols).map(|_| rng.next_u64()).collect();
    // One guard vanishes for a whole chunk, the other for one eight-cycle block.
    data[g] = 0;
    data[h] &= !0xff;
    for &z in x[32..].iter().chain(&y[32..]) {
        data[cols + z] = 0;
    }
    // A nonzero constant tail followed by one last live chunk.
    for cw in data[4 * cols..(chunks - 1) * cols].chunks_exact_mut(cols) {
        cw.fill(0);
        cw[g] = u64::MAX;
        cw[x[63]] = u64::MAX;
        cw[y[7]] = u64::MAX;
    }
    let planes = Planes::dense(cols, chunks, data);
    let wide: Vec<_> = x.iter().zip(y).map(|(&a, &b)| vec![a, b]).collect();
    let narrow = |z: &[usize]| z[..13].iter().map(|&k| vec![k]).collect::<Vec<_>>();
    // Reuse a full lane under two guards. The narrow linear part starts at
    // bit 13, and the two terms with guard g add into the same output.
    let mut blocks = [
        Block {
            seg: Segment::Xa,
            lw: 6,
            used: 64,
            terms: vec![(vec![g], wide.clone()), (vec![h], wide)],
            linear: vec![vec![]; 64],
        },
        Block {
            seg: Segment::B,
            lw: 4,
            used: 13,
            terms: vec![(vec![g], narrow(x))],
            linear: narrow(y),
        },
    ];
    let n = (chunks * 64).ilog2() as usize;
    let (r, s) = (rng.ks(n), rng.ks(n));
    let mut low = rng.ks(4);
    low[3] = zero(); // Only the second point of the narrow word uses the low byte alone.
    let mut claims = [
        claim(&blocks[0], &planes, rng.ks(6), &r),
        claim(&blocks[0], &planes, rng.ks(6), &s),
        claim(&blocks[1], &planes, rng.ks(4), &r),
        claim(&blocks[1], &planes, low, &s),
    ];
    let run = |blocks: &[Block], claims: &[Claim]| {
        let (proved, verified, bytes) = prove_verify(
            |tr| prove_broadcast_on(tr, &c, &map, &planes, blocks, claims, false),
            |tr| verify_broadcast_on(tr, &c, &map, blocks, claims, false),
        );
        let output = proved.unwrap().claims;
        assert_eq!(output, verified.unwrap().claims);
        (bytes, output)
    };
    let paired = run(&blocks, &claims);
    // The input segment name selects the prover path. It is absent from the
    // broadcast messages, so an alias exercises the generic path on the same data.
    blocks[0].seg = Segment::And;
    for input in &mut claims[..2] {
        input.poly = Poly::Virtual(Segment::And);
    }
    assert_eq!(paired, run(&blocks, &claims));
}
