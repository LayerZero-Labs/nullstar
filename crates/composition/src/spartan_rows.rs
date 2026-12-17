#[cfg(all(test, feature = "pcs-flock"))]
mod tests {
    use nullstar_spartan::row_batch::*;
    use nullstar_sumcheck::tail::hole_blocks;
    use nullstar_spartan::{G_CYCLE,G_ROW, f2_row_vars, f128_row_vars};
    use crate::protocol::*;
    use nullstar_circuit::circuit::BlockKind;
    use nullstar_polynomial::eq::eq_table;
    use nullstar_witness::Planes;
    use crate::pcs::flock::FlockSlim;
    use crate::zkvm::prover::inputs::guest_parts;

    use crate::zkvm::circuit::gates;
    use crate::zkvm::prover::{
        assemble::Preprocessed, inputs::load_guest, params::GateMode, templates::STANDARD_PROVIDERS,
    };

    // Six matrix values followed by the incoming carry and the logic selector.
    type Values = [K; 8];

    fn residual(a: Values, lambda: K) -> K {
        lambda * (a[0] * (a[1] + a[6] * a[7]) + a[2]) + a[3] * a[4] + a[5]
    }

    // Coefficients of t^2 and t^3 after substituting a + t (a + b).
    // The selector is constant in the row variables, so row rounds have no cubic term.
    fn higher(a: Values, b: Values, lambda: K) -> [K; 2] {
        let d: Values = std::array::from_fn(|i| a[i] + b[i]);
        let square = d[0] * (d[1] + a[6] * d[7] + d[6] * a[7]) + a[0] * d[6] * d[7];
        [lambda * square + d[3] * d[4], lambda * d[0] * d[6] * d[7]]
    }

    #[test]
    fn every_joint_round_matches_dense_field_arithmetic() {
        for mode in [GateMode::Original, GateMode::Alu] {
            check_joint_rounds(mode);
        }
    }

    fn check_joint_rounds(mode: GateMode) {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let (elf, config, input) = load_guest(&guest, None).unwrap();
        let pre = Preprocessed::<FlockSlim>::full(&elf, config, STANDARD_PROVIDERS)
            .unwrap()
            .with_gates(mode)
            .unwrap();
        let parts = pre.parts(&input).unwrap().0;
        let c = &parts.circuits.cpu;
        let planes = parts.cpu.planes();
        let n = parts.params.n;
        let h = f2_row_vars(c).max(f128_row_vars(c));
        let tag = b"joint-row-reference";
        let mut prover = jt::prover(tag);
        let claims = prove(&mut prover, c, &planes, n).unwrap();
        let proof = prover.narg();
        let mut verifier = jt::verifier(tag, proof);
        assert_eq!(verify(&mut verifier, c, n).unwrap(), claims);
        verifier.finish().unwrap();

        let mut tr = jt::verifier(tag, proof);
        tr.check_grind(grind_bits((n + h - 1) as u64)).unwrap();
        let tau = tr.challenges(n + h - 1);
        let lambda = tau[n + h - 2];
        let trace_weights = eq_table(&tau[..n]);
        let carries = gates::carries(c);
        let selector = gates::selector(c);
        let mut buf = planes.buf();
        let mut cycles = (0..1 << n)
            .map(|t| {
                let cw = planes.chunk_into(t / 64, &mut buf);
                let bit = |y: usize| (cw[y] >> (t % 64)) & 1;
                let mut rows = vec![[zero(); 8]; 1 << h];
                if mode.alu() {
                    let g = selector.iter().fold(zero(), |s, &y| s + K::from_raw(bit(y) as u128));
                    for row in &mut rows {
                        row[7] = g;
                    }
                    for i in 1..64 {
                        rows[i][6] = K::from_raw(bit(carries[i - 1]) as u128);
                    }
                }
                for (dst, r) in rows.iter_mut().zip(&c.f2) {
                    for side in 0..3 {
                        dst[side] = K::from_raw(r[side].iter().fold(0, |s, &y| s ^ bit(y)) as u128);
                    }
                }
                for (dst, r) in rows.iter_mut().zip(&c.f128) {
                    for side in 0..3 {
                        dst[3 + side] = K::from_raw(
                            r[side]
                                .iter()
                                .filter(|&&(y, _)| bit(y) != 0)
                                .fold(0, |s, &(_, v)| s ^ v),
                        );
                    }
                }
                rows
            })
            .collect::<Vec<_>>();
        let fold = |values: &mut Vec<Values>, r: K| {
            for i in 0..values.len() / 2 {
                let a = values[2 * i];
                let b = values[2 * i + 1];
                values[i] = std::array::from_fn(|k| a[k] + r * (a[k] + b[k]));
            }
            values.truncate(values.len() / 2);
        };
        let quotient = tr.recv(4).unwrap();
        tr.check_grind(skip::GRIND).unwrap();
        let x = tr.challenge();
        let high = eq_table(&tau[n..n + h - 2]);
        for rows in &mut cycles {
            for coord in skip::coordinates(x) {
                fold(rows, coord);
            }
        }
        let direct = cycles
            .iter()
            .zip(&trace_weights)
            .fold(zero(), |sum, (rows, &e)| {
                sum + e * rows
                    .iter()
                    .zip(&high)
                    .fold(zero(), |s, (&r, &w)| s + w * residual(r, lambda))
            });
        assert_eq!(skip::claim(&quotient, x), direct, "four-row skip");
        for k in 2..h {
            let ew = eq_table(&tau[n + k - 1..n + h - 2]);
            let mut q = [zero(); 2];
            for (&e, rows) in trace_weights.iter().zip(&cycles) {
                for (&w, pair) in ew.iter().zip(rows.chunks_exact(2)) {
                    q[0] += e * w * residual(pair[0], lambda);
                    q[1] += e * w * higher(pair[0], pair[1], lambda)[0];
                }
            }
            assert_eq!(tr.recv(2).unwrap(), q, "row round {k}");
            tr.check_grind(G_ROW).unwrap();
            let r = tr.challenge();
            for rows in &mut cycles {
                fold(rows, r);
            }
        }
        let mut table = cycles.into_iter().map(|row| row[0]).collect::<Vec<_>>();
        for k in 0..n {
            let ew = eq_table(&tau[k + 1..n]);
            let mut q = [zero(); 3];
            for (&w, pair) in ew.iter().zip(table.chunks_exact(2)) {
                q[0] += w * residual(pair[0], lambda);
                let [q2, q3] = higher(pair[0], pair[1], lambda);
                q[1] += w * q2;
                q[2] += w * q3;
            }
            let width = if mode.alu() { 3 } else { 2 };
            assert_eq!(tr.recv(width).unwrap(), q[..width], "cycle round {k}");
            tr.check_grind(G_CYCLE).unwrap();
            fold(&mut table, tr.challenge());
        }
        let width = if mode.alu() { 8 } else { 6 };
        assert_eq!(tr.recv(width).unwrap(), table[0][..width]);
    }

    #[test]
    fn padded_alu_proof_matches_dense_passes() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let c = &parts.circuits.cpu;
        let planes = parts.cpu.planes();
        assert!(c.gates.alu());
        if !crate::zkvm::witness::dense_passes() {
            assert!(hole_blocks(planes.words / 16, 16, &planes.tail_chunks()).len() >= 2);
        }
        let run = || {
            let mut p = jt::prover(b"padded-alu");
            let claims = prove(&mut p, c, &planes, parts.params.n).unwrap();
            (p.narg().to_vec(), claims)
        };
        assert_eq!(run(), crate::zkvm::witness::inherit_dense_passes(true, run));
    }

    #[test]
    fn spartan_rejects_nonzero_public_trap_state() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let c = &parts.circuits.cpu;
        let honest = parts.cpu.planes();
        let mut buf = honest.buf();
        let mut data = Vec::with_capacity(honest.z_cols * honest.words);
        for w in 0..honest.words {
            data.extend_from_slice(honest.chunk_into(w, &mut buf));
        }
        let base = Planes::dense(honest.z_cols, honest.words, data);
        let zero_blocks: Vec<_> = c
            .blocks
            .iter()
            .filter(|b| b.kind == BlockKind::Zero)
            .collect();
        assert_eq!(zero_blocks.len(), 4);
        for b in zero_blocks {
            assert!(b.poly.is_none());
            let mut changed = base.clone();
            *changed.dense_word_mut(b.base, 0) ^= 1;
            let mut p = jt::prover(b"public-trap-state");
            if prove(&mut p, c, &changed, parts.params.n).is_ok() {
                let mut v = jt::verifier(b"public-trap-state", p.narg());
                assert!(verify(&mut v, c, parts.params.n).is_err(), "{}", b.name);
            }
        }
    }

    #[test]
    fn both_actual_c_matrices_are_bound() {
        let guest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/jolt-guests/fibonacci");
        let parts = guest_parts::<FlockSlim>(&guest, None).unwrap();
        let tag = b"joint-row-invalid-witness";
        for binary in [true, false] {
            let mut bad = parts.circuits.cpu.clone();
            if binary {
                bad.f2[0][2].push(bad.const_z);
            } else {
                bad.f128[0][2].push((bad.const_z, 1));
            }
            let mut p = jt::prover(tag);
            if prove(&mut p, &bad, &parts.cpu.planes(), parts.params.n).is_ok() {
                let mut v = jt::verifier(tag, p.narg());
                assert!(verify(&mut v, &bad, parts.params.n).is_err());
            }
        }
    }
}
