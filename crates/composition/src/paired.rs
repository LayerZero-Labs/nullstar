#[cfg(test)]
mod tests {
    use nullstar_multiplication::product::*;
    use nullstar_bitz as bitz; use nullstar_riscv::rom::MOp; use nullstar_circuit::circuit::Circuit;
    use crate::zkvm::prover::advice_source::HonestHost;
    use crate::zkvm::prover::exec::{run, MachineJ};
    use crate::zkvm::prover::testkit::{honest::{gen, ProgramFx}, prove_verify};
    use crate::zkvm::prover::{trace, RAM_START};

    #[test]
    fn paired_products_from_guest_cycles_roundtrip() {
        let lp = crate::subprotocols::mtable::L_MIN;
        let mut words = vec![gen::i(0x13, 0, 1, 0, -1)];
        for operand in 1..=1 << (lp - 1) {
            words.push(gen::i(0x13, 0, 2, 0, operand));
            words.push(gen::r(0x33, 0, 1, 3, 1, 2)); // MUL x3, x1, x2
            words.push(gen::r(0x33, 3, 1, 4, 1, 2)); // MULHU x4, x1, x2
        }
        words.push(gen::HALT);
        let guest = ProgramFx::new(words, gen::config(), Default::default(), false, &gen::providers());
        let mut machine = MachineJ::new(0, guest.table.w_pc(), guest.ram());
        let mut host = HonestHost::new(RAM_START, guest.bytes(), Vec::new());
        let exec = run(&mut machine, &guest.table, &guest.regions, &mut host, 1 << 9, |_, _| {}).unwrap();
        let cpu = Circuit::jolt(guest.l as usize, guest.table.w_pc() as usize).unwrap();
        let planes = trace::planes(&cpu, &exec.cycles, &guest.table, None);
        let tau: Vec<_> = [MOp::Mul, MOp::Mulhu].into_iter().flat_map(|op| {
            exec.cycles.iter().enumerate().filter_map(move |(i, cycle)| {
                (MOp::from_mop(cycle.mop) == Some(op)).then_some(i as u32)
            })
        }).collect();

        assert_eq!(tau.len(), 1 << lp);
        let (proved, verified, _) = prove_verify(
            |tr| pair_prove(tr, &cpu, &planes, &tau, lp, &bitz::Profile::SHIPPED),
            |tr| pair_verify(tr, lp, &bitz::Profile::SHIPPED),
        );
        assert_eq!(proved.unwrap(), verified.unwrap());
    }
}
