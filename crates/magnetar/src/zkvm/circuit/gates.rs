//! Experimental CPU relations. The trusted program key selects the mode.
use super::{Circuit, Def};

/// Cumulative changes, encoded in both program and circuit identities.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum GateMode {
    #[default]
    Original = 0,
    Control = 1,
    Ram = 2,
    Alu = 3,
}

impl GateMode {
    pub(crate) fn control(self) -> bool {
        self >= Self::Control
    }
    pub(crate) fn ram(self) -> bool {
        self >= Self::Ram
    }
    pub(crate) fn alu(self) -> bool {
        self == Self::Alu
    }

    pub(crate) fn omitted(self, name: &str) -> bool {
        (self.control()
            && matches!(
                name,
                "virtual.ra1"
                    | "virtual.ra2"
                    | "virtual.wa"
                    | "virtual.mode_guard"
                    | "virtual.static_cause"
            ))
            || (self.alu() && name == "virtual.and")
    }
}

pub(crate) fn selector(c: &Circuit) -> Vec<usize> {
    use crate::zkvm::prover::table::wvec::kmode;
    let m = &c.segments["c0.rom.mode"];
    vec![
        m[kmode::AND as usize],
        m[kmode::OR as usize],
        m[kmode::ANDN as usize],
    ]
}
pub(crate) fn carries(c: &Circuit) -> Vec<usize> {
    (1..=64)
        .map(|i| c.segments[&format!("c0.carry[{i}]")][0])
        .collect()
}

pub(crate) fn lower(c: &mut Circuit, mode: GateMode) -> Result<(), String> {
    if !mode.control() {
        return Ok(());
    }
    c.gates = mode;
    c.manifest_digest = crate::zkvm::statement::digest_framed(
        b"nullstar/experimental/gates/v1",
        &[&c.manifest_digest, &[mode as u8]],
    );
    let z = &c.segments;
    let col = |s: &str| z[&format!("c0.{s}")][0];
    let carry = carries(c);
    // Public halt and next.halt are zero. Keep the trap exclusion and cause checks.
    // Thus normal = 1, active = 1. Register selectors are already checked by Shout.
    let mut replace = std::collections::HashMap::<usize, Vec<usize>>::new();
    for (&old, &new) in z["c0.mode_guard"].iter().zip(&z["c0.rom.mode"]) {
        replace.insert(old, vec![new]);
    }
    replace.insert(z["c0.mode_guard"][14], z["c0.rom.mop"][..13].to_vec());
    for (&old, &new) in z["c0.static_cause"].iter().zip(&z["c0.rom.scause"]) {
        replace.insert(old, vec![new]);
    }
    // Each misalignment product must vanish on every accepted cycle.
    // Replace the priority chain by three direct checks and an explicit zero trap.
    let removed = [
        "mem_aligned01",
        "mem_aligned",
        "mem_fault_store",
        "ebreak_fires",
        "branch_eq",
        "branch_lt",
        "mem_fault",
    ];
    let dead: Vec<_> = removed.iter().map(|s| col(s)).collect();
    // Only erase the seven definitions, never another equation using a fault bit.
    for y in dead {
        let index =
            c.f2.iter()
                .position(|r| r[2] == [y])
                .ok_or("control gate: missing definition")?;
        c.f2.remove(index);
    }
    for i in 0..3 {
        let mis = col(&format!("mem_misaligned[{i}]"));
        let row =
            c.f2.iter_mut()
                .find(|r| r[2] == [mis])
                .ok_or("control gate: missing alignment row")?;
        row[2].clear();
    }
    // Preserve the zero fault flags wherever packed rows or other gates consume them.
    for s in ["mem_fault", "mem_fault_store"] {
        replace.insert(col(s), vec![]);
    }
    // jump + inv + lt + (eq + lt)*carry64 = control when no trap fires.
    let ctl = col("control");
    *c.f2
        .iter_mut()
        .find(|r| r[2] == [ctl])
        .ok_or("control gate: missing control row")? = [
        vec![col("rom.br_eq"), col("rom.br_lt")],
        vec![carry[63]],
        vec![ctl, col("rom.jump"), col("rom.br_inv"), col("rom.br_lt")],
    ];
    if mode.ram() {
        for (i, &y) in z["c0.ramaddr"].iter().enumerate() {
            let d = c
                .defs
                .iter_mut()
                .find(|d| d.col() == y)
                .ok_or("RAM gate: missing address definition")?;
            *d = Def::Product {
                col: y,
                a: vec![col("memory_access")],
                b: vec![z["c0.rv1"][i + 3], z["c0.rom.imm"][i + 3], carry[i + 2]],
                offset: vec![],
            };
        }
    }
    if mode.alu() {
        for (&old, &new) in z["c0.and"].iter().zip(&carry) {
            replace.insert(old, vec![new]);
        }
    }
    let expand = |y: usize| replace.get(&y).cloned().unwrap_or_else(|| vec![y]);
    for side in c.f2.iter_mut().flatten() {
        *side = side.iter().flat_map(|&y| expand(y)).collect();
    }
    for side in c.f128.iter_mut().flatten() {
        *side = side
            .iter()
            .flat_map(|&(y, k)| expand(y).into_iter().map(move |v| (v, k)))
            .collect();
    }
    if mode.alu() {
        lower_alu(c, carry)?;
    }
    for b in c.blocks.iter().filter(|b| mode.omitted(&b.name)) {
        let unused = |y| !(b.base..b.base + b.size).contains(&y);
        if !c.f2.iter().flatten().flatten().all(|&y| unused(y))
            || !c.f128.iter().flatten().flatten().all(|&(y, _)| unused(y))
        {
            return Err(format!("gate still reads omitted block {}", b.name));
        }
    }
    Ok(())
}

fn lower_alu(c: &mut Circuit, carry: Vec<usize>) -> Result<(), String> {
    // The row weights in the extra form are indexed by carry position.
    // Validate the complete product and its offset against the generator DAG.
    for (i, &y) in carry.iter().enumerate() {
        let Some(Def::Product { a, b, offset, .. }) = c.defs.iter().find(|d| d.col() == y) else {
            return Err(format!("missing carry definition {i}"));
        };
        let Some(row) = c.f2.get(i) else {
            return Err(format!("missing carry row {i}"));
        };
        let mut rhs = offset.clone();
        rhs.push(y);
        rhs.sort_unstable();
        let mut actual = row[2].clone();
        actual.sort_unstable();
        if &row[0] != a
            || &row[1] != b
            || rhs != actual
            || (i > 0
                && (offset != &[carry[i - 1]]
                    || !a.contains(&carry[i - 1])
                    || !b.contains(&carry[i - 1])))
        {
            return Err(format!("unexpected carry row {i}"));
        }
    }
    let g = selector(c);
    let scratch = &c.segments["c0.and"];
    // A=a+b, B=b+c, C=b+c_next. For bits A*(B+g*c)+C = 0 is
    // c_next = a*b + (1+g)*c*(a+b). c0=sub is zero in logic mode.
    // Scratch is used only for the Boolean witness and row kernels, never opened.
    let mut defs = Vec::new();
    for d in std::mem::take(&mut c.defs) {
        if scratch.contains(&d.col()) {
            continue;
        }
        if let Some(i) = carry.iter().position(|&y| y == d.col()).filter(|&i| i != 0) {
            let [a, b, _] = &c.f2[i];
            let mut parity = a.clone();
            for &v in b.iter() {
                if parity.contains(&v) {
                    parity.retain(|&x| x != v);
                } else {
                    parity.push(v);
                }
            }
            let incoming = vec![carry[i - 1]];
            let operand: Vec<_> = b
                .iter()
                .copied()
                .filter(|v| !incoming.contains(v))
                .collect();
            let mut rhs = operand.clone();
            rhs.push(carry[i]);
            let mut masked = b.clone();
            defs.push(Def::Product {
                col: scratch[i],
                a: g.clone(),
                b: incoming,
                offset: vec![],
            });
            masked.push(scratch[i]);
            defs.push(Def::Product {
                col: carry[i],
                a: parity.clone(),
                b: masked,
                offset: operand,
            });
            c.f2[i] = [parity, b.clone(), rhs];
        } else {
            defs.push(d);
        }
    }
    // Keep the layout's first scratch column defined.
    defs.push(Def::Product {
        col: scratch[0],
        a: vec![],
        b: vec![],
        offset: vec![],
    });
    c.defs = defs;
    Ok(())
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    #[test]
    fn carry_permutations_are_not_a_valid_layout() {
        let mut c = Circuit::jolt(20, 16).unwrap();
        c.f2.swap(17, 18);
        assert!(lower(&mut c, GateMode::Alu)
            .unwrap_err()
            .contains("carry row"));
    }

    #[test]
    fn shared_carry_truth_table() {
        for g in [false, true] {
            for a in [false, true] {
                for b in [false, true] {
                    for c in [false, true] {
                        let next = b ^ ((a ^ b) & (b ^ c ^ (g & c)));
                        let expected = if g { a & b } else { (a & b) | (c & (a | b)) };
                        assert_eq!(next, expected);
                    }
                }
            }
        }
    }
}
