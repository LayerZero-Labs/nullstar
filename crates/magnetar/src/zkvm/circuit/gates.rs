//! Local experiment. The mode is fixed before parameter derivation and domain separated.
//! The original block offsets are retained for comparable commitments across variants.
use super::{Circuit, Def};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    Original,
    Control,
    Ram,
    Alu,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("NULLSTAR_GATES").as_deref() {
        Err(_) | Ok("original") => Mode::Original,
        Ok("control") => Mode::Control,
        Ok("ram") => Mode::Ram,
        Ok("alu") => Mode::Alu,
        _ => panic!("unknown NULLSTAR_GATES mode"),
    })
}

pub(crate) fn control() -> bool {
    mode() >= Mode::Control
}
pub(crate) fn ram() -> bool {
    mode() >= Mode::Ram
}
pub(crate) fn alu() -> bool {
    mode() == Mode::Alu
}

pub(crate) fn omitted(name: &str) -> bool {
    (control()
        && matches!(
            name,
            "virtual.ra1"
                | "virtual.ra2"
                | "virtual.wa"
                | "virtual.mode_guard"
                | "virtual.static_cause"
        ))
        || (alu() && name == "virtual.and")
}

pub(crate) fn selector(c: &Circuit) -> Vec<usize> {
    let m = &c.segments["c0.rom.mode"];
    vec![m[3], m[4], m[13]]
}
pub(crate) fn carries(c: &Circuit) -> Vec<usize> {
    (1..=64)
        .map(|i| c.segments[&format!("c0.carry[{i}]")][0])
        .collect()
}

pub(crate) fn lower(c: &mut Circuit) {
    if !control() {
        return;
    }
    c.manifest_digest = crate::zkvm::statement::digest_framed(
        b"nullstar/experimental/gates/v1",
        &[&c.manifest_digest, &[mode() as u8]],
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
    c.f2.retain(|row| !row[2].iter().any(|x| dead.contains(x)));
    for i in 0..3 {
        let mis = col(&format!("mem_misaligned[{i}]"));
        let row = c.f2.iter_mut().find(|r| r[2] == [mis]).unwrap();
        row[2].clear();
    }
    // Preserve the zero fault flags wherever packed rows or other gates consume them.
    for s in ["mem_fault", "mem_fault_store"] {
        replace.insert(col(s), vec![]);
    }
    // jump + inv + lt + (eq + lt)*carry64 = control when no trap fires.
    let ctl = col("control");
    *c.f2.iter_mut().find(|r| r[2] == [ctl]).unwrap() = [
        vec![col("rom.br_eq"), col("rom.br_lt")],
        vec![carry[63]],
        vec![ctl, col("rom.jump"), col("rom.br_inv"), col("rom.br_lt")],
    ];
    if ram() {
        for (i, &y) in z["c0.ramaddr"].iter().enumerate() {
            let d = c.defs.iter_mut().find(|d| d.col() == y).unwrap();
            *d = Def::Product {
                col: y,
                a: vec![col("memory_access")],
                b: vec![z["c0.rv1"][i + 3], z["c0.rom.imm"][i + 3], carry[i + 2]],
                offset: vec![],
            };
        }
    }
    if alu() {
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
    if alu() {
        lower_alu(c, carry);
    }
    for b in c.blocks.iter().filter(|b| omitted(&b.name)) {
        let unused = |y| !(b.base..b.base + b.size).contains(&y);
        assert!(c.f2.iter().flatten().flatten().all(|&y| unused(y)));
        assert!(c.f128.iter().flatten().flatten().all(|&(y, _)| unused(y)));
    }
}

fn lower_alu(c: &mut Circuit, carry: Vec<usize>) {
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
}
