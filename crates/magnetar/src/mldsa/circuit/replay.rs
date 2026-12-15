// SPDX-License-Identifier: MIT OR Apache-2.0
//! Prover-only replay of the data-independent assignments emitted by `define`.
//! The plan contains indices and constants only. The verifier uses the canonical
//! rows and never consumes this program or any output from a previous call.

use super::*;
use std::sync::OnceLock;

/// A linear form in the plan's flat array of bit indices.
struct Form {
    start: u32,
    len: u16,
    one: bool,
}

impl Form {
    #[inline]
    fn eval(&self, indices: &[u32], w: &[u64]) -> bool {
        let start = self.start as usize;
        indices[start..start + self.len as usize]
            .iter()
            .fold(self.one, |v, &b| v ^ f2::get(w, b as usize))
    }
}

enum Step {
    Gate(u32, Form, Form, Form),
    Perm(usize, Box<[Form]>),
    Hint(usize),
}

struct Hint {
    base: usize,
    u: Vec<Lin>,
    hp: Lin,
    hn: Lin,
}

#[derive(Default)]
pub(super) struct Plan {
    steps: Vec<Step>,
    indices: Vec<u32>,
    hints: Vec<Hint>,
}

impl Plan {
    fn form(&mut self, l: &Lin) -> Form {
        let start = self.indices.len().try_into().expect("plan offset");
        let len = l.bits.len().try_into().expect("linear form length");
        self.indices.extend_from_slice(&l.bits);
        Form {
            start,
            len,
            one: l.one,
        }
    }

    pub(super) fn gate(&mut self, dst: usize, x: &Lin, y: &Lin, add: &Lin) {
        let step = Step::Gate(
            dst.try_into().expect("wire"),
            self.form(x),
            self.form(y),
            self.form(add),
        );
        self.steps.push(step);
    }

    pub(super) fn perm(&mut self, k: usize, input: &[Lin]) {
        let forms = input.iter().map(|l| self.form(l)).collect();
        self.steps.push(Step::Perm(k, forms));
    }

    pub(super) fn hint(&mut self, base: usize, u: &[Lin], hp: &Lin, hn: &Lin) {
        self.steps.push(Step::Hint(self.hints.len()));
        self.hints.push(Hint {
            base,
            u: u.to_vec(),
            hp: hp.clone(),
            hn: hn.clone(),
        });
    }
}

fn plan() -> &'static Plan {
    // Each parameter set and message mode has its own circuit module and plan.
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let tweak = Tweak::default();
        let mut cx = Cx::new(None, &tweak);
        cx.plan = Some(Plan::default());
        define(&mut cx);
        cx.plan.take().unwrap()
    })
}

pub(super) fn generate(w: &mut [u64], trace: &Trace) {
    let plan = plan();
    assert_eq!(trace.perms.len(), USED_PERMS);
    for step in &plan.steps {
        match step {
            Step::Gate(z, x, y, add) => {
                let eval = |l: &Form| l.eval(&plan.indices, w);
                let v = (eval(x) & eval(y)) ^ eval(add);
                f2::set(w, *z as usize, v);
            }
            Step::Perm(k, input) => {
                let mut st = [0u64; 25];
                for (i, l) in input.iter().enumerate() {
                    st[i / 64] |= (l.eval(&plan.indices, w) as u64) << (i % 64);
                }
                assert!(st == trace.perms[*k], "F2 Keccak input differs at slot {k}");
                let ib = (KECCAK_IN_BASE + (k << STATE_LOG)) / 64;
                let ob = (KECCAK_OUT_BASE + (k << STATE_LOG)) / 64;
                w[ib..ib + 25].copy_from_slice(&st);
                f1600(&mut st);
                w[ob..ob + 25].copy_from_slice(&st);
            }
            Step::Hint(i) => {
                let h = &plan.hints[*i];
                hint_bits(w, h.base, &h.u, &h.hp, &h.hn, None);
            }
        }
    }
    // Unused covered slots still prove Keccak-f(0). Higher slots stay zero.
    let mut z = [0; 25];
    f1600(&mut z);
    for k in USED_PERMS..super::super::keccak_gkr::KECCAK_COVER {
        let ob = (KECCAK_OUT_BASE + (k << STATE_LOG)) / 64;
        w[ob..ob + 25].copy_from_slice(&z);
    }
}

/// Replay the same plan on 64 unrelated records. Wire i is a mask
/// whose c-th bit belongs to record c. Only wiring is shared.
pub(in super::super) fn generate64(copies: &mut [Vec<u64>], inputs: &[Vec<[u64; 25]>]) {
    use crate::subprotocols::binary::{pack64, unpack64};
    use crate::zkvm::witness::transpose64;
    let plan = plan();
    assert_eq!(inputs.len(), 64);
    assert!(inputs.iter().all(|trace| trace.len() == USED_PERMS));
    let mut w = pack64(copies);
    let linear = |one: bool, indices: &[u32], w: &[u64]| {
        indices
            .iter()
            .fold(if one { u64::MAX } else { 0 }, |v, &b| v ^ w[b as usize])
    };
    let eval = |l: &Form, w: &[u64]| {
        let start = l.start as usize;
        linear(l.one, &plan.indices[start..start + l.len as usize], w)
    };
    for step in &plan.steps {
        match step {
            Step::Gate(z, x, y, add) => {
                w[*z as usize] = (eval(x, &w) & eval(y, &w)) ^ eval(add, &w);
            }
            Step::Perm(k, forms) => {
                // Check every input against the reference stream before
                // using that permutation's output in subsequent assignments.
                let ib = KECCAK_IN_BASE + (k << STATE_LOG);
                let ob = KECCAK_OUT_BASE + (k << STATE_LOG);
                let mut states = [[0u64; 25]; 64];
                assert_eq!(forms.len(), 1600);
                for (lane, group) in forms.chunks_exact(64).enumerate() {
                    let mut tile = std::array::from_fn(|i| eval(&group[i], &w));
                    w[ib + 64 * lane..ib + 64 * (lane + 1)].copy_from_slice(&tile);
                    transpose64(&mut tile);
                    for (state, word) in states.iter_mut().zip(tile) {
                        state[lane] = word;
                    }
                }
                for (st, trace) in states.iter_mut().zip(inputs) {
                    assert_eq!(*st, trace[*k], "F2 Keccak input differs at slot {k}");
                    f1600(st);
                }
                for lane in 0..25 {
                    let mut tile = std::array::from_fn(|i| states[i][lane]);
                    transpose64(&mut tile);
                    w[ob + 64 * lane..ob + 64 * (lane + 1)].copy_from_slice(&tile);
                }
            }
            Step::Hint(i) => {
                let h = &plan.hints[*i];
                let eval = |l: &Lin| linear(l.one, &l.bits, &w);
                let (hp, hn) = (eval(&h.hp), eval(&h.hn));
                let mut values = [0u64; 64];
                for (j, l) in h.u.iter().enumerate() {
                    values[j] = eval(l);
                }
                transpose64(&mut values);
                for (j, value) in values.iter_mut().enumerate() {
                    let cand = *value as i64 + ((hp >> j) & 1) as i64 - ((hn >> j) & 1) as i64;
                    *value = cand.rem_euclid(W1_MOD as i64) as u64
                        | (((cand >= W1_MOD as i64) as u64) << W1_BITS)
                        | (((cand < 0) as u64) << (W1_BITS + 1));
                }
                transpose64(&mut values);
                w[h.base..h.base + W1_BITS + 2].copy_from_slice(&values[..W1_BITS + 2]);
            }
        }
    }
    let mut z = [0; 25];
    f1600(&mut z);
    for k in USED_PERMS..super::super::keccak_gkr::KECCAK_COVER {
        let ob = KECCAK_OUT_BASE + (k << STATE_LOG);
        for i in 0..1600 {
            w[ob + i] = 0u64.wrapping_sub((z[i / 64] >> (i % 64)) & 1);
        }
    }
    unpack64(w, copies);
}
