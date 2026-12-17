//! Reduce overlap between packed B forms before scanning the trace.
use super::{Circuit, F128Rows, WordForm, K};

struct Change {
    dst: usize,
    src: usize,
    scale: K,
}

pub(super) struct MomentBasis {
    pub(super) packed: F128Rows,
    changes: Vec<Change>,
}

// Prefer narrow words, then fewer set coefficient bits for equal widths.
fn cost(row: &[u64]) -> (u32, usize) {
    let bits = row.iter().fold(0, |acc, &x| acc | x);
    (
        64 - bits.leading_zeros(),
        row.iter().map(|x| x.count_ones() as usize).sum(),
    )
}

impl MomentBasis {
    pub(super) fn new(c: &Circuit, original: &F128Rows, cols: usize, chunks: usize) -> Self {
        // C moments come from the diagonal. Exclude C from both the fallback
        // and the slot count that a change of basis must improve on.
        let items = c
            .f128
            .iter()
            .enumerate()
            .map(|(j, row)| (1, j, WordForm::compile(&row[1])))
            .collect();
        let mut basis = Self {
            packed: F128Rows::pack(original.guards.clone(), items),
            changes: Vec::new(),
        };
        basis.reduce(c, cols, chunks);
        basis
    }

    fn reduce(&mut self, c: &Circuit, cols: usize, chunks: usize) {
        let rows = self.packed.rows();
        // Amortize the one-time search over active chunks. This also bounds
        // the dense scratch to at most one word per active chunk.
        if rows < 2 || self.packed.slots.len() <= 1 || chunks < rows.saturating_mul(cols) {
            return;
        }
        let mut forms = vec![vec![0u64; cols]; rows];
        for (form, row) in forms.iter_mut().zip(&c.f128) {
            // WordForm::compile already checked that the coefficients fit.
            for &(z, w) in &row[1] {
                form[z] ^= w as u64;
            }
        }
        let mut costs: Vec<_> = forms.iter().map(|r| cost(r)).collect();
        let mut order: Vec<_> = (0..rows).collect();
        order.sort_by_key(|&i| costs[i]);
        let mut changes = Vec::new();
        let mut diff = vec![0u64; cols];
        for src in order {
            for dst in 0..rows {
                if src == dst || costs[src].0 == 0 || costs[src].0 > costs[dst].0 {
                    continue;
                }
                for ((v, &a), &b) in diff.iter_mut().zip(&forms[src]).zip(&forms[dst]) {
                    *v = a ^ b;
                }
                // A common power of x divides every coefficient exactly.
                // Save it so B_dst = x^shift B_new + B_src can be restored.
                let bits = diff.iter().fold(0u64, |acc, &x| acc | x);
                let shift = if bits == 0 { 0 } else { bits.trailing_zeros() };
                if shift > 0 {
                    for v in &mut diff {
                        *v >>= shift;
                    }
                }
                let next = cost(&diff);
                if next < costs[dst] {
                    std::mem::swap(&mut forms[dst], &mut diff);
                    costs[dst] = next;
                    changes.push(Change {
                        dst,
                        src,
                        scale: K::from_raw(1u128 << shift),
                    });
                }
            }
        }
        if changes.is_empty() {
            return;
        }
        let items = forms
            .into_iter()
            .enumerate()
            .map(|(j, form)| {
                let terms: Vec<_> = form
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, x)| x != 0)
                    .map(|(z, x)| (z, x as u128))
                    .collect();
                (1, j, WordForm::compile(&terms))
            })
            .collect();
        let packed = F128Rows::pack(self.packed.guards.clone(), items);
        if packed.slots.len() < self.packed.slots.len() {
            self.packed = packed;
            self.changes = changes;
        }
    }

    pub(super) fn is_reduced(&self) -> bool {
        !self.changes.is_empty()
    }

    // For each guard, the weighted sum is linear in B. Undo the changes
    // on matrix columns in reverse order, once after the parallel reduction.
    pub(super) fn restore(&self, matrix: &mut [K]) {
        for row in matrix.chunks_exact_mut(self.packed.rows()) {
            for op in self.changes.iter().rev() {
                row[op.dst] = row[op.dst] * op.scale + row[op.src];
            }
        }
    }
}
