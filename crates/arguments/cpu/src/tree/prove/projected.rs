//! Cycle sumcheck on the memory address blocks. All trees use the same
//! round challenge even when their block sizes and equality points differ.
use super::*;
use nullstar_sumcheck::{ProductBatch, ProductInst};

pub(super) fn masses(layer: &Layer<'_>) -> Vec<Vec<K>> {
    let mut masses: Vec<Vec<K>> = Vec::with_capacity(layer.blocks.len());
    if layer.blocks.is_empty() {
        return masses;
    }
    let _sp = nullstar_runtime::measure::span("tree.ihist");
    let point = |j: usize| &layer.trees[j].point[layer.ivars..];
    for (j, b) in layer.blocks.iter().enumerate() {
        let same = (0..j).find(|&k| std::ptr::eq(*b, layer.blocks[k]) && point(k) == point(j));
        masses.push(same.map_or_else(|| b.mass(point(j)), |k| masses[k].clone()));
    }
    masses
}

type Row = [K; 2];
fn pair(a: Row, b: Row) -> [K; 2] {
    [a[0] * a[1], (a[0] + b[0]) * (a[1] + b[1])]
}

struct Fold<'a> {
    blocks: &'a Blocks,
    rows: Vec<Row>,
    mass: Vec<K>,
}
impl Fold<'_> {
    /// For a round within the block, compute products on one copy of
    /// each sequence, then multiply by its high-coordinate mass. Taking
    /// products after summing different sequences would add cross terms.
    fn message(&self, j: usize, tau: &[K]) -> [K; 2] {
        let w = eq_table(&tau[j + 1..self.blocks.log]);
        let mut q = [zero(); 2];
        for (&m, rows) in self.mass.iter().zip(self.rows.chunks_exact(2 * w.len())) {
            let mut r = [zero(); 2];
            for (ab, &x) in rows.chunks_exact(2).zip(&w) {
                let v = pair(ab[0], ab[1]);
                r[0] += x * v[0];
                r[1] += x * v[1];
            }
            q[0] += m * r[0];
            q[1] += m * r[1];
        }
        q
    }
    fn bind(&mut self, r: K) {
        for i in 0..self.rows.len() / 2 {
            let (a, b) = (self.rows[2 * i], self.rows[2 * i + 1]);
            self.rows[i] = std::array::from_fn(|j| a[j] + r * (a[j] + b[j]));
        }
        self.rows.truncate(self.rows.len() / 2);
    }

    /// A partial bind leaves several rows per ID. Beyond the block,
    /// one row combines consecutive IDs with weights eq(r_high, j).
    /// Scale the table once for each position before streaming the IDs.
    fn lookup(&self, r: &[K]) -> impl Fn(usize) -> Row + Sync + '_ {
        let log = self.blocks.log;
        let sub = log.saturating_sub(r.len());
        let scaled: Vec<Vec<Row>> = if r.len() > log {
            eq_table(&r[log..]).into_iter().map(|e| self.rows.iter().map(|v| v.map(|x| x * e)).collect()).collect()
        } else {
            vec![]
        };
        move |i| {
            let ids = &self.blocks.ids;
            if scaled.is_empty() {
                return self.rows[((ids[i >> sub] as usize) << sub) + (i & ((1 << sub) - 1))];
            }
            let group = &ids[i * scaled.len()..][..scaled.len()];
            let mut row = scaled[0][group[0] as usize];
            for j in 1..group.len() {
                let b = scaled[j][group[j] as usize];
                row[0] += b[0];
                row[1] += b[1];
            }
            row
        }
    }
}

impl Layer<'_> {
    pub(super) fn block_rounds<P: ProverTr>(
        &self,
        tr: &mut P,
        mut insts: Vec<ProductInst>,
        bufs: &mut (Vec<u128>, Vec<u128>),
        mut r: Vec<K>,
        masses: Vec<Vec<K>>,
    ) -> Result<(Vec<K>, Vec<K>)> {
        let (i, blocks) = (self.ivars, self.blocks);
        let sp = nullstar_runtime::measure::span("tree.low");
        let e = eq_table(&r);
        let mut folds: Vec<_> = blocks
            .iter()
            .zip(masses)
            .enumerate()
            .map(|(k, (&blocks, mass))| {
                let tl = &self.trees[k];
                let v = ChildValues::new(&tl.rho, tl.d, &self.child_tabs[k], &e, self.cw[k]);
                let rows = blocks
                    .addrs
                    .iter()
                    .map(|&a| {
                        let (x, y) = v.at(a);
                        [x, y]
                    })
                    .collect();
                Fold { blocks, mass, rows }
            })
            .collect();
        // Four low rounds balance the cost of repeated lookups and the
        // size of the stored table. With only long blocks, bind all six.
        let count = blocks.iter().map(|b| b.log).min().unwrap().max(4);
        // The tail is in pairs. Every block divides a 64-cycle chunk.
        let tail = |j| self.tails.pairs.start >> (j - 1)..self.tails.pairs.end >> (j - 1);
        for j in 0..count {
            let mut q = vec![];
            for (f, t) in folds.iter().zip(self.trees) {
                if j < f.blocks.log {
                    q.extend(f.message(j, &t.point[i..]));
                } else {
                    let lookup = f.lookup(&r[i..]);
                    let sums = tail_eq_pass(&[&t.point[i + j + 1..]], 2, 1 << (self.n - j - 1), &tail(j + 1), |start, _, out| {
                        for (k, row) in out.chunks_exact_mut(2).enumerate() {
                            let a = 2 * (start + k);
                            row.copy_from_slice(&pair(lookup(a), lookup(a + 1)));
                        }
                    });
                    q.extend(sums);
                }
            }
            let x = gruen_round(tr, &mut insts, i + j, &q, G_ROUND)?;
            r.push(x);
            for f in &mut folds {
                if j < f.blocks.log {
                    f.bind(x);
                }
            }
        }
        drop(sp);
        let sp = nullstar_runtime::measure::span("tree.produce");
        let lookup: Vec<_> = folds.iter().map(|f| f.lookup(&r[i..])).collect();
        let width = 2 * lookup.len();
        let mut batch = ProductBatch::produce(
            width,
            self.n - count,
            insts,
            i + count,
            std::mem::take(bufs),
            |start, rows| {
                for (k, get) in lookup.iter().enumerate() {
                    for (j, row) in rows.chunks_exact_mut(width).enumerate() {
                        let v = get(start + j);
                        row[2 * k] = v[0].to_raw();
                        row[2 * k + 1] = v[1].to_raw();
                    }
                }
            },
            tail(count),
        );
        drop(sp);
        let _sp = nullstar_runtime::measure::span("tree.stored");
        r.extend(batch.prove_rounds(tr, G_ROUND)?);
        let msg = batch.finals();
        *bufs = batch.into_buffers();
        Ok((msg, r))
    }
}
