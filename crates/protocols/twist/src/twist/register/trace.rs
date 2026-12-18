//! Borrowed register trace, with periodic snapshots and exact grouping of repeated port sequences.

use super::CELLS;
use rayon::prelude::*;

/// Address ports, in slot order: RA1 (rv1), RA2 (rv2), WA (wv).
pub(super) const PORTS: usize = 3;
pub(super) const WRITE: usize = 2;

/// Cycles per register-file snapshot.
pub(super) const SNAP_BITS: usize = 12;

/// A set of the 128 cells, bit k for cell k.
#[derive(Clone, Copy, Default)]
pub(super) struct CellSet(u128);

impl CellSet {
    #[inline(always)]
    pub fn insert(&mut self, k: usize) {
        self.0 |= 1 << k;
    }

    #[inline(always)]
    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Remove and return the lowest cell.
    #[inline(always)]
    pub fn pop(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let k = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(k)
    }
}

/// Access mask of cell c in a cycle's ports: bit s set when port s addresses c.
#[inline(always)]
pub(super) fn mask_of(a: &[usize; PORTS], c: usize) -> usize {
    (a[0] == c) as usize | ((a[1] == c) as usize) << 1 | ((a[2] == c) as usize) << 2
}

/// The trace columns the register Twist reads: per cycle the ports ra1 | ra2 << 8 | wa << 16 and the committed
/// Inc_reg word from the guest trace.
#[derive(Clone, Copy, Debug)]
pub struct RegisterColumns<'a> {
    pub ports: &'a [u32],
    pub inc_reg: &'a [u64],
}

impl RegisterColumns<'_> {
    pub fn len(&self) -> usize {
        self.inc_reg.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inc_reg.is_empty()
    }
}

/// The borrowed trace columns and the register file before every 2^SNAP_BITS-th cycle. Every cell
/// starts at 0 and Val(k, t) = sum_{t' < t, wa(t') = k} Inc(t'), so the words before any cycle follow
/// by replaying the increments from the snapshot below it.
pub(super) struct Trace<'a> {
    addr: &'a [u32],
    pub inc: &'a [u64],
    snaps: Vec<[u64; CELLS]>,
    /// Padding-aware: every cycle from `tail` on has the last cycle's ports and a zero increment
    /// (a halted trace's padding; a data check). `len()` without such a run, or with the padding-aware
    /// passes off (`witness::dense_passes`).
    pub tail: usize,
}

impl<'a> Trace<'a> {
    /// The trace, or None when any port is outside the register file. The caller checked that
    /// the columns have equal lengths.
    pub fn of(columns: RegisterColumns<'a>) -> Option<Self> {
        let (addr, inc) = (columns.ports, columns.inc_reg);
        let snap = 1usize << SNAP_BITS;
        let mut snaps = vec![[0u64; CELLS]; addr.len().div_ceil(snap)];
        let last = addr.last().copied().unwrap_or_default();

        // Each chunk computes its write delta, the union of all port bits for validation,
        // and the last cycle outside the constant zero-increment suffix.
        let (used, live) = snaps
            .par_iter_mut()
            .zip(addr.par_chunks(snap))
            .zip(inc.par_chunks(snap))
            .enumerate()
            .map(|(chunk, ((delta, ports), words))| {
                let (mut used, mut live) = (0, 0);
                for (i, (&p, &x)) in ports.iter().zip(words).enumerate() {
                    used |= p;
                    // Keep the index in bounds until the unmasked addresses are validated.
                    delta[(p >> 16) as usize & (CELLS - 1)] ^= x;
                    if p != last || x != 0 {
                        live = chunk * snap + i + 1;
                    }
                }
                (used, live)
            })
            .reduce(|| (0, 0), |(a, x), (b, y)| (a | b, x.max(y)));
        const MASK: u32 = (CELLS - 1) as u32;
        if used & !(MASK | MASK << 8 | MASK << 16) != 0 {
            return None;
        }
        let tail = if nullstar_witness::dense_passes() { addr.len() } else { live };

        // Exclusive prefix XOR turns each chunk's delta into its starting register file.
        let mut regs = [0u64; CELLS];
        for delta in &mut snaps {
            for (slot, word) in delta.iter_mut().zip(&mut regs) {
                let x = *slot;
                *slot = *word;
                *word ^= x;
            }
        }
        Some(Trace { addr, inc, snaps, tail })
    }

    pub fn len(&self) -> usize {
        self.inc.len()
    }

    /// (ra1, ra2, wa) of cycle u.
    #[inline(always)]
    pub fn ports(&self, u: usize) -> [usize; PORTS] {
        let a = self.addr[u] as usize;
        [a & (CELLS - 1), (a >> 8) & (CELLS - 1), (a >> 16) & (CELLS - 1)]
    }

    #[inline(always)]
    pub fn wa(&self, u: usize) -> usize {
        (self.addr[u] >> 16) as usize & (CELLS - 1)
    }

    /// The register file before cycle u.
    pub fn regs_at(&self, u: usize) -> [u64; CELLS] {
        let s = u >> SNAP_BITS;
        let mut r = self.snaps[s];
        for v in s << SNAP_BITS..u {
            r[self.wa(v)] ^= self.inc[v];
        }
        r
    }
}

/// Partition the live prefix into blocks. When address sequences repeat, each group
/// contains the indices of blocks with *exactly* the same three ports at every offset.
/// Registers, increments and equality weights can all differ within a group.
pub(super) struct Blocks {
    pub depth: usize,
    pub groups: Vec<Vec<usize>>,
}

impl Blocks {
    pub fn new(tr: &Trace<'_>, n: usize) -> Self {
        // Projecting 1024 cycles amortizes the sparse row build while keeping the
        // per-worker dot products small. Try shorter blocks for smaller traces.
        let depth = n.saturating_sub(12).clamp(5, 10);
        let width = 1 << depth;
        let live = tr.tail.div_ceil(width);
        if live >= 256 && depth + 2 <= n {
            let groups = Self::partition(tr, width, live);
            // Bound both work and storage for projected increments on irregular traces.
            if groups.len() <= live / 8 && groups.len() <= (1 << 22) / width {
                return Self { depth, groups };
            }
        }
        // With little reuse, stream each virtual round directly from the columns.
        let depth = match n {
            23.. => 7,
            21.. => 6,
            _ => 5.min(n),
        };
        Self {
            depth,
            groups: Vec::new(),
        }
    }

    pub(super) fn partition(tr: &Trace<'_>, width: usize, live: usize) -> Vec<Vec<usize>> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let ports = |h: usize| &tr.addr[h * width..(h + 1) * width];
        let mut order: Vec<_> = (0..live)
            .into_par_iter()
            .map(|h| {
                let mut hash = DefaultHasher::new();
                ports(h).hash(&mut hash);
                (hash.finish(), h)
            })
            .collect();
        order.par_sort_unstable();
        // Split large runs to keep workers busy even for a single repeating group.
        // A hash collision may split a run, but can never merge unequal sequences.
        let limit = live.div_ceil(rayon::current_num_threads() * 8).max(16);
        order
            .par_chunks(limit)
            .flat_map_iter(|chunk| {
                chunk
                    .chunk_by(|a, b| a.0 == b.0 && ports(a.1) == ports(b.1))
                    .map(|run| run.iter().map(|&(_, h)| h).collect())
            })
            .collect()
    }
}
