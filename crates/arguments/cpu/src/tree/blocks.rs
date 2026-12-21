//! Group equal aligned runs of addresses. Low-cycle messages only depend on
//! the run and on the total high-cycle equality weight of its occurrences.
use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A plan covers every requested column list or none of them. Different
/// address points on the same bits share IDs but keep separate child values.
pub(super) type Plan = HashMap<Vec<usize>, Blocks>;
pub(super) struct Blocks {
    /// Each ID selects 2^log consecutive entries in addrs, in cycle order.
    pub(super) log: usize,
    pub(super) ids: Vec<u16>,
    pub(super) addrs: Arc<Vec<u32>>,
}

impl Blocks {
    /// At most twelve bits per key. Interleave the cycles within each bit
    /// so packing can read the original bit planes without a transpose.
    fn narrow(planes: &Planes, bits: &[usize]) -> Self {
        let d = bits.len();
        fn pack<const W: usize, const N: usize>(planes: &Planes, bits: &[usize]) -> Vec<u16> {
            let mut cols = bits.to_vec();
            let rd = planes.reader(&mut [&mut cols]);
            let tail = planes.tail_chunks();
            (0..planes.words)
                .into_par_iter()
                .map_init(
                    || rd.buf(),
                    |buf, k| {
                        let row = rd.chunk(if tail.contains(&k) { tail.start } else { k }, buf);
                        let mut keys = [0u16; N];
                        for (bit, &z) in cols.iter().enumerate() {
                            let x = row[z];
                            for (j, key) in keys.iter_mut().enumerate() {
                                *key |= (((x >> (W * j)) as u16) & ((1 << W) - 1)) << (W * bit);
                            }
                        }
                        keys
                    },
                )
                .collect::<Vec<_>>()
                .into_flattened()
        }
        let (ids, log) = if d <= 3 { (pack::<4, 16>(planes, bits), 2) } else { (pack::<2, 32>(planes, bits), 1) };
        let width = 1 << log;
        let addrs = (0u32..1 << (width * d))
            .flat_map(|a| (0..width).map(move |j| (0..d).fold(0u32, |v, b| v | (((a >> (b * width + j)) & 1) << b))))
            .collect();
        Self { log, ids, addrs: Arc::new(addrs) }
    }

    /// Intern complete 64-cycle chunks before transposing. Limit the number
    /// of temporary maps and require at least eight uses per entry on average.
    /// The sample can decline the optimization. Equality of the entire column
    /// list is checked by the maps for every accepted chunk.
    fn repeated(planes: &Planes, bits: &[usize]) -> Option<Self> {
        let mut cols = bits.to_vec();
        let rd = planes.reader(&mut [&mut cols]);
        let tail = planes.tail_chunks();
        let limit = 2048.min(planes.words / 8);
        let grain = planes.words.div_ceil(64).max(256);
        let mut buf = rd.buf();
        let mut sample = HashSet::new();
        let mut key = vec![0u64; cols.len()];
        for k in 0..512 {
            let w = k * (planes.words / 512);
            let row = rd.chunk(w, &mut buf);
            for (x, &z) in key.iter_mut().zip(&cols) {
                *x = row[z];
            }
            if !sample.contains(&key) {
                if sample.len() >= 256 {
                    return None;
                }
                sample.insert(key.clone());
            }
        }
        let chunks: Option<Vec<_>> = (0..planes.words.div_ceil(grain))
            .into_par_iter()
            .map(|h| {
                let mut buf = rd.buf();
                let mut seq = vec![0; cols.len()];
                let mut map = HashMap::new();
                let mut ids = Vec::with_capacity(grain);
                for w in h * grain..planes.words.min((h + 1) * grain) {
                    let cw = rd.chunk(if tail.contains(&w) { tail.start } else { w }, &mut buf);
                    for (o, &z) in seq.iter_mut().zip(&cols) {
                        *o = cw[z];
                    }
                    let i = map.len();
                    let id = *map.get(&seq).unwrap_or(&i);
                    if id == i {
                        map.insert(seq.clone(), i);
                    }
                    if id >= limit {
                        return None;
                    }
                    ids.push(id as u16);
                }
                Some((map, ids))
            })
            .collect();
        let mut unique = HashMap::new();
        let mut addrs = Vec::new();
        let mut indices = Vec::with_capacity(planes.words);
        for (map, ids) in chunks? {
            let mut remap = vec![0u16; map.len()];
            for (row, old) in map {
                let i = unique.len();
                let id = *unique.entry(row).or_insert_with_key(|row| {
                    let mut a = [0u64; 64];
                    a[..row.len()].copy_from_slice(row);
                    nullstar_witness::transpose64(&mut a);
                    addrs.extend(a.map(|x| x as u32));
                    i
                });
                if id >= limit {
                    return None;
                }
                remap[old] = id as u16;
            }
            indices.extend(ids.iter().map(|&i| remap[i as usize]));
        }

        Some(Self { log: 6, ids: indices, addrs: Arc::new(addrs) })
    }

    pub(super) fn gather(planes: &Planes, claims: &[EqAddrClaim]) -> Option<Plan> {
        let _sp = nullstar_runtime::measure::span("tree.blocks");
        if planes.words < 1024
            || !planes.words.is_power_of_two()
            || claims.iter().any(|c| {
                !(2..=32).contains(&c.bits.len()) || c.rho.len() != c.bits.len() || c.point.len() != planes.words.ilog2() as usize + 6
            })
        {
            return None;
        }
        let mut plan = Plan::new();
        // Try wide addresses first. If their dictionary overflows, retain
        // the existing pair and radix paths without building narrow tables.
        for c in claims.iter().filter(|c| c.bits.len() > 6).chain(claims.iter().filter(|c| c.bits.len() <= 6)) {
            if plan.contains_key(&c.bits) {
                continue;
            }
            let b = Self::repeated(planes, &c.bits).or_else(|| (c.bits.len() <= 6).then(|| Self::narrow(planes, &c.bits)))?;
            plan.insert(c.bits.clone(), b);
        }
        Some(plan)
    }

    /// For each ID sum eq(point_high, h) over its occurrences h. Split
    /// equality across a worker's chunk and the high chunk index.
    pub(super) fn mass(&self, point: &[K]) -> Vec<K> {
        let r = &point[self.log..];
        let split = r.len().saturating_sub(7).min(16);
        let lo = eq_table(&r[..split]);
        let hi = eq_table_par(&r[split..]);
        let init = || vec![zero(); self.addrs.len() >> self.log];
        self.ids
            .par_chunks(lo.len())
            .zip(hi.par_iter())
            .fold(init, |mut row, (ids, &h)| {
                for (&i, &x) in ids.iter().zip(&lo) {
                    row[i as usize] += h * x;
                }
                row
            })
            .reduce(init, |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            })
    }

    /// Keep repeated addresses as separate entries. The index sums and
    /// leaf evaluations are linear in their weights.
    pub(super) fn hist(&self, point: &[K], mass: &[K]) -> AddrHist {
        let w = eq_table(&point[..self.log]);
        let single = mass.iter().flat_map(|&x| w.iter().map(move |&y| x * y)).collect();
        AddrHist { single, pair: None, addrs: Some(self.addrs.clone()) }
    }

    pub(super) fn leaves(&self, point: &[K], d: usize) -> Vec<K> {
        let h = self.hist(point, &self.mass(point));
        let mut out = vec![zero(); d];
        for (&x, &a) in h.single.iter().zip(self.addrs.iter()) {
            let mut a = a;
            while a != 0 {
                out[a.trailing_zeros() as usize] += x;
                a &= a - 1;
            }
        }
        out
    }
}
