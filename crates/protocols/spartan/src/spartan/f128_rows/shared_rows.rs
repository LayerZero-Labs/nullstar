//! Witness passes for the joint binary and packed row sumcheck.
use super::cycle_words::CycleWords;
use super::moment_basis::MomentBasis;
use super::*;
use crate::kernels;
use nullstar_field::simd::V;

// Sum the common full word with fixed-width vector lookups. A last,
// partially occupied word only needs lookups for its live bytes.
#[inline]
fn binary_sum(tabs: &ByteTables, [lo, hi]: [u64; 2]) -> K {
    let Some((low, upper)) = tabs.tables.split_first_chunk::<8>() else {
        return tabs.sum_bits(&[lo]);
    };
    let mut sum = chunk_sum(low, lo);
    if hi != 0 {
        for (table, byte) in upper.iter().zip(hi.to_le_bytes()) {
            sum = sum.add(V::at(table, byte as usize));
        }
    }
    sum.get()
}

// Adjacent binary rows often share a parity S between their two
// operands, with A = X + S, B = S + Y + Z and S = W + fixed terms.
// Identify the longest such run by its actual column indices.
#[derive(Default)]
struct SharedRun {
    at: usize,
    len: usize,
    src: [usize; 4],
    fixed: Vec<usize>,
}

impl SharedRun {
    fn new(rows: &kernels::F2Rows) -> Self {
        // Recognize the common parity only when the actual operand lists
        // agree. Irregular rows are evaluated from their full column lists.
        fn pattern(row: &[Vec<usize>; 3]) -> Option<([usize; 4], &[usize])> {
            let [x, fixed @ .., w] = row[0].as_slice() else {
                return None;
            };
            let [shared @ .., y, z] = row[1].as_slice() else {
                return None;
            };
            (shared == &row[0][1..]).then_some(([*x, *w, *y, *z], fixed))
        }
        let mut best = Self::default();
        let mut at = 0;
        while at < rows.len() {
            let Some((src, fixed)) = pattern(&rows[at]) else {
                at += 1;
                continue;
            };
            let mut len = 1;
            while at + len < rows.len()
                && pattern(&rows[at + len]) == Some((src.map(|z| z + len), fixed))
            {
                len += 1;
            }
            if len > best.len {
                best = Self {
                    at,
                    len,
                    src,
                    fixed: fixed.to_vec(),
                };
            }
            at += len;
        }
        best
    }

    #[inline]
    fn fill(&self, rows: &kernels::F2Rows, cw: &[u64], a: &mut [u64], b: &mut [u64]) {
        let fixed = self.fixed.iter().fold(0, |acc, &z| acc ^ cw[z]);
        let [x, w, y, z] = self.src.map(|i| &cw[i..i + self.len]);
        let ar = &mut a[self.at..self.at + self.len];
        let br = &mut b[self.at..self.at + self.len];
        for i in 0..self.len {
            let shared = w[i] ^ fixed;
            ar[i] = shared ^ x[i];
            br[i] = shared ^ y[i] ^ z[i];
        }
        for i in (0..self.at).chain(self.at + self.len..rows.len()) {
            a[i] = rows[i][0].iter().fold(0, |acc, &z| acc ^ cw[z]);
            b[i] = rows[i][1].iter().fold(0, |acc, &z| acc ^ cw[z]);
        }
    }
    #[inline]
    fn evaluate(&self, rows: &kernels::F2Rows, cw: &[u64]) -> [[u64; 64]; 2] {
        let mut a = [0; 64];
        let mut b = [0; 64];
        self.fill(&rows[..64], cw, &mut a, &mut b);
        transpose64(&mut a);
        transpose64(&mut b);
        [a, b]
    }
}

// The high 16 binary rows of A and B, 24 guard bits and 8 source
// columns of packed C fit in the same transpose. Larger circuits
// retain the variable-width path below.
struct BinaryChunk {
    low: SharedRun,
    c_columns: Vec<usize>,
    c_table: ByteTables,
}

impl BinaryChunk {
    fn new(c: &Circuit, weights: &[K]) -> Option<Self> {
        // Ten bytes of binary row bits, with the first eight in the low word.
        if c.f2.len().div_ceil(8) != 10 || c.f128.len() > 24 {
            return None;
        }
        let mut c_columns = Vec::new();
        let mut coeffs = [zero(); 8];
        for (row, &w) in c.f128.iter().zip(weights) {
            for &(z, v) in &row[2] {
                *coeffs.get_mut(c_columns.len())? = w * K::from_raw(v);
                c_columns.push(z);
            }
        }
        Some(Self {
            low: SharedRun::new(&c.f2[..64]),
            c_columns,
            c_table: ByteTables::new(&coeffs),
        })
    }

    #[inline]
    fn masks(&self, c: &Circuit, rows: &F128Rows, cw: &[u64]) -> [u64; 64] {
        let mut bits = [0; 64];
        for (i, row) in c.f2[64..].iter().enumerate() {
            bits[i] = row[0].iter().fold(0, |acc, &z| acc ^ cw[z]);
            bits[i + 16] = row[1].iter().fold(0, |acc, &z| acc ^ cw[z]);
        }
        for (out, guard) in bits[32..56].iter_mut().zip(&rows.guards) {
            *out = guard.iter().fold(0, |acc, &z| acc ^ cw[z]);
        }
        for (out, &z) in bits[56..].iter_mut().zip(&self.c_columns) {
            *out = cw[z];
        }
        transpose64(&mut bits);
        bits
    }
}

#[inline(always)]
fn sum10(tabs: &[[K; 256]; 10], lo: u64, hi: u64) -> V {
    let (low, upper) = tabs.split_first_chunk::<8>().unwrap();
    chunk_sum(low, lo).add3(
        V::at(&upper[0], hi as u8 as usize),
        V::at(&upper[1], (hi >> 8) as u8 as usize),
    )
}

pub(in crate::spartan) fn cycle_cache_fill<'a>(
    c: &'a Circuit,
    rows: &'a F128Rows,
    planes: &'a Planes,
    weights: &'a [K],
    lambda: K,
) -> impl Fn(usize, &mut [u128]) + Sync + 'a {
    let tabs = ByteTables::new(&weights[..c.f2.len()]);
    let mixed: Vec<_> = weights[..c.f2.len()].iter().map(|&w| lambda * w).collect();
    let mixed = ByteTables::new(&mixed);
    assert!(rows.rows() <= 32);
    let b_plan = CycleWords::new(c, 1, weights, planes.z_cols);
    enum CachePlan {
        Combined(BinaryChunk),
        Separate(CycleWords),
    }
    let plan_c = match BinaryChunk::new(c, weights) {
        Some(chunk) => CachePlan::Combined(chunk),
        None => CachePlan::Separate(CycleWords::new(c, 2, weights, planes.z_cols)),
    };
    let mut cols = rows.columns();
    cols.extend(c.f2.iter().flat_map(|r| r[..2].iter().flatten().copied()));
    let plan = planes.plan(&cols);
    move |mut pos, mut dst| {
        assert_eq!(pos % 4, 0);
        assert_eq!(dst.len() % 17, 0);
        let mut buf = planes.buf();
        while !dst.is_empty() {
            let cw = planes.chunk_plan(pos / 64, plan.as_ref(), &mut buf);
            let packed_b = b_plan.evaluate(cw);
            let offset = pos % 64;
            let len = (dst.len() / 17 * 4).min(64 - offset);
            let (part, rest) = dst.split_at_mut(17 * (len / 4));
            pos += len;
            dst = rest;
            let c_plan = match &plan_c {
                CachePlan::Separate(plan) => plan,
                CachePlan::Combined(binary) => {
                    let [a, b] = binary.low.evaluate(&c.f2, cw);
                    let masks = binary.masks(c, rows, cw);
                    let at = tabs.tables.first_chunk::<10>().unwrap();
                    let bt = mixed.tables.first_chunk::<10>().unwrap();
                    let ct = &binary.c_table.tables[0];
                    for (group, raw) in part.chunks_exact_mut(17).enumerate() {
                        let mut guards = 0u128;
                        for (j, out) in raw[..16].chunks_exact_mut(4).enumerate() {
                            let t = offset + 4 * group + j;
                            let m = masks[t];
                            let x = sum10(at, a[t], m);
                            let y = sum10(bt, b[t], m >> 16);
                            // On Boolean cycles honest binary rows have C = A & B.
                            let c = sum10(bt, a[t] & b[t], m & (m >> 16))
                                .add(V::at(ct, (m >> 56) as usize));
                            guards |= ((m >> 32 & 0xff_ffff) as u128) << (32 * j);
                            out.copy_from_slice(&[
                                x.get().to_raw(),
                                y.get().to_raw(),
                                packed_b[t].to_raw(),
                                c.get().to_raw(),
                            ]);
                        }
                        raw[16] = guards;
                    }
                    continue;
                }
            };
            let mut gu = [0; 64];
            rows.guard_words(cw, &mut gu);
            let packed_c = c_plan.evaluate(cw);
            let bits = [0, 1].map(|side| {
                let mut w = [0; kernels::MAX_ROWS];
                kernels::row_words(&c.f2, side, cw, &mut w);
                kernels::row_vectors(&w, c.f2.len())
            });
            for (group, raw) in part.chunks_exact_mut(17).enumerate() {
                let mut guard_word = 0u128;
                for (j, out) in raw[..16].chunks_exact_mut(4).enumerate() {
                    let t = offset + 4 * group + j;
                    guard_word |= (gu[t] as u128) << (32 * j);
                    let [a, b] = [bits[0][t], bits[1][t]];
                    // Honest binary rows satisfy C_i = A_i & B_i at Boolean cycles.
                    let binary_c = [a[0] & b[0], a[1] & b[1]];
                    out.copy_from_slice(&[
                        binary_sum(&tabs, a).to_raw(),
                        binary_sum(&mixed, b).to_raw(),
                        packed_b[t].to_raw(),
                        (packed_c[t] + binary_sum(&mixed, binary_c)).to_raw(),
                    ]);
                }
                raw[16] = guard_word;
            }
        }
    }
}

/// A ternary grid for one tile of consecutive binary rows. Padding rows are zero.
struct TileGrid {
    live: usize,
    steps: Vec<(usize, usize, usize)>,
    aliases: Vec<(usize, usize)>,
}

impl TileGrid {
    fn new(grid: &kernels::Grid, live: usize) -> Self {
        let mut source = vec![None; grid.points()];
        for &i in &grid.binary[..live] {
            source[i] = Some(i);
        }
        let mut steps = Vec::new();
        let mut aliases = Vec::new();
        for &(dst, lo, hi) in &grid.steps {
            source[dst] = match (source[lo], source[hi]) {
                (Some(a), Some(b)) => {
                    steps.push((dst, a, b));
                    Some(dst)
                }
                (Some(i), None) | (None, Some(i)) => {
                    // At infinity the operand is the XOR of its endpoints.
                    // One zero endpoint leaves the other endpoint's product.
                    aliases.push((dst, i));
                    Some(i)
                }
                (None, None) => None,
            };
        }
        Self {
            live,
            steps,
            aliases,
        }
    }
}

// Eight complete byte tables for a 64-bit piece of a binary row mask.
#[inline]
fn chunk_sum(tables: &[[K; 256]; 8], bits: u64) -> V {
    tables
        .iter()
        .zip(bits.to_le_bytes())
        .fold(V::zero(), |sum, (table, byte)| {
            sum.add(V::at(table, byte as usize))
        })
}

// Expand just the lower four axes. The final axis has two endpoints
// and their XOR. Compute all three products from the same four loads.
#[inline(always)]
fn expand_half(input: &[u64]) -> [u64; 81] {
    #[inline(always)]
    fn finish<const N: usize>(out: &mut [u64]) {
        for j in 0..N {
            out[2 * N + j] = out[j] ^ out[N + j];
        }
    }
    let mut out = [0; 81];
    for (rows, quarter) in input.chunks_exact(8).zip(out.chunks_exact_mut(27)) {
        for (rows, block) in rows.chunks_exact(4).zip(quarter.chunks_exact_mut(9)) {
            let [a, b, c, d] = *rows.first_chunk::<4>().unwrap();
            block.copy_from_slice(&[a, b, a ^ b, c, d, c ^ d, a ^ c, b ^ d, a ^ b ^ c ^ d]);
        }
        finish::<9>(quarter);
    }
    finish::<27>(&mut out);
    out
}

#[cfg(test)]
fn expand_tile(input: &[u64; 32]) -> [u64; 243] {
    let a = expand_half(&input[..16]);
    let b = expand_half(&input[16..]);
    std::array::from_fn(|i| {
        if i < 81 {
            a[i]
        } else if i < 162 {
            b[i - 81]
        } else {
            a[i - 162] ^ b[i - 162]
        }
    })
}

// Retain the two wide halves of eight word products in registers.
const GROUP: usize = 8;

// For a single guard pattern the sums for several consecutive rows
// fit in vector registers across all its active cycles.
#[inline]
fn add_group(active: u64, weights: &[K; 64], words: &[(&[u64; 64], u64)], dst: &mut [WordAcc]) {
    debug_assert_eq!(words.len(), dst.len());
    debug_assert_eq!(dst.len() % GROUP, 0);
    let (inputs, _) = words.as_chunks::<GROUP>();
    let (outputs, _) = dst.as_chunks_mut::<GROUP>();
    for (src, dst) in inputs.iter().zip(outputs) {
        let mut sums = *dst;
        let mut bits = active;
        while bits != 0 {
            let t = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            for j in 0..GROUP {
                let (word, mask) = src[j];
                sums[j].fmadd_word(weights[t], word[t] & mask);
            }
        }
        *dst = sums;
    }
}

// One 10-bit group followed by six 9-bit groups covers 64 cycles.
// Each nonzero mask now needs seven loads. The 64 KiB table is
// constructed once per proof and shared by all workers.
fn cycle_weight_table(weights: &[K]) -> Vec<K> {
    use nullstar_polynomial::eq::subset_sums;
    assert_eq!(weights.len(), 64);
    let mut table = Vec::with_capacity(4096);
    table.extend(subset_sums(&weights[..10]));
    for chunk in weights[10..].chunks_exact(9) {
        table.extend(subset_sums(chunk));
    }
    table
}

#[inline(always)]
fn cycle_sum(table: &[K; 4096], mask: u64) -> V {
    let mut result = V::at(table, (mask & 1023) as usize);
    for i in 0..6 {
        let bits = (mask >> (10 + 9 * i)) & 511;
        result = result.add(V::at(table, 1024 + 512 * i + bits as usize));
    }
    result
}

// Read the witness once for packed moments and binary operands, then
// process the binary interpolation grid in a separate pass per block.
pub(in crate::spartan) fn row_moments(
    c: &Circuit,
    packed: &F128Rows,
    planes: &Planes,
    tu: &[K],
    grid: &kernels::Grid,
    local: usize,
    tail: &Range<usize>,
) -> (Vec<K>, Vec<Vec<K>>, Vec<K>) {
    let work = planes.words - tail.len();
    let basis = MomentBasis::new(c, packed, planes.z_cols, work);
    let packed = &basis.packed;
    let mut cols = packed.columns();
    cols.extend(c.f2.iter().flat_map(|r| r[..2].iter().flatten().copied()));
    let plan = planes.plan(&cols);
    let little = kernels::Grid::new(local);
    let width = 1 << local;
    let tiles = c.f2.len().div_ceil(width);
    let size = little.points();
    let tile_grids: Vec<_> =
        c.f2.chunks(width)
            .map(|rows| TileGrid::new(&little, rows.len()))
            .collect();
    let split = tu.len().min(12);
    let lo = eq_table(&tu[..split]);
    let hi = eq_table_par(&tu[split..]);
    let table = cycle_weight_table(&eq_table(&tu[..6]));
    let table = table.first_chunk::<4096>().unwrap();
    let chunk_weights = eq_table(&tu[6..split]);
    let per = chunk_weights.len();
    let hole = hole_blocks(hi.len(), per, tail);
    let rows = packed.rows();
    // Padded rows have a zero mask, so every update covers whole groups.
    assert!(rows <= 32);
    let stride = rows.next_multiple_of(GROUP);
    let unit = [one(); 64];

    let binary = SharedRun::new(&c.f2);
    // Each chunk stores A followed by B. Keep the stride nonzero even
    // for a packed-only circuit.
    let operand_len = c.f2.len().max(1);
    let block = |operands: &mut [u64], start: usize, eh: K, constant: bool| {
        let mut buf = planes.buf();
        // Empty forms can use slot zero with a zero mask.
        let mut words = vec![[0; 64]; packed.slots.len().max(1)];
        let mut buckets = Buckets::new(stride);
        let mut masks = Vec::<u64>::new();
        // All chunks revisit the same grid. Reduce each binary product
        // before adding it so the accumulator for each point fits
        // in one vector. On SIMD builds this cuts it from 48 bytes to 16.
        let mut acc = vec![V::zero(); tiles * size];
        let mut a = vec![0u64; size];
        let mut b = vec![0u64; size];
        for (i, chunk) in operands.chunks_exact_mut(2 * operand_len).enumerate() {
            let cw = planes.chunk_plan(start + i, plan.as_ref(), &mut buf);
            let mut guards = [0; 64];
            packed.chunk(cw, &mut words, &mut guards);
            let weights = if constant {
                &unit
            } else {
                lo[i * 64..].first_chunk::<64>().unwrap()
            };
            // Avoid shifting every word by keeping the packed bit positions
            // until the final matrix is available.
            let mut lanes = [(&words[0], 0u64); 32];
            for (dst, lane) in lanes.iter_mut().zip(&packed.b) {
                *dst = (&words[lane.slot], lane.mask << lane.shift);
            }
            // One bit per cycle in this chunk. Only visit buckets that
            // appear here, even if the block has many other patterns.
            let mut live = [0; 64];
            let mut count = 0;
            for (t, &pattern) in guards[..if constant { 1 } else { 64 }].iter().enumerate() {
                if pattern == 0 {
                    continue;
                }
                let slot = buckets.index(pattern);
                if slot == masks.len() {
                    masks.push(0);
                }
                if masks[slot] == 0 {
                    live[count] = slot;
                    count += 1;
                }
                masks[slot] |= 1u64 << t;
            }
            for &slot in &live[..count] {
                let active = std::mem::take(&mut masks[slot]);
                let dst = &mut buckets.acc[slot * stride..(slot + 1) * stride];
                add_group(active, weights, &lanes[..stride], dst);
            }
            let (aw, bw) = chunk.split_at_mut(operand_len);
            binary.fill(&c.f2, cw, aw, bw);
        }
        // Group the lookups for this block so packed word reads do not
        // evict the cycle table between successive chunks.
        for (i, chunk) in operands.chunks_exact(2 * operand_len).enumerate() {
            let (aw, bw) = chunk.split_at(operand_len);
            let ew = Mul::new(if constant { one() } else { chunk_weights[i] });
            for (tile, part) in acc.chunks_mut(size).enumerate() {
                let tile_grid = &tile_grids[tile];
                // The final partial tile keeps its sparse evaluation plan.
                if tile_grid.live == 32 && local == 5 {
                    let at = tile * width;
                    let [a, b, c, d] = [
                        expand_half(&aw[at..at + 16]),
                        expand_half(&aw[at + 16..at + 32]),
                        expand_half(&bw[at..at + 16]),
                        expand_half(&bw[at + 16..at + 32]),
                    ];
                    let (left, rest) = part.split_first_chunk_mut::<81>().unwrap();
                    let (right, rest) = rest.split_first_chunk_mut::<81>().unwrap();
                    let inf = rest.first_chunk_mut::<81>().unwrap();
                    for j in 0..81 {
                        let products = [
                            (&mut left[j], a[j] & c[j]),
                            (&mut right[j], b[j] & d[j]),
                            (&mut inf[j], (a[j] ^ b[j]) & (c[j] ^ d[j])),
                        ];
                        for (sum, xy) in products {
                            if xy != 0 {
                                *sum = sum.add(ew.mul(cycle_sum(table, xy)));
                            }
                        }
                    }
                    continue;
                }
                for (j, &idx) in little.binary[..tile_grid.live].iter().enumerate() {
                    a[idx] = aw[tile * width + j];
                    b[idx] = bw[tile * width + j];
                    let xy = a[idx] & b[idx];
                    if xy != 0 {
                        part[idx] = part[idx].add(ew.mul(cycle_sum(table, xy)));
                    }
                }
                for &(d, x, y) in &tile_grid.steps {
                    a[d] = a[x] ^ a[y];
                    b[d] = b[x] ^ b[y];
                    let xy = a[d] & b[d];
                    if xy != 0 {
                        part[d] = part[d].add(ew.mul(cycle_sum(table, xy)));
                    }
                }
            }
        }
        let mut sums = vec![zero(); rows * rows + tiles * size];
        for (s, &g) in buckets.patterns.iter().enumerate() {
            let v: Vec<_> = buckets.acc[s * stride..s * stride + rows]
                .iter()
                .map(|&a| eh * a.reduce())
                .collect();
            for i in (0..rows).filter(|&i| g >> i & 1 != 0) {
                for (dst, &x) in sums[i * rows..(i + 1) * rows].iter_mut().zip(&v) {
                    *dst += x;
                }
            }
        }
        for (dst, a) in sums[rows * rows..].iter_mut().zip(acc) {
            *dst = eh * a.get();
        }
        sums
    };
    let add = |mut a: Vec<K>, b: Vec<K>| {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        a
    };
    let mut sums = hi
        .par_iter()
        .enumerate()
        .filter(|(h, _)| !hole.contains(h))
        // SharedRun::fill overwrites both operands on each use.
        .map_init(
            || vec![0; 2 * operand_len * per],
            |operands, (h, &eh)| block(operands, h * per, eh, false),
        )
        .reduce(|| vec![zero(); rows * rows + tiles * size], add);
    if !hole.is_empty() {
        sums = add(
            sums,
            block(
                &mut vec![0; 2 * operand_len],
                tail.start,
                hole_mass(&hi, hole),
                true,
            ),
        );
    }
    let mut q = vec![zero(); grid.points()];
    for (t, v) in sums[rows * rows..].chunks(size).enumerate() {
        let base = grid.binary[t * width];
        let values = &mut q[base..base + size];
        values.copy_from_slice(v);
        for &(dst, src) in &tile_grids[t].aliases {
            values[dst] = values[src];
        }
    }
    // Each column still contains its packing factor x^shift. Since all
    // contributions had the same shift, remove it once per matrix entry.
    for (j, lane) in packed.b.iter().enumerate() {
        if lane.shift != 0 {
            use jolt_algebra::Field;
            let scale = K::from_raw(1 << lane.shift)
                .inverse()
                .expect("nonzero basis word");
            for row in sums[..rows * rows].chunks_exact_mut(rows) {
                row[j] *= scale;
            }
        }
    }
    if basis.is_reduced() {
        basis.restore(&mut sums[..rows * rows]);
    }
    let m = sums[..rows * rows]
        .chunks(rows)
        .map(|r| r.to_vec())
        .collect();
    // For honest packed rows the C moments are the diagonal of M.
    let l = (0..rows).map(|i| sums[i * rows + i]).collect();
    (q, m, l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycle_table_matches_direct_subset_sums() {
        let weights: Vec<_> = (1..=64u128)
            .map(|i| {
                K::from_raw(
                    i.wrapping_mul(0x9e3779b97f4a7c15_6a09e667f3bcc909)
                        .rotate_left(i as u32),
                )
            })
            .collect();
        let table = cycle_weight_table(&weights);
        let table = table.first_chunk::<4096>().unwrap();
        let check = |mask: u64| {
            let mut expected = zero();
            for (i, &weight) in weights.iter().enumerate() {
                if mask & (1u64 << i) != 0 {
                    expected += weight;
                }
            }
            assert_eq!(cycle_sum(table, mask).get(), expected, "mask={mask:#018x}");
        };
        check(0);
        check(u64::MAX);
        for i in 0..64 {
            check(1u64 << i);
            check(0x9e37_79b9_7f4a_7c15u64.rotate_left(i));
        }
    }

    #[test]
    fn binary_moments_match_all_ternary_products() {
        let mut c = Circuit::pair_table();
        c.z_bits = 8;
        c.f2 = (0..75)
            .map(|i| [vec![2 * i], vec![2 * i + 1], vec![]])
            .collect();
        c.f128 = vec![[vec![(200, 1)], vec![(201, 1)], vec![]]];
        let packed = F128Rows::new(&c);
        let grid = kernels::Grid::new(7);
        let tu: Vec<_> = (0..8)
            .map(|i| K::from_raw(0x7a3a_7192_5555_c3b2 ^ (13 * i)))
            .collect();
        let eq = eq_table(&tu);
        for (constant, sparse) in [(false, false), (true, false), (false, true)] {
            let mut data: Vec<_> = (0..1024u64)
                .map(|i| {
                    let v = (i % 256 + 1)
                        .wrapping_mul(0x9e3779b97f4a7c15)
                        .rotate_left(i as u32);
                    if constant {
                        (v >> 63).wrapping_neg()
                    } else {
                        v ^ (i / 256).wrapping_mul(0x6a09e667f3bcc909)
                    }
                })
                .collect();
            if sparse {
                for (chunk, cols) in data.chunks_exact_mut(256).enumerate() {
                    // Start with disjoint cycles, then move a single active
                    // cycle across the chunk. In the second tile only the XOR
                    // of the two halves has a nonzero product.
                    cols[..128].fill(0);
                    cols[0] = 1;
                    cols[1] = 2;
                    if chunk != 0 {
                        let bit = 1u64 << (chunk * 19);
                        for row in 0..32 {
                            cols[2 * row] = bit;
                            cols[2 * row + 1] = if row % 3 == chunk % 3 { bit } else { 0 };
                        }
                    }
                    cols[64] = 1 << 63;
                    cols[97] = 1 << 63;
                }
            }
            let planes = Planes::dense(256, 4, data.clone());
            let tail = if constant { 0..4 } else { 0..0 };
            let (q, _, _) = row_moments(&c, &packed, &planes, &tu, &grid, 5, &tail);
            for first in (0..c.f2.len()).step_by(32) {
                for point in 0..243usize {
                    // Zero and one select the corresponding branch. Infinity
                    // adds the two children in characteristic two.
                    let active: Vec<_> = (0..32.min(c.f2.len() - first))
                        .filter(|&row| {
                            (0..5).all(|k| {
                                let digit = point / 3usize.pow(k) % 3;
                                digit == 2 || digit == (row >> k) & 1
                            })
                        })
                        .collect();
                    let mut expected = zero();
                    for (chunk, cols) in data.chunks_exact(256).enumerate() {
                        let [a, b] = [0, 1].map(|side| {
                            active
                                .iter()
                                .fold(0, |x, &row| x ^ cols[2 * (first + row) + side])
                        });
                        for t in 0..64 {
                            if (a & b) >> t & 1 != 0 {
                                expected += eq[64 * chunk + t];
                            }
                        }
                    }
                    assert_eq!(
                        q[grid.binary[first] + point],
                        expected,
                        "first={first} point={point}"
                    );
                }
            }
        }
    }

    #[test]
    fn padded_tiles_preserve_all_grid_products() {
        let grid = kernels::Grid::new(5);
        for live in 1..=grid.binary.len() {
            let tile = TileGrid::new(&grid, live);
            // Each set bit identifies one independent row. The operand at an
            // infinity coordinate is the XOR of its two endpoint masks.
            let mut dense = vec![0u32; grid.points()];
            for (row, &index) in grid.binary[..live].iter().enumerate() {
                dense[index] = 1 << row;
            }
            let mut pruned = dense.clone();
            for &(dst, a, b) in &grid.steps {
                dense[dst] = dense[a] ^ dense[b];
            }
            let input = std::array::from_fn(|i| if i < live { 1u64 << i } else { 0 });
            let expanded = expand_tile(&input).map(|v| v as u32);
            assert_eq!(expanded.as_slice(), dense);
            for &(dst, a, b) in &tile.steps {
                pruned[dst] = pruned[a] ^ pruned[b];
            }
            for &(dst, src) in &tile.aliases {
                pruned[dst] = pruned[src];
            }
            assert_eq!(pruned, dense, "live rows: {live}");
        }
    }

    #[test]
    fn packed_word_runs_match_scalar_rows() {
        let mut c = Circuit::pair_table();
        c.z_bits = 9;
        let columns: [u64; 512] = std::array::from_fn(|i| {
            (1 + i as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(i as u32)
        });
        // Full, high, disjoint and overlapping masks, including a zero
        // coefficient and a gap before the first full-width input.
        for (n, mask) in [
            0,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_8000_0000,
            0xb6a,
            0x6,
            0x1f1,
        ]
        .into_iter()
        .enumerate()
        {
            let mut terms = vec![(1, mask), (2, mask), (3, 0x6)];
            for i in 0..n {
                terms.extend((0..64).map(|bit| (64 + i * 64 + bit, 1u128 << bit)));
            }
            c.f128.push([vec![(n, 1)], terms, vec![(8 + n, 0x77)]]);
        }
        let packed = F128Rows::new(&c);
        let mut words = vec![[u64::MAX; 64]; packed.slots.len()];
        packed.chunk(&columns, &mut words, &mut [0; 64]);
        for (i, lane) in packed.b.iter().enumerate() {
            for t in 0..64 {
                let expected = c.f128[i][1]
                    .iter()
                    .fold(0, |v, &(z, m)| v ^ ((m as u64) * ((columns[z] >> t) & 1)));
                assert_eq!(lane.get(&words, t), expected);
            }
        }
    }

    #[test]
    fn packed_cycle_cache_matches_row_evaluation() {
        let mut c = Circuit::pair_table();
        c.z_bits = 9;
        let data: Vec<_> = (1..=1024u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(i as u32))
            .collect();
        let planes = Planes::dense(512, 2, data.clone());
        let weights: Vec<_> = (0..32)
            .map(|i| K::from_raw((data[i] as u128) << 64 | data[32 + i] as u128))
            .collect();
        c.f128 = (0..32).map(|i| [vec![(i, 1)], vec![], vec![]]).collect();
        // Exercise full and shared words, duplicate columns, cancellation,
        // partial bytes and more than 64 scattered columns.
        for (row, len) in [64, 32, 17, 8].into_iter().enumerate() {
            c.f128[row][1] = (0..len).map(|bit| (64 * row + bit, 1u128 << bit)).collect();
        }
        c.f128[4][1] = vec![(0, 5), (0, 5), (510, 3), (510, 6)];
        for (b, d) in [(0, 0), (15, 3), (4, 8), (50, 72), (7, 32)] {
            let scattered = |len| (0..len).map(|i| (256 + 2 * i, data[i] as u128)).collect();
            c.f128[5][1] = scattered(b);
            c.f128[6][2] = scattered(d);
            let rows = F128Rows::new(&c);
            let fill = cycle_cache_fill(&c, &rows, &planes, &weights, one());
            let mut dst = [0; 17 * 3];
            fill(60, &mut dst);
            for (group, raw) in dst.chunks_exact(17).enumerate() {
                for j in 0..4 {
                    let cycle = 60 + group * 4 + j;
                    let eval = |terms: &[(usize, u128)]| {
                        terms.iter().fold(0, |sum, &(z, a)| {
                            sum ^ (a * ((data[cycle / 64 * 512 + z] >> (cycle % 64)) & 1) as u128)
                        })
                    };
                    let mut guards = 0;
                    let mut expected = [zero(); 2];
                    for (i, row) in c.f128.iter().enumerate() {
                        guards |= eval(&row[0]) << i;
                        for side in 0..2 {
                            expected[side] += weights[i] * K::from_raw(eval(&row[1 + side]));
                        }
                    }
                    assert_eq!(raw[16] >> (32 * j) & 0xffff_ffff, guards);
                    assert_eq!(raw[4 * j + 2], expected[0].to_raw());
                    assert_eq!(raw[4 * j + 3], expected[1].to_raw());
                }
            }
        }
    }

    #[test]
    fn fused_binary_chunk_matches_padded_cache() {
        let mut c = Circuit::pair_table();
        c.z_bits = 9;
        let data: Vec<_> = (1..=1024u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(i as u32))
            .collect();
        let planes = Planes::dense(512, 2, data.clone());
        let weights: Vec<_> = (0..128)
            .map(|i| K::from_raw((data[i] as u128) << 64 | data[256 + i] as u128))
            .collect();
        c.f128 = (0..24)
            .map(|i| {
                [
                    vec![(i, 1)],
                    vec![(32 + i, 1 << i)],
                    if i < 8 {
                        vec![(60 + i, 1 << (i * 3))]
                    } else {
                        vec![]
                    },
                ]
            })
            .collect();
        let packed = F128Rows::new(&c);
        for live in [73, 75, 80] {
            c.f2 = (0..live)
                .map(|i| {
                    [
                        vec![80 + i, 2, 4, 160 + i],
                        vec![2, 4, 160 + i, 240 + i, 320 + i],
                        vec![],
                    ]
                })
                .collect();
            // Irregular rows before, during and after the shared run.
            for i in [0, 17, 63] {
                c.f2[i][1].push(430 + i);
            }
            assert!(BinaryChunk::new(&c, &weights).is_some());
            let mut padded = c.clone();
            padded.f2.resize_with(81, Default::default);
            assert!(BinaryChunk::new(&padded, &weights).is_none());
            for lambda in [zero(), weights[93]] {
                let mut expected = [0; 17 * 22];
                let mut actual = [u128::MAX; 17 * 22];
                cycle_cache_fill(&padded, &packed, &planes, &weights, lambda)(28, &mut expected);
                cycle_cache_fill(&c, &packed, &planes, &weights, lambda)(28, &mut actual);
                assert_eq!(actual, expected);
            }
        }

        c.f128[8][2].push((68, 1));
        assert!(BinaryChunk::new(&c, &weights).is_none());
        c.f128[8][2].clear();
        c.f128.push(Default::default());
        assert!(BinaryChunk::new(&c, &weights).is_none());
    }

    #[test]
    fn packed_moments_match_ungrouped_rows() {
        // First chunk has 64 distinct patterns, forcing bucket growth. Next
        // contains only two. The last block is constant and takes the tail path.
        let mut data = vec![0u64; 128 * 64];
        for i in 0..6 {
            for t in 0..64 {
                data[i] |= ((t >> i) & 1) << t;
            }
        }
        data[64] = 0x5555_5555_5555_5555;
        data[65] = !data[64];
        for i in 0..32 {
            data[32 + i] = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            data[96 + i] = !data[32 + i];
        }
        data[4096..].fill(u64::MAX);
        let mut c = Circuit::pair_table();
        c.z_bits = 6;
        let planes = Planes::dense(64, 128, data);
        let tau: Vec<_> = (2..15).map(K::from_raw).collect();
        for rows in [7, 8, 9, 23, 32] {
            c.f128 = (0..rows)
                .map(|i| {
                    let b = if i % 5 == 0 {
                        vec![]
                    } else if i >= 12 {
                        vec![(32 + i, 1 << 63), (i, 1)]
                    } else {
                        vec![(32 + i, (1u128 << (2 * i + 1)) - 1)]
                    };
                    [vec![(i, 1)], b, vec![]]
                })
                .collect();
            let packed = F128Rows::new(&c);
            let grid = kernels::Grid::new(5);
            let (_, m, l) = row_moments(&c, &packed, &planes, &tau, &grid, 5, &(64..128));
            let expected = f128_moments(&packed, &planes, &tau, &(0..0));
            assert_eq!((m, l), expected, "rows={rows}");
        }
    }

    #[test]
    fn dropping_c_does_not_count_as_a_basis_saving() {
        let mut c = Circuit::pair_table();
        c.z_bits = 6;
        // Subtracting the shared high bit shrinks the second B to one
        // bit, but the first B still fills a slot. Only C saves a slot.
        c.f128 = vec![
            [vec![(0, 1)], vec![(2, 1 << 63)], vec![(4, 1 << 63)]],
            [vec![(1, 1)], vec![(2, 1 << 63), (3, 1)], vec![]],
        ];
        let packed = F128Rows::new(&c);
        assert_eq!(packed.slots.len(), 3);
        for chunks in [1, 512] {
            let basis = MomentBasis::new(&c, &packed, 64, chunks);
            assert!(!basis.is_reduced());
            assert_eq!(basis.packed.slots.len(), 2);
            assert!(!basis.packed.columns().contains(&4));
        }
    }

    #[test]
    fn reduced_b_moments_match_original_matrix() {
        let mut c = Circuit::pair_table();
        c.z_bits = 6;
        // A shared high bit, shifted differences, duplicate columns and
        // a duplicate row force nontrivial elimination and reconstruction.
        c.f128 = (0..5)
            .map(|i| {
                let mut b = vec![(31, 1 << 63), (34, 7), (34, 7)];
                if i != 0 {
                    b.push((32 + i, 3 << (3 * i)));
                }
                [vec![(i, 1)], b, vec![]]
            })
            .collect();
        c.f128[4][1] = c.f128[1][1].clone();
        let packed = F128Rows::new(&c);
        assert!(!MomentBasis::new(&c, &packed, 64, 1).is_reduced());
        assert!(MomentBasis::new(&c, &packed, 64, 512).is_reduced());
        let data = (1..=512 * 64u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(i as u32))
            .collect();
        let planes = Planes::dense(64, 512, data);
        let tau: Vec<_> = (2..17).map(K::from_raw).collect();
        let grid = kernels::Grid::new(5);
        let (_, m, l) = row_moments(&c, &packed, &planes, &tau, &grid, 5, &(0..0));
        assert_eq!((m, l), f128_moments(&packed, &planes, &tau, &(0..0)));
    }
}
