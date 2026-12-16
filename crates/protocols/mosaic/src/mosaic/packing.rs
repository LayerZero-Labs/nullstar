//! Pack the committed component planes into Mosaic carriers.

use super::LO;
#[cfg(test)]
use nullstar_circuit::claims::{Poly, Claim};
use nullstar_circuit::circuit::Circuit;
use nullstar_circuit::columns::{Component, GLayout};
use nullstar_transcript::K;
use nullstar_witness::{transpose64, Planes};
use rayon::prelude::*;

/// The bits of block `zb..zb + width` of `planes`, row-major (bit f of row u at f + width u), into
/// `region` (128-bit words; width a power of two <= 64 dividing 128, region covering every row).
fn pack_block(planes: &Planes, zb: usize, width: usize, region: &mut [u128]) {
    pack_block_prefix(planes, zb, width, planes.words * 64, region);
}

/// [`pack_block`] of the first `rows` rows only (a multiple of 64, `region` covering them): the general-row prefix of
/// the single M table (MR, MC1..MC4 on 2^ℓ_g rows). The rows beyond are zero (the assembly refuses a table where they
/// are not, `mtable::prefix::check_prefix`); debug builds check it here again.
fn pack_block_prefix(planes: &Planes, zb: usize, width: usize, rows: usize, region: &mut [u128]) {
    assert!(width.is_power_of_two() && width <= 64 && rows.is_multiple_of(64) && rows <= planes.words * 64);
    assert_eq!(region.len() * 128, rows * width, "the region covers the packed rows");
    let per_word = 128 / width;
    // Committed blocks are stored columns (also in compact planes): read their slots in place.
    let sb = planes.stored_range(zb, width);
    debug_assert!(
        (rows / 64..planes.words).into_par_iter().all(|w| planes.stored_chunk(w)[sb..sb + width].iter().all(|&x| x == 0)),
        "block {zb} holds a nonzero bit beyond its first {rows} rows"
    );
    if width == 1 {
        region.par_iter_mut().enumerate().for_each(|(w, out)| {
            *out = planes.stored_chunk(2 * w)[sb] as u128 | ((planes.stored_chunk(2 * w + 1)[sb] as u128) << 64);
        });
        return;
    }
    let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    region.par_chunks_mut(64 * width / 128).enumerate().for_each(|(chunk, out)| {
        let cw = planes.stored_chunk(chunk);
        let mut m = [0u64; 64];
        for (i, mi) in m.iter_mut().enumerate().take(width) {
            *mi = cw[sb + i];
        }
        transpose64(&mut m);
        out.iter_mut().for_each(|o| *o = 0);
        for (u, &row) in m.iter().enumerate() {
            out[u / per_word] |= ((row & mask) as u128) << ((u % per_word) * width);
        }
    });
}

/// The pair table's τ′ bits (P.T, bitz.md M16) into its region: block p.T of the pair planes.
fn pack_pairs(lay: &GLayout, pplanes: Option<&Planes>, region: &mut [u128]) {
    let pl = pplanes.expect("a layout with P.T needs the pair-table planes");
    assert_eq!(pl.words * 64, 1 << lay.lp);
    let c = Circuit::pair_table();
    let blk = c.blocks.iter().find(|b| Some(b.name.as_str()) == Component::PT.z_block()).expect("p.T");
    pack_block(pl, blk.base, blk.size, region);
}
/// Pack CPU columns, M tables and untrusted advice into their aligned regions in G.
#[allow(clippy::too_many_arguments)]
pub fn pack(
    lay: &GLayout,
    circ: &Circuit,
    planes: &Planes,
    inc_reg: &[u64],
    inc_ram: &[u64],
    mcirc: &Circuit,
    mplanes: &Planes,
    pplanes: Option<&Planes>,
    u: Option<&[u64]>,
    w: Option<&[u64]>,
) -> Vec<u128> {
    pack_rows(lay, circ, planes, inc_reg, inc_ram, mcirc, mplanes, pplanes, u, w.map(Rows::Flat))
}

pub enum Rows<'a> {
    Flat(&'a [u64]),
    Calls(&'a mut [Vec<u64>]),
}

fn put_pairs(dst: &mut [u128], src: &[u64]) {
    assert_eq!(dst.len() * 2, src.len());
    for (out, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *out = pair[0] as u128 | ((pair[1] as u128) << 64);
    }
}

/// CPU columns have already been written. Take their actual committed bits
/// into the free coordinates of the lane witness before the F2 reshape.
/// All W claims, including the full random one, see the same polynomial.
fn put_shared(region: &mut [u128], block: nullstar_circuit::columns::SharedBlock, mut rows: Rows<'_>) {
    let row_words = 1 << (block.row_log - LO);
    let chunk = 1 << (block.block_log - LO);
    let count = region.len() / row_words;
    let start = block.index * count * chunk;
    let reserved = &region[start..start + count * chunk];
    if let Rows::Flat(src) = &rows {
        assert_eq!(src.len(), region.len() * 2);
    }
    if let Rows::Calls(calls) = &mut rows {
        assert_eq!(calls.len(), count);
        calls.par_iter_mut().enumerate().for_each(|(i, row)| {
            assert_eq!(row.len(), row_words * 2);
            let dst = &mut row[2 * block.index * chunk..2 * (block.index + 1) * chunk];
            assert!(dst.iter().all(|&x| x == 0), "the circuit wrote inside the reserved subcube");
            for (pair, &word) in dst.chunks_exact_mut(2).zip(&reserved[i * chunk..][..chunk]) {
                pair[0] = word as u64;
                pair[1] = (word >> 64) as u64;
            }
        });
    }
    region.par_chunks_exact_mut(chunk).enumerate().for_each(|(i, dst)| {
        let (index, call) = (i / count, i % count);
        let row = match &rows {
            Rows::Calls(calls) => &calls[call][..],
            Rows::Flat(src) => &src[2 * call * row_words..][..2 * row_words],
        };
        let source = &row[2 * index * chunk..][..2 * chunk];
        if index != block.index {
            put_pairs(dst, source);
        } else if matches!(&rows, Rows::Flat(_)) {
            // A caller with an immutable witness must have filled the shared coordinates itself.
            assert!(dst.iter().zip(source.chunks_exact(2)).all(|(&w, p)| w == p[0] as u128 | ((p[1] as u128) << 64)));
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn pack_rows(
    lay: &GLayout,
    circ: &Circuit,
    planes: &Planes,
    inc_reg: &[u64],
    inc_ram: &[u64],
    mcirc: &Circuit,
    mplanes: &Planes,
    pplanes: Option<&Planes>,
    u: Option<&[u64]>,
    mut w: Option<Rows<'_>>,
) -> Vec<u128> {
    let (n, l) = (lay.n, lay.l);
    let t = 1usize << n;
    assert_eq!((inc_reg.len(), inc_ram.len()), (t, t), "one increment per cycle");
    assert_eq!(planes.words * 64, t);
    assert_eq!(mplanes.words * 64, if l == nullstar_circuit::dimensions::NO_TABLE { 0 } else { 1 << l });
    let mut words = par_zeros_u128(1 << (lay.n_g - LO));
    let mut rest: &mut [u128] = &mut words;
    let mut at = 0usize;
    for &(comp, base, size) in lay.regions() {
        let (start, len) = (base / 128, ((1usize << size) / 128).max(1));
        let (_, tail) = rest.split_at_mut(start - at);
        let (region, tail) = tail.split_at_mut(len);
        rest = tail;
        at = start + len;
        let width = 1usize << comp.log_width();
        match comp {
            Component::IncReg | Component::IncRam => {
                let inc = if comp == Component::IncReg { inc_reg } else { inc_ram };
                region.par_iter_mut().enumerate().for_each(|(w, out)| *out = inc[2 * w] as u128 | ((inc[2 * w + 1] as u128) << 64));
            }
            Component::U => {
                let u = u.expect("a layout with U needs the untrusted-advice words");
                assert_eq!(u.len() * 64, 1 << size, "U holds 2^(d_U - 3) words of 64 bits");
                for (j, &word) in u.iter().enumerate() {
                    region[j / 2] |= (word as u128) << (64 * (j % 2));
                }
            }
            Component::W => {
                match w.take().expect("W requires its witness") {
                    Rows::Flat(src) => {
                        assert_eq!(src.len(), 2 * len);
                        region.par_iter_mut().enumerate().for_each(|(k, out)| *out = src[2 * k] as u128 | ((src[2 * k + 1] as u128) << 64));
                    }
                    Rows::Calls(rows) => {
                        assert!(rows.len().is_power_of_two() && rows.len() <= len);
                        region.par_chunks_exact_mut(len / rows.len()).zip_eq(rows.par_iter()).for_each(|(dst, src)| put_pairs(dst, src));
                    }
                }
            }
            Component::PT => pack_pairs(lay, pplanes, region),
            Component::PcHi(_) => {
                let blk = circ.blocks.iter().find(|b| b.name == "direct.state.pc_hi").expect("the guest circuit's D.pc_hi block");
                assert_eq!(blk.size, width, "D.pc_hi's width");
                pack_block(planes, blk.base, width, region);
            }
            c => {
                let (pl, cc) = if c.is_m() { (mplanes, mcirc) } else { (planes, circ) };
                let blk = cc.blocks.iter().find(|b| Some(b.name.as_str()) == c.z_block()).expect("block");
                assert_eq!(blk.size, width);
                // MR, MC1..MC4 on the first 2^ℓ_g rows of the single table (J10.2); every other block on all its rows.
                pack_block_prefix(pl, blk.base, width, 1 << lay.row_vars(c), region);
            }
        }
    }
    if let Some(block) = lay.shared {
        let (base, log) = lay.of(block.owner);
        put_shared(&mut words[base >> LO..][..1 << (log - LO)], block, w.expect("shared region requires its witness"));
    }
    words
}

#[cfg(not(target_arch = "x86_64"))]
fn par_zeros_u128(len: usize) -> Vec<u128> {
    nullstar_runtime::pool::reserve(len * 16);
    let mut v = Vec::with_capacity(len);
    v.par_extend(rayon::iter::repeat_n(0u128, len));
    v
}

/// Zeroed pages from the allocator: the regions are then written once, by the packing tasks,
/// instead of after a pass of zero stores (memory bandwidth bounds the x86 prover).
#[cfg(target_arch = "x86_64")]
fn par_zeros_u128(len: usize) -> Vec<u128> {
    nullstar_runtime::pool::reserve(len * 16);
    vec![0u128; len]
}

/// Dense G as K values (test oracle only; 2^(n+8) entries).
pub fn dense_g(words: &[u128]) -> Vec<K> {
    let mut g = Vec::with_capacity(words.len() * 128);
    for &w in words {
        for j in 0..128 {
            g.push(K::from_raw((w >> j) & 1));
        }
    }
    g
}

#[cfg(test)]
#[test]
fn shared_trace_is_a_permutation_with_aligned_inner_regions() {
    use nullstar_transcript::{bits_point, TestRng};
    use nullstar_circuit::dimensions::NO_TABLE;
    use nullstar_circuit::columns::SharedBlock;

    // Synthetic component with 16 rows of 4096 bits and 1024 free bits in each.
    let mut layout = GLayout::new(6, NO_TABLE, NO_TABLE, NO_TABLE, None, Some(7), Some(16));
    let block = SharedBlock { owner: Component::W, row_log: 12, block_log: 10, index: 2 };
    let before = layout.clone();
    assert!(layout.share(SharedBlock { index: 4, ..block }).is_none());
    assert!(layout.share(SharedBlock { block_log: 9, ..block }).is_none());
    assert_eq!(layout, before);
    layout.share(block).unwrap();
    assert_eq!(layout.n_g, 16);
    assert!(layout.share(block).is_none());
    let mut end = 2 << 14;
    for &(_, base, log) in layout.regions() {
        assert!(end <= base && base.is_multiple_of(1 << log));
        end = base + (1 << log);
        assert!(end <= 3 << 14);
    }
    let mut rng = TestRng(0x3bf);
    let mut rows: Vec<Vec<u64>> = (0..16).map(|_| {
        let mut row: Vec<_> = (0..64).map(|_| rng.next_u64()).collect();
        row[32..48].fill(0);
        row
    }).collect();
    let mut words = vec![0u128; 512];
    for w in &mut words[256..384] {
        *w = (rng.next_u64() as u128) << 64 | rng.next_u64() as u128;
    }
    let original = words[256..384].to_vec();
    put_shared(&mut words, block, Rows::Calls(&mut rows));
    assert_eq!(&words[256..384], &original);
    for (row, bits) in rows.iter().enumerate() {
        for (offset, &word) in bits.iter().enumerate() {
            let logical = row * 4096 + offset * 64;
            let claim = Claim { poly: Poly::Committed(Component::W), point: bits_point(logical, 16), value: nullstar_transcript::zero() };
            let lifted = super::lift(&claim, &layout);
            let physical = (offset / 16) * 16384 + row * 1024 + (offset % 16) * 64;
            assert_eq!(lifted, bits_point(physical, 16));
            assert_eq!(word, (words[physical / 128] >> (physical % 128)) as u64);
        }
    }
}
