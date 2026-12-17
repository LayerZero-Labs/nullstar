//! Sparse guest RAM read, write-protection, output and value sumchecks.

use nullstar_twist::ram::{address_rounds_with, replay, zero_cells_ra, AddressTerms, LiveCycles, Trace};
use nullstar_twist::sparse::{cycle_rounds_with_products, Layout, MultiFold, RamProducts};
use nullstar_twist::{halted_tail, val_rounds, word_mle_multi, Phases, WordFold, WORD_VARS};
use crate::field::eq::eq_eval;
use crate::protocol::{grind_bits, zero, Claim, Error, ProverTr, Result, K};
use crate::zkvm::prover::ram::twist1::{parse, Step1, Trace1, Twist1, Twist1Prove, ADDRESS_LOSS, CYCLE_LOSS};
use crate::zkvm::prover::types::Claims;
use rayon::prelude::*;

/// The fast prover, for `prover::stage::ram` through [`Twist1Prove`]: the same bytes and claims as the reference
/// (`twist1::Reference`).
pub struct Fast;

impl Twist1Prove for Fast {
    fn prove<P: ProverTr + ?Sized>(&self, tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
        prove(tw, tr, trace, inputs)
    }
}

/// The fast prover: the same bytes and claims as [`Twist1::prove_reference`].
pub(crate) fn prove<P: ProverTr + ?Sized>(tw: &Twist1, tr: &mut P, trace: &Trace1, inputs: &[Claim]) -> Result<Claims> {
    let (pts, _) = parse(inputs)?;
    let [rho1_o, rho1_t, rho2_o, rho2_t] = pts;
    let (n, l, v) = (rho1_t.len(), tw.bits.len(), tw.output.v as usize);
    let t = 1usize << n;
    let (addr, inc) = (trace.addr, trace.inc);
    let ok = tw.check_shape()
        && [addr.len(), inc.len()] == [t; 2]
        && addr.par_iter().all(|&a| (a as u64) >> l == 0 && !tw.masks.outside.contains(u64::from(a)))
        && trace.m0.iter().all(|&(k, _)| k >> l == 0)
        && trace.m0.windows(2).all(|w| w[0].0 < w[1].0);
    if !ok {
        return Err(Error::Witness("RAM Twist: shapes"));
    }
    let mut ph = Phases::new("guest RAM Twist");
    // M0's nonzero words, ascending.
    let m0: Vec<(u64, u64)> = trace.m0.iter().copied().filter(|w| w.1 != 0).collect();

    // Step 1.
    tr.grind(grind_bits((n + v + WORD_VARS + 1) as u64));
    let pt = tr.challenges(n + v + WORD_VARS);
    let (rho_z, pt) = pt.split_at(n);
    let (r_f, r_o) = pt.split_at(v);
    let io = tw.output.weight(r_f);
    let g = tr.challenges(5);
    let (f1, f2) = (WordFold::at(rho1_o), WordFold::at(rho2_o));
    let lay = Layout { ra: 1, folds: vec![&f1, &f2], terms: vec![(0, 0, 0), (1, 0, 1)] };
    // The replay up to the halted tail's first cycle.
    let last = t - 1;
    let tail = halted_tail(t, |u| inc[u] == 0 && addr[u] == addr[last]);
    let end = (tail + 1).min(t);
    let (prev, live_bits) = replay(&m0, &addr[..end], &inc[..end]);
    let tail_word = if tail < t { prev[tail] } else { 0 };
    let live = LiveCycles::new(live_bits, end);
    ph.mark("replay");
    let mf = MultiFold::new(&lay.folds);
    let src = Trace::new(addr, &prev, inc, &mf, &live, tail, tail_word);
    let fold = WordFold::at(r_o);
    let weights = crate::zkvm::prover::ram::eq_run(r_f, tw.output.k_out - (tw.output.c << v), tw.output.expected.len());
    let row = |k: u32, word: u64| {
        let k = u64::from(k);
        let weight = k.checked_sub(tw.output.k_out).and_then(|i| weights.get(i as usize)).copied().unwrap_or_else(zero);
        [fold.fold(word), K::from_raw(tw.masks.protected.contains(k) as u128), weight]
    };
    let rows = (0..end).into_par_iter().map(|t| row(addr[t], inc[t])).collect();
    let mut prods = RamProducts::new(rows, row(addr[last], 0), g[2], g[3]);
    let (r_t, mat) = cycle_rounds_with_products(tr, &src, 1, lay.stride(), &lay, &[rho1_t, rho2_t, &rho_z], &g[..2], &mut prods, grind_bits(CYCLE_LOSS));
    crate::runtime::pool::give(prev);
    let inc_r = prods.inc();
    drop(prods);
    ph.mark("cycle rounds");

    // Address rounds on the support of RA, Val_1, Val_2, with the masks at both siblings.
    let (ks, metas) = mat.into_row();
    // Only RA multiplies the value columns. For an aligned page
    // with no trace address, RA vanishes at *all* points of that page
    // throughout its low rounds. Delay the initial values of these pages.
    let mut cells = Vec::new();
    let mut delayed = Vec::new();
    split_initial(
        &m0,
        addr,
        l,
        |k, w| {
            if metas.binary_search_by_key(&(k as u32), |m| m.col).is_err() {
                cells.push((k, [zero(), f1.fold(w), f2.fold(w)]));
            }
        },
        &mut delayed,
    );
    cells.extend(zero_cells_ra(addr, &live, &r_t, tail).into_iter().map(|(k, ra)| (k, [ra, zero(), zero()])));
    cells.extend(ks.chunks(lay.stride()).zip(&metas).map(|(e, meta)| (meta.col as u64, [e[0], e[1], e[2]])));
    cells.par_sort_unstable_by_key(|c| c.0);
    drop((ks, metas));
    let (e1, e2, ez) = (eq_eval(rho1_t, &r_t), eq_eval(rho2_t, &r_t), eq_eval(&rho_z, &r_t));
    let terms = AddressTerms {
        prods: vec![(g[0] * e1, 0, 1), (g[1] * e2, 0, 2)],
        lins: vec![],
        masks: vec![(g[2] * ez * inc_r, 0, &tw.masks.protected), (g[3] * inc_r, 0, &io), (g[4] * ez, 0, &tw.masks.outside)],
    };
    let (r_k, fin) = address_rounds_with(
        tr,
        cells,
        l,
        &terms,
        grind_bits(ADDRESS_LOSS),
        PAGE_BITS,
        |point, cells| {
            if !delayed.is_empty() {
                restore_initial(cells, &delayed, point, &f1, &f2);
            }
        },
    );
    let m = vec![fin[1], fin[2], fin[0], inc_r];
    tr.send(&m);
    // The M0 terms' values, point by point (J6.5's round-7 pin), from the trace's prover-side sources.
    let mut sent = Vec::with_capacity(tw.sent_terms());
    for nu in [rho1_o, rho2_o] {
        sent.extend(tw.prover_values(trace, nu, &r_k)?);
    }
    tr.send(&sent);
    let (_, claims) = tw.m0_terms([rho1_o, rho2_o], &r_k, &sent).map_err(|_| Error::Witness("M0 terms"))?;
    let s1 = Step1 { r_t, r_k, sent: m };
    ph.mark("address rounds");

    // Step 2.
    tr.grind(grind_bits(1));
    let b = tr.challenges(2);
    let fold = WordFold::combined(&[rho1_o, rho2_o], &b[..2]);
    let (addr_at, inc_at) = (|u: usize| addr[u] as usize, |u: usize| inc[u]);
    let (r_val, wa_r) = val_rounds(tr, &s1.r_k, &s1.r_t, &addr_at, &inc_at, &fold, tail, &mut ph);
    let folds = [WordFold::at(rho1_o), WordFold::at(rho2_o)];
    let incs = word_mle_multi(&r_val, inc_at, &MultiFold::new(&folds.iter().collect::<Vec<_>>()), tail);
    let s2 = vec![wa_r, incs[0], incs[1]];
    tr.send(&s2);
    ph.mark("val evaluation");
    Ok(tw.output(pts, &s1, claims, r_o, &r_val, &s2))
}

const PAGE_BITS: usize = 10;

fn split_initial<'a>(
    m0: &'a [(u64, u64)],
    addresses: &[u32],
    l: usize,
    mut include: impl FnMut(u64, u64),
    delayed: &mut Vec<&'a [(u64, u64)]>,
) {
    if l <= PAGE_BITS || m0.len() < 1 << 16 || m0.len() <= addresses.len() {
        for &(k, w) in m0 {
            include(k, w);
        }
        return;
    }
    // Bounded by the size of the trace even for huge sparse address
    // spaces. A collision merely keeps an extra page in the normal path.
    let n = (1usize << (l - PAGE_BITS).min(20)).min(m0.len().next_power_of_two());
    let mut live = vec![false; n];
    for &k in addresses {
        live[(k as usize >> PAGE_BITS) & (n - 1)] = true;
    }
    let mut rest = m0;
    while let Some(&(k, _)) = rest.first() {
        let page = k >> PAGE_BITS;
        let upper = rest.len().min(1 << PAGE_BITS);
        let end = rest[..upper].partition_point(|&(a, _)| a >> PAGE_BITS == page);
        let (entries, tail) = rest.split_at(end);
        if live[page as usize & (n - 1)] {
            for &(k, w) in entries {
                include(k, w);
            }
        } else {
            delayed.push(entries);
        }
        rest = tail;
    }
}

fn restore_initial(cells: &mut Vec<(u64, [K; 3])>, delayed: &[&[(u64, u64)]], point: &[K], a: &WordFold, b: &WordFold) {
    use crate::field::{
        eq::eq_table,
        simd::{Wide, V},
    };
    let low = eq_table(point);
    let folded: Vec<_> = delayed
        .par_iter()
        .map(|page| {
            let mut values = [Wide::zero(); 2];
            for &(k, w) in *page {
                let weight = V::of(low[k as usize & (low.len() - 1)]);
                values[0].madd2(weight, V::of(a.fold(w)));
                values[1].madd2(weight, V::of(b.fold(w)));
            }
            (page[0].0 >> point.len(), [zero(), values[0].get(), values[1].get()])
        })
        .collect();
    cells.extend(folded);
    cells.par_sort_unstable_by_key(|c| c.0);
}

// Delayed pages must affect the final openings, and every high
// polynomial once their siblings can meet a nonzero RA.
#[cfg(test)]
#[test]
fn deferred_pages_match_literal_address_messages() {
    use nullstar_twist::ram::{address_rounds, PartialMle};
    use crate::protocol::{jt, TestRng};
    struct Odd;
    impl PartialMle for Odd {
        fn bind(&self, point: &[K]) -> Box<dyn Fn(u64) -> K + Sync + '_> {
            let x = point.first().copied();
            Box::new(move |k| x.unwrap_or_else(|| K::from_raw((k & 1) as u128)))
        }
    }
    let mut rng = TestRng(19482);
    let a = WordFold::at(&rng.ks(6));
    let b = WordFold::at(&rng.ks(6));
    let m0: Vec<_> = (0..1u64 << 17)
        .filter(|k| k % 5 != 2)
        .map(|k| (k, rng.next_u64()))
        .collect();
    let addresses = [0u32, 1, 1023, 8195, (1 << 17) - 1];
    let w = rng.ks(3);
    let terms = AddressTerms {
        prods: vec![(w[0], 0, 1), (w[1], 0, 2)],
        lins: vec![],
        masks: vec![(w[2], 0, &Odd)],
    };
    let cell = |k: u64, value: u64| {
        let ra = if addresses.contains(&(k as u32)) {
            K::from_raw((k + 1) as u128)
        } else {
            zero()
        };
        (k, [ra, a.fold(value), b.fold(value)])
    };
    let all = m0.iter().map(|&(k, v)| cell(k, v)).collect();
    let mut sparse = Vec::new();
    let mut delayed = Vec::new();
    split_initial(&m0, &addresses, 17, |k, w| sparse.push(cell(k, w)), &mut delayed);
    assert!(delayed.len() > 100);
    let mut x = jt::prover(b"deferred");
    let mut y = jt::prover(b"deferred");
    let literal = address_rounds(&mut x, all, 17, &terms, 2);
    let actual = address_rounds_with(&mut y, sparse, 17, &terms, 2, PAGE_BITS, |r, c| {
        restore_initial(c, &delayed, r, &a, &b)
    });
    assert_eq!(actual, literal);
    assert_eq!(x.narg(), y.narg());
}
