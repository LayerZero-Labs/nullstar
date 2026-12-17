//! Dense tables: folds of the low variable.

use nullstar_transcript::K;

/// Pairs per parallel task.
pub fn chunk_len(items: usize) -> usize {
    items.div_ceil(rayon::current_num_threads() * 8).max(64)
}

/// Fold the low variable of a dense table at r.
#[cfg(not(zmm))]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    let m = nullstar_field::simd::Mul::new(r);
    nullstar_runtime::pool::collect(v.len() / 2, |j| m.fold_at(v, 2 * j).get())
}

/// Fold the low variable of a dense table at r.
#[cfg(zmm)]
fn fold_low(v: &[K], r: K) -> Vec<K> {
    nullstar_sumcheck::folded(v, r)
}

/// Fold a dense table in place of the old one (returned to the table pool).
pub fn fold_table(v: &mut Vec<K>, r: K) {
    let out = fold_low(v, r);
    nullstar_runtime::pool::give(std::mem::replace(v, out));
}
