//! Scoped worker state and disjoint writes using the caller's Rayon pool.
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Each worker reuses its scratch and claims another block as it finishes.
/// The reductions are field sums, so block order does not affect the result.
pub fn map_reduce_with_state<S: Send, A: Send>(
    n: usize,
    init_state: impl Fn() -> S + Sync + Send,
    init_acc: impl Fn() -> A + Sync + Send,
    fold: impl Fn(&mut S, &mut A, usize) + Sync + Send,
    combine: impl Fn(A, A) -> A + Sync + Send,
) -> A {
    let tasks = rayon::current_num_threads().min(n);
    let next = AtomicUsize::new(tasks);
    (0..tasks)
        .into_par_iter()
        .map(|task| {
            let (mut s, mut a) = (init_state(), init_acc());
            fold(&mut s, &mut a, task);
            if n > tasks {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    fold(&mut s, &mut a, i);
                }
            }
            a
        })
        .reduce_with(combine)
        .unwrap_or_else(init_acc)
}
// Pointer-backed witness storage assigns disjoint blocks to worker tasks.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
// SAFETY: transferring the pointer does not access T. Dereferencing requires the
// unsafe methods' allocation-lifetime and exclusive-region contracts.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: sharing this wrapper does not provide shared access to T; callers of
// its unsafe methods must assign disjoint, bounded regions to workers.
unsafe impl<T: Send> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// # Safety
    /// The caller must own this region exclusively for the returned lifetime.
    pub unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        // SAFETY: the caller guarantees an exclusively owned, initialized region
        // within the live allocation for the entire returned lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}
