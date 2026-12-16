// Compiled only into the disposable CI benchmark binaries. Never change the
// verifier, the transcript's nonce check, or searches outside BitZ Round 1.
use super::{kernel, least, least_by, KeccakPow, BLOCK, PARALLEL_FROM_BITS};
use std::{cell::Cell, time::Instant};

thread_local! {
    static BITZ: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn measure(grind: impl FnOnce()) {
    assert!(!BITZ.replace(true));
    grind();
    assert!(!BITZ.get(), "BitZ did not use the instrumented search");
}

pub(super) fn search(m: &KeccakPow, bits: u32) -> Option<u64> {
    if !BITZ.replace(false) {
        return least(m, bits);
    }
    // Identify the search independently of the order in which lanes run.
    let tag = m.check_word(0);
    let replay = std::env::var("BENCH_BITZ_REPLAY").ok();
    let start = Instant::now();
    let nonce = if let Some(list) = replay {
        let key = format!("{bits}:{tag}:");
        let n = list.split(',').find_map(|item| item.strip_prefix(&key)).expect("unknown BitZ search");
        let n = n.parse::<u64>().unwrap();
        assert!(n <= super::last_nonce(bits) && m.check_word(n) & m.mask == 0);
        // Keep the real kernel, pool, block size and lane scheduling. Cover
        // exactly the mean logical search length, continuing past early hits.
        let kernel = kernel();
        let threads = if bits >= PARALLEL_FROM_BITS { rayon::current_num_threads() } else { 1 };
        let hit = least_by((1 << bits) - 1, BLOCK, threads, |mut lo, hi| {
            while let Some(found) = std::hint::black_box(kernel.scan(m, lo, hi)) {
                if found == hi {
                    break;
                }
                lo = found + 1;
            }
            None
        });
        assert_eq!(hit, None);
        n
    } else {
        least(m, bits).expect("BitZ search exhausted")
    };
    eprintln!("bench_bitz bits={bits} tag={tag} nonce={nonce} ns={}", start.elapsed().as_nanos());
    Some(nonce)
}
