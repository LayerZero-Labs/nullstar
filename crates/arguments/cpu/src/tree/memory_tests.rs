use super::*;
use nullstar_circuit::claims::{Poly, Segment};
use nullstar_testkit::prove_verify;

// Evaluate the equality at every cycle before interpolating. Split the
// address so even a full 32-bit claim only needs two 16-bit tables.
fn claim(planes: &Planes, bits: &[usize], rho: Vec<K>, point: Vec<K>) -> EqAddrClaim {
    let split = bits.len().min(16);
    let lo = eq_table(&rho[..split]);
    let hi = eq_table(&rho[split..]);
    let values: Vec<_> = addresses(planes, bits).into_iter().map(|a| lo[a as usize & (lo.len() - 1)] * hi[(a as usize) >> split]).collect();
    let value = mle(&values, &point);
    EqAddrClaim { bits: bits.to_vec(), rho, point, value }
}

#[test]
fn deepest_first_preserves_input_order_at_equal_padded_depth() {
    let mut rng = TestRng(0x5eed);
    let roots = [3, 6, 4, 17, 3].map(|d| EqAddrClaim { bits: (0..d).collect(), rho: rng.ks(d), point: rng.ks(8), value: zero() });
    let [load, shift, four_bits, ram, store] = roots.clone();
    // Both three-bit roots and the four-bit root have depth two.
    assert_eq!(deepest_first(roots.into()), [ram, shift, load, four_bits, store]);
}

#[test]
fn memory_trees_match_the_original_merge_and_tree_proofs() {
    const N: usize = 18;
    const CHUNKS: usize = 1 << (N - 6);
    let map = ColumnMap::from_columns((0..64).map(|z| (Poly::Virtual(Segment::B), z, 6)));
    let shift = [1, 5, 9, 13, 17, 21];
    let offset = [23, 7, 31];
    let mut rng = TestRng(0x5eed);
    for (d, repeat_ram, repeat_narrow) in [(17, true, false), (32, true, true), (32, false, false)] {
        let ram: Vec<_> = (0..d).map(|i| (14 * i + 4) % 64).collect();
        let mut words: Vec<_> = (0..64 * CHUNKS).map(|_| rng.next_u64()).collect();
        for k in 0..CHUNKS {
            let row = 64 * k;
            if repeat_ram {
                for &z in &ram {
                    words[row + z] = words[64 * (k % 7) + z];
                }
            } else {
                // More distinct 64-cycle blocks than the dictionary allows.
                for &z in &ram {
                    words[row + z] = 0;
                }
                words[row + ram[0]] = k as u64;
                words[row + ram[d - 1]] = u64::MAX;
            }
            if repeat_narrow {
                for &z in shift.iter().chain(&offset) {
                    words[row + z] = words[64 * (k % 5) + z];
                }
            }
        }
        // The high RAM bit is live throughout a nonzero constant tail.
        // Leave one more live chunk after the tail.
        for chunk in words.chunks_exact_mut(64).take(CHUNKS - 1).skip(3075) {
            chunk.fill(0);
            chunk[ram[d - 1]] = u64::MAX;
            chunk[shift[5]] = u64::MAX;
            chunk[offset[0]] = u64::MAX;
        }
        let planes = Planes::dense(64, CHUNKS, words);
        let rho = rng.ks(d);
        // Shared offsets have different address points. Only the last
        // two claims refer to the same function and should merge.
        let claims = [
            claim(&planes, &shift, rng.ks(6), rng.ks(N)),
            claim(&planes, &offset, rng.ks(3), rng.ks(N)),
            claim(&planes, &offset, rng.ks(3), rng.ks(N)),
            claim(&planes, &ram, rho.clone(), rng.ks(N)),
            claim(&planes, &ram, rho, rng.ks(N)),
        ];
        assert_eq!(Blocks::gather(&planes, &claims).is_some(), repeat_ram);
        let run = |memory: bool| {
            let (proved, verified, bytes) = prove_verify(
                |tr| {
                    if memory {
                        return prove_memory(tr, &planes, &map, &claims);
                    }
                    let roots = deepest_first(merge_prove(tr, &planes, &claims)?);
                    prove(tr, &planes, &map, &roots)
                },
                |tr| {
                    let roots = deepest_first(merge_verify(tr, &claims)?);
                    verify(tr, &map, &roots)
                },
            );
            let leaves = proved.unwrap();
            assert_eq!(leaves, verified.unwrap());
            assert_eq!(leaves.len(), d + shift.len() + offset.len());
            (bytes, leaves)
        };
        assert_eq!(run(true), run(false), "width {d}, repeated RAM blocks {repeat_ram}");
    }
}

#[test]
fn sample_hits_still_require_exact_address_matches() {
    // Every sampled chunk (a multiple of eight) has address zero.
    // The complete set of blocks exceeds the dictionary limit.
    let mut words = vec![0; 4096 * 8];
    for (w, row) in words.chunks_exact_mut(8).enumerate() {
        if w % 8 != 0 {
            row[0] = w as u64;
        }
    }
    let planes = Planes::dense(8, 4096, words);
    let bits = (0..8).collect::<Vec<_>>();
    let c = claim(&planes, &bits, vec![one(); 8], vec![zero(); 18]);
    assert!(Blocks::gather(&planes, &[c]).is_none());
}
