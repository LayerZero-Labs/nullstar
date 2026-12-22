#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use super::skip_words::{skip_row_portable, SkipAcc};
use super::skip_words::{SkipBlock as PortableSkipBlock, SkipWeights as PortableSkipWeights};
use super::*;
use crate::keccak::BITS;
use crate::primitives::test_rng::Rng;
use std::collections::BTreeSet;

#[test]
fn extension_follows_the_ternary_digits() {
    let mut rng = Rng::new(31);
    let v: [u32; GROUP] = std::array::from_fn(|_| {
        u32::from_le_bytes(rng.next_u64().to_le_bytes()[..4].try_into().unwrap())
    });
    let out = extend_group(&v);
    let points = mixed_points();
    let mut seen = [false; TERNARY];
    for (mixed_slot, &p) in points.iter().enumerate() {
        // A digit at infinity sums both points of its variable.
        let digits: [usize; SKIP] =
            std::array::from_fn(|k| p / 3usize.pow(u32::try_from(k).unwrap()) % 3);
        assert!(digits.contains(&2) && !seen[p]);
        seen[p] = true;
        let expected = (0..GROUP)
            .filter(|q| (0..SKIP).all(|k| digits[k] == 2 || digits[k] == q >> k & 1))
            .fold(0, |acc, q| acc ^ v[q]);
        assert_eq!(out[mixed_slot], expected, "mixed_slot {mixed_slot}");
    }
}

#[test]
fn mixed_slots_cover_both_groups_once() {
    let slots: BTreeSet<usize> = (0..2)
        .flat_map(|h| (0..MIXED).map(move |i| mixed_slot(h, i)))
        .collect();
    assert_eq!(slots, (0..2 * MIXED).collect());
}

#[test]
fn vector_kernels_match_the_portable_ones() {
    let mut rng = Rng::new(32);
    for _ in 0..20 {
        let words: [u64; BLOCK_WORDS] = std::array::from_fn(|_| rng.next_u64());
        let e = embed(&words);
        assert_eq!(e, embed_portable(&words));
        let (b, c) = (
            embed(&std::array::from_fn(|_| rng.next_u64())),
            embed(&std::array::from_fn(|_| rng.next_u64())),
        );
        assert_eq!(products(&e, &b, &c), products_portable(&e, &b, &c));

        let (mut xe, mut xp) = ([0u32; MIXED_PADDED], [0u32; MIXED_PADDED]);
        embed_extend(&words, &mut xe);
        extend(&embed_portable(&words), &mut xp);
        assert_eq!(xe[..2 * MIXED], xp[..2 * MIXED]);
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            let row = std::array::from_fn(|_| {
                let mut extended = [0u32; MIXED_PADDED];
                extend(
                    &embed_portable(&std::array::from_fn(|_| rng.next_u64())),
                    &mut extended,
                );
                extended
            });
            let (mut fast, mut slow) = (SkipAcc::ZERO, SkipAcc::ZERO);
            for _ in 0..2 {
                let weights: [[u64; FIELD_WORDS]; 5] =
                    std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
                neon::skip_row(&mut fast, &row, weights.each_ref());
                skip_row_portable(&mut slow, &row, weights.each_ref());
                assert!(slow.0.iter().flatten().any(|&v| v != 0));
                assert_eq!(fast.0, slow.0);
            }
        }
        let fold: [[u64; GROUP]; FIELD_WORDS] =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.next_u64()));
        let group: &[u32; GROUP] = e[..GROUP].try_into().unwrap();
        assert_eq!(fold_group(group, &fold), fold_group_portable(group, &fold));
    }

    for all_ones in [false, true] {
        let weights: Vec<[u64; FIELD_WORDS]> = (0..BITS)
            .map(|_| std::array::from_fn(|_| if all_ones { u64::MAX } else { rng.next_u64() }))
            .collect();
        let layer_weights = SkipWeights::new(&weights);
        let mut actual = SkipBlock::new(&layer_weights);
        let mut expected = PortableSkipBlock::new(&PortableSkipWeights::new(&weights));
        for _ in 0..2 {
            let block: Vec<_> = (0..BITS * BLOCK_WORDS).map(|_| rng.next_u64()).collect();
            actual.run(&block);
            expected.run_portable(&block);
            assert!((0..MIXED_PADDED).any(|i| expected.get(i) != [0; FIELD_WORDS + 1]));
            for i in 0..MIXED_PADDED {
                assert_eq!(actual.get(i), expected.get(i), "slot {i}");
            }
        }
    }
}
