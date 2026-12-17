// SPDX-License-Identifier: MIT OR Apache-2.0
//! Time the public arithmetic of an alternative aggregate statement. No proof or verdict.
use magnetar::pcs;
use rayon::prelude::*;
use serde_json::json;
use std::{hint::black_box, time::Instant};

// Instantiate against the same constants and fixed streams as V17. Only pk, M and the
// challenge hash feed these calculations. The stored tr and mu are checks on the corpus.
macro_rules! instance {
    ($variant:ident) => {
        fn $variant(record: &[u8]) -> Option<usize> {
            use magnetar::mldsa::$variant::{f2, params::*, reference::*};
            let pk: &[u8; PK_BYTES] = record[..PK_BYTES].try_into().ok()?;
            let rho = pk[..32].try_into().ok()?;
            let (tr, keys) = tr_of(pk);
            let (mu, msgs) = mu_of(&tr, &record[f2::STMT_MSG..f2::STMT_OUT]);
            if tr != record[f2::STMT_TR..f2::STMT_MSG] || mu != record[f2::STMT_MU..f2::STMT_TR] {
                return None;
            }
            let hash = record[f2::STMT_SIG..][..CTILDE_BYTES].try_into().ok()?;
            let ball = sample_in_ball(hash)?;
            let c = ntt(&ball.c.map(|x| modq(i64::from(x))));
            let t1 = unpack(&pk[32..], 10, K * N);
            for row in t1.as_chunks::<N>().0 {
                let t = ntt(&row.map(|x| x << D));
                black_box(std::array::from_fn::<_, N, _>(|i| mulq(c[i], t[i])));
            }
            let mut count = keys.len() + msgs.len() + ball.perms.len();
            for row in 0..K {
                for col in 0..L {
                    let entry = rej_ntt_poly(rho, col as u8, row as u8)?;
                    count += entry.perms.len();
                    black_box(&entry.coeffs);
                }
            }
            Some(count)
        }
    };
}

instance!(v44m);
instance!(v87m);

pub fn run(set: u8, records: &[u8]) -> pcs::Result<()> {
    use magnetar::mldsa::{v44m, v87m};
    type Derive = fn(&[u8]) -> Option<usize>;
    let (stride, derive): (_, Derive) = match set {
        44 => (v44m::link::RECORD_BYTES, v44m),
        87 => (v87m::link::RECORD_BYTES, v87m),
        _ => return Err("unsupported parameter set".into()),
    };
    if records.is_empty() || !records.len().is_multiple_of(stride) {
        return Err("expected complete live records".into());
    }
    let threads = rayon::current_num_threads();
    let mut samples = Vec::new();
    let mut permutations = 0;
    for _ in 0..5 {
        let start = Instant::now();
        permutations = records
            .par_chunks_exact(stride)
            .map(derive)
            .sum::<Option<usize>>()
            .ok_or("public inputs disagree or fixed stream exhausted")?;
        samples.push(start.elapsed().as_secs_f64());
    }
    let report = json!({
        "kind": "public-work-only", "set": set, "live": records.len() / stride,
        "records_sha256": super::sha256(records), "threads": threads,
        "permutations": permutations, "samples_s": samples,
    });
    println!("{report}");
    Ok(())
}
