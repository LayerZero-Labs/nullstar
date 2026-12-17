//! On each enabled LD row, the ordinary CPU load router and RAM proof
//! authenticate WV. Shout checks WV against input[lane, entry]. ROM selects
//! the lane and gate. Register consistency supplies one held pointer per call.
use super::{is_lane, kflag, kmode, Module, RowJ, Table};
use crate::field::eq::eq_eval;
use crate::subprotocols::sumcheck::{fold_in_place, GruenClaim};
use crate::{
    field::eq::eq_table_par,
    protocol::*,
    subprotocols::{sumcheck::dense_product_rounds, tree, twist::WordFold},
    zkvm::{
        columns::roles,
        prover::{
            stage::{
                keccak_lookup::{
                    bits_for_lookup, merge_registers_prove, merge_registers_verify, port_words,
                    rom_claim,
                },
                shout::{self, GroupRows, ShoutClaimJ},
            },
            table::TableJ,
            types::{Claims, Pool, ProgGroup, PublicJ, WitnessJ},
            ProverJ, VerifierJ,
        },
    },
};
use rayon::prelude::*;
/// Reduce Σ eq(tau,x) A(x) B(x) to A(r), B(r).
fn product_at(
    tr: &mut impl ProverTr,
    tau: &[K],
    value: K,
    mut a: Vec<K>,
    mut b: Vec<K>,
) -> Result<(Vec<K>, K, K)> {
    let mut sc = GruenClaim {
        claim: value,
        pi: one(),
    };
    let mut point = Vec::with_capacity(tau.len());
    for (i, &t) in tau.iter().enumerate() {
        let weights = eq_table_par(&tau[i + 1..]);
        let (c0, c2) = weights
            .par_iter()
            .enumerate()
            .map(|(j, &e)| {
                let (a0, a1, b0, b1) = (a[2 * j], a[2 * j + 1], b[2 * j], b[2 * j + 1]);
                (e * a0 * b0, e * (a0 + a1) * (b0 + b1))
            })
            .reduce(|| (zero(), zero()), |(a, b), (c, d)| (a + c, b + d));
        let r = sc.round(tr, t, c0, &[c2], 2)?;
        fold_in_place(&mut a, r);
        fold_in_place(&mut b, r);
        point.push(r);
    }
    tr.send(&[a[0], b[0]]);
    Ok((point, a[0], b[0]))
}

fn verify_product_at(tr: &mut impl VerifierTr, tau: &[K], value: K) -> Result<(Vec<K>, K, K)> {
    let (r, final_value) = verify_rounds(tr, value, tau.len(), 3, 2)?;
    let v = tr.recv(2)?;
    if final_value != eq_eval(tau, &r) * v[0] * v[1] {
        return Err(Error::Reject("Keccak load equality sumcheck"));
    }
    Ok((r, v[0], v[1]))
}

const LABEL: &[u8] = b"nullstar/keccak-shout/ordinary-loads/v1";
const SHAKE_LABEL: &[u8] = b"nullstar/keccak-shout/shake-blocks/v1";
struct Tags<'a>(&'a TableJ, bool);

fn enabled(row: &RowJ, shake: bool) -> bool {
    is_lane(row)
        || (shake
            && row.mode == 1 << kmode::ADD
            && row.flags & kflag::USE_IMM != 0
            && row.imm == 0
            && row.ra1 == 0
            && row.ra2 == 79
            && matches!(row.wd, 121 | 122))
}

// A SHAKE block has data lanes [0,8) or [0,10). The rest must be
// the canonical padded suffix. Partition [8,32) into aligned subcubes
// with starts 8, 10, 12, 16. One point z evaluates both masked tails.
const BLOCKS: [(usize, usize); 4] = [(8, 1), (10, 1), (12, 2), (16, 4)];
struct Suffix {
    z: Vec<K>,
    eq: Vec<K>,
    pad: [K; 2],
}

impl Suffix {
    fn new(z: Vec<K>, fold: &WordFold) -> Self {
        let eq = eq_table_par(&z);
        let pad = [8, 10].map(|start| eq[start] * fold.fold(0x1f) + eq[16] * fold.fold(1 << 63));
        Self { z, eq, pad }
    }

    // Cells 25 and 26 of U start at zero by the endpoint padding proof.
    // Add the corresponding residual to make each cell a lookup target
    // for a ROM-selected zero write. All full permutation loads stay literal.
    fn augment(&self, row: &mut [K]) {
        let parts = BLOCKS.map(|(start, log)| {
            row[start..start + (1 << log)]
                .iter()
                .zip(&self.eq[start..])
                .fold(zero(), |s, (&x, &e)| s + x * e)
        });
        let rest = parts[1] + parts[2] + parts[3];
        row[25] += parts[0] + rest + self.pad[0];
        row[26] += rest + self.pad[1];
    }

    // Recover the unmodified U evaluation at the histogram point. Open
    // each subcube separately at its unrestricted low coordinates. Never
    // divide by a selector, including when z or q is Boolean.
    fn authenticate(
        &self,
        pool: &mut Pool,
        t: Table,
        d: usize,
        f: &[K],
        q: &[K],
        value: K,
        parts: &[K],
    ) -> K {
        let mut weighted = [zero(); 4];
        let mut claims = Vec::new();
        for (i, &(start, log)) in BLOCKS.iter().enumerate() {
            let hi = bits_point(start >> log, 5 - log);
            let point = [f, &self.z[..log], &hi, &[zero()], &q[5..]].concat();
            claims.push(t.component_claim(d, point, parts[i]));
            weighted[i] = parts[i] * eq_eval(&self.z[log..], &hi);
        }
        route(pool, claims);
        let rest = weighted[1] + weighted[2] + weighted[3];
        value
            + eq_eval(&q[..5], &bits_point(25, 5)) * (weighted[0] + rest + self.pad[0])
            + eq_eval(&q[..5], &bits_point(26, 5)) * (rest + self.pad[1])
    }
}

impl GroupRows for Tags<'_> {
    fn w_f(&self) -> u32 {
        self.0.w_f
    }
    fn group(&self, _: ProgGroup, k: usize) -> u128 {
        let row = self.0.row(k);
        u128::from(row.wd & 31) | ((enabled(row, self.1) as u128) << 5)
    }
}
fn route(pool: &mut Pool, claims: Vec<Claim>) {
    pool.push(
        "keccak_lookup",
        Claims {
            claims,
            ..Default::default()
        },
    );
}
fn terminals(
    pool: &mut Pool,
    p: &PublicJ,
    t: Table,
    f: &[K],
    r: &[K],
    q: &[K],
    lookup: K,
    residual: K,
    input: K,
) {
    route(
        pool,
        vec![
            Claim {
                poly: Poly::Virtual(Segment::Wv),
                point: [f, r].concat(),
                value: residual + lookup,
            },
            t.component_claim(
                p.statement.d_u.unwrap() as usize,
                [f, &q[..5], &[zero()], &q[5..]].concat(),
                input,
            ),
        ],
    );
}
fn tags(pool: &mut Pool, r: &[K], gate: K, mut leaves: Vec<Claim>) -> Vec<ShoutClaimJ> {
    let pointers = leaves.split_off(5);
    route(pool, pointers);
    let mut tags = vec![rom_claim(5, r, gate)];
    for (k, c) in leaves.iter().enumerate() {
        tags.push(rom_claim(k, &c.point[7..], c.value));
    }
    tags
}
fn fetch_root(p: &PublicJ, sh: shout::CoreOut) -> Result<EqAddrClaim> {
    Ok(EqAddrClaim {
        bits: shout::circuit_fetch_columns(p, p.key.w_f)?,
        rho: sh.r_k,
        point: sh.r_t,
        value: sh.ra,
    })
}
pub(crate) fn prove(
    tr: &mut impl ProverJ,
    p: &PublicJ,
    w: &WitnessJ,
    pool: &mut Pool,
    t: Table,
) -> Result<()> {
    let shake = t.module == Module::KeccakGkrShake;
    tr.label(if shake { SHAKE_LABEL } else { LABEL });
    let n = p.params.n;
    tr.grind(grind_bits((n + if shake { 12 } else { 7 }) as u64));
    let f = tr.challenges(6);
    let suffix = shake.then(|| Suffix::new(tr.challenges(5), &WordFold::at(&f)));
    let tau = tr.challenges(n);
    let timer = crate::runtime::measure::scope("keccak_lookup.prepare", None);
    let fold = WordFold::at(&f);
    let entries = &w.advice.untrusted[t.byte_offset..t.byte_offset + (512usize << t.log_entries)];
    let mut input: Vec<K> = (0..(32usize << t.log_entries))
        .into_par_iter()
        .map(|a| {
            let at = (a / 32) * 512 + 8 * (a % 32);
            fold.fold(u64::from_le_bytes(entries[at..at + 8].try_into().unwrap()))
        })
        .collect();
    if let Some(suffix) = &suffix {
        input.par_chunks_exact_mut(32).for_each(|row| {
            suffix.augment(row);
        });
    }
    let planes = w.cpu.planes();
    let bits = bits_for_lookup(p, t, 9);
    let addr = tree::addresses(&planes, &bits);
    let pc: Vec<_> = w
        .cpu
        .trace
        .fetch
        .read()
        .par_iter()
        .map(|a| a >> 1)
        .collect();
    let gates = pc
        .par_iter()
        .map(|&i| K::from_raw(enabled(w.table.row(i as usize), shake) as u128))
        .collect();
    let ports = [roles::RV1, roles::RV2, roles::WV]
        .map(|s| port_words(&planes, &p.circuits.cpu.segments[s]));
    let diffs = ports[2]
        .par_iter()
        .zip(&addr)
        .map(|(&word, &a)| fold.fold(word) + input[a as usize])
        .collect();
    drop(timer);
    let timer = crate::runtime::measure::scope("keccak_lookup.load_equality", None);
    let (r, gate, diff) = product_at(tr, &tau, zero(), gates, diffs)?;
    drop(timer);
    let timer = crate::runtime::measure::scope("keccak_lookup.histogram", None);
    let mut hist = vec![zero(); input.len()];
    for (&a, e) in addr.iter().zip(eq_table_par(&r)) {
        hist[a as usize] += e;
    }
    let lookup = hist
        .par_iter()
        .zip(&input)
        .map(|(&a, &b)| a * b)
        .reduce(zero, |a, b| a + b);
    tr.send(&[lookup]);
    let (q, h, value, _) = dense_product_rounds(tr, hist, input, lookup, bits.len(), 1);
    tr.send(&[h, value]);
    let raw = if let Some(suffix) = &suffix {
        let eq = eq_table_par(&q[5..]);
        let low = BLOCKS.map(|(_, log)| crate::field::eq::eq_table(&suffix.z[..log]));
        let parts = entries
            .par_chunks_exact(512)
            .zip_eq(eq.par_iter())
            .map(|(row, &e)| {
                std::array::from_fn(|i| {
                    let start = BLOCKS[i].0;
                    let weights = &low[i];
                    row[start * 8..].chunks_exact(8).zip(weights).fold(
                        zero(),
                        |acc, (word, &weight)| {
                            acc + fold.fold(u64::from_le_bytes(word.try_into().unwrap())) * weight
                        },
                    ) * e
                })
            })
            .reduce(|| [zero(); 4], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        tr.send(&parts);
        suffix.authenticate(
            pool,
            t,
            p.statement.d_u.unwrap() as usize,
            &f,
            &q,
            value,
            &parts,
        )
    } else {
        value
    };
    terminals(pool, p, t, &f, &r, &q, lookup, diff, raw);
    let root = EqAddrClaim {
        bits,
        rho: q,
        point: r.clone(),
        value: h,
    };
    drop(timer);
    let timer = crate::runtime::measure::scope("keccak_lookup.address_and_rom", None);
    let leaves = tree::prove_at(tr, &planes, &p.circuits.map, &[root], vec![addr])?;
    let tags = tags(pool, &r, gate, leaves);
    let sh = shout::prove_core(tr, &Tags(w.table, shake), &pc, n, &tags, false)?;
    route(
        pool,
        tree::prove_at(
            tr,
            &planes,
            &p.circuits.map,
            &[fetch_root(p, sh)?],
            vec![pc],
        )?,
    );
    drop(timer);
    let _timer = crate::runtime::measure::scope("keccak_lookup.register_merge", None);
    merge_registers_prove(tr, pool, &ports, n)
}
pub(crate) fn verify(
    tr: &mut impl VerifierJ,
    p: &PublicJ,
    pool: &mut Pool,
    t: Table,
) -> Result<()> {
    let shake = t.module == Module::KeccakGkrShake;
    tr.label(if shake { SHAKE_LABEL } else { LABEL });
    let n = p.params.n;
    tr.check_grind(grind_bits((n + if shake { 12 } else { 7 }) as u64))?;
    let f = tr.challenges(6);
    let suffix = shake.then(|| Suffix::new(tr.challenges(5), &WordFold::at(&f)));
    let tau = tr.challenges(n);
    let (r, gate, diff) = verify_product_at(tr, &tau, zero())?;
    let lookup = tr.recv(1)?[0];
    let bits = bits_for_lookup(p, t, 9);
    let (q, end) = verify_rounds(tr, lookup, bits.len(), 2, 1)?;
    let v = tr.recv(2)?;
    if end != v[0] * v[1] {
        return Err(Error::Reject("Keccak Shout input histogram"));
    }
    let raw = if let Some(suffix) = &suffix {
        suffix.authenticate(
            pool,
            t,
            p.statement.d_u.unwrap() as usize,
            &f,
            &q,
            v[1],
            &tr.recv(4)?,
        )
    } else {
        v[1]
    };
    terminals(pool, p, t, &f, &r, &q, lookup, diff, raw);
    let root = EqAddrClaim {
        bits,
        rho: q,
        point: r.clone(),
        value: v[0],
    };
    let leaves = tree::verify(tr, &p.circuits.map, &[root])?;
    let tags = tags(pool, &r, gate, leaves);
    let table = Tags(p.table.ok_or(Error::Reject("Keccak Shout ROM"))?, shake);
    let sh = shout::verify_core(tr, Some(&table), p.key.w_f, n, &tags, false)?;
    route(
        pool,
        tree::verify(tr, &p.circuits.map, &[fetch_root(p, sh)?])?,
    );
    merge_registers_verify(tr, pool, n)
}
