//! Gate tables and the children values L(u), R(u) as lookups on the address.

use super::*;

/// Gate values of layer `l` as tables: gate j covers leaves [j 2^l, (j+1) 2^l) and depends on
/// those 2^l address bits: table[j][m] = prod_k f_{j 2^l + k}(bit k of m).
pub(super) fn gate_tables(rho: &[K], d: usize, l: usize) -> Vec<Vec<K>> {
    let w = 1usize << l;
    (0..(1usize << log_d(d)) >> l).map(|j| gate_tables_at(rho, d, j * w, w)).collect()
}

/// Byte tables over the raw address: child c covers address bits [c w, (c+1) w) (w <= 8, so every
/// byte holds whole children) and adds weight(c) V_c(bits) into one output slot; one lookup per
/// address byte returns the byte's contributions to its few slots.
pub(super) struct ByteSlots {
    /// Per address byte: the byte's slots as runs of consecutive slots ((first, count) each) and
    /// its table [256][total count].
    bytes: Vec<(Vec<(usize, usize)>, usize, Vec<K>)>,
}

impl ByteSlots {
    pub(super) fn new<'a>(children: usize, w: usize, tab: impl Fn(usize) -> &'a [K], target: impl Fn(usize) -> (usize, K)) -> Self {
        assert!(w <= 8);
        let nb = (children * w).div_ceil(8);
        let bytes = (0..nb)
            .map(|b| {
                let cs: Vec<usize> = (0..children).filter(|c| c * w >= 8 * b && c * w < 8 * b + 8).collect();
                let mut slots: Vec<usize> = cs.iter().map(|&c| target(c).0).collect();
                slots.sort_unstable();
                slots.dedup();
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &x in &slots {
                    match runs.last_mut() {
                        Some((f, cnt)) if *f + *cnt == x => *cnt += 1,
                        _ => runs.push((x, 1)),
                    }
                }
                let total = slots.len();
                let mut t = vec![zero(); 256 * total];
                for m in 0..256usize {
                    for &c in &cs {
                        let (slot, weight) = target(c);
                        let k = slots.iter().position(|&x| x == slot).unwrap();
                        t[m * total + k] += weight * tab(c)[(m >> (c * w - 8 * b)) & ((1usize << w) - 1)];
                    }
                }
                (runs, total, t)
            })
            .collect();
        ByteSlots { bytes }
    }

    #[inline]
    pub(super) fn add(&self, a: u32, out: &mut [K]) {
        for b in 0..self.bytes.len() {
            self.add_byte(b, ((a >> (8 * b)) & 0xff) as usize, out);
        }
    }

    /// Contributions of address byte b with value m.
    #[inline]
    fn add_byte(&self, b: usize, m: usize, out: &mut [K]) {
        let (runs, total, t) = &self.bytes[b];
        let mut row = &t[m * total..(m + 1) * total];
        for &(first, count) in runs {
            for (o, &v) in out[first..first + count].iter_mut().zip(&row[..count]) {
                *o += v;
            }
            row = &row[count..];
        }
    }
}

/// Children values of the bound gate index at a Boolean cycle: L(u) = sum_i e[i] V(2i, u) and
/// R(u) = sum_i e[i] V(2i+1, u), as lookups on the address. Children of at most 8 bits: byte
/// tables (slot 0 = L, 1 = R). Wider children (16 bits, the root of a 32-leaf tree): the product
/// of the child's two byte-factor tables.
pub(super) enum ChildValues {
    /// Per address byte: (L, R) contribution of the byte's children.
    Bytes(Vec<[[K; 2]; 256]>),
    /// Two 16-bit children. Each product includes its scale in the first byte.
    Wide([Box<[K; 256]>; 4]),
}

impl ChildValues {
    pub(super) fn new(rho: &[K], d: usize, child_tabs: &[Vec<K>], e: &[K], w: usize) -> Self {
        if w <= 8 {
            // Only the bytes holding address bits; the constant rest (padded leaves) folds into
            // byte 0.
            let bs = ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| (c & 1, e[c / 2]));
            let nb = d.div_ceil(8).max(1);
            let mut tabs = vec![[[zero(); 2]; 256]; nb];
            for (b, t) in tabs.iter_mut().enumerate() {
                for (m, o) in t.iter_mut().enumerate() {
                    let mut v = [zero(); 2];
                    bs.add_byte(b, m, &mut v);
                    *o = v;
                }
            }
            let mut rest = [zero(); 2];
            for b in nb..bs.bytes.len() {
                bs.add_byte(b, 0, &mut rest);
            }
            for o in tabs[0].iter_mut() {
                o[0] += rest[0];
                o[1] += rest[1];
            }
            return ChildValues::Bytes(tabs);
        }
        assert_eq!(w, 16);
        // Child c's value is the product over its two bytes of prod_k f_{16c + 8h + k}(bit k).
        assert_eq!((child_tabs.len(), e.len()), (2, 1));
        let mut factors: [Box<[K; 256]>; 4] = std::array::from_fn(|i| {
            gate_tables_at(rho, d, 8 * i, 8).into_boxed_slice().try_into().unwrap()
        });
        if e[0] != one() {
            Self::scale_wide(&mut factors, e[0]);
        }
        ChildValues::Wide(factors)
    }

    fn scale_wide(factors: &mut [Box<[K; 256]>; 4], f: K) {
        for t in factors.iter_mut().step_by(2) {
            for v in t.iter_mut() {
                *v *= f;
            }
        }
    }

    /// The values times f (both are linear in the tables).
    pub(super) fn scaled(&self, f: K) -> Self {
        match self {
            ChildValues::Bytes(tabs) => ChildValues::Bytes(tabs.iter().map(|t| t.map(|[x, y]| [f * x, f * y])).collect()),
            ChildValues::Wide(t) => {
                let mut scaled = t.clone();
                Self::scale_wide(&mut scaled, f);
                ChildValues::Wide(scaled)
            }
        }
    }

    #[inline(always)]
    pub(super) fn at(&self, a: u32) -> (K, K) {
        match self {
            ChildValues::Bytes(tabs) => {
                let (mut l, mut r) = (zero(), zero());
                for (b, t) in tabs.iter().enumerate() {
                    let [x, y] = t[((a >> (8 * b)) & 0xff) as usize];
                    l += x;
                    r += y;
                }
                (l, r)
            }
            ChildValues::Wide([x, y, z, w]) => {
                let [i, j, k, m] = a.to_le_bytes().map(usize::from);
                (x[i] * y[j], z[k] * w[m])
            }
        }
    }
}

/// prod_{k < w} f_{t0 + k}(bit k of m) for m < 2^w (padded leaves are 1).
pub(super) fn gate_tables_at(rho: &[K], d: usize, t0: usize, w: usize) -> Vec<K> {
    // Each new live bit expands the partial products once. Padded bits
    // contribute one for either selector and just duplicate the table.
    let bits = d.saturating_sub(t0).min(w);
    let start = t0.min(d);
    let mut tab = eq_table(&rho[start..start + bits]);
    tab.reserve_exact((1 << w) - tab.len());
    for _ in bits..w {
        tab.extend_from_within(..);
    }
    tab
}

/// Byte-slot tables of i-round j (children of w <= 8 bits): with gate i = pre + npre (x + 2 rest),
/// slots hold L_{x,rest} = sum_pre e_pre[pre] V(2i) (slot x + 2 rest) and R_{x,rest} alike scaled
/// by eq_rest[rest] (slot 2 nrest + x + 2 rest), as byte-table sums over the address.
pub(super) fn i_round_slots(tl: &TreeLayer, child_tabs: &[Vec<K>], r_pre: &[K], j: usize, ivars: usize, w: usize) -> ByteSlots {
    let npre = 1usize << j;
    let ns = 2usize << (ivars - 1 - j);
    let e_pre = eq_table(r_pre);
    let eq_rest = eq_table(&tl.point[j + 1..ivars]);
    ByteSlots::new(child_tabs.len(), w, |c| &child_tabs[c], |c| {
        let (i, side) = (c / 2, c & 1);
        let weight = if side == 0 { e_pre[i % npre] } else { e_pre[i % npre] * eq_rest[i / (2 * npre)] };
        (i / npre + side * ns, weight)
    })
}

/// (s0, s_inf) of an i round at one address: sum_rest L_{0,rest} R_{0,rest} and
/// sum_rest (L_0 + L_1)(R_0 + R_1).
#[cfg(all(test, not(zmm)))]
fn i_round_value(bs: &ByteSlots, a: u32, nrest: usize) -> (K, K) {
    let mut buf = [zero(); 32];
    let v = &mut buf[..4 * nrest];
    bs.add(a, v);
    products(v, nrest)
}

#[cfg(not(zmm))]
fn products(v: &[K], nrest: usize) -> (K, K) {
    let (l, r) = v.split_at(2 * nrest);
    let (mut s0, mut si) = (zero(), zero());
    for rest in 0..nrest {
        s0 += l[2 * rest] * r[2 * rest];
        si += (l[2 * rest] + l[2 * rest + 1]) * (r[2 * rest] + r[2 * rest + 1]);
    }
    (s0, si)
}

#[cfg(not(zmm))]
impl AddrHist {
    /// A rest index spans 4·2^j consecutive children, a power of two. The
    /// corresponding address bits either fit in a byte or span whole bytes.
    /// Precompute the products only in the former case. In the latter case
    /// sum the four factors first, retaining every cross-byte term.
    pub(super) fn isum(&self, bs: &ByteSlots, nrest: usize) -> (K, K) {
        let nb = bs.bytes.len();
        if self.single.len() < 4096 {
            return self.isum_direct(bs, nrest);
        }
        if nrest >= nb {
            let mut tables = vec![[(zero(), zero()); 256]; nb];
            for (b, tab) in tables.iter_mut().enumerate() {
                for (m, entry) in tab.iter_mut().enumerate() {
                    let mut v = [zero(); 32];
                    bs.add_byte(b, m, &mut v);
                    *entry = products(&v[..4 * nrest], nrest);
                }
            }
            return self.sum2(|a| {
                tables.iter().enumerate().fold((zero(), zero()), |(x, y), (b, t)| {
                    let (u, v) = t[((a >> (8 * b)) & 255) as usize];
                    (x + u, y + v)
                })
            });
        }
        let bytes_per_rest = nb / nrest;
        let mut tables = vec![[[zero(); 4]; 256]; nb];
        for (b, tab) in tables.iter_mut().enumerate() {
            let l = 2 * (b / bytes_per_rest);
            let r = 2 * nrest + l;
            for (m, entry) in tab.iter_mut().enumerate() {
                let mut v = [zero(); 32];
                bs.add_byte(b, m, &mut v);
                *entry = [v[l], v[r], v[l] + v[l + 1], v[r] + v[r + 1]];
            }
        }
        self.sum2(|a| {
            let mut q = (zero(), zero());
            for (i, group) in tables.chunks_exact(bytes_per_rest).enumerate() {
                let mut v = [zero(); 4];
                for (b, tab) in group.iter().enumerate() {
                    let m = (a >> (8 * (i * bytes_per_rest + b))) & 255;
                    let t = &tab[m as usize];
                    for j in 0..4 {
                        v[j] += t[j];
                    }
                }
                q.0 += v[0] * v[1];
                q.1 += v[2] * v[3];
            }
            q
        })
    }
}

#[cfg(all(test, not(zmm)))]
#[test]
fn byte_products_match_direct_sum() {
    let mut rng = TestRng(0x74b);
    for d in [3, 4, 7, 8, 12, 16, 17, 25, 32] {
        let bits = log_d(d);
        let tl = TreeLayer { addr: vec![], pairs: None, rho: rng.ks(d), d, point: rng.ks(bits), claim: zero() };
        let addrs: Vec<_> = (0..4099).map(|_| (rng.next_u64() >> (64 - d)) as u32).collect();
        let h = AddrHist { single: rng.ks(addrs.len()), pair: None, addrs: Some(std::sync::Arc::new(addrs)) };
        for layer in 0..bits - 1 {
            let tabs = gate_tables(&tl.rho, d, layer);
            let ivars = bits - 1 - layer;
            for j in 0..ivars {
                let bs = i_round_slots(&tl, &tabs, &rng.ks(j), j, ivars, 1 << layer);
                let nrest = 1 << (ivars - 1 - j);
                let mut direct = (zero(), zero());
                for (&a, &weight) in h.addrs.as_ref().unwrap().iter().zip(&h.single) {
                    let (x, y) = i_round_value(&bs, a, nrest);
                    direct.0 += weight * x;
                    direct.1 += weight * y;
                }
                assert_eq!(h.isum(&bs, nrest), direct, "d={d}, layer={layer}, round={j}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn scaled_children_match_gate_products() {
    use nullstar_transcript::TestRng;
    let mut rng = TestRng(0x80);
    for d in [3, 8, 11, 16, 17, 23, 24, 31, 32] {
        let rho = rng.ks(d);
        for l in 0..log_d(d) {
            let w = 1 << l;
            let tabs = gate_tables(&rho, d, l);
            let e = rng.ks(tabs.len() / 2);
            let values = ChildValues::new(&rho, d, &tabs, &e, w);
            for f in [zero(), one(), rng.ks(1)[0]] {
                let scaled = values.scaled(f);
                for _ in 0..19 {
                    let a = rng.next_u64() as u32;
                    let at = |c: usize| {
                        (c * w..((c + 1) * w).min(d)).fold(one(), |v, i| {
                            v * if (a >> i) & 1 == 1 { rho[i] } else { one() + rho[i] }
                        })
                    };
                    let value = |j: usize| e.iter().enumerate().fold(zero(), |x, (i, &b)| x + b * at(2 * i + j));
                    assert_eq!(scaled.at(a), (f * value(0), f * value(1)));
                }
            }
        }
    }
}
