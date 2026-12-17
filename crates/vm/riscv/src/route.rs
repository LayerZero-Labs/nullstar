//! The shift, load and store Routers' semantics on 64-bit words (the guest datapath's operations).

#[inline(always)]
fn sx32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// Universal shift Router (onecycle_router.apply): XOR over set kind bits of the route of kind h
/// by amount b & 63 (W kinds: b & 31, low word in, sign-extended out).
#[inline(always)]
pub fn shift_route(q_kind: u8, b: u64, x: u64) -> u64 {
    let mut y = 0;
    let mut q = q_kind;
    let s = (b & 63) as u32;
    let a = s & 31;
    while q != 0 {
        y ^= match q.trailing_zeros() {
            0 => x << s,
            1 => x >> s,
            2 => ((x as i64) >> s) as u64,
            3 => sx32(((x as u32) << a) as u64),
            4 => sx32(((x as u32) >> a) as u64),
            5 => ((x as u32 as i32) >> a) as i64 as u64,
            _ => 0, // padded kinds 6, 7
        };
        q &= q - 1;
    }
    y
}

/// Load Router (datapath.apply_load_router): kinds LB, LH, LW, LD, LBU, LHU, LWU at byte offset a.
/// Bit o < w reads source 8a + o; LB/LH/LW fill o >= w from 8a + w - 1; sources >= 64 are absent.
#[inline(always)]
pub fn load_route(xm: u64, q_ld: u8, a: u32) -> u64 {
    const WIDTH: [u32; 7] = [8, 16, 32, 64, 8, 16, 32];
    let base = 8 * a;
    let mut y = 0;
    let mut q = q_ld & 0x7f;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        let w = WIDTH[h];
        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let mut v = (xm >> base) & mask;
        if h < 3 && base + w - 1 < 64 && (xm >> (base + w - 1)) & 1 == 1 {
            v |= !mask;
        }
        y ^= v;
        q &= q - 1;
    }
    y
}

/// Store Router (datapath.apply_store_router): kinds SB, SH, SW, SD at byte offset a. Output bit
/// o in [8a, min(8a + w, 64)) is old[o] ^ src[o - 8a]; every other bit is zero.
#[inline(always)]
pub fn store_route(xm: u64, xs: u64, q_st: u8, a: u32) -> u64 {
    const WIDTH: [u32; 4] = [8, 16, 32, 64];
    let lo = 8 * a;
    let mut y = 0;
    let mut q = q_st & 0xf;
    while q != 0 {
        let w = WIDTH[q.trailing_zeros() as usize].min(64 - lo);
        let window = if w == 64 { u64::MAX } else { ((1u64 << w) - 1) << lo };
        y ^= (xm ^ (xs << lo)) & window;
        q &= q - 1;
    }
    y
}

/// Shift kinds: the universal SLL64 SRL64 SRA64 SLLW SRLW SRAW, then 6 = ROTR and 7 = ROTRW/REV8W (J11.4).
pub const SHIFT_KINDS_JOLT: usize = 8;
/// Kind 6 (ROTR).
pub const ROTR: usize = 6;
/// Kind 7 (ROTRW for s < 32, REV8W for s >= 32).
pub const ROTRW_REV8W: usize = 7;
/// The amount at which kind 7 is REV8W (J12.3; any s >= 32 is).
pub const REV8W_AMOUNT: u64 = 32;

/// rx for one cycle: the XOR over the set bits of `q_kind` of each kind's route of `x` by s = b & 63, i.e.
/// rx_o = XOR_h q_h · x[shift_source(o, h, s)]. For kinds 0..6 it equals `route::shift_route`; the Jolt executor uses it
/// for ROTR, ROTRW and REV8W rows.
pub fn shift_apply(q_kind: u8, b: u64, x: u64) -> u64 {
    let s = (b & 63) as usize;
    let mut y = 0u64;
    let mut q = q_kind;
    while q != 0 {
        let h = q.trailing_zeros() as usize;
        for o in 0..64 {
            if let Some(i) = shift_source(o, h, s) {
                y ^= ((x >> i) & 1) << o;
            }
        }
        q &= q - 1;
    }
    y
}

/// Load kinds LB LH LW LD LBU LHU LWU (3 kind bits; 7 is padding).
pub const LOAD_KINDS: usize = 7;
/// Store kinds SB SH SW SD (2 kind bits).
pub const STORE_KINDS: usize = 4;

/// R_sh(o, h, s, i) = 1 exactly at i = shift_source(o, h, s): for h < 6 the universal shifts (onecycle_router.source),
/// R_sh(o, 6, s, i) = [i = (o + s) mod 64], R_sh(o, 7, s, i) = [o < 32]·[i = (o + s) mod 32] for s < 32 and
/// [i = 32·floor(o/32) + 8·(3 - floor((o mod 32)/8)) + o mod 8] for s >= 32 (J11.4 item 2).
pub fn shift_source(o: usize, h: usize, s: usize) -> Option<usize> {
    match h {
        ROTR => return Some((o + s) % 64),
        ROTRW_REV8W if s < 32 => return (o < 32).then_some((o + s) % 32),
        ROTRW_REV8W => return Some(32 * (o / 32) + 8 * (3 - (o % 32) / 8) + o % 8),
        h if h >= SHIFT_KINDS_JOLT => return None,
        _ => {}
    }
    let width = if h < 3 { 64 } else { 32 };
    let a = s % width;
    let out = if h < 3 { o } else { o.min(31) };
    match h % 3 {
        0 => (out >= a).then(|| out - a),
        1 => (out + a < width).then_some(out + a),
        _ => Some((out + a).min(width - 1)),
    }
}

/// R_ld(o, x, h, a) = 1 exactly at x = load_source(o, h, a) (datapath.load_sources): bit o < w
/// reads 8a + o, LB/LH/LW fill o >= w from 8a + w - 1, and sources >= 64 are absent.
pub fn load_source(o: usize, h: usize, a: usize) -> Option<usize> {
    const BYTES: [usize; LOAD_KINDS] = [1, 2, 4, 8, 1, 2, 4];
    if h >= LOAD_KINDS {
        return None;
    }
    let (w, base) = (8 * BYTES[h], 8 * a);
    let x = if o < w {
        base + o
    } else if h < 3 {
        base + w - 1
    } else {
        return None;
    };
    (x < 64).then_some(x)
}

/// R_st(o, x, h, a) = 1 exactly at x = o (old word) and x = 64 + o - 8a (store source) for o in
/// the window [8a, min(8a + w, 64)) (datapath.store_sources).
pub fn store_sources(o: usize, h: usize, a: usize) -> Option<[usize; 2]> {
    const BYTES: [usize; STORE_KINDS] = [1, 2, 4, 8];
    let (lo, w) = (8 * a, 8 * BYTES[h]);
    (lo <= o && o < (lo + w).min(64)).then(|| [o, 64 + o - lo])
}
