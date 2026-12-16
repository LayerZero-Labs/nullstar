// SPDX-License-Identifier: MIT OR Apache-2.0
//! FIPS 205, Algorithms 24 and 20. Pure SHAKE-128s, empty context, 512-byte messages.
//! One Keccak Shout invocation per actual SHAKE256 block, including variable WOTS+ chains.
#![no_std]
#![no_main]

use core::arch::{asm, global_asm};

// In mixed mode V17 checks each ML-DSA message inside the linked lane.
// Its verdicts occupy the start of U. Publish them before the SLH results.
#[cfg(mixed)]
global_asm!(
    ".section .text.mixed",
    ".global _mixed",
    "_mixed:",
    "lla t0, ml_verdicts",
    "lla t1, ml_outputs",
    "lla t2, outputs",
    "2:",
    "ld t3, 0(t0)",
    "sd t3, 0(t1)",
    "addi t0, t0, 8",
    "addi t1, t1, 8",
    "bne t1, t2, 2b",
    "j _start",
);

global_asm!(
    ".section .text.start",
    ".global _start",
    "_start:",
    "lla sp, stack_top",
    "lla a0, records",
    "lla a1, outputs",
    "lla a2, records_end",
    "call batch",
    ".insn r 0x5b, 3, 0, zero, zero, zero",
);

// compiler-builtins memset multiplies a byte by a broadcast constant. Even
// one such MUL triggers the zkVM's M table and BitZ. The guest only needs
// aligned zero fills, with a byte loop for the general memset ABI.
#[no_mangle]
unsafe extern "C" fn memset(dst: *mut u8, value: i32, len: usize) -> *mut u8 {
    if value == 0 && (dst as usize | len) & 7 == 0 {
        for i in 0..len / 8 {
            dst.cast::<u64>().add(i).write_volatile(0);
        }
    } else {
        for i in 0..len {
            dst.add(i).write_volatile(value as u8);
        }
    }
    dst
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

type Node = [u64; 2];
type State = [u64; 25];

#[repr(C)]
struct Record {
    seed: Node,
    root: Node,
    message: [u64; 64],
    randomizer: Node,
    fors: [[Node; 13]; 14],
    xmss: [[Node; 44]; 7],
}

const _: () = assert!(size_of::<Record>() == 8400);

#[no_mangle]
unsafe extern "C" fn batch(mut records: *const Record, mut outputs: *mut u64, end: *const Record) {
    // The linker fixes both aligned guest regions. Each result is a public word.
    while records < end {
        outputs.write_volatile(verify(&*records) as u64);
        outputs = outputs.add(1);
        records = records.add(1);
    }
}

#[inline(always)]
fn permutation(input: &State) -> &'static State {
    // The inline authenticates all 25 input words and returns a pointer into
    // the immutable, disjoint output bank of the committed Keccak table.
    unsafe {
        let ptr: *const State;
        asm!(".insn r 0x0b, 2, 1, {out}, {src}, zero", out = out(reg) ptr, src = in(reg) input,
             options(nostack, readonly));
        &*ptr
    }
}

#[inline(always)]
fn first(s: &State) -> Node {
    [s[0], s[1]]
}

// Multiple-rate-block SHAKE256. The only partial word is the last two message
// bytes of H_msg. An exact multiple of the rate still takes a padding block.
fn shake(words: &[u64], tail: u64, tail_bytes: u32) -> &'static State {
    let mut s = [0u64; 25];
    // Avoid a runtime division by 17, which would add a MULHU table.
    let mut last = words;
    while let Some((block, rest)) = last.split_first_chunk::<17>() {
        last = rest;
        for i in 0..17 {
            s[i] ^= block[i];
        }
        s = *permutation(&s);
    }
    for i in 0..last.len() {
        s[i] ^= last[i];
    }
    s[last.len()] ^= tail | (0x1f << (8 * tail_bytes));
    s[16] ^= 1 << 63;
    permutation(&s)
}

fn digest(r: &Record) -> [u8; 32] {
    // R || PK || 00 00 || M. The first 30 bytes of SHAKE256 are consumed.
    let mut words = [0; 70];
    words[..2].copy_from_slice(&r.randomizer);
    words[2..4].copy_from_slice(&r.seed);
    words[4..6].copy_from_slice(&r.root);
    let mut carry = 0;
    for (out, &word) in words[6..].iter_mut().zip(&r.message) {
        *out = (word << 16) | carry;
        carry = word >> 48;
    }
    let h = shake(&words, carry, 2);
    let mut d = [0; 32];
    for (chunk, word) in d.chunks_exact_mut(8).zip(h) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    d
}

// PK.seed and the first 24 bytes of the big-endian ADRS in little-endian lanes.
// Layer and type are single-byte values. Only the low 54 tree bits are used.
fn prefix(seed: Node, layer: u64, tree: u64, kind: u64, key: u64) -> [u64; 5] {
    [
        seed[0],
        seed[1],
        layer << 24,
        tree.swap_bytes(),
        (kind << 24) | key.swap_bytes(),
    ]
}

fn short(prefix: [u64; 5]) -> State {
    let mut s = [0; 25];
    s[..5].copy_from_slice(&prefix);
    s[8] = 0x1f;
    s[16] = 1 << 63;
    s
}

// The SHAKE profile reads only the payload and proves the remainder
// of the entire state against the SHAKE256 suffix inside the lookup.
#[inline(always)]
fn short_permutation<const N: usize>(s: &State) -> &'static State {
    #[cfg(shake_blocks)]
    unsafe {
        let ptr: *const State;
        let code = match N { 8 => 126, 10 => 127, _ => panic!() };
        // funct7 is an assembler immediate.
        if code == 126 {
            asm!(".insn r 0x0b, 2, 126, {out}, {src}, zero", out = out(reg) ptr, src = in(reg) s,
                 options(nostack, readonly));
        } else {
            asm!(".insn r 0x0b, 2, 127, {out}, {src}, zero", out = out(reg) ptr, src = in(reg) s,
                 options(nostack, readonly));
        }
        &*ptr
    }
    #[cfg(not(shake_blocks))]
    permutation(s)
}

// All WOTS+ chain hashes and the FORS leaves use this one-block F function.
#[inline(always)]
fn f(s: &mut State, address: u64, x: Node) -> Node {
    s[5] = address;
    s[6] = x[0];
    s[7] = x[1];
    first(short_permutation::<8>(s))
}

fn climb(prefix: [u64; 5], mut idx: u64, mut node: Node, auth: &[Node]) -> Node {
    let mut s = short(prefix);
    s[10] = 0x1f;
    for (i, &sibling) in auth.iter().enumerate() {
        let (left, right) = if idx & 1 == 0 {
            (node, sibling)
        } else {
            (sibling, node)
        };
        idx >>= 1;
        s[5] = ((i as u64 + 1) << 24) | idx.swap_bytes();
        s[6] = left[0];
        s[7] = left[1];
        s[8] = right[0];
        s[9] = right[1];
        node = first(short_permutation::<10>(&s));
    }
    node
}

fn fors(r: &Record, d: &[u8; 32], tree: u64, leaf: u64) -> Node {
    let address = prefix(r.seed, 0, tree, 3, leaf);
    let mut s = short(address);
    let mut roots = [0; 6 + 2 * 14];
    roots[..5].copy_from_slice(&prefix(r.seed, 0, tree, 4, leaf));
    for (i, path) in r.fors.iter().enumerate() {
        // base_2b(md, 12, 14), MSB first. The high bits select the FORS tree.
        let j = 3 * i / 2;
        let pair = u16::from_be_bytes([d[j], d[j + 1]]);
        let digit = if i & 1 == 0 { pair >> 4 } else { pair & 4095 };
        let idx = ((i as u64) << 12) | u64::from(digit);
        let node = f(&mut s, idx.swap_bytes(), path[0]);
        let root = climb(address, idx, node, &path[1..]);
        roots[6 + 2 * i..8 + 2 * i].copy_from_slice(&root);
    }
    first(shake(&roots, 0, 0))
}

fn wots(seed: Node, layer: u64, tree: u64, leaf: u64, msg: Node, sig: &[Node]) -> Node {
    let mut digits = [0u8; 35];
    let mut checksum = 0u16;
    for (i, b) in msg.iter().flat_map(|x| x.to_le_bytes()).enumerate() {
        digits[2 * i] = b >> 4;
        digits[2 * i + 1] = b & 15;
        checksum += 30 - u16::from(b >> 4) - u16::from(b & 15);
    }
    digits[32] = (checksum >> 8) as u8;
    digits[33] = (checksum >> 4) as u8 & 15;
    digits[34] = checksum as u8 & 15;

    let mut s = short(prefix(seed, layer, tree, 0, leaf));
    let mut pk = [0; 6 + 2 * 35];
    pk[..5].copy_from_slice(&prefix(seed, layer, tree, 1, leaf));
    for (i, (&start, initial)) in digits.iter().zip(sig).enumerate() {
        #[cfg(shake_blocks)]
        let x = {
            // The second pointer addresses either a signature element or
            // a previous immutable SHAKE output. A zero-step chain uses
            // the signature element itself.
            let mut node = initial as *const Node;
            let address = ((i as u64) << 24) | (u64::from(start) << 56);
            // Branch on the address directly. Its high byte is the
            // step and the chain number stays in the low 56 bits.
            unsafe {
                asm!("bgeu {addr}, {limit}, 3f",
                     "2:",
                     "sd {addr}, 40({prefix})",
                     ".insn r 0x0b, 2, 125, {ptr}, {prefix}, {ptr}",
                     "add {addr}, {addr}, {inc}",
                     "bltu {addr}, {limit}, 2b",
                     "3:",
                     addr = inout(reg) address => _, ptr = inout(reg) node,
                     prefix = in(reg) &mut s, inc = in(reg) 1u64 << 56,
                     limit = in(reg) 15u64 << 56, options(nostack));
                *node
            }
        };
        #[cfg(not(shake_blocks))]
        let x = {
            let mut x = *initial;
            for step in u64::from(start)..15 {
                x = f(&mut s, ((i as u64) << 24) | (step << 56), x);
            }
            x
        };
        pk[6 + 2 * i..8 + 2 * i].copy_from_slice(&x);
    }
    first(shake(&pk, 0, 0))
}

// Keep the record stride in the caller. Inlining generates a MUL per signature.
#[inline(never)]
fn verify(r: &Record) -> bool {
    let d = digest(r);
    let mut tree = u64::from_be_bytes(d[20..28].try_into().unwrap()) & ((1 << 54) - 1);
    let mut leaf = u64::from(u16::from_be_bytes([d[28], d[29]]) & 511);
    let mut node = fors(r, &d, tree, leaf);
    for (i, path) in r.xmss.iter().enumerate() {
        node = wots(r.seed, i as u64, tree, leaf, node, &path[..35]);
        node = climb(
            prefix(r.seed, i as u64, tree, 2, 0),
            leaf,
            node,
            &path[35..],
        );
        leaf = tree & 511;
        tree >>= 9;
    }
    node == r.root
}
