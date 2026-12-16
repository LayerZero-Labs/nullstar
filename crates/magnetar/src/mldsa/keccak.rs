// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keccak-f[1600] and the SHAKE sponges (FIPS 202), with every permutation's input recorded for the F2 lane
//! (specs/nullstar/mldsa.md V4.1).

pub use crate::subprotocols::keccak_gkr::{round, f1600, RC, RHO};

/// A SHAKE sponge (rate in bytes: 168 for SHAKE128, 136 for SHAKE256) that records the input state of every
/// permutation it runs.
#[derive(Clone, Debug)]
pub struct Shake {
    rate: usize,
    state: [u64; 25],
    buf: Vec<u8>,
    squeezing: bool,
    out: Vec<u8>,
    pos: usize,
    /// Input state of every permutation, in order.
    pub perms: Vec<[u64; 25]>,
}

impl Shake {
    pub fn new(rate: usize) -> Self {
        Shake { rate, state: [0; 25], buf: Vec::new(), squeezing: false, out: Vec::new(), pos: 0, perms: Vec::new() }
    }
    pub fn shake128() -> Self {
        Self::new(168)
    }
    pub fn shake256() -> Self {
        Self::new(136)
    }

    fn permute(&mut self) {
        self.perms.push(self.state);
        f1600(&mut self.state);
    }

    fn xor_block(&mut self, block: &[u8]) {
        for (i, chunk) in block.chunks(8).enumerate() {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            self.state[i] ^= u64::from_le_bytes(w);
        }
    }

    pub fn absorb(&mut self, data: &[u8]) {
        assert!(!self.squeezing, "absorb after squeeze");
        self.buf.extend_from_slice(data);
        while self.buf.len() >= self.rate {
            let block: Vec<u8> = self.buf.drain(..self.rate).collect();
            self.xor_block(&block);
            self.permute();
        }
    }

    /// Pad (SHAKE domain bits 1111, then pad10*1) and run the first squeezing permutation.
    fn finish(&mut self) {
        let mut block = std::mem::take(&mut self.buf);
        let len = block.len();
        block.resize(self.rate, 0);
        block[len] ^= 0x1f;
        block[self.rate - 1] ^= 0x80;
        self.xor_block(&block);
        self.permute();
        self.squeezing = true;
        self.refill();
    }

    fn refill(&mut self) {
        self.out = self.state.iter().flat_map(|w| w.to_le_bytes()).take(self.rate).collect();
        self.pos = 0;
    }

    /// Squeeze `n` bytes.
    pub fn squeeze(&mut self, n: usize) -> Vec<u8> {
        if !self.squeezing {
            self.finish();
        }
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            if self.pos == self.rate {
                self.permute();
                self.refill();
            }
            let take = (n - v.len()).min(self.rate - self.pos);
            v.extend_from_slice(&self.out[self.pos..self.pos + take]);
            self.pos += take;
        }
        v
    }
}
