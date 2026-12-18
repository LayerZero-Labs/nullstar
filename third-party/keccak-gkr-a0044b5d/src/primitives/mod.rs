#[cfg(feature = "prover")]
#[allow(unsafe_code)] // Architecture-specific bit transpose intrinsics.
#[allow(clippy::inline_always)] // Packed-bit arithmetic kernels.
pub mod bits;
pub mod multilinear;
#[cfg(any(test, feature = "prover"))]
pub mod packed;

#[cfg(test)]
pub mod test_rng {
    use super::packed::from_limbs;
    use crate::F128;
    pub struct Rng(u64);
    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed)
        }
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        #[cfg(feature = "prover")]
        pub fn next_u8(&mut self) -> u8 {
            self.next_u64().to_le_bytes()[0]
        }
        pub fn ext(&mut self) -> F128 {
            from_limbs(self.next_u64(), self.next_u64())
        }
        pub fn ext_vec(&mut self, n: usize) -> Vec<F128> {
            (0..n).map(|_| self.ext()).collect()
        }
    }
}
