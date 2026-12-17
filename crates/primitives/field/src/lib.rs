pub mod field;
pub mod prime;
pub use field::simd;
pub type K = jolt_algebra::F128;
#[inline]
pub fn zero() -> K {
    K::from_raw(0)
}
#[inline]
pub fn one() -> K {
    K::from_raw(1)
}
#[cfg(feature="flock")]
pub mod flock;
