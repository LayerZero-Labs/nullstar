mod binary;
/// A packed Boolean row, owned during witness generation or borrowed from G.
pub trait BitRow: std::ops::Deref<Target = [u64]> + Sync {}
impl<T: std::ops::Deref<Target = [u64]> + Sync> BitRow for T {}
pub mod mldsa;
pub use mldsa::*;
