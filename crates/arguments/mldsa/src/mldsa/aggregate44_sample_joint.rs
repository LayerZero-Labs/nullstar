// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    keccak,
    v44m::{pcs, reference},
};
#[path = "sample.rs"]
mod sampler;
const SAMPLE_BITS: usize = sampler::BITS;
const PUBLIC_INPUTS: bool = true;
mod params {
    pub use super::super::v44m::params::*;
    pub const CALL_LOG: usize = 16;
    pub const PRIME_LOG: usize = 13;
    pub const STMT_LOG: usize = 11;
    pub const PERMS_LOG: usize = 4;
    pub const KECCAK_GKR: &[(usize, usize)] = &[(0, 3), (8, 0)];
    pub const KECCAK_ZERO: &[(usize, usize)] = &[];
    pub const BATCH_LABEL: &[u8] =
        concat!("magnetar/aggregate44m512/sample-joint/v1", "/batch/v1").as_bytes();
    pub const F2_LABEL: &[u8] =
        concat!("magnetar/aggregate44m512/sample-joint/v1", "/f2/v1").as_bytes();
    pub const KECCAK_LABEL: &[u8] =
        concat!("magnetar/aggregate44m512/sample-joint/v1", "/keccak/v1").as_bytes();
    pub const PRIME_LABEL: &[u8] =
        concat!("magnetar/aggregate44m512/sample-joint/v1", "/prime/v1").as_bytes();
}

#[cfg(test)]
macro_rules! record_tests {
    ($test:item) => {};
    ($test:item $attacks:item) => {};
}
#[path = "circuit.rs"]
mod circuit;
#[path = "f2.rs"]
mod f2;
#[path = "f2lane.rs"]
mod f2lane;
#[path = "keccak_gkr.rs"]
mod keccak_gkr;
#[path = "prime.rs"]
mod prime;
#[path = "aggregate.rs"]
mod protocol;
#[path = "reshape.rs"]
mod reshape;
pub use protocol::*;
