//! Convert field elements without changing the bit order.
use crate::K;
use flock_core::field::F128;

pub fn to_flock(x: K) -> F128 {
    let raw = x.to_raw();
    F128 { lo: raw as u64, hi: (raw >> 64) as u64 }
}

pub fn from_flock(x: F128) -> K {
    K::from_raw(x.lo as u128 | ((x.hi as u128) << 64))
}
