pub mod runtime;
mod streaming;
pub use runtime::*;
pub use streaming::streams;

/// Use small cutoffs in unit tests, including tests in crates that depend on this runtime.
pub const TEST_SCHEDULES: bool = cfg!(any(test, feature = "test-support"));
