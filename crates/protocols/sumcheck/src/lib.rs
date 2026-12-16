pub mod sumcheck;
pub use sumcheck::*;

#[cfg(all(test, zmm))]
#[test]
fn small_tables_cover_both_store_paths() {
    assert!(!nullstar_runtime::streams(64));
    assert!(nullstar_runtime::streams(65));
}
