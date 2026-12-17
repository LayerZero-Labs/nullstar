//! VM inputs and the proof over their execution.
pub use nullstar_circuit::{circuit, columns};
pub use nullstar_executor::jolt_eei;
pub use nullstar_riscv::rom;
pub use nullstar_witness as witness;
pub mod prover;
pub mod statement;
