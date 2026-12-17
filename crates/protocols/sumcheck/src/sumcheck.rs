//! Product sumchecks over GF(2^128), binding the low variable first.

mod batch;
mod dense;
pub mod packed;
pub mod cycle;
pub mod bits;
pub mod lines;
mod passes;
pub mod product;
mod rows;
pub mod tail;

pub use batch::{gruen_round, ProductBatch, ProductInst};
pub use dense::{dense_product_rounds, fold_in_place, GruenClaim};
pub use dense::plain_msg;
pub use passes::{eq_pass_tail, PassTail};
pub use passes::pass_blocks;
pub use rows::streams;
#[cfg(zmm)]
pub use dense::folded;
