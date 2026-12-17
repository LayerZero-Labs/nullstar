/// Smallest ℓ of this prototype: the bit-sliced kernels (Spartan's small-value rounds, the
/// definition layers, the trees) work on 64-row chunks and Spartan needs 2^8 rows. ℓ = 8 is a
/// parameter set of the spec (1 <= ℓ <= n); programs with fewer than 256 M cycles use it.
pub const L_MIN: usize = 8;

/// ℓ without an M table, hence no M block: an image without M operations (ROM specialization) or a run without M
/// cycles (`pairs::choose`; the frontend's admission, J2.3).
pub const NO_TABLE: usize = 0;

/// Smallest ℓ_g, the general-row prefix of the single M table (R and C1..C4 committed on its first 2^ℓ_g
/// rows): one 64-row word of the planes.
pub const L_G_MIN: usize = 6;
