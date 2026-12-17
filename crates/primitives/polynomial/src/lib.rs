pub mod bit_sums;
pub mod eq;
use nullstar_field::K;
/// The batched G claim G~(r_g) = v_g: the frontend's last claim and the PCS claim (README 7.3).
#[derive(Clone, Debug, PartialEq)]
pub struct GClaim {
    pub r_g: Vec<K>,
    pub v_g: K,
}
