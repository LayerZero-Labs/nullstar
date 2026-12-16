/// The PCS part of the parameter-set identity. The PCS layer computes it ([`nullstar_pcs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcsIdentity {
    /// The PCS protocol: Akita's protocol name, proof-stream tag and root challenge mode.
    pub protocol: [u8; 32],
    /// The committed geometry: one binary group, its carriers, word width (the base protocol: 1), columns,
    /// geometry label (`wide-c-v1`) and pinned schedule row and grinding plan.
    pub geometry: [u8; 32],
    /// The public-matrix seed: Akita's own setup-seed digest of the registered seed.
    pub setup: [u8; 32],
}

pub const TAG_PCS_LAYOUT: &[u8] = b"magnetar/jolt/pcs-layout";
