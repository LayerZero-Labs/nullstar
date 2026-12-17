/// The code-table index width bounds (J9.1: W_F_MIN, W_F_MAX; w_pc = w_f + 1).
pub const W_F_MIN: u32 = 8;
pub const W_F_MAX: u32 = 29;
/// The 128-cell register file (J3.1, J8.4): 7-bit register fields.
pub mod cells {
    pub const REG_BITS: u32 = 7;
    pub const COUNT: usize = 128;
    /// x0..x31: guest registers.
    pub const GUEST_END: u8 = 32;
    /// LR/SC reservations, word and doubleword (v32, v33).
    pub const RES_W: u8 = 32;
    pub const RES_D: u8 = 33;
    /// CSR cells (v34..v39): mtvec, mscratch, mepc, mcause, mtval, mstatus (MIE and MPIE only).
    pub const MTVEC: u8 = 34;
    pub const MSCRATCH: u8 = 35;
    pub const MEPC: u8 = 36;
    pub const MCAUSE: u8 = 37;
    pub const MTVAL: u8 = 38;
    pub const MSTATUS: u8 = 39;
    /// Sequence temporaries (Jolt's instruction registers v40..v47); `t0`..`t3` of J8 are 40..43. Cells 48..127 are
    /// Jolt's inline registers (`allocate_for_inline`); J12.4's strict-block cells s0..s6 are 120..126.
    pub const TEMP_START: u8 = 40;
}
