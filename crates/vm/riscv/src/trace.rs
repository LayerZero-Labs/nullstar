/// One cycle of the Jolt trace: the values the stages read (J4x's trace columns are built from them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CycleJ {
    pub pc_f: u64,
    pub next_pc_f: u64,
    pub rv1: u64,
    pub rv2: u64,
    pub wv: u64,
    /// The shared adder's sum (s′ on memory rows).
    pub s: u64,
    pub xa: u64,
    pub b: u64,
    pub rx: u64,
    pub ly: u64,
    /// RAM read value at `ramaddr` (window index 0 on cycles without an access).
    pub ramrv: u64,
    pub inc_reg: u64,
    pub inc_ram: u64,
    /// Window index of the access (0 without one).
    pub ramaddr: u64,
    pub ra1: u8,
    pub ra2: u8,
    pub wa: u8,
    pub offset: u8,
    pub memory_access: bool,
    /// The row's `store` bit (a store access when `memory_access`).
    pub store: bool,
    /// The row's `ld` bit (J6.3 P_mem: every load, rd = x0 included, and the reading row of a swap, LR/SC or AMO):
    pub ld: bool,
    /// The row's `mop` (one-hot RV64M operation of an M cycle, else 0): the M table's cycles (the M extension).
    pub mop: u16,
    /// Whether the cycle fetches a guest row (an instruction starts here).
    pub guest: bool,
}

/// An honest run to the tracer's halt, padded with the stall to T cycles (J5.7).
#[derive(Clone, Debug)]
pub struct RunJ {
    pub cycles: Vec<CycleJ>,
    /// The cycle that executes the halting instruction X for the first time (s*'s step).
    pub halt_cycle: usize,
    /// Guest instructions executed to the halt (Jolt's steps), the halting one included.
    pub steps: u64,
}
