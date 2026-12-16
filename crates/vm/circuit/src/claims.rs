use nullstar_field::K;

/// What a claim talks about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Poly {
    /// A committed Mosaic component (README 4.1).
    Committed(crate::columns::Component),
    /// A virtual polynomial owned by a later stage (README 5.1 step 5).
    Virtual(Segment),
}

/// Virtual polynomials whose claims are discharged by a later stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    /// virtual.rom0 / rom1 blocks (128, 64 columns), owned by Shout.
    Rom0,
    Rom1,
    Rv1,
    Rv2,
    Wv,
    Rx,
    Ly,
    /// RAM read value (64 wide), owned by RAM Twist.
    RamRv,
    NextPc,
    /// Router selector columns, owned by Shout (README 5.8).
    QKind,
    QLd,
    QSt,
    /// base virtual-defined words, owned by definition layers.
    Xa,
    B,
    And,
    RamAddr,
    Ra1,
    Ra2,
    Wa,
    ModeGuard,
    StaticCause,
    /// the M extension: virtual.rom3 (the 16 mop columns, Shout) and virtual.mcov (coverage).
    Rom3,
    Mcov,
    /// M-extension M-table blocks of z_M: Router blocks (M Router) ...
    MX,
    MY,
    MW,
    MCc,
    MK,
    /// ... DL-M2 blocks ...
    MA,
    MB,
    MLo,
    ME,
    MSg,
    /// ... and DL-M1 blocks.
    MP,
    MPp,
    MHi,
    MYn,
    /// BitZ design C (M16): the pair table's Router blocks x, y, w, k (rv2, rv1, wv, rom3 at τ′).
    PX,
    PY,
    PW,
    PK,
    /// Jolt (specs/nullstar/jolt/J9-program.md J9.1): the next state's high PC
    /// bits (virtual block `next.pc_hi`), owned by Next.
    NextPcHi,
    /// Jolt (J9.4): the program's effective write-address columns, whose bits the
    /// register-selector tree opens on the program slot.
    WriteAddress,

}

/// p~(point) = value, where point lists the polynomial's variables low first:
/// within-cycle (bit/offset) variables, then cycle variables.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    pub poly: Poly,
    pub point: Vec<K>,
    pub value: K,
}

/// A claim on the MLE of u -> prod_t eq(rho_t, a_t(u)) for committed address bits a_t
/// (README 5.0): RA_rho~(point) = value. Discharged by a product tree (stage 9) into Mosaic claims
/// on the bits. Used for E_s / E_a' (Routers) and RA / WA (Twists, Shout).
#[derive(Clone, Debug, PartialEq)]
pub struct EqAddrClaim {
    /// z columns of the address bits a_0 .. a_{d-1}, low bit first.
    pub bits: Vec<usize>,
    /// The address point rho, one coordinate per bit.
    pub rho: Vec<K>,
    /// Cycle point.
    pub point: Vec<K>,
    pub value: K,
}
