use nullstar_transcript::{TestRng, jt, Result};
pub const STATEMENT: &[u8] = b"magnetar/jolt/testkit";

/// Runs `prove` on a fresh Jolt prover transcript, then `verify` on a verifier transcript over the prover's NARG,
/// requiring exact EOF after `verify`. Returns both results and the NARG.
pub fn prove_verify<A, B>(
    prove: impl FnOnce(&mut jt::P<jt::ProverState>) -> Result<A>,
    verify: impl FnOnce(&mut jt::V<jt::VerifierState<'_>>) -> Result<B>,
) -> (Result<A>, Result<B>, Vec<u8>) {
    let mut p = jt::prover(STATEMENT);
    let proved = prove(&mut p);
    let narg = p.narg().to_vec();
    let verified = verify_narg(&narg, verify);
    (proved, verified, narg)
}

/// Verifies a NARG (for example a forged one) with `verify`, requiring exact EOF.
pub fn verify_narg<B>(narg: &[u8], verify: impl FnOnce(&mut jt::V<jt::VerifierState<'_>>) -> Result<B>) -> Result<B> {
    let mut v = jt::verifier(STATEMENT, narg);
    let out = verify(&mut v)?;
    v.finish()?;
    Ok(out)
}

/// The NARG with bit `bit` of byte `at` flipped.
pub fn flip(narg: &[u8], at: usize, bit: u8) -> Vec<u8> {
    let mut v = narg.to_vec();
    v[at] ^= 1 << (bit & 7);
    v
}

/// A deterministic generator for synthetic inputs.
pub fn rng(seed: u64) -> TestRng {
    TestRng(seed)
}
