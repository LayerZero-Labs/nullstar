//! Linux process peak RSS for the corpus and Reth benchmarks.
use magnetar::{
    pcs::{self, Pcs},
    zkvm::prover::{e2e, inputs::ProverInputs, params::ProgramMode, types::PublicJ},
};
use std::time::{Duration, Instant};

pub fn reset_peak_rss() -> pcs::Result<()> {
    if magnetar::runtime::measure::enabled() {
        return Err("MAGNETAR_MEASURE also resets the process peak RSS".into());
    }
    std::fs::write("/proc/self/clear_refs", "5")?;
    Ok(())
}

pub fn peak_rss() -> pcs::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let kib = status
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))
        .and_then(|s| s.split_whitespace().next())
        .ok_or("VmHWM missing")?;
    Ok(kib.parse::<u64>()? * 1024)
}

/// Keep the verifier's public inputs, release the witness and restart the
/// high-water mark before timing verification in the same process.
pub fn verify_without_witness<B: Pcs>(
    parts: ProverInputs,
    vk: &B::VerifierKey,
    c_t: Option<&[u8]>,
    narg: &[u8],
) -> pcs::Result<(Duration, u64)> {
    drop((
        parts.cpu,
        parts.mplanes,
        parts.tau,
        parts.pair,
        parts.ram_w,
        parts.advice_w,
        parts.program_w,
        parts.slots_w,
    ));
    let lane = parts.mldsa.map(|(public, _)| public);
    // Committed programs only need the compact module descriptors. Drop the
    // code rows before clearing the pool and resetting the verifier peak.
    let modules = parts.table.modules().to_vec();
    let table = (parts.key.mode == ProgramMode::Full).then_some(parts.table);
    magnetar::runtime::pool::clear();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim takes only a padding size and is thread-safe.
    unsafe {
        libc::malloc_trim(0);
    }
    let public = PublicJ {
        circuits: &parts.circuits,
        key: &parts.key,
        params: &parts.params,
        statement: &parts.statement,
        table: table.as_ref(),
        ram: &parts.ram,
        advice: &parts.advice,
        program: &parts.program,
        slots: &parts.slots,
        modules: &modules,
        mldsa: lane.as_ref(),
    };
    reset_peak_rss()?;
    let start = Instant::now();
    e2e::verify_unadmitted::<B>(vk, &public, c_t, narg)?;
    Ok((start.elapsed(), peak_rss()?))
}
