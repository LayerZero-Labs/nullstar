/// Tables of more bytes than this are written with non-temporal stores on x86-64 (`streamed`):
/// they exceed the last-level cache, so the next pass reads them from memory anyway, and plain
/// stores would first read every line they write (half again the traffic of a fold). Unit tests
/// stream from 1 KiB, so that both paths run.
const STREAM_BYTES: usize = if crate::TEST_SCHEDULES { 1 << 10 } else { 64 << 20 };

/// Whether a table of `len` raw values is written through `streamed` (or with non-temporal
/// stores directly).
#[inline]
pub fn streams(len: usize) -> bool {
    cfg!(zmm) && len * 16 > STREAM_BYTES
}
