use sha3::Digest;

/// The digest hash of `bytes`.
pub fn digest_bytes(bytes: &[u8]) -> [u8; 32] {
    jolt_transcript::DigestHasher::digest(bytes).into()
}

/// The digest of `tag` followed by `parts`, each framed as a u64 LE length and its bytes.
pub fn digest_framed(tag: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = jolt_transcript::DigestHasher::new();
    for part in std::iter::once(tag).chain(parts.iter().copied()) {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher.finalize().into()
}
