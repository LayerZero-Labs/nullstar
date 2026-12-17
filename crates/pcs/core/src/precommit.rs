use super::*;

/// Commits a precommitted slot (the program at key generation, trusted advice by its provider) and returns the
/// precommitment and its canonical encoding. The commitment depends only on slot-local data (J10.3: the
/// backend's protocol and profile, its setup, the slot's role and certified row), never on the
/// trace's row or the rest of the layout: it is made under the one-slot layout of `spec` alone, so one C_P serves
/// every n and every trusted-advice choice. `carriers` fill the slot's committed size (the logical bits, zero above
/// them: J10.4's padding). Frozen by the J4 skeleton.
pub fn precommit<B: Pcs>(
    spec: &SlotSpec,
    carriers: &[u128],
    env: &KeyEnv,
) -> PcsResult<(Precommitment<B>, Vec<u8>)> {
    // On the prover's rayon pool ([`nullstar_runtime::workers`]): the slot's key and commitment.
    nullstar_runtime::workers::install("prover::slots::precommit", || {
        if spec.lifetime == Lifetime::Proof {
            return Err(PcsError::NotAdmitted(format!("slot {} is committed in the proof, not before it", spec.id.0)));
        }
        // The spec first, as given (`Layout::new` bounds its log; the backend's `params` refuses what it does not
        // admit, a length-aware slot included), then the carriers against it.
        let layout = Layout::new(vec![*spec])?;
        if carriers.len() as u64 != 1u64 << spec.log_carriers {
            return Err(PcsError::Witness(format!("{} carriers for a slot of 2^{}", carriers.len(), spec.log_carriers)));
        }
        let params = B::params(&layout)?;
        let key = B::prover_key(&params, env)?;
        let (commitment, data) = B::commit(&key, SlotInput::new(spec.id, Carriers::Borrowed(carriers)))?;
        let encoding = B::encode(&commitment)?;
        Ok((Precommitment { slot: spec.id, commitment, data }, encoding))
    })
}

/// A precommitment made once and issued to many proofs. Each proof consumes the precommitment it is given (the
/// opening moves its data), so the cache keeps one and hands out copies ([`PrecommitmentCache::issue`]); with binary
/// WHIR a copy shares the codeword and the tree, so no proof encodes or hashes the slot again. The slot is kept
/// resident between proofs (the key's default residency).
///
/// Under WHIR's per-role set (`pcs::hash::PerRoleHash`) the
/// precommitted slots are at rate 1/16, under the default rate-1/4 set at rate 1/4. At rate 1/16 their codewords are 4
/// times rate 1/4's, so a prover that runs [`precommit`] again for every proof pays that encode and hash each time; the
/// per-proof saving of the smaller openings comes with the cache: commit once, then [`PrecommitmentCache::issue`] per
/// proof.
pub struct PrecommitmentCache<B: ReusablePrecommitment>
where
    B::Commitment: Clone,
    B::ProverData: Clone,
{
    pre: Precommitment<B>,
    encoding: Vec<u8>,
}

impl<B: ReusablePrecommitment> PrecommitmentCache<B>
where
    B::Commitment: Clone,
    B::ProverData: Clone,
{
    /// Commits the slot once ([`precommit`]).
    pub fn new(spec: &SlotSpec, carriers: &[u128], env: &KeyEnv) -> PcsResult<Self> {
        let (pre, encoding) = precommit::<B>(spec, carriers, env)?;
        Self::kept(pre, encoding)
    }

    /// Keeps a precommitment already made (by [`precommit`], or a program key's), with its encoding. Refused when its
    /// prover data cannot be shared ([`ReusablePrecommitment::issuable`]: a released WHIR slot).
    pub fn keep(pre: Precommitment<B>) -> PcsResult<Self> {
        let encoding = B::encode(&pre.commitment)?;
        Self::kept(pre, encoding)
    }

    fn kept(pre: Precommitment<B>, encoding: Vec<u8>) -> PcsResult<Self> {
        if !B::issuable(&pre.data) {
            return Err(PcsError::Witness(format!("slot {}: this precommitment's data cannot be shared by several proofs", pre.slot.0)));
        }
        Ok(PrecommitmentCache { pre, encoding })
    }

    /// The precommitment's canonical encoding (what the statement or the program key carries).
    pub fn encoding(&self) -> &[u8] {
        &self.encoding
    }

    /// The commitment itself.
    pub fn commitment(&self) -> &B::Commitment {
        &self.pre.commitment
    }

    /// A precommitment for one more proof.
    pub fn issue(&self) -> Precommitment<B> {
        self.pre.clone()
    }
}
