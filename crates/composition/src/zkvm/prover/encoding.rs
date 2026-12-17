//! The proof starts with the enabled sections in wire order, followed by the main transcript.
//! Wire order is independent of the order in which lane workers finish.

use super::{
    frontend::{LaneNargs, LaneSections},
    plan::Lanes,
};
use nullstar_pcs::{MainSizes, Result};

/// Section sizes include the length header. A missing section occupies zero bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub m_lane: usize,
    pub trees_m_lane: usize,
    pub keccak_lane: usize,
    pub mldsa_lane: usize,
    pub commitment: usize,
    pub frontend: usize,
    pub opening: usize,
}

impl Sizes {
    pub fn lanes(&self) -> usize {
        self.m_lane + self.trees_m_lane + self.keccak_lane + self.mldsa_lane
    }
}

impl Lanes {
    // Visit each section once in the same order for encoding and decoding.
    fn sections(self) -> impl Iterator<Item = Section> {
        use Section::*;
        [
            (M, self.multiplication),
            (TreesM, self.multiplication),
            (Keccak, self.keccak),
            (MlDsa, self.mldsa),
        ]
        .into_iter()
        .filter_map(|(section, active)| active.then_some(section))
    }

    pub(super) fn frame(
        self,
        lanes: LaneNargs,
        main: Vec<u8>,
        sizes: MainSizes,
    ) -> Result<(Vec<u8>, Sizes)> {
        let mut sizes = Sizes {
            commitment: sizes.commitment,
            frontend: sizes.frontend,
            opening: sizes.opening,
            ..Default::default()
        };
        lanes
            .sections()
            .check(self)
            .map_err(|e| format!("prover lane sections: {e:?}"))?;
        if self == Self::default() {
            return Ok((main, sizes));
        }
        let mut parts = lanes.sections();
        let len = self
            .sections()
            .map(|s| s.bytes(&mut parts).unwrap().len() + 8)
            .sum::<usize>();
        let mut proof = Vec::with_capacity(len + main.len());
        for s in self.sections() {
            let bytes = s.bytes(&mut parts).unwrap();
            proof.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            proof.extend_from_slice(bytes);
            *s.size(&mut sizes) = bytes.len() + 8;
        }
        proof.extend_from_slice(&main);
        Ok((proof, sizes))
    }

    pub(super) fn split(self, mut proof: &[u8]) -> Result<(LaneSections<'_>, &[u8])> {
        let mut sections = LaneSections::default();
        for s in self.sections() {
            let (bytes, rest) = section(proof, s.errors())?;
            *s.bytes(&mut sections) = Some(bytes);
            proof = rest;
        }
        Ok((sections, proof))
    }
}

#[derive(Clone, Copy)]
enum Section {
    M,
    TreesM,
    Keccak,
    MlDsa,
}

impl Section {
    fn bytes<'a, 'b>(self, parts: &'a mut LaneSections<'b>) -> &'a mut Option<&'b [u8]> {
        match self {
            Self::M => &mut parts.m,
            Self::TreesM => &mut parts.trees_m,
            Self::Keccak => &mut parts.keccak,
            Self::MlDsa => &mut parts.mldsa,
        }
    }
    fn size(self, sizes: &mut Sizes) -> &mut usize {
        match self {
            Self::M => &mut sizes.m_lane,
            Self::TreesM => &mut sizes.trees_m_lane,
            Self::Keccak => &mut sizes.keccak_lane,
            Self::MlDsa => &mut sizes.mldsa_lane,
        }
    }
    fn errors(self) -> [&'static str; 3] {
        match self {
            Self::M => [
                "a proof shorter than its M lane header",
                "an M lane length above usize",
                "an M lane length beyond the proof",
            ],
            Self::TreesM => [
                "a proof shorter than its Trees M lane header",
                "a Trees M lane length above usize",
                "a Trees M lane length beyond the proof",
            ],
            Self::Keccak => [
                "short Keccak lane header",
                "Keccak lane length above usize",
                "Keccak lane length beyond the proof",
            ],
            Self::MlDsa => [
                "a proof shorter than its ML-DSA lane header",
                "an ML-DSA lane length above usize",
                "an ML-DSA lane length beyond the proof",
            ],
        }
    }
}

/// A lane section at the start of `proof`: an 8-byte u64 LE length that must fit the rest, then that many bytes.
/// Returns the section and the rest; `errors` name the lane in the three refusals (short header, above usize, beyond
/// the proof).
fn section<'a>(proof: &'a [u8], errors: [&'static str; 3]) -> Result<(&'a [u8], &'a [u8])> {
    let (head, rest) = proof.split_first_chunk::<8>().ok_or(errors[0])?;
    let len = usize::try_from(u64::from_le_bytes(*head)).map_err(|_| errors[1])?;
    if len > rest.len() {
        return Err(errors[2].into());
    }
    Ok(rest.split_at(len))
}

impl LaneSections<'_> {
    pub(super) fn check(&self, plan: Lanes) -> nullstar_transcript::Result<()> {
        use nullstar_transcript::Error;
        if self.m.is_some() != plan.multiplication {
            return Err(Error::Decode("an M lane section exactly with an M table"));
        }
        if self.trees_m.is_some() != plan.multiplication {
            return Err(Error::Decode(
                "a Trees M lane section exactly with an M table",
            ));
        }
        if self.mldsa.is_some() != plan.mldsa {
            return Err(Error::Decode(
                "an ML-DSA lane section exactly with the ML-DSA lane",
            ));
        }
        if self.keccak.is_some() != plan.keccak {
            return Err(Error::Decode(
                "a Keccak lane section exactly with a compact Keccak table",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_lane_combination_has_exact_offsets() {
        for bits in 0..8 {
            let plan = Lanes {
                multiplication: bits & 1 != 0,
                keccak: bits & 2 != 0,
                mldsa: bits & 4 != 0,
            };
            let data = LaneNargs {
                m: plan.multiplication.then(|| vec![1]),
                trees_m: plan.multiplication.then(|| vec![2, 2]),
                keccak: plan.keccak.then(|| vec![3; 3]),
                mldsa: plan.mldsa.then(|| vec![4; 4]),
            };
            let (proof, sizes) = plan
                .frame(data.clone(), vec![5], MainSizes::default())
                .unwrap();
            assert_eq!(sizes.lanes(), proof.len() - 1);
            assert_eq!(sizes.mldsa_lane, if plan.mldsa { 12 } else { 0 });
            assert_eq!(plan.split(&proof).unwrap(), (data.sections(), &[5][..]));
            for cut in 0..sizes.lanes() {
                assert!(plan.split(&proof[..cut]).is_err());
            }
        }
    }
}
