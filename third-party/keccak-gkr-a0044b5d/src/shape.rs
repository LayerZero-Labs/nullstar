use crate::{
    error::ShapeError,
    keccak::{LOCAL_VARS, ROUNDS, STATE_SLOTS},
};

const SEGMENTS_BY_DEPTH: [usize; ROUNDS + 1] = {
    let mut segments = [0; ROUNDS + 1];
    let mut depth = 1;
    while depth <= ROUNDS {
        if ROUNDS.is_multiple_of(depth) {
            segments[depth] = ROUNDS / depth;
        }
        depth += 1;
    }
    segments
};

/// Validated batch and segmentation of the 24 Keccak rounds.
/// The binary commitment table is `Q(instance, slot, bit)`, with LSB-first
/// coordinates and `slot = 32 * segment + lane`. Protocol admission does not
/// depend on the host's pointer width or available memory.
/// Unused lane slots 25–31 and padded segments must be zero; the enclosing
/// commitment layer enforces this layout requirement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// `log2` of the number of instances, at least 9.
    pub(crate) n_log: usize,
    /// Rounds between two committed states. Divides 24.
    pub(crate) depth: usize,
    segments: usize,
}

impl Shape {
    /// Smallest batch dimension (512 permutations, or 64 eight-permutation records).
    pub const MIN_LOG_INSTANCES: usize = 9;
    /// Largest supported batch dimension, independent of the verifier's pointer width.
    pub const MAX_LOG_INSTANCES: usize = 32;

    /// Validate a batch dimension and a nonzero divisor of 24 rounds.
    ///
    /// # Errors
    /// Returns [`ShapeError`] for a dimension outside [`Self::MIN_LOG_INSTANCES`]..=[`Self::MAX_LOG_INSTANCES`] or an invalid depth.
    pub fn new(log_instances: usize, depth: usize) -> Result<Self, ShapeError> {
        if !(Self::MIN_LOG_INSTANCES..=Self::MAX_LOG_INSTANCES).contains(&log_instances) {
            return Err(ShapeError::LogInstances);
        }
        let segments = SEGMENTS_BY_DEPTH
            .get(depth)
            .copied()
            .filter(|&count| count > 0)
            .ok_or(ShapeError::Depth)?;
        Ok(Self {
            n_log: log_instances,
            depth,
            segments,
        })
    }

    /// The base-two logarithm of the padded instance count.
    #[must_use]
    pub fn n_log(&self) -> usize {
        self.n_log
    }
    /// Rounds per segment.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }
    /// Padded number of permutation instances.
    #[must_use]
    pub fn n(&self) -> usize {
        1 << self.n_log
    }
    #[cfg(feature = "prover")]
    pub(crate) fn n_blocks(&self) -> usize {
        self.n().div_ceil(512)
    }
    /// Number of round segments.
    #[must_use]
    pub fn segments(&self) -> usize {
        self.segments
    }
    pub(crate) fn seg_log(&self) -> usize {
        self.segments().next_power_of_two().ilog2() as usize
    }
    /// Variables of a pack index: the instance index without its low four bits.
    pub(crate) fn pack_vars(&self) -> usize {
        self.n_log - 4
    }
    /// Variables the layer sumcheck binds: a pack, then a segment.
    #[must_use]
    pub fn y_vars(&self) -> usize {
        self.pack_vars() + self.seg_log()
    }
    /// The pack, segment and position rounds of one layer.
    #[must_use]
    pub fn layer_rounds(&self) -> usize {
        self.y_vars() + LOCAL_VARS
    }
    /// Committed lanes per instance: the state each segment starts from.
    pub(crate) fn slots(&self) -> usize {
        STATE_SLOTS * self.segments()
    }
    /// Number of slot coordinates, including padded segments.
    #[must_use]
    pub fn slot_log(&self) -> usize {
        self.slots().next_power_of_two().ilog2() as usize
    }
    /// Number of coordinates of the packed word table.
    #[must_use]
    pub fn stack_log(&self) -> usize {
        self.n_log + self.slot_log()
    }
    /// Exact number of field elements in a complete reduction proof.
    #[must_use]
    pub fn proof_len(&self) -> usize {
        self.proof_len_with_ticks(0)
    }

    /// Field count with the indicated layers' rounds carried by a shared sumcheck.
    #[must_use]
    pub fn proof_len_with_ticks(&self, ticked: u32) -> usize {
        let middle = if self.segments() > 1 {
            2 + 2 * self.slot_log()
        } else {
            0
        };
        let ticked = (ticked & ((1 << self.depth) - 1)).count_ones() as usize;
        let layers = self.depth * self.layer_len() - ticked * self.layer_message_count();
        layers + middle + 2 * (4 + self.slot_log()) + 64
    }
    /// The number of ticked layers when `ticked` selects a top run of this shape's layers.
    #[must_use]
    pub fn ticked_layers(&self, ticked: u32) -> Option<usize> {
        let all_layers = (1u32 << self.depth) - 1;
        let standalone = all_layers & !ticked;
        (ticked & !all_layers == 0 && standalone & standalone.wrapping_add(1) == 0)
            .then(|| ticked.count_ones() as usize)
    }
    pub(crate) fn layer_len(&self) -> usize {
        47 + self.layer_message_count() + 3
    }

    fn layer_message_count(&self) -> usize {
        2 * self.y_vars() + 3 * LOCAL_VARS
    }
    /// The round at the end of segment `segment` after `step` backwards layers.
    #[cfg(feature = "prover")]
    pub(crate) fn round(&self, segment: usize, step: usize) -> usize {
        self.depth * (segment + 1) - step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_is_bounded_and_platform_independent() {
        // These are protocol admission bounds, not tunable implementation limits.
        assert!(Shape::new(8, 12).is_err());
        assert!(Shape::new(9, 12).is_ok());
        assert!(Shape::new(32, 12).is_ok());
        assert!(Shape::new(33, 12).is_err());
        for depth in [1, 2, 3, 4, 6, 8, 12, 24] {
            for log in Shape::MIN_LOG_INSTANCES..=Shape::MAX_LOG_INSTANCES {
                let shape = Shape::new(log, depth).unwrap();
                assert_eq!(shape.n_log(), log);
                assert_eq!(shape.depth(), depth);
                assert_eq!(shape.segments(), ROUNDS / depth);
            }
            for log in [
                0,
                3,
                Shape::MIN_LOG_INSTANCES - 1,
                Shape::MAX_LOG_INSTANCES + 1,
                usize::MAX,
            ] {
                assert_eq!(Shape::new(log, depth), Err(ShapeError::LogInstances));
            }
        }
        for depth in (0..=ROUNDS + 1).chain([usize::MAX]) {
            if ROUNDS.checked_rem(depth) != Some(0) {
                assert_eq!(Shape::new(9, depth), Err(ShapeError::Depth));
            }
        }
    }
}
