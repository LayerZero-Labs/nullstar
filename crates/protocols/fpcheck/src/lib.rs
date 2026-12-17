pub mod fpcheck;
pub use fpcheck::*;
#[cfg(test)]
mod tests {
    use nullstar_transcript::{sites::*, VerifierTr, Labeled, K};

    /// The census's round message is the one the implemented verifier reads: fpcheck's design A (constraint degree 2,
    /// rounds of degree 3 with eq) recorded on a transcript of zeros reads 3 words before each round draw (c0, c2, c3;
    /// `compressed_eval` recovers c1), which `round_words` gives for its degree-3 F_p site. The census took 4 (the
    /// full polynomial), so a live recording of the M block would have failed the comparison its replay passed.
    #[test]
    fn round_words_are_what_the_fpcheck_verifier_reads() {
        struct Zeros;
        impl VerifierTr for Zeros {
            fn recv(&mut self, n: usize) -> nullstar_transcript::Result<Vec<K>> {
                Ok(vec![K::from_raw(0); n])
            }
            fn challenge(&mut self) -> K {
                K::from_raw(5)
            }
            fn check_grind(&mut self, _: u32) -> nullstar_transcript::Result<()> {
                Ok(())
            }
        }
        impl Labeled for Zeros {
            fn label(&mut self, _: &[u8]) {}
        }
        let log_n = 4;
        let mut tr = Recorder::new(Zeros);
        let _ = crate::verify(&mut tr, log_n);
        let (_, draws) = tr.into_parts();
        let round = Site {
            index: 0,
            stage: "M product: fpcheck".into(),
            role: "rounds".into(),
            field: Field::Fp,
            kind: "site".into(),
            elements: 1,
            multiplicity: log_n,
            loss: 3,
            degree: Some(3),
            round_message_words: None,
            grind_bits: 2,
            fresh: true,
            transcript: Transcript::Main,
            message_words: None,
            runs: [0, 0],
        };
        let rounds: Vec<usize> = draws[1..=log_n].iter().map(|d| d.received).collect();
        assert_eq!(rounds, vec![round_words(&round).unwrap(); log_n]);
        assert!(draws[1..=log_n].iter().all(|d| d.field == Field::Fp && d.elements == 1));
    }
}
