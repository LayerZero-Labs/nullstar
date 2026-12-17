//! The Routers' public 0/1 tensors R(o, h, m, x) (output bit o, kind h, middle variable m: the shift
//! amount s or the offset a, source bit x): their supports, the verifier's evaluations of R~ and the
//! prover's contraction of R(r_o, .).

use nullstar_polynomial::eq::{eq_table, Acc};
use nullstar_transcript::{zero, K};
use jolt_algebra::Accumulator;

pub use nullstar_riscv::route::*;

/// A Router tensor: `sources(o, h, m)` lists the x with R(o, h, m, x) = 1, for h < `kinds` and
/// m < `mids`. The small variables bind h first, then m before x (`x_last`) or x before m.
pub(super) struct Tensor {
    kinds: usize,
    mids: usize,
    /// Variables of (h, m, x).
    pub vars: [usize; 3],
    x_last: bool,
    sources: fn(usize, usize, usize) -> [Option<usize>; 2],
}

/// R_sh(o, h, s, i); small variables (h, s, i).
pub(super) const SHIFT: Tensor = Tensor {
    kinds: SHIFT_KINDS_JOLT,
    mids: 64,
    vars: [3, 6, 6],
    x_last: true,
    sources: |o, h, s| [shift_source(o, h, s), None],
};

/// R_ld(o, x, h, a); small variables (h, x, a).
pub(super) const LOAD: Tensor = Tensor {
    kinds: LOAD_KINDS,
    mids: 8,
    vars: [3, 3, 6],
    x_last: false,
    sources: |o, h, a| [load_source(o, h, a), None],
};

/// R_st(o, x, h, a), x < 128 (x_6 = 0: old word, x_6 = 1: store source); small variables (h, x, a).
pub(super) const STORE: Tensor = Tensor {
    kinds: STORE_KINDS,
    mids: 8,
    vars: [2, 3, 7],
    x_last: false,
    sources: |o, h, a| match store_sources(o, h, a) {
        Some([old, src]) => [Some(old), Some(src)],
        None => [None, None],
    },
};

impl Tensor {
    /// The small variables.
    pub fn small_vars(&self) -> usize {
        self.vars.iter().sum()
    }

    /// The binding-order index of (h, m, x).
    #[inline]
    pub fn index(&self, h: usize, m: usize, x: usize) -> usize {
        let [vh, vm, vx] = self.vars;
        if self.x_last {
            h | m << vh | x << (vh + vm)
        } else {
            h | x << vh | m << (vh + vx)
        }
    }

    /// The small point's (eta, mu, xi) parts: the coordinates of h, m and x.
    pub fn split<'a>(&self, small: &'a [K]) -> (&'a [K], &'a [K], &'a [K]) {
        let [vh, vm, vx] = self.vars;
        assert_eq!(small.len(), vh + vm + vx, "Router small point");
        let (eta, rest) = small.split_at(vh);
        if self.x_last {
            let (mu, xi) = rest.split_at(vm);
            (eta, mu, xi)
        } else {
            let (xi, mu) = rest.split_at(vx);
            (eta, mu, xi)
        }
    }

    fn support(&self, mut f: impl FnMut(usize, usize, usize, usize)) {
        for h in 0..self.kinds {
            for m in 0..self.mids {
                for o in 0..64 {
                    for x in (self.sources)(o, h, m).into_iter().flatten() {
                        f(o, h, m, x);
                    }
                }
            }
        }
    }

    /// Verifier: R~(r_o, eta, mu, xi) in O(|support|), summed per kind and middle value.
    pub fn mle(&self, r_o: &[K], eta: &[K], mu: &[K], xi: &[K]) -> K {
        assert_eq!((r_o.len(), [eta.len(), mu.len(), xi.len()]), (6, self.vars), "Router tensor point arity");
        let (eo, eh, em, ex) = (eq_table(r_o), eq_table(eta), eq_table(mu), eq_table(xi));
        let mut total = Acc::default();
        for (h, &e_h) in eh.iter().enumerate().take(self.kinds) {
            let mut by_kind = Acc::default();
            for (m, &e_m) in em.iter().enumerate().take(self.mids) {
                let mut inner = Acc::default();
                for (o, &e_o) in eo.iter().enumerate() {
                    for x in (self.sources)(o, h, m).into_iter().flatten() {
                        inner.fmadd(e_o, ex[x]);
                    }
                }
                by_kind.fmadd(e_m, inner.reduce());
            }
            total.fmadd(e_h, by_kind.reduce());
        }
        total.reduce()
    }

    /// Prover: R(r_o, .) contracted over o as a dense table in binding order (low variable first).
    pub fn contract(&self, r_o: &[K]) -> Vec<K> {
        let eo = eq_table(r_o);
        let mut t = vec![zero(); 1 << self.small_vars()];
        self.support(|o, h, m, x| t[self.index(h, m, x)] += eo[o]);
        t
    }
}

/// Verifier: R~_sh(r_o, eta, sigma, iota).
pub fn shift_mle(r_o: &[K], eta: &[K], sigma: &[K], iota: &[K]) -> K {
    SHIFT.mle(r_o, eta, sigma, iota)
}

/// Verifier: R~_ld(r_o, xi, eta, alpha).
pub fn load_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    LOAD.mle(r_o, eta, alpha, xi)
}

/// Verifier: R~_st(r_o, xi, eta, alpha); xi has 7 coordinates (x_6 = 0: old word, x_6 = 1: store source).
pub fn store_mle(r_o: &[K], xi: &[K], eta: &[K], alpha: &[K]) -> K {
    STORE.mle(r_o, eta, alpha, xi)
}
