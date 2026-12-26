"""A likelihood summary against the exact fit, for catalogues of 10^4 to 10^8 objects.

Measurements x of a 1-D truth (K bins on [0, 1]) with one Gaussian error are counted in fine
cells, so any N is a table of a few thousand weighted rows and the exact posterior is cheap. The
summary is the second-order expansion of sum_i w_i log(L_i . rho) in rho at a point near the
mode, which one pass over the catalogue gives; the prior stays exact. Rows of
high leverage can be kept exactly.
"""

from __future__ import annotations

import time
import warnings

import binference as bf
import numpy as np
import scipy.stats as st
from binference import _kernels as kern
from binference.model import PopulationModel

FINE = 40  # measurement cells per bin


def population(K, kind):
    e = np.linspace(0, 1, K + 1)
    if kind == "bimodal":  # two peaks and a floor
        c = 0.55 * st.norm.cdf(e, 0.3, 0.08) + 0.40 * st.norm.cdf(e, 0.65, 0.05) + 0.05 * e
    else:  # "steep": 5 decades from the first bin to the last
        c = -np.expm1(-np.log(1e5) * e)
    p = np.diff(c)
    return p / p.sum()


def catalogue(K, sigma_bins, N, kind, rng):
    """Counts of the measurements in fine cells and the bin-averaged likelihood of each cell."""
    s = sigma_bins / K
    pad = int(np.ceil(6 * sigma_bins)) * FINE
    x = (np.arange(-pad, K * FINE + pad + 1)) / (K * FINE)
    e = np.linspace(0, 1, K + 1)
    # p(cell j | bin k), by averaging the cell masses over the bin (Gauss-Legendre)
    u, w = np.polynomial.legendre.leggauss(12)
    P = np.zeros((x.size - 1, K))
    for ui, wi in zip(u, w):
        z = (e[:-1] + e[1:]) / 2 + ui / (2 * K)
        P += 0.5 * wi * np.diff(st.norm.cdf(x[:, None], z, s), axis=0)
    n = rng.multinomial(N, P @ population(K, kind) / (P @ population(K, kind)).sum())
    on = n > 0
    return P[on], n[on]


def case(K, sigma_bins, kind, prior, N, rng):
    """One test case: the rows and counts of ``catalogue``, as likelihoods, and the prior."""
    L, n = catalogue(K, sigma_bins, N, kind, rng)
    pr = {"flat": bf.priors.Dirichlet(1.0), "gp": bf.priors.LogisticGP()}[prior]
    return L, n, bf.Likelihoods(L, bf.Bins.linear(0, 1, K), weights=n), pr


class SummaryModel(PopulationModel):
    """``PopulationModel`` whose likelihood is the exact sum over ``keep`` plus, for the other
    rows, value, gradient and Hessian at ``rho0``."""

    def condense(self, rho0, keep=None, H=None):
        assert self.selection is None, "not written for a selection"
        L, w = self._L, self._w
        keep = np.zeros(self.N, bool) if keep is None else keep
        s = L @ rho0
        r = ~keep
        self.rho0 = rho0
        self.ll0 = float(w[r] @ np.log(s[r]))
        self.g0 = L[r].T @ (w[r] / s[r])
        self.H = (L[r].T * (w[r] / s[r] ** 2)) @ L[r] if H is None else H
        self.Lk, self.wk = L[keep], w[keep]
        return self

    def _ll_and_deta(self, value, S=None):
        d = value - self.rho0
        Hd = self.H @ d.astype(self.H.dtype)
        ll = self.ll0 + d @ (self.g0 - 0.5 * Hd)
        g = value * (self.g0 - Hd)
        if len(self.wk):
            l2, n2, _ = kern.loglike_and_counts(self.Lk, self.wk, value)
            if l2 == -np.inf:
                return l2, np.zeros_like(value)
            ll, g = ll + l2, g + n2
        # the chain rule through the softmax: g sums to W for the exact likelihood alone
        return ll, g - value * g.sum()

    def approx(self, V):  # this model's log-likelihood at each row of V
        d = V - self.rho0
        out = self.ll0 + d @ self.g0 - 0.5 * np.einsum("nk,nk->n", d @ self.H, d)
        return out + (kern.loglike_many(self.Lk, self.wk, V) if len(self.wk) else 0.0)

    def jacobian(self, x, h):  # of the population with respect to x, by central differences
        e = h * np.eye(x.size)
        return np.array([(self.to_value(x + a) - self.to_value(x - a)) / (2 * h) for a in e]).T


def quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def fit(model, n=1000, seed=0, **kw):
    t = time.perf_counter()
    r = quiet(
        lambda: bf.infer(model, method="nuts", n_samples=n, rng=seed, n_jobs=1, check=False, **kw)
    )
    return r.chains.reshape(-1, model.K), r, time.perf_counter() - t


def compare(A, B, w=None):
    """Differences of B's (weighted) posterior from A's, per bin, in units of A's: the shift of
    the mean in sds and the ratio of the sds."""
    w = np.full(len(B), 1 / len(B)) if w is None else w / w.sum()
    m, s = A.mean(0), A.std(0)
    mb = w @ B
    sb = np.sqrt(w @ (B - mb) ** 2)
    return (mb - m) / s, sb / s
