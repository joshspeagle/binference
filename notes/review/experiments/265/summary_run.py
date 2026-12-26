import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from binference import diagnostics as diag

from summary import (
    PopulationModel,
    SummaryModel,
    bf,
    case,
    compare,
    fit,
    kern,
    quiet,
)

K, sb, kind, prior = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
if __name__ == "__main__":
    for N in [int(float(a)) for a in sys.argv[5:]]:
        L, n, lk, pr = case(K, sb, kind, prior, N, np.random.default_rng([1, K, N]))
        exact = PopulationModel(lk, pr)
        A, _, ta = fit(exact, seed=1)
        d0, r0 = compare(A, fit(exact, seed=2)[0])
        mode = quiet(
            lambda: bf.infer(exact, method="map", space="unconstrained", check=False)
        ).value
        S = SummaryModel(lk, pr)
        # leverage of a weighted row at the mode, from the curvature in the unconstrained space:
        # here from the exact posterior covariance (what a Laplace step would give)
        C = np.cov(A.T)
        u2 = np.einsum("ik,ik->i", L @ C, L) / (L @ mode) ** 2
        for tau in (np.inf, 1e-2, 1e-3):
            keep = u2 > tau
            if np.isfinite(tau) and not keep.any():
                continue
            S.condense(mode, keep)
            B, _, tb = fit(S, seed=3)
            V = B[::4]
            lr = kern.loglike_many(exact._L, exact._w, V) - S.approx(V)
            lw, khat = diag.psis(lr)
            w = np.exp(lw - lw.max())
            d, r = compare(A, B)
            d2, r2_ = compare(A, V, w)
            print(
                f"K={K} s={sb} {kind} {prior} N={N:.0e} tau={tau:g} kept {int(n[keep].sum())} objects | "
                f"shift max {abs(d).max():.3f} sd-ratio {r.min():.3f}-{r.max():.3f} | corrected {abs(d2).max():.3f} {r2_.min():.3f}-{r2_.max():.3f} "
                f"| two exact runs {abs(d0).max():.3f} {r0.min():.3f}-{r0.max():.3f} | sd(log ratio) {lr.std():.3f} k-hat {khat:.2f} ESS share {diag.importance_ess(w) / len(w):.2f} | t {ta:.0f}s {tb:.0f}s",
                flush=True,
            )
