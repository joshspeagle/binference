"""The whole route of the design against exact NUTS, on summary_run.py's cases: start from a random
subset's mode, repeat passes with the one-pass leverage and an H from sampled objects until the
mode settles, then sample the summary and check it with 64 draws."""

import sys

import numpy as np

from summary import PopulationModel, SummaryModel, bf, case, compare, fit, kern, quiet

KEEP, DENSE = 1e-3, 2e4  # as in demo.py, with a higher threshold


def mode(model, init=None):
    return quiet(
        lambda: bf.infer(model, method="map", space="unconstrained", init=init, check=False)
    ).value


if __name__ == "__main__":
    K, sb, kind, prior = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
    N = int(float(sys.argv[5]))
    L, n, lk, pr = case(K, sb, kind, prior, N, np.random.default_rng([1, K, N]))
    exact = PopulationModel(lk, pr)
    A, _, _ = fit(exact, seed=1)
    rng = np.random.default_rng([9, K, N])
    n0 = max(N // 100, 2000)
    m = rng.multivariate_hypergeometric(n, n0, method="marginals")
    v = mode(PopulationModel(bf.Likelihoods(L[m > 0], lk.bins, weights=m[m > 0]), pr))
    S = SummaryModel(lk, pr)
    for passes in range(1, 9):
        s = L @ v
        h = (L**2 @ v) / (N * s**2)
        p = np.minimum(1.0, DENSE * h)
        drawn = rng.binomial(n, p) * (h <= KEEP)  # the objects of a row are drawn one by one
        Q = L * (np.sqrt(drawn / p) / s)[:, None]
        S.condense(v, h > KEEP, H=Q.T @ Q)
        new = mode(S, v)
        J = S.H + (S.Lk.T * (S.wk / (S.Lk @ v) ** 2)) @ S.Lk
        move, v = np.sqrt((new - v) @ J @ (new - v)), new
        if move < 1:
            break
    B, _, _ = fit(S, seed=3)
    V = B[:: len(B) // 64][:64]
    lr = kern.loglike_many(exact._L, exact._w, V) - S.approx(V)
    d, r = compare(A, B)
    d0, r0 = compare(A, fit(exact, seed=2)[0])
    print(
        f"K={K} s={sb} {kind} {prior} N={N:.0e}: {passes} passes from a subset of {n0}, "
        f"kept {int(n[h > KEEP].sum())}, drawn {drawn.sum()}; shift max {abs(d).max():.3f} "
        f"sd-ratio {r.min():.3f}-{r.max():.3f}; sd(exact - summary) {lr.std():.3f}; "
        f"two exact runs {abs(d0).max():.3f} {r0.min():.3f}-{r0.max():.3f}"
    )
