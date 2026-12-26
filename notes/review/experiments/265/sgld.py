"""Stochastic-gradient Langevin dynamics on the population, by its cost in reads of the catalogue.

In coordinates whitened at the mode the posterior is close to N(0, I) and a minibatch of m of N
objects gives a gradient with variance close to N/m, so the stationary variance is about
1 + eps N / (4 m) + eps / 4 and the autocorrelation time about 4 / eps steps. "cv" subtracts the
second-order expansion of the likelihood at the mode, the part the summary route integrates.
"""

import sys
import time

import numpy as np
from binference.engines import MAP
from binference.engines._curvature import fd_hessian

from summary import PopulationModel, SummaryModel, bf, catalogue, fit, quiet

K, sb, N, m = 20, 0.5, int(float(sys.argv[1])), int(float(sys.argv[2]))
rng = np.random.default_rng(4)
L, n = catalogue(K, sb, N, "bimodal", rng)
lk = bf.Likelihoods(L, bf.Bins.linear(0, 1, K), weights=n)
pr = bf.priors.Dirichlet(np.full(K, 20.0))
M = PopulationModel(lk, pr)
mode = quiet(lambda: MAP(M, space="unconstrained").run())
S = SummaryModel(lk, pr).condense(mode.value)
x0 = S.from_value(mode.value)
lam, U = np.linalg.eigh(-fd_hessian(S.log_density_unconstrained_and_grad, x0, h=1e-5))
A = U / np.sqrt(lam)
p = n / N
s0 = L @ mode.value


def grad(z, cv):  # whitened gradient of the log posterior from one minibatch
    x = x0 + A @ z
    c = rng.multinomial(m, p)
    r = c > 0
    c = c[r] * (N / m)
    Lr = L[r]
    eta, cache = M.prior.forward(x)
    v = M._value(eta)
    G = Lr.T @ (c / (Lr @ v))
    if cv:
        d = v - mode.value
        G = G - Lr.T @ (c / s0[r] * (1 - (Lr @ d) / s0[r])) + S.g0 - S.H @ d
    g = v * G
    g -= v * g.sum()
    return A.T @ M.prior.log_prior_and_grad(x, cache, v, g)[1]


z = rng.standard_normal(K - 1)
print(
    "one-batch gradient variance, naive:",
    np.var([grad(0 * z, False) for _ in range(400)], axis=0).mean().round(1),
    " with control variates at a posterior draw:",
    np.mean(
        [
            np.var([grad(q, True) for _ in range(100)], axis=0).mean()
            for q in rng.standard_normal((5, K - 1))
        ]
    ).round(5),
    " N/m =",
    N / m,
)
XR = fit(M, seed=5)[1].x.reshape(-1, K - 1)
ZR = np.linalg.solve(A, (XR - x0).T).T
print(f"NUTS, whitened sd {ZR.std(0).mean():.3f}")
for cv, eps in ((False, 0.1), (False, 0.02), (False, 0.01), (True, 0.1)):
    T = 40_000
    Z = np.empty((T, K - 1))
    z = np.zeros(K - 1)
    t = time.perf_counter()
    for i in range(T):
        z = z + 0.5 * eps * grad(z, cv) + np.sqrt(eps) * rng.standard_normal(K - 1)
        Z[i] = z
        if not np.all(np.isfinite(z)) or abs(z).max() > 1e4:
            Z = Z[:i]
            break
    if len(Z) < T:
        print(f"cv={cv} eps={eps:.2g}: diverged at step {len(Z)}")
        continue
    Z = Z[T // 10 :]
    print(
        f"cv={cv} eps={eps:.2g}: sd over NUTS's {(Z.std(0) / ZR.std(0)).mean():.3f} (predicted {np.sqrt(1 + eps / 4 * (1 + (0 if cv else N / m))):.3f}), steps per independent draw (predicted) {4 / eps:.0f}, reads per independent draw {4 / eps * m / N:.2g}, {time.perf_counter() - t:.0f} s",
        flush=True,
    )
