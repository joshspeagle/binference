"""Gibbs that redraws a random share q of the labels per draw of the population: exact, but no
cheaper per object read. N = 5000, K = 10, errors half a bin wide, Dirichlet(1)."""

import numpy as np
from binference.diagnostics import ess as ess_bulk

from summary import catalogue, kern

K, N = 10, 5000
rng = np.random.default_rng(0)
L, n = catalogue(K, 0.5, N, "bimodal", rng)
L = np.repeat(L, n, axis=0)
L = L / L.max(1, keepdims=True)
for q in (1.0, 0.1, 0.02):
    m = int(q * N)
    T = int(6000 / q)
    burn = T // 6
    draws = np.empty((4, T - burn, K))
    for c in range(4):
        rho = np.full(K, 1 / K)
        lab = kern._sample_labels_dense(L, rho, rng)
        cnt = np.bincount(lab, minlength=K)
        for t in range(T):
            i = rng.integers(0, N, m) if q < 1 else slice(None)
            if q < 1:
                i = np.unique(i)
            new = kern._sample_labels_dense(L[i], rho, rng)
            cnt = cnt + np.bincount(new, minlength=K) - np.bincount(lab[i], minlength=K)
            lab[i] = new
            rho = rng.dirichlet(1.0 + cnt)
            if t >= burn:
                draws[c, t - burn] = rho
    e = np.array([ess_bulk(draws[:, :, k]) for k in range(K)])
    print(
        f"q={q}: reads per effective draw of the slowest bin {4 * (T - burn) * q / e.min():.0f}; posterior mean of bin 3 {draws[:, :, 3].mean():.4f} sd {draws[:, :, 3].std():.4f}",
        flush=True,
    )
