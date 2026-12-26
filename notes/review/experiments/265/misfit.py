"""Why demo.py's posterior misses the true population by more than its width: the score of the true
population on 2 x 10^7 new objects, whitened over the directions of the fitted map (the 403
coordinates of the prior). A correct model gives a mean square of about 1.

Rows are cut to 17 x 17 cells as in demo.py or to 25 x 25; objects are drawn from the smooth
population or from one that is flat within each cell, as the model assumes.
"""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.stats import beta

from demo import SD, G, K, load_summary, rows

e = np.linspace(0, 1, G + 1)
p = lambda a, b: np.diff(beta.cdf(e, a, b))
T = (0.6 * np.outer(p(4, 8), p(4, 8)) + 0.4 * np.outer(p(9, 4), p(9, 4))).ravel()
B = 2000


def chunk(args):
    c, M, flat = args
    r = np.random.default_rng([266, c])
    z = np.where(r.random((B, 1)) < 0.6, r.beta(4, 8, (B, 2)), r.beta(9, 4, (B, 2)))
    if flat:
        z = (np.floor(z * G) + r.random((B, 2))) / G
    d, i = rows(z + SD * r.standard_normal((B, 2)), np.full((B, 2), SD), M)
    ptr = np.arange(0, B * M * M + 1, M * M)
    s = sp.csr_array((d, i, ptr), shape=(B, K)) @ T
    return sp.csc_array((d, i, ptr), shape=(K, B)) @ (1 / s)


if __name__ == "__main__":
    S, x = load_summary()
    H, Lk, v = S.H, S.Lk, S.rho0
    C = 10_000
    N = C * B
    J = S.jacobian(x, 1e-5)
    A = Lk @ J / (Lk @ v)[:, None]  # the objects kept as rows add their own curvature
    lam, U = np.linalg.eigh(J.T @ (H @ J) + A.T @ A)
    on = lam > 10  # directions the data determine
    W = J @ (U[:, on] / np.sqrt(lam[on]))
    for M, flat in ((17, False), (25, False), (25, True)) if len(sys.argv) < 2 else ():
        with ProcessPoolExecutor(4) as ex:
            g = sum(ex.map(chunk, [(c, M, flat) for c in range(C)], chunksize=50))
        t = W.T @ (g - N)
        print(
            f"{M} x {M} cells, population {'flat within cells' if flat else 'smooth'}: mean square {np.mean(t**2):.2f} over {on.sum()} directions",
            flush=True,
        )
    # the part of the truth that no map of this prior can follow, to first order at the fit
    Hv = lambda d: H @ d + Lk.T @ ((Lk @ d) / (Lk @ v) ** 2)
    q = np.load("demo.npz")
    d = T - q["mean"]
    HJ = np.column_stack([Hv(c) for c in J.T])
    a = np.linalg.solve(J.T @ HJ + np.eye(J.shape[1]), HJ.T @ d)
    r = d - J @ a
    big = T * N > 1000
    z = lambda u: np.sqrt(np.mean((u / q["sd"])[big] ** 2))
    print(
        f"(mean - truth) / sd over the {big.sum()} cells with over 1000 objects: rms {z(d):.2f}; within the prior's directions {z(J @ a):.2f}, outside them {z(r):.2f}"
    )
