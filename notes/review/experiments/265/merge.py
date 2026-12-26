"""Merging near-identical objects before the likelihoods are built: rows left and error made.

Objects are (x, sigma) with sigma spread by 0.2 dex about one bin width (K = 50 bins, a two-peaked
population on a floor). They are merged on a grid of spacing `a` in x / sigma and in log sigma, as
one weighted row at the mean x and mean log sigma of each cell ("mean"), at the cell's centre
("centre"), or shared between the four nearest nodes ("linear"). The error is the shift of the
maximum-likelihood population it causes, in posterior sds: C dg / sqrt(diag C), with dg the change
of the likelihood's gradient at the truth and C the inverse curvature on the simplex.
"""

import sys

import numpy as np
from scipy import linalg
from scipy.special import ndtr

from summary import population

K = 50
E = np.linspace(0, 1, K + 1)
RHO = population(K, "bimodal")


def draw(n, rng):
    k = rng.choice(K, n, p=RHO)
    s = 10 ** rng.normal(0, 0.2, n) / K
    return (k + rng.random(n)) / K + s * rng.standard_normal(n), s


def sums(x, s, w, curv=False):  # gradient (and curvature) of sum w log(L . rho) at RHO, by blocks
    g, J = np.zeros(K), np.zeros((K, K))
    for i in range(0, x.size, 50_000):
        sl = slice(i, i + 50_000)
        L = np.maximum(np.diff(ndtr((E - x[sl, None]) / s[sl, None])), 1e-300)
        t = 1 / (L @ RHO)
        g += (w[sl] * t) @ L
        if curv:
            R = L * (np.sqrt(w[sl]) * t)[:, None]
            J += R.T @ R
    return (g, J) if curv else g


def shift(J, dg):  # of the fit, in posterior sds, by a change dg of the gradient; J: curvature
    H = linalg.null_space(np.ones((1, len(J))))
    C = H @ np.linalg.inv(H.T @ J @ H) @ H.T
    return C @ dg / np.sqrt(np.diag(C))


def merge(x, s, a, how):
    y = np.log(s) / a
    j = np.floor(y)
    if how == "linear":
        # nodes at integer j; x nodes at multiples of a * sigma_j, for each of the two sigmas
        out = []
        for dj in (0, 1):
            wj = 1 - abs(y - (j + dj))
            sn = np.exp((j + dj) * a)
            v = x / (sn * a)
            i = np.floor(v)
            for di in (0, 1):
                out.append((j + dj, i + di, wj * (1 - abs(v - i - di))))
        jj, ii, ww = (np.concatenate(c) for c in zip(*out))
        key, inv = np.unique(jj * 2**32 + ii, return_inverse=True)
        w = np.bincount(inv, ww)
        jn = np.round(key / 2**32)
        sn = np.exp(jn * a)
        return (key - jn * 2**32) * sn * a, sn, w
    i = np.floor(x / (np.exp((j + 0.5) * a) * a))
    key, inv = np.unique(j * 2**32 + i, return_inverse=True)
    w = np.bincount(inv).astype(float)
    if how == "mean":
        return np.bincount(inv, x) / w, np.exp(np.bincount(inv, np.log(s)) / w), w
    jn = np.round(key / 2**32)
    sn = np.exp((jn + 0.5) * a)
    return (key - jn * 2**32 + 0.5) * sn * a, sn, w


if __name__ == "__main__":
    for N in [int(float(a)) for a in sys.argv[1:]]:
        x, s = draw(N, np.random.default_rng(N))
        g, J = sums(x, s, np.ones(N), True)
        for a in (1.0, 0.5, 0.25, 0.125, 0.0625):
            line = f"N={N:.0e} a={a:<6g}"
            for how in ("centre", "mean", "linear"):
                xm, sm, w = merge(x, s, a, how)
                z = shift(J, sums(xm, sm, w) - g)
                line += f" | {how} {len(w):7d} rows, shift max {abs(z).max():7.3f} rms {np.sqrt(np.mean(z**2)):7.3f}"
            print(line, flush=True)
