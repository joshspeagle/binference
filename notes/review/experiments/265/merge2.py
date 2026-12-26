"""merge.py's "mean" rule at N = 10^8 in one dimension, and in two dimensions (a 20 x 20 grid) with
one or two error scales per object: rows left, and the shift of the fit in posterior sds."""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import ndtr

import merge as m1

G = 20
E = np.linspace(0, 1, G + 1)
B = 10**6


def one_d(c):  # a chunk's exact gradient and its cell sums (count, x, log sigma) for each a
    x, s = m1.draw(B, np.random.default_rng([7, c]))
    g, J = m1.sums(x, s, np.ones(B), True)
    out = []
    for a in (0.125, 0.0625, 0.03125):
        y = np.log(s)
        j = np.floor(y / a)
        i = np.floor(x / (np.exp((j + 0.5) * a) * a))
        key, inv = np.unique(j * 2**32 + i, return_inverse=True)
        out.append((key, np.bincount(inv), np.bincount(inv, x), np.bincount(inv, y)))
    return g, J, out


def join(parts):
    key, inv = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
    return (
        key,
        *[
            np.bincount(inv, np.concatenate([p[i] for p in parts]))
            for i in range(1, len(parts[0]))
        ],
    )


def rows2(x, s):
    return np.einsum(
        "ni,nj->nij", *[np.diff(ndtr((E - x[:, d, None]) / s[:, d, None])) for d in (0, 1)]
    ).reshape(len(x), -1)


R = np.histogram2d(*np.random.default_rng(0).normal(0.45, 0.17, (2, 10**6)), bins=[E, E])[
    0
].ravel()
R = 0.7 * R / R.sum() + 0.3 / R.size


def two_d(args):
    c, D, n = args
    r = np.random.default_rng([8, D, c])
    k = r.choice(R.size, n, p=R)
    s = 10 ** r.normal(0, 0.2, (n, D - 2)) / G
    s = np.broadcast_to(s, (n, 2)) if D == 3 else s
    x = (np.stack([k // G, k % G], 1) + r.random((n, 2))) / G + s * r.standard_normal((n, 2))
    return x, s


def sums2(x, s, w, curv=False):
    g, J = 0.0, 0.0
    for i in range(0, len(x), 20_000):
        L = np.maximum(rows2(x[i : i + 20_000], s[i : i + 20_000]), 1e-300)
        t = 1 / (L @ R)
        ww = w[i : i + 20_000]
        g = g + (ww * t) @ L
        if curv:
            Q = L * (np.sqrt(ww) * t)[:, None]
            J = J + Q.T @ Q
    return g, J


def case2(D):
    N = 10**6
    x, s = two_d((0, D, N))
    g, J = sums2(x, s, np.ones(N), True)
    lines = []
    for a in (1.0, 0.5, 0.25):
        y = np.log(s[:, : D - 2])
        j = np.floor(y / a)
        i = np.floor(x / (np.exp((j + 0.5) * a) * a))
        _, inv = np.unique(np.concatenate([j, i], 1).astype(np.int64), axis=0, return_inverse=True)
        inv = inv.ravel()
        w = np.bincount(inv).astype(float)
        mean = lambda v: np.stack([np.bincount(inv, v[:, d]) / w for d in range(v.shape[1])], 1)
        sm = np.exp(mean(y))
        sm = np.broadcast_to(sm, (len(w), 2))
        z = m1.shift(J, sums2(mean(x), sm, w)[0] - g)
        lines.append(
            f"2-D, {D} inputs per object, N=1e+06 a={a:g}: {len(w)} rows, shift max {abs(z).max():.3f} rms {np.sqrt(np.mean(z**2)):.3f}"
        )
    return lines


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        if sys.argv[1] == "2d":
            for l in ex.map(case2, (3, 4)):
                print("\n".join(l), flush=True)
        else:
            C = int(float(sys.argv[1])) // B
            P = list(ex.map(one_d, range(C)))
            g = sum(p[0] for p in P)
            J = sum(p[1] for p in P)
            for k, a in enumerate((0.125, 0.0625, 0.03125)):
                _, w, sx, sy = join([p[2][k] for p in P])
                z = m1.shift(J, m1.sums(sx / w, np.exp(sy / w), w.astype(float)) - g)
                print(
                    f"1-D N={C * B:.0e} a={a:g}: {len(w)} rows, shift max {abs(z).max():.3f} rms {np.sqrt(np.mean(z**2)):.3f}",
                    flush=True,
                )
