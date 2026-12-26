"""The whole route on 2 x 10^7 objects (35 GB on disk, over twice this machine's memory).

A 100 x 100 grid under LogisticGP(n_basis=20), the workload of issue #268 with 200 times the
objects: fit a random subset in memory, correct it with reads of the whole catalogue, sample the
summary with NUTS, and check it against the exact likelihood in one more read.

    python demo.py PATH N DRAWS        (PATH written by: python stream.py write f4u2 N PATH)
    python demo.py resume PATH N DRAWS   (samples the saved summary)
"""

import mmap
import os
import pickle
import resource
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from binference import diagnostics as diag
from binference.engines import MAP
from binference.engines.nuts import (
    _advance_chain,
    _centred,
    _Chain,
    _recentre,
    fd_hessian,
)
from scipy import linalg, optimize
from threadpoolctl import threadpool_limits

from stream import ROWS, SD, G, K, M, chunk_bytes, csc, csr, decode, inputs, rows
from summary import PopulationModel, SummaryModel, bf, quiet

BINS = bf.Bins.grid(np.linspace(0, 1, G + 1), np.linspace(0, 1, G + 1))
PRIOR = bf.priors.LogisticGP(n_basis=20)
T0 = time.perf_counter()


def say(s):
    print(
        f"[{time.perf_counter() - T0:6.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.1f} GB] {s}",
        flush=True,
    )


def table(path, C):  # a function that maps f over the chunks, on 4 threads, in chunk order
    size = chunk_bytes("f4u2")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    loc = threading.local()

    def load(c):
        if not hasattr(loc, "b"):
            loc.b = mmap.mmap(-1, size)
        assert os.preadv(fd, [loc.b], c * size) == size
        return decode(loc.b, "f4u2")

    def run(f):
        with ThreadPoolExecutor(4) as ex:
            yield from ex.map(lambda c: f(c, *load(c)), range(C))

    return run


def whitener(S, x):  # the Cholesky factor of the summary's curvature in x, with the prior's as I
    J = S.jacobian(x, 1e-5)
    v = S.to_value(x)
    g = S.g0 - S.H @ (v - S.rho0)
    D = np.maximum(v @ g - g, 0) / v  # cells losing mass
    return np.linalg.cholesky(J.T @ (S.H @ J) + (J.T * D) @ J + np.eye(x.size))


def chain(args):  # one NUTS chain whose dense metric starts from the summary's curvature
    S, x, cov, seed, n = args
    rng = np.random.default_rng([5, seed])
    fn = S.log_density_unconstrained_and_grad
    with threadpool_limits(1):
        c = _Chain(x, fn, rng, n, 0.9, True)
        c.reset_geometry(fn, x + np.linalg.cholesky(cov) @ rng.standard_normal(len(x)), cov)
        _advance_chain(c, n, True, 10, False)
        return _advance_chain(c, n, False, 10, True)


def summary_mode(S, x):
    """The mode of the summary by L-BFGS in coordinates whitened with the curvature at the start."""
    n = 0
    for _ in range(10):  # whiten again where the last round stopped
        R = whitener(S, x)
        to_x = lambda y, x0=x, R=R: x0 + linalg.solve_triangular(R, y, lower=True, trans="T")

        def f(y):
            l, g = S.log_density_unconstrained_and_grad(to_x(y))
            return -l, -linalg.solve_triangular(R, g, lower=True)

        r = optimize.minimize(
            f,
            np.zeros(x.size),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "maxcor": 30, "ftol": 1e-15, "gtol": 1e-3},
        )
        x = to_x(r.x)
        n += r.nfev
        if (left := float(abs(r.jac).max())) < 0.01:
            break
    return x, n, left


WIN = (np.arange(M)[:, None] * G + np.arange(M)).ravel()  # a window's cells, from its first
KEEP, DENSE = 3e-4, 2e4  # see part()


def part(c, d, i, v, N):
    """A chunk's share of one read at the population v.

    An object's leverage is h = sum_k (L_k v_k / L.v)^2 / (N v_k), about the posterior variance of
    its log(L . rho). Objects with h > KEEP go into the summary as they are. The others add to the
    value and the gradient, and are drawn for the curvature with probability min(1, DENSE h)."""
    s = csr(d, i) @ v
    h = (csr(d * d, i) @ (v / N)) / s**2
    keep = h > KEEP
    p = np.minimum(1.0, DENSE * h)
    p[keep] = 0
    take = np.random.default_rng([1, c]).random(ROWS) < p
    D, f = d.reshape(ROWS, -1), i.reshape(ROWS, -1)[:, 0]
    return (
        float(np.log(s[~keep]).sum()),
        csc(d, i) @ np.where(keep, 0, 1 / s),
        D[keep],
        f[keep],
        (D[take] / (s[take] * np.sqrt(p[take]))[:, None]).astype(np.float32),
        f[take],
    )


def curvature(Q, first):  # sum of q q' over the drawn rows, grouped by window: dense products
    o = np.argsort(first, kind="stable")
    cut = np.flatnonzero(np.diff(first[o])) + 1

    def one(g):
        B = Q[g].astype(float)
        return first[g[0]], (B.T @ B).ravel()

    uo, inv = np.unique((WIN[:, None] - WIN).ravel(), return_inverse=True)
    at = inv * K + np.tile(WIN, M * M)  # no cell twice within a window
    D = np.zeros(len(uo) * K)  # by offset between the two cells
    with ThreadPoolExecutor(4) as ex:
        for a0, B in ex.map(one, np.split(o, cut)):
            D[at + a0] += B
    return sp.dia_array((D.reshape(-1, K), -uo), shape=(K, K))


def main():
    path, N = sys.argv[1], int(float(sys.argv[2]))
    C = -(-N // ROWS)
    N = C * ROWS
    n0 = 200_000
    read = table(path, C)
    X = np.concatenate([inputs(c)[0] for c in range(n0 // ROWS)])
    m = len(X)  # chunks are random subsets here
    d, j = rows(X, np.full_like(X, SD))
    L0 = sp.csr_array((d, j, np.arange(0, m * M * M + 1, M * M, dtype=np.int32)), shape=(m, K))
    sub = PopulationModel(bf.Likelihoods(L0, BINS), PRIOR)
    del d, j, L0
    say(f"subset of {m} objects in memory")
    r = quiet(lambda: MAP(sub, space="unconstrained", tol=1e-6, max_iter=300).run())
    v, x = r.value, r.x
    say(f"mode of the subset, {r.n_iter} L-BFGS steps")
    sub = None  # its table is no longer needed
    S = SummaryModel(bf.Likelihoods(np.ones((1, K)), BINS), PRIOR)  # its rows are not used
    for it in range(6):
        S.ll0, S.g0, kept, drawn = 0.0, np.zeros(K), [], []
        t = time.perf_counter()
        for l, g, dk, fk, q, fq in read(lambda c, d, i: part(c, d, i, v, N)):
            S.ll0 += l
            S.g0 += g
            kept.append((dk, fk))
            drawn.append((q, fq))
        S.rho0 = v
        tr = time.perf_counter() - t
        t = time.perf_counter()
        dk, fk = (np.concatenate(a) for a in zip(*kept))
        n = len(fk)
        S.Lk = sp.csr_array(
            (dk.ravel(), (fk[:, None] + WIN).ravel(), np.arange(0, n * M * M + 1, M * M)),
            shape=(n, K),
        )
        S.wk = np.ones(n)
        q, fq = (np.concatenate(a) for a in zip(*drawn))
        S.H = H = curvature(q, fq)
        tc = time.perf_counter() - t
        t = time.perf_counter()
        del drawn, kept
        x, nit, gn = summary_mode(S, x)
        new = S.to_value(x)
        step = new - v
        move = float(np.sqrt(step @ (H @ step)))
        say(
            f"read {it + 1}: {tr:.1f} s; {n} objects kept, curvature from {len(fq)} in {tc:.0f} s; mode found in {time.perf_counter() - t:.0f} s ({nit} gradients, largest left {gn:.1g}), {move:.2g} sd away"
        )
        v = new
        if move < 1:
            break
    pickle.dump(((S.ll0, S.g0, S.H, S.Lk, S.wk, S.rho0), x), open("summary.pkl", "wb"))
    sample(S, x, int(sys.argv[3]), read, N)


def load_summary():
    parts, x = pickle.load(open("summary.pkl", "rb"))
    S = SummaryModel(bf.Likelihoods(np.ones((1, K)), BINS), PRIOR)
    S.ll0, S.g0, S.H, S.Lk, S.wk, S.rho0 = parts
    return S, x


def sample(S, x, n, read, N):
    # as the engine's own geometry step, at the mode instead of after 25 draws: the data determine
    # every coefficient, so all are centred, and the curvature there gives the metric. The engine
    # raises eigenvalues below 1e-6 of the largest, which at this N (5.7e7 to 3e-3) made NUTS over
    # ten times slower, so they are kept
    t = time.perf_counter()
    zero = np.zeros(S.prior.n_active)
    x = _recentre(S.prior, x, zero)
    S = _centred(S, zero)
    h = fd_hessian(S.log_density_unconstrained_and_grad, x)
    lam, U = np.linalg.eigh(-h)
    cov = (U / np.maximum(abs(lam), 1e-3)) @ U.T
    say(f"geometry for NUTS in {time.perf_counter() - t:.0f} s")
    S.H = S.H.astype(np.float32)  # half the memory traffic per gradient
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(chain, [(S, x, cov, c, n) for c in range(4)]))
    X = np.stack([o[0] for o in out])
    lf = np.concatenate([o[2][3] for o in out])
    B = np.stack([S.transform(q) for q in X])
    say(
        f"NUTS on the summary, 4 chains x ({n} + {n}): {time.perf_counter() - t:.0f} s; {lf.mean():.0f} gradients per draw, {sum(o[3] for o in out)} divergences; over the {X.shape[2]} dimensions max R-hat {max(diag.rhat(X[:, :, j]) for j in range(X.shape[2])):.3f}, smallest bulk ESS {min(diag.ess(X[:, :, j]) for j in range(X.shape[2])):.0f}; over the cells {min(diag.ess(B[:, :, j]) for j in range(0, K, 7)):.0f}"
    )
    B = B.reshape(-1, K)
    V = B[:: max(1, len(B) // 64)][:64]

    def many(c, d, i):
        return np.log(csr(d, i) @ V.T).sum(axis=0)

    t = time.perf_counter()
    ex = np.sum(list(read(many)), axis=0)
    lr = ex - S.approx(V)
    say(
        f"check read with {len(V)} draws in {time.perf_counter() - t:.0f} s: exact minus summary log-likelihood has sd {lr.std():.3f} over draws"
    )
    np.savez_compressed("demo.npz", mean=B.mean(0), sd=B.std(0))


if __name__ == "__main__":
    if sys.argv[1] == "resume":  # sample a saved summary: python demo.py resume PATH N DRAWS
        S, x = load_summary()
        C = -(-int(float(sys.argv[3])) // ROWS)
        sample(S, x, int(sys.argv[4]), table(sys.argv[2], C), C * ROWS)
    else:
        main()
