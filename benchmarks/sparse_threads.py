"""Sparse likelihood kernels in row blocks on threads, against the 0.3.0 kernels.

Run from the repository root::

    python benchmarks/sparse_threads.py              # kernels, block sizes, Gibbs
    python benchmarks/sparse_threads.py --no-gibbs   # kernels and block sizes only

Times are the best of ``--repeat`` runs. The thread count is set as in a fit, by the
BLAS limit (``threadpoolctl.threadpool_limits``); "all" is the limit in force when the
script starts. The 0.3.0 label sampler is copied here; its products are SciPy's, which
the current kernels run on a matrix below ``2 * BLOCK_NNZ`` entries.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

import binference
from binference import _kernels as kern
from binference._utils import thread_limit


def labels_030(L, rho, rng, chunk=None):
    """``_kernels.sample_labels`` of 0.3.0 for CSR ``L``: one cumulative sum over all rows."""
    Lc = sp.csr_array(L)
    indptr, indices = Lc.indptr, Lc.indices
    data = Lc.data * rho[indices]
    n = Lc.shape[0]
    row_tot = np.asarray(Lc @ rho).ravel()
    counts = np.diff(indptr)
    data = data / np.repeat(np.where(row_tot > 0, row_tot, 1.0), counts)
    cs = np.cumsum(data)
    start = np.concatenate(([0.0], cs))[indptr[:-1]]
    u = start + (1.0 - rng.random(n))
    pos = np.searchsorted(cs, u, side="left")
    pos = np.clip(pos, indptr[:-1], np.maximum(indptr[1:] - 1, indptr[:-1]))
    return indices[pos]


def banded(N: int, K: int, width: int, seed: int = 0) -> sp.csr_array:
    """``(N, K)`` CSR with ``width`` adjacent stored entries per row at a random offset."""
    rng = np.random.default_rng(seed)
    cols = rng.integers(0, K - width, N)[:, None] + np.arange(width)
    indptr = np.arange(N + 1, dtype=np.int32) * width
    return sp.csr_array((rng.random(N * width), cols.ravel().astype(np.int32), indptr), (N, K))


def best(fn, repeat: int) -> float:
    fn()  # warm caches and the row blocks
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


def kernel_table(N: int, K: int, width: int, repeat: int, n_all: int) -> None:
    L = banded(N, K, width)
    rng = np.random.default_rng(1)
    rho, x, y = rng.dirichlet(np.ones(K)), rng.random(K), rng.random(N)
    rows = {
        "label draws": (
            lambda: labels_030(L, rho, rng),
            lambda: kern.sample_labels(L, rho, rng),
        ),
        "L @ x": (lambda: L @ x, lambda: kern.matvec(L, x)),
        "L.T @ y": (lambda: L.T @ y, lambda: kern.rmatvec(L, y)),
    }
    same = np.mean(
        labels_030(L, rho, np.random.default_rng(2))
        == kern.sample_labels(L, rho, np.random.default_rng(2))
    )
    print(f"N = {N}, K = {K}, {width} stored entries per row, {len(kern._row_blocks(L))} blocks")
    print(f"  labels equal to 0.3.0's for one seed: {same:.6f}")
    print(f"  {'kernel':12s} {'0.3.0':>9s} {'1 thread':>9s} {f'{n_all} threads':>11s}")
    for name, (old, new) in rows.items():
        t_old = best(old, repeat)
        with threadpool_limits(1):
            t_one = best(new, repeat)
        with threadpool_limits(n_all):
            t_all = best(new, repeat)
        print(f"  {name:12s} {t_old:8.4f}s {t_one:8.4f}s {t_all:10.4f}s")


def block_sweep(K: int, width: int, repeat: int, n_all: int) -> None:
    """One block on the calling thread against row blocks of several sizes on all threads."""
    sizes = [2**18, 2**19, 2**20, 2**21]
    print(f"label draws and L @ x (ms), K = {K}, {width} entries per row, {n_all} threads:")
    head = " ".join(f"{f'blocks of 2^{s.bit_length() - 1}':>16s}" for s in sizes)
    print(f"  {'nnz':>9s} {'one block':>16s} {head}")
    default = kern.BLOCK_NNZ
    try:
        for log_nnz in range(19, 26):
            L = banded(2**log_nnz // width, K, width)
            rng = np.random.default_rng(1)
            rho, x = rng.dirichlet(np.ones(K)), rng.random(K)
            cells = []
            for size in [L.nnz, *sizes]:  # L.nnz: one block
                kern.BLOCK_NNZ = size
                kern._BLOCKS.clear()  # blocks are made once per matrix
                if size != L.nnz and len(kern._row_blocks(L)) < 2:
                    cells.append(f"{'':>16s}")
                    continue
                with threadpool_limits(n_all):
                    t_lab = best(
                        lambda L=L, rho=rho, rng=rng: kern.sample_labels(L, rho, rng), repeat
                    )
                    t_mv = best(lambda L=L, x=x: kern.matvec(L, x), repeat)
                cells.append(f"{1e3 * t_lab:8.2f} {1e3 * t_mv:7.2f}")
            print(f"  {L.nnz:9d} " + " ".join(cells))
    finally:
        kern.BLOCK_NNZ = default
        kern._BLOCKS.clear()


def gibbs_timing(n_objects: int, n_side: int, n_draws: int, repeat: int, n_all: int) -> None:
    bins = binference.Bins.grid(np.linspace(0, 1, n_side + 1), np.linspace(0, 1, n_side + 1))
    mock = binference.simulate.mock_2d(n_objects, bins, rng=3)
    lk = mock.likelihoods.to_sparse(rtol=1e-8)
    model = binference.PopulationModel(lk)
    print(
        f"Gibbs, {n_side} x {n_side} grid, {n_objects} objects of mock_2d, to_sparse(1e-8) "
        f"({lk.nnz / lk.N:.0f} stored entries per row), one chain, {n_draws} draws, "
        f"best of {repeat}:"
    )

    def run():
        binference.engines.Gibbs(model, n_chains=1, n_warmup=0, rng=4).run(n_draws)

    new, block = kern.sample_labels, kern.BLOCK_NNZ
    try:  # 0.3.0: its label sampler, and SciPy's products on the whole matrix
        kern.sample_labels, kern.BLOCK_NNZ = labels_030, 2 * lk.nnz
        kern._BLOCKS.clear()
        t_old = best(run, repeat)
    finally:
        kern.sample_labels, kern.BLOCK_NNZ = new, block
        kern._BLOCKS.clear()
    with threadpool_limits(1):
        t_one = best(run, repeat)
    with threadpool_limits(n_all):
        t_all = best(run, repeat)
    print(f"  0.3.0 {t_old:.2f} s, 1 thread {t_one:.2f} s, {n_all} threads {t_all:.2f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=7, help="runs per timing (best kept)")
    ap.add_argument("--no-gibbs", action="store_true", help="skip the Gibbs timing")
    args = ap.parse_args()
    n_all = thread_limit()
    kernel_table(100_000, 10_000, 300, args.repeat, n_all)
    block_sweep(1000, 64, args.repeat, n_all)
    if not args.no_gibbs:
        gibbs_timing(20_000, 100, 30, max(1, args.repeat // 2), n_all)


if __name__ == "__main__":
    main()
