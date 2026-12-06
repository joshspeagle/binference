"""Low-level numerical kernels shared by models and engines.

Every function accepts the likelihood matrix ``L`` (shape ``(N, K)``) either as
a dense ``numpy.ndarray`` or as a ``scipy.sparse`` CSR array/matrix. The hot
paths are two matrix-vector products:

    s     = L @ rho                       (per-object marginal likelihoods)
    n_hat = rho * (L.T @ (w / s))          (expected counts / EM "stack")
"""

from __future__ import annotations

import functools
import itertools
import math
import os
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

from ._utils import chunk_slices, cpu_count, thread_limit

# Gibbs labels were drawn as fast in blocks of 4096 as of 65536 objects (N = 2e4 to 2e5,
# K = 20 to 80)
#: Objects per block of the chunked likelihood kernels.
DEFAULT_CHUNK = 4096

# rows are normalised to a maximum of one, so this is a log-likelihood below -575
#: An object whose normalised evidence is below this is impossible.
MIN_EVIDENCE = 1e-250

# the largest fill at which sparse beat dense in every measured case (DECISIONS #77)
#: Likelihoods are stored sparse below this share of non-zero entries.
SPARSE_FILL = 0.1

# the fastest block size for label draws and products from 2^18 to 2^21 entries, on 16
# threads (benchmarks/sparse_threads.py); two blocks beat one from 2^21 entries
#: Stored entries per row block of a CSR likelihood matrix, whose products and label
#: draws run block by block on as many threads as BLAS may use; a matrix with fewer than
#: two blocks' entries is one block, run on the calling thread.
BLOCK_NNZ = 2**20

_BLOCKS: dict[int, tuple] = {}  # id(L) -> (its arrays, its row blocks), dropped with L


def _row_blocks(L) -> list[tuple[slice, sp.csr_array, sp.csc_array | None]] | None:
    """Row blocks of a sparse ``L`` balanced by stored entries, each ``(rows, L[rows],
    L[rows].T)`` with stored entries, as views of ``L``'s arrays made once per CSR matrix
    (``.T`` would copy a block on every call); one block, without the transpose, below
    ``2 * BLOCK_NNZ`` entries, and ``None`` for a dense ``L``."""
    if not sp.issparse(L):
        return None
    if L.format != "csr" or L.nnz < 2 * BLOCK_NNZ:
        return [(slice(0, L.shape[0]), sp.csr_array(L), None)]
    arrays = (L.data, L.indices, L.indptr)
    hit = _BLOCKS.get(id(L))
    if hit is not None and all(a is b for a, b in zip(hit[0], arrays, strict=True)):
        return hit[1]
    ip, (N, K) = L.indptr, L.shape
    cuts = np.searchsorted(ip, np.linspace(0, ip[-1], L.nnz // BLOCK_NNZ + 1)[1:-1])
    bounds = [0]
    for c in np.unique(cuts).tolist():  # a long row takes several cuts
        if 0 < c < N and ip[c] > ip[bounds[-1]]:  # no block without stored entries
            bounds.append(c)
    if len(bounds) > 1 and ip[N] == ip[bounds[-1]]:
        bounds.pop()  # empty last rows join the block before them
    bounds.append(N)
    blocks = []
    for a, b in itertools.pairwise(bounds):
        lo, hi = ip[a], ip[b]
        # set on empty matrices: the constructor would copy views of a larger array
        csr, csc = sp.csr_array((b - a, K)), sp.csc_array((K, b - a))
        for M in (csr, csc):
            M.data, M.indices, M.indptr = L.data[lo:hi], L.indices[lo:hi], ip[a : b + 1] - lo
        blocks.append((slice(a, b), csr, csc))
    if hit is None:
        weakref.finalize(L, _BLOCKS.pop, id(L), None)
    _BLOCKS[id(L)] = (arrays, blocks)
    return blocks


@functools.cache
def _pool(pid: int) -> ThreadPoolExecutor:
    # one per process: a forked child cannot use its parent's threads
    return ThreadPoolExecutor(cpu_count(), thread_name_prefix="binference")


def _run(fn, blocks: list):
    """``fn`` of each block, yielded in order, computed on up to
    :func:`~binference._utils.thread_limit` threads, each taking a run of consecutive
    blocks (SciPy's products and NumPy's array operations release the GIL)."""
    n = min(thread_limit(), len(blocks))
    if n < 2:
        return map(fn, blocks)
    pool = _pool(os.getpid())
    runs = [pool.submit(lambda g: [fn(b) for b in g], g) for g in _split(blocks, n)]
    return (out for run in runs for out in run.result())


def _split(items: list, n: int) -> list[list]:
    """``items`` in ``n`` runs of consecutive items, as even as possible."""
    cut = np.linspace(0, len(items), n + 1).round().astype(int)
    return [items[a:b] for a, b in itertools.pairwise(cut)]


def matvec(L, x: np.ndarray) -> np.ndarray:
    """``L @ x`` for dense or sparse ``L`` (a large CSR ``L`` in row blocks on threads)."""
    blocks = _row_blocks(L)
    if blocks is None or len(blocks) == 1:
        return np.asarray(L @ x).ravel()
    return np.concatenate(list(_run(lambda b: b[1] @ x, blocks)))


def rmatvec(L, y: np.ndarray) -> np.ndarray:
    """``L.T @ y`` for dense or sparse ``L`` (a large CSR ``L`` in row blocks on threads)."""
    blocks = _row_blocks(L)
    if blocks is None or len(blocks) == 1:
        return np.asarray(L.T @ y).ravel()
    # the blocks' sums added in block order: the same result on any number of threads
    out = np.zeros(L.shape[1])
    for part in _run(lambda b: b[2] @ y[b[0]], blocks):
        out += part
    return out


def possible(s: np.ndarray) -> bool:
    """Whether every object's evidence ``L_i . rho`` is positive.

    Evidences below :data:`MIN_EVIDENCE` count as zero; the one test used by the
    log-likelihood, EM and the KKT gap (it also keeps ``w / s`` finite).
    """
    return bool(s.min() > MIN_EVIDENCE)  # the comparison also catches NaN


def loglike(L, w: np.ndarray, rho: np.ndarray) -> float:
    """``sum_i w_i log(L_i . rho)`` (``-inf`` if some object is impossible), one pass."""
    return loglike_of_evidences(w, matvec(L, rho))


def loglike_of_evidences(w: np.ndarray, s: np.ndarray) -> float:
    """``sum_i w_i log(L_i . rho)`` for the evidences ``s = L @ rho``: ``-inf`` if an object is
    impossible or the sum is not finite, as in every likelihood kernel."""
    ll = float(np.dot(w, np.log(s))) if possible(s) else -np.inf
    return ll if math.isfinite(ll) else -np.inf


def loglike_many(
    L, w: np.ndarray, V: np.ndarray, block: int = 256, chunk: int | None = DEFAULT_CHUNK
) -> np.ndarray:
    """:func:`loglike` at each row of ``V`` ``(n, K)``: ``chunk`` objects at a time (each
    sliced once), ``block`` rows of ``V`` per product (so at most ``block * chunk``
    evidences held)."""
    N, n = L.shape[0], V.shape[0]
    out, low = np.zeros(n), np.full(n, np.inf)
    for sl in chunk_slices(N, chunk):
        Ls = L if sl.stop - sl.start == N else L[sl]
        for pts in chunk_slices(n, block):
            s = np.asarray(Ls @ V[pts].T)
            low[pts] = np.minimum(low[pts], s.min(axis=0))
            with np.errstate(divide="ignore", invalid="ignore"):
                out[pts] += w[sl] @ np.log(s)
    # the test of possible() per point
    return np.where((low > MIN_EVIDENCE) & np.isfinite(out), out, -np.inf)


def loglike_and_counts(L, w: np.ndarray, rho: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted marginal log-likelihood, expected counts and per-object evidences.

    Parameters
    ----------
    L : (N, K) array or sparse matrix
        Bin-averaged likelihoods (rows may carry arbitrary positive scales).
    w : (N,) array
        Object weights.
    rho : (K,) array
        Population fractions (or rates); must be non-negative.

    Returns
    -------
    loglike : float
        ``sum_i w_i log(L_i . rho)`` (``-inf`` if any object has zero evidence).
    n_hat : (K,) array
        ``rho_k * sum_i w_i L_ik / (L_i . rho)``.
    s : (N,) array
        ``L_i . rho``.
    """
    s = matvec(L, rho)
    ll = loglike_of_evidences(w, s)
    if ll == -np.inf:
        return ll, np.zeros_like(rho), s
    return ll, rho * rmatvec(L, w / s), s


def responsibilities(
    L, rho: np.ndarray, idx=None, chunk: int | None = DEFAULT_CHUNK
) -> np.ndarray:
    """Per-object posterior over bins given ``rho``: ``r_ik = L_ik rho_k / (L_i . rho)``.

    Returns a dense ``(n, K)`` array for the selected objects ``idx`` (all by
    default). Memory scales as ``n * K``; select a subset for large catalogues.
    """
    if idx is not None:
        L = L[np.atleast_1d(idx)]
    N = L.shape[0]
    out = np.empty((N, rho.size))
    for sl in chunk_slices(N, chunk):
        block = L[sl]
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        P = block * rho
        tot = P.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[sl] = np.where(tot > 0, P / tot, 0.0)
    return out


def _sample_labels_dense(Lc: np.ndarray, rho: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = Lc * rho
    np.cumsum(c, axis=1, out=c)
    # u in (0, total]: the first index with c_k >= u always has P_k > 0
    u = (1.0 - rng.random(Lc.shape[0])) * c[:, -1]
    idx = np.sum(c < u[:, None], axis=1)
    return np.minimum(idx, Lc.shape[1] - 1)


def _sample_labels_csr(Lc, rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """A label per row of the CSR ``Lc`` from a uniform ``u_i`` in (0, 1] per row; a row
    without mass gets an arbitrary label."""
    indptr, indices = Lc.indptr, Lc.indices
    if indices.size == 0:  # no stored entries: every row is without mass
        return np.zeros(Lc.shape[0], dtype=indices.dtype)
    first, last = indptr[:-1], indptr[1:] - 1
    p = np.multiply(Lc.data, rho[indices], dtype=float)
    # each row normalised: its part of the cumulative sum keeps its precision whatever
    # the other rows' totals
    tot = np.asarray(Lc @ rho).ravel()
    p /= np.repeat(np.where(tot > 0, tot, 1.0), np.diff(indptr))
    np.cumsum(p, out=p)
    start = np.where(first > 0, p[first - 1], 0.0)
    end = np.where(last >= first, p[last], start)
    # above the row's start and at most its end, so the first entry to reach it has mass
    # (an empty row takes the entry before it)
    t = np.clip(start + u, np.nextafter(start, np.inf), end)
    pos = np.searchsorted(p, t, side="left")
    return indices[np.clip(pos, first, last)]


def sample_labels(L, rho: np.ndarray, rng: np.random.Generator, chunk: int | None = DEFAULT_CHUNK):
    """Draw one bin label per object from ``Cat(r_i(rho))`` (vectorised; dense rows
    ``chunk`` at a time, sparse rows in the row blocks of :func:`matvec`, whose cost and
    memory follow the nonzeros). Sparse rows take their uniforms in one draw, so the labels
    do not depend on the number of threads."""
    blocks = _row_blocks(L)
    if blocks is not None:
        u = 1.0 - rng.random(L.shape[0])
        return np.concatenate(list(_run(lambda b: _sample_labels_csr(b[1], rho, u[b[0]]), blocks)))
    N = L.shape[0]
    out = np.empty(N, dtype=np.int64)
    for sl in chunk_slices(N, chunk):
        block = L if sl.stop - sl.start == N else L[sl]  # one chunk: no copy
        out[sl] = _sample_labels_dense(np.asarray(block), rho, rng)
    return out


def _multinomial_csr(Lc, m: np.ndarray, rho: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draws of ``Mult(m_i, r_i)`` on the nonzeros of each CSR row, one per stored entry.

    Conditional binomials position by position within rows, rows sorted by
    their number of nonzeros: the cost follows the nonzeros, not K or ``m_i``.
    """
    nnz = np.diff(Lc.indptr)
    order = np.argsort(-nnz, kind="stable")
    n_sorted = nnz[order]
    start = Lc.indptr[:-1][order]
    p = Lc.data * rho[Lc.indices]
    mass = np.asarray(Lc @ rho, dtype=float).ravel()[order]
    left = m[order].astype(np.int64)
    out = np.zeros(p.size)
    for j in range(int(n_sorted[0]) if n_sorted.size else 0):
        a = int(np.searchsorted(-n_sorted, -j, side="left"))  # rows with more than j nonzeros
        pos = start[:a] + j
        q = np.divide(p[pos], mass[:a], out=np.ones(a), where=mass[:a] > 0)
        q = np.where(n_sorted[:a] == j + 1, 1.0, np.clip(q, 0.0, 1.0))  # last entry takes the rest
        d = rng.binomial(left[:a], q)
        out[pos] = d
        left[:a] -= d
        mass[:a] -= p[pos]
    return out


def sample_counts(
    L,
    w_int: np.ndarray,
    rho: np.ndarray,
    rng: np.random.Generator,
    chunk: int | None = DEFAULT_CHUNK,
    unit_weights: bool | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Draw latent bin counts ``n_k = sum_i w_i 1[k_i = k]``.

    For unit weights a label is drawn per object (and returned). Integer weights
    ``m_i`` (compressed duplicate rows) draw one ``Mult(m_i, r_i)`` per row and
    return ``labels=None``; for sparse ``L`` only over the row's nonzeros, so
    the cost follows the nonzeros whatever K and the ``m_i``.

    Returns
    -------
    counts : (K,) float array
    labels : (N,) int array or None
    """
    K = rho.size
    if unit_weights is None:
        unit_weights = bool(np.all(w_int == 1))
    if unit_weights:
        labels = sample_labels(L, rho, rng, chunk)
        return np.bincount(labels, minlength=K).astype(float), labels
    counts = np.zeros(K)
    N = L.shape[0]
    m_all = np.asarray(np.round(w_int), dtype=np.int64)
    if sp.issparse(L):  # all rows at once, as sample_labels
        Lc = sp.csr_array(L)
        n = _multinomial_csr(Lc, m_all, rho, rng)
        return np.bincount(Lc.indices, weights=n, minlength=K), None
    for sl in chunk_slices(N, chunk):
        R = responsibilities(L[sl], rho, chunk=None)
        # guard tiny negative round-off and renormalise
        R = np.clip(R, 0.0, None)
        R /= R.sum(axis=1, keepdims=True)
        counts += rng.multinomial(m_all[sl], R).sum(axis=0)
    return counts, None
