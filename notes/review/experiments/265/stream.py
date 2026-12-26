"""One gradient pass over a catalogue larger than memory: stored tables against rows made on demand.

Objects have Gaussian likelihoods on a 100 x 100 grid, sd 2.4 cells per axis, cut to a 17 x 17
window (289 entries, which drops entries up to about 1e-3 of the largest). A chunk of rows is the unit
of work: a thread reads (or makes) it, computes the evidences and its part of the gradient, and
the parts are added in chunk order.

    python stream.py write FORMAT N PATH     FORMAT: f8i4 (12 bytes per entry) or f4u2 (6)
    python stream.py pass  FORMAT N PATH     on four threads
    python stream.py map   FORMAT N PATH     the same file memory-mapped
    python stream.py pass  demand N -        rows made from the measurements
"""

import mmap
import os
import resource
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr

G, M, K = 100, 17, 10_000
SD = 0.024
ROWS = 2**20 // (M * M)  # objects per chunk: about 2^20 entries
NNZ = ROWS * M * M
INDPTR = np.arange(0, NNZ + 1, M * M, dtype=np.int32)
TYPES = {"f8i4": (np.float64, np.int32), "f4u2": (np.float32, np.uint16)}


def inputs(c):  # the measurements of chunk c (32 bytes per object), from a seed per chunk
    rng = np.random.default_rng([265, c])
    z = np.where(rng.random((ROWS, 1)) < 0.6, rng.beta(4, 8, (ROWS, 2)), rng.beta(9, 4, (ROWS, 2)))
    return z + SD * rng.standard_normal(z.shape), np.full((ROWS, 2), SD)


def chunk_bytes(fmt):  # a chunk's size on disk, page-aligned for direct reads
    return -(-NNZ * sum(np.dtype(t).itemsize for t in TYPES[fmt]) // 4096) * 4096


def decode(b, fmt):  # a chunk's values and columns, in the types the kernels take
    tv, ti = TYPES[fmt]
    d = np.frombuffer(b, tv, NNZ)
    i = np.frombuffer(b, ti, NNZ, offset=d.nbytes)
    return d.astype(np.float64, copy=False), i.astype(np.int32, copy=False)


def csr(data, ind):  # a chunk's rows, skipping SciPy's checks of the indices
    A = sp.csr_array((ROWS, K))
    A.data, A.indices, A.indptr = data, ind, INDPTR
    return A


def csc(data, ind):  # their transpose, from the same arrays
    A = sp.csc_array((K, ROWS))
    A.data, A.indices, A.indptr = data, ind, INDPTR
    return A


def rows(x, s, M=M):  # bin-averaged Gaussians on the window, as (data, indices)
    i = np.clip(np.floor(x * G).astype(np.int64) - M // 2, 0, G - M)
    e = (i[:, :, None] + np.arange(M + 1)) / G
    p = np.diff(ndtr((e - x[:, :, None]) / s[:, :, None]), axis=2)
    p /= p.max(axis=2, keepdims=True)
    data = (p[:, 0, :, None] * p[:, 1, None, :]).ravel()
    ind = ((i[:, 0, None] + np.arange(M)) * G)[:, :, None] + (i[:, 1, None] + np.arange(M))[
        :, None, :
    ]
    return data, ind.astype(np.int32).ravel()


def grad(data, ind, rho):  # the chunk's log-likelihood and L.T @ (1 / (L @ rho))
    s = csr(data, ind) @ rho
    return float(np.log(s).sum()), csc(data, ind) @ (1.0 / s)


def main():
    what, fmt, N, path = sys.argv[1], sys.argv[2], int(float(sys.argv[3])), sys.argv[4]
    C = -(-N // ROWS)
    if fmt != "demand":
        size = chunk_bytes(fmt)
    if what == "write":
        tv, ti = TYPES[fmt]
        fd = os.open(path, os.O_CREAT | os.O_WRONLY)

        def put(c):
            d, i = rows(*inputs(c))
            os.pwrite(fd, d.astype(tv).tobytes() + i.astype(ti).tobytes(), c * size)

        t = time.perf_counter()
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(put, range(C)))
        os.ftruncate(fd, C * size)
        os.fsync(fd)
        os.close(fd)
        print(
            f"wrote {fmt} N={C * ROWS:.3g} {C * size / 1e9:.1f} GB in {time.perf_counter() - t:.0f} s"
        )
        return
    threads = 4
    rho = np.full(K, 1 / K)
    loc = threading.local()
    io = [0.0] * C
    mapped = what == "map"
    if mapped:
        mm = np.memmap(path, np.uint8, "r")
    elif fmt != "demand":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)

    def one(c):
        if fmt == "demand":
            t = time.perf_counter()
            d, i = rows(*INP[c])
            io[c] = time.perf_counter() - t
        else:
            if mapped:
                b = mm[c * size : (c + 1) * size]
            else:
                if not hasattr(loc, "b"):
                    loc.b = mmap.mmap(-1, size)
                t = time.perf_counter()
                assert os.preadv(fd, [loc.b], c * size) == size
                io[c] = time.perf_counter() - t
                b = loc.b
            d, i = decode(b, fmt)
        return grad(d, i, rho)

    if (
        fmt == "demand"
    ):  # the inputs (32 bytes per object) are in memory; drawing them is not timed
        with ThreadPoolExecutor(4) as ex:
            INP = list(ex.map(inputs, range(C)))
    for rep in range(3):
        if mapped:  # start each pass cold
            f = os.open(path, os.O_RDONLY)
            os.posix_fadvise(f, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(f)
        t = time.perf_counter()
        ll, g = 0.0, np.zeros(K)
        with ThreadPoolExecutor(threads) as ex:
            for l, h in ex.map(one, range(C)):
                ll += l
                g += h
        dt = time.perf_counter() - t
        n = C * ROWS
        gb = 0 if fmt == "demand" else C * size / 1e9
        print(
            f"{what:4s} {fmt:6s} N={n:.3g} {gb:5.1f} GB threads={threads:2d} pass {dt:6.2f} s  {n / dt / 1e6:5.2f} M objects/s "
            f"{1e9 * dt / (n * M * M):5.2f} ns/entry {gb / dt:5.2f} GB/s  read-or-make share {sum(io) / dt / threads:.2f} "
            f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.2f} GB  ll={ll:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
