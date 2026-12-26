"""Memory binference 0.3.0 (main 5664488) needs today: build and fit a sparse 2-D Gaussian catalogue."""

import resource
import sys
import time

import binference as bf
import numpy as np
from binference import _kernels as k

from stream import inputs, rows

N = int(float(sys.argv[1]))
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
rng = np.random.default_rng(0)
bins = bf.Bins.grid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
z = rng.beta(2, 4, (N, 2))
sig = 0.024
t = time.perf_counter()
lk = bf.Likelihoods.from_gaussian(
    z + rng.normal(0, sig, z.shape), bins, np.full((N, 2), sig), rtol=1e-4, warn_outside=False
)
tb = time.perf_counter() - t
L = lk.values
b = (L.data.nbytes + L.indices.nbytes + L.indptr.nbytes) / 1e9
print(
    f"N={N:.0e} nnz/row={L.nnz / N:.0f} stored={b:.2f} GB ({1e9 * b / N / 1e3:.2f} kB/object) build {tb:.1f} s = {1e9 * tb / L.nnz:.0f} ns/entry; peak RSS {rss():.2f} GB"
)
m = bf.PopulationModel(lk)
r = rss()
x = np.full(m.K, 1 / m.K)
k.loglike_and_counts(m._L, m._w, x)
t = time.perf_counter()
for _ in range(5):
    k.loglike_and_counts(m._L, m._w, x)
dt = (time.perf_counter() - t) / 5
print(f"gradient {1e3 * dt:.0f} ms = {1e9 * dt / L.nnz:.2f} ns/entry (4 threads)")
t = time.perf_counter()
k.sample_labels(m._L, x, rng)
dt = time.perf_counter() - t
print(f"label draw {1e3 * dt:.0f} ms = {1e9 * dt / L.nnz:.2f} ns/entry; peak RSS {rss():.2f} GB")
chunks = [inputs(c) for c in range(20)]
rows(*chunks[0])
t = time.perf_counter()
for c in chunks:
    n = len(rows(*c)[0])
dt = time.perf_counter() - t
print(f"rows built on their window (stream.py), 1 thread: {1e9 * dt / (20 * n):.1f} ns/entry")
