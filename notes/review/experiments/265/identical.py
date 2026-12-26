"""A pass in chunks against the in-memory kernels, on the same rows."""

import numpy as np
import scipy.sparse as sp
from binference import _kernels as kern

from stream import ROWS, K, M, grad, inputs, rows

C = 28
parts = [rows(*inputs(c)) for c in range(C)]
N = C * ROWS
d, i = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
L = sp.csr_array((d, i, np.arange(0, N * M * M + 1, M * M)), shape=(N, K))
rho = np.random.default_rng(0).dirichlet(np.ones(K))
ll, nhat, _ = kern.loglike_and_counts(L, np.ones(N), rho)
a, g = 0.0, np.zeros(K)
for p in parts:
    l, h = grad(*p, rho)
    a += l
    g += h
print(
    f"N={N}, {L.nnz:.3g} entries: log-likelihood {ll!r} in memory, {a!r} in chunks; expected counts differ by {abs(rho * g - nhat).max() / nhat.max():.1e} of the largest"
)
