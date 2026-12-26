"""What truncation (rtol) and 4-byte storage of the likelihoods do to the fit, in posterior sds.

merge.py's one-dimensional catalogue. The shift grows as sqrt(N), so it is given at N = 10^6 and
scaled to 10^9.
"""

import numpy as np
from scipy.special import ndtr

from merge import RHO, E, K, draw, shift

N = 10**6
x, s = draw(N, np.random.default_rng(1))
g0, J = np.zeros(K), np.zeros((K, K))
out = {}
cases = {
    "float32 values": lambda L: L.astype(np.float32).astype(float),
    **{f"rtol={r:g}": (lambda L, r=r: np.where(L < r, 0, L)) for r in (1e-6, 1e-4, 1e-3, 1e-2)},
}
G = {k: np.zeros(K) for k in cases}
for i in range(0, N, 50_000):
    L = np.maximum(np.diff(ndtr((E - x[i : i + 50_000, None]) / s[i : i + 50_000, None])), 0)
    L /= L.max(1, keepdims=True)
    t = 1 / (L @ RHO)
    g0 += t @ L
    R = L * t[:, None]
    J += R.T @ R
    for k, f in cases.items():
        M = f(L)
        G[k] += (1 / (M @ RHO)) @ M
for k in cases:
    z = abs(shift(J, G[k] - g0)).max()
    print(f"{k}: shift max {z:.2g} sd at N=1e6, {z * 10**1.5:.2g} at N=1e9 (scaled)")
