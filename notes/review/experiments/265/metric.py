"""python metric.py engine|kept DRAWS: gradients per warm-up draw of NUTS on demo.py's summary, from the mode, with the engine's
starting metric and with the one that keeps the small eigenvalues of the curvature."""

import sys

import numpy as np
from binference.engines._curvature import covariance_from_hessian, fd_hessian, neg_hessian_eigen
from binference.engines.nuts import _advance_chain, _centred, _Chain, _recentre
from threadpoolctl import threadpool_limits

from demo import load_summary

n = int(sys.argv[2])
S, x = load_summary()
zero = np.zeros(S.prior.n_active)
x = _recentre(S.prior, x, zero)
S = _centred(S, zero)
fn = S.log_density_unconstrained_and_grad
with threadpool_limits(1):
    H = fd_hessian(fn, x)
    lam, U = neg_hessian_eigen(H)
    cov = covariance_from_hessian(H)
    if sys.argv[1] == "kept":
        cov = (U / np.maximum(abs(lam), 1e-3)) @ U.T
    S.H = S.H.astype(np.float32)
    rng = np.random.default_rng([5, 0])
    c = _Chain(x, fn, rng, 250, 0.9, True)
    c.reset_geometry(fn, x + np.linalg.cholesky(cov) @ rng.standard_normal(len(x)), cov)
    st = _advance_chain(c, n, True, 10, True)[2]
print(
    f"{sys.argv[1]} metric, curvature eigenvalues {lam.min():.1e} to {lam.max():.1e}: "
    f"tree depth of the first {n} warm-up draws {st[1].astype(int).tolist()}, "
    f"{st[3].mean():.0f} gradients per draw"
)
