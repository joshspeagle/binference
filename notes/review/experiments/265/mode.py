"""Reads of the whole catalogue needed to find the mode: from a cold start, from a random subset's
mode, by correcting a subset-based summary, and by minibatches (stochastic variational / online EM).

The error is the largest distance from the mode in posterior sds, over the bins.
"""

import sys

import numpy as np
from binference.engines import MAP
from binference.engines._curvature import fd_hessian

from summary import PopulationModel, SummaryModel, bf, case, quiet

K, sb, kind, prior, N, n0 = (
    int(sys.argv[1]),
    float(sys.argv[2]),
    sys.argv[3],
    sys.argv[4],
    int(float(sys.argv[5])),
    int(float(sys.argv[6])),
)
rng = np.random.default_rng([3, K, N])
L, n, lk, pr = case(K, sb, kind, prior, N, rng)
full = PopulationModel(lk, pr)


class Counted(PopulationModel):  # records the value at every evaluation of the full catalogue
    def _ll_and_deta(self, value, S=None):
        self.trace.append(value)
        return super()._ll_and_deta(value, S)

    def expected_counts(self, value):  # the EM steps of the default start
        self.trace.append(value)
        return super().expected_counts(value)


def newton(v, H=None, steps=8, tol=0):  # one read per step: gradient at v, then the summary's mode
    S = SummaryModel(full.likelihoods, pr)
    out = [v]
    for _ in range(steps):
        S.condense(v, H=H)
        v = quiet(lambda: MAP(S, space="unconstrained", init=v, tol=1e-14).run()).value
        out.append(v)
    return out


best = newton(quiet(lambda: MAP(full, space="unconstrained").run()).value)[-1]
S = SummaryModel(full.likelihoods, pr).condense(best)
x = S.from_value(best)
lam, U = np.linalg.eigh(-fd_hessian(S.log_density_unconstrained_and_grad, x, h=1e-5))
C = (U / np.maximum(lam, 1.0)) @ U.T  # a smoothing scale can be unbounded at its mode
J = S.jacobian(x, 1e-6)
sd = np.sqrt(np.einsum("ij,jk,ik->i", J, C, J))
err = lambda v: float(np.max(np.abs(v - best) / sd))
stays = lambda es: next(
    (i for i in range(len(es)) if max(es[i:]) < 0.1), None
)  # reads until the error stays below 0.1
show = lambda name, es, at: print(
    f"{name:34s} below 0.1 after {stays(es)} | "
    + "  ".join(f"{p}: {es[p]:.2g}" for p in at if p < len(es)),
    flush=True,
)
print(f"K={K} s={sb} {kind} {prior} N={N:.0e} subset {n0:.0e}; error in sds after so many reads")


def lbfgs(init):
    m = Counted(full.likelihoods, pr)
    m.trace = []
    quiet(lambda: MAP(m, space="unconstrained", init=init, tol=1e-12).run())
    return [err(v) for v in m.trace]


e = lbfgs(None)
P = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500]
show("L-BFGS, cold", e, [*P, len(e) - 1])
keep = rng.multivariate_hypergeometric(n, n0, method="marginals")
sub = PopulationModel(bf.Likelihoods(L[keep > 0], lk.bins, weights=keep[keep > 0]), pr)
v0 = quiet(lambda: MAP(sub, space="unconstrained").run()).value
e = lbfgs(v0)
show("L-BFGS from the subset's mode", e, [0, *P, len(e) - 1])
Hs = SummaryModel(sub.likelihoods, pr).condense(v0).H * (N / n0)
show("summary, subset's curvature", [err(v) for v in newton(v0, Hs)], range(9))
show("summary, curvature from each read", [err(v) for v in newton(v0)], range(6))
if prior == "flat":  # online EM, the natural-gradient step of stochastic variational inference
    B = 1000
    m = N // B
    for name, step in (
        ("t^-0.6", lambda t: (t + 1) ** -0.6),
        *((f"{c}", lambda t, c=c: c) for c in (0.3, 0.1, 0.03)),
    ):
        nhat, out, t = v0 * (N + K), [err(v0)], 0
        for r in range(10):
            avg = 0.0
            for w in rng.multinomial(m, n / N, size=B):
                v = nhat / nhat.sum()
                nhat = nhat + step(t) * (
                    v * (L.T @ (w / (L @ v))) * (N / m) + 1 - nhat
                )  # 1: prior
                t += 1
                avg = avg + nhat
            out.append(err(avg / avg.sum()))  # the average over the last read
        show(f"minibatch EM, 1000/read, step {name}", out, [0, 1, 2, 3, 5, 10])
