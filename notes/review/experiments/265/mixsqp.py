"""Iterations of the package's mix-SQP on mode.py's flat-prior catalogues; each needs one pass for the
gradient and curvature and at least one more for the line search."""

import numpy as np
from binference.engines import MAP

from summary import PopulationModel, case, quiet

for sb, kind, N in ((1.0, "bimodal", 10**6), (0.5, "steep", 10**8)):
    _, _, lk, pr = case(20, sb, kind, "flat", N, np.random.default_rng([3, 20, N]))
    m = PopulationModel(lk, pr)
    r = quiet(lambda: MAP(m).run())
    print(
        kind,
        f"N={N:.0e}",
        r.info["algorithm"],
        r.n_iter,
        "iterations after 10 EM steps, converged",
        r.converged,
    )
