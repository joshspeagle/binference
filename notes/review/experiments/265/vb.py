"""Passes the package's variational engine makes on mode.py's flat-prior catalogues."""

import numpy as np
from binference.engines import MeanFieldVB

from summary import PopulationModel, case, quiet

for sb, kind, N in ((1.0, "bimodal", 10**6), (0.5, "steep", 10**8)):
    _, _, lk, pr = case(20, sb, kind, "flat", N, np.random.default_rng([3, 20, N]))
    model = PopulationModel(lk, pr)
    r = quiet(lambda m=model: MeanFieldVB(m).run())
    print(
        f"{kind} N={N:.0e}: {r.info['n_iter']} iterations, converged: {r.info['converged']}",
        flush=True,
    )
