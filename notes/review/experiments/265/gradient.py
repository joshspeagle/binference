"""Time of one gradient of demo.py's summary on one thread, from the saved summary.pkl."""

import time

import numpy as np
from threadpoolctl import threadpool_limits

from demo import load_summary

S, _ = load_summary()
S.H = S.H.astype(np.float32)
v = S.rho0 * (1 + 1e-4 * np.sin(np.arange(S.rho0.size)))


def ms(n=40):
    S._ll_and_deta(v)
    t = time.perf_counter()
    for _ in range(n):
        S._ll_and_deta(v)
    return 1e3 * (time.perf_counter() - t) / n


with threadpool_limits(1):
    print(f"with {len(S.wk)} objects kept: {ms():.0f} ms")
    S.wk = S.wk[:0]
    print(f"the expansion alone: {ms():.0f} ms")
