# Scale up

This page says what makes a fit slow or large, and how to make it faster and smaller.

## What costs time

Every engine is built on one operation. It passes over the likelihood matrix $L$ to
compute $L\rho$, and back to compute $L^\top\big(w/(L\rho)\big)$, element by element. A
dense $N\times K$ matrix costs $O(NK)$ per pass. A sparse one costs O(number of non-zero
entries).

These timings come from `python benchmarks/bench_kernels.py --engines`, run on
2026-10-27 (the two larger dense rows with `bench_kernels(N, K)` on 2026-11-15) on one
thread (`OMP_NUM_THREADS=1`) of an Intel Xeon at 2.1 GHz. The engine
fits use `mock_1d(2000)` in 30 bins. Raw time misleads for samplers, so the table gives
each fit's smallest bulk effective sample size (ESS) too.

| operation | $N$ | $K$ | time | smallest bulk ESS |
|---|---|---|---|---|
| log-likelihood and its gradient, dense | 20,000 | 80 | 1.3 ms | |
| the same, dense | 200,000 | 100 | 18 ms | |
| the same, dense | 1,000,000 | 50 | 64 ms | |
| the same, sparse (`rtol=1e-6`, 56% of entries non-zero) | 20,000 | 80 | 1.7 ms | |
| one Gibbs sweep (a bin for every object) | 20,000 | 80 | 10 ms | |
| all per-object responsibilities | 20,000 | 80 | 8 ms | |
| a NUTS fit with the defaults, Dirichlet prior | 2000 | 30 | 36 s | 1402 |
| the same with `LogisticGP` | 2000 | 30 | 31 s | 4095 |
| a Gibbs fit with the defaults | 2000 | 30 | 2.8 s | 13 |
| a MAP fit | 2000 | 30 | 0.01 s | |
| a Laplace fit | 2000 | 30 | 0.4 s | |

Larger problems cost in proportion to $NK$, about 1 ns per entry of $L$.

At 56% non-zero entries, sparse storage is slower than dense; it pays only when far
fewer entries are non-zero.

The engines spend these passes differently:

- **NUTS** needs tens of gradient evaluations per draw. Its time grows roughly with
  $N\times K$.
- **Gibbs** costs one sweep per draw. Each sweep is cheap. When likelihoods are broad,
  successive draws are correlated, so compare *effective* draws per second.
- **MAP** with mix-SQP converges in tens of second-order iterations. EM, used for
  the other conjugate priors, needs one pass per iteration. It can need thousands of
  iterations when likelihoods are broad compared with the bins.
- **Laplace** costs a MAP fit and a Hessian from $2K$ gradient evaluations. Its
  importance correction then evaluates the log density at every proposal. **VB** costs
  about as much as EM.

## Making it faster

1. **Run chains in parallel.** `binference.infer(lk, n_jobs=-1)` uses one process per
   chain. Each process gets an equal share of the cores for its linear algebra. The
   random streams are the same as in a serial run, so the draws agree up to rounding.
   In scripts on macOS and Windows, put the call under `if __name__ == "__main__":`.
2. **Use sparse likelihoods.** Narrow likelihoods on many bins are mostly zeros, or
   nearly so. Every `from_*` constructor takes `rtol=`, which drops entries below
   `rtol` times each row's largest value, and `sparse=`. With the default
   `sparse=None` the result is stored sparse when few enough entries are left
   ({doc}`defaults <../reference/defaults>`). `lk.to_sparse(rtol=...)` does the same to
   likelihoods you already have. Sparse storage pays when only a small share of
   entries is non-zero.

   Smooth likelihoods, such as Gaussians, are never exactly zero, so they stay dense
   unless you set `rtol`. Set it when a dense table would not fit in memory
   ([Memory](#memory)), or when each likelihood covers a small share of the bins. The
   default, `rtol=0`, keeps every entry exactly. Truncation changes the likelihood:
   each object's $L_i\cdot\rho$ falls by at most `rtol` times its largest $L_{ik}$.
   That is a small relative change unless the population puts almost no mass where
   the object's likelihood peaks. Per-object records, such as
   `meta["outside_fraction"]`, are computed before truncation.
3. **Compress duplicates.** `lk.compress()` merges identical rows into one weighted
   row. Binned photometry, discrete measurements and unfolding data often shrink by
   orders of magnitude, and inference is unchanged.
4. **Choose bins deliberately.** Cost grows with $K$, but bins much wider than the
   population's features cause {term}`binning bias` ({doc}`bins`). A smoothness prior
   lets you use fine bins without noisy results.
5. **Draw what you need.** If the effective sample sizes are well above what you need,
   shorten a NUTS run, for example with `n_samples=500, n_warmup=500`. Under
   `method="auto"`, leave the run length to auto ({doc}`engines`). Always check the
   diagnostics afterwards.
6. **Threads.** Dense likelihoods use NumPy's BLAS threads for the matrix–vector
   products. Sparse likelihoods with at least two million stored entries are split into
   row blocks of about a million entries. Their products and Gibbs' label draws then run
   on as many threads as BLAS may use (Gibbs with integer weights draws its counts on one
   thread). That is every core by default, an equal share per
   process for parallel chains, and one under `OMP_NUM_THREADS=1`. The labels for a seed
   do not depend on the number of threads. For many small fits, set `OMP_NUM_THREADS=1`
   and run the fits in parallel instead.

   These timings come from `python benchmarks/sparse_threads.py`, run on 2026-12-06 on
   an 8-core, 16-thread AMD Ryzen 7 9800X3D while other jobs kept the load average
   between 5 and 15, so the 16-thread figures are not those of an idle machine. Each is
   the best of seven runs. The matrix has $N=10^5$ rows, $K=10^4$ bins and 300 adjacent
   stored entries per row.

   | operation | 0.3.0 | 1 thread | 16 threads |
   |---|---|---|---|
   | label draws | 0.24 s | 0.18 s | 0.14 s |
   | $L x$ | 13 ms | 14 ms | 6 ms |
   | $L^\top y$ | 14 ms | 14 ms | 7 ms |

   Thirty Gibbs draws of one chain (best of three) took 12.4 s with 0.3.0's kernels,
   8.0 s with the row blocks on one thread and 7.7 s on 16 threads: most of the gain
   comes from the per-block label sampler, not from the threads. The fit used
   `mock_2d(20000)` on a $100\times100$ grid, stored sparse with `to_sparse(1e-8)`, about
   1,800 entries per row.

## Memory

A dense float64 likelihood matrix takes $8NK$ bytes: 160 MB for $N=10^6$ and $K=20$.
Sparse storage keeps 12 bytes per non-zero entry: 8 for the value and 4 for its column.
Beyond $2^{31}$ entries it keeps 16, and it adds 4 or 8 bytes per row. The constructors
build the matrix in blocks of rows of at most `BLOCK_ENTRIES` entries
({doc}`defaults <../reference/defaults>`), and store each block before the next. A
sparse build therefore holds about twice the stored entries, never the $8NK$ bytes of
the dense matrix. With `sparse=None`, blocks above the fill limit are held dense until
the total decides, so a sparse result can briefly hold those blocks at 8 bytes per entry. The exception is `from_density` with a function, which
returns every row at once. The per-object methods
(`assignment_probabilities`, `predict_proba`, `log_predictive`) work through the objects
`chunk` at a time, so beyond their output they hold only one chunk's rows. A response
inferred with the population is the exception: its rows differ per draw, so those
methods hold one $N\times K$ block per draw used.
