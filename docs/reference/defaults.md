# Defaults

This page lists the thresholds and run-time defaults that the code sets as named
constants; each function's parameter defaults are in its signature on the
{doc}`API pages <api/index>`. The tables are generated from the code. Every engine
takes `rng=None`, which draws fresh entropy from the operating system: pass a seed for
reproducible draws. Names that start with an underscore are internal: they are listed to
explain behaviour, not as settings to change.

<!-- defaults:start -->

## Results and diagnostics

| Name | Value | Module | What it controls |
|---|---|---|---|
| `TAIL_QUANTILES` | `(0.05, 0.95)` | `binference.diagnostics` | Quantiles whose indicators define the tail ESS. |
| `K_HAT_MAX` | `0.7` | `binference.diagnostics` | Pareto k-hat at or above which importance sampling is unreliable, reached from about 2,000 weights; with n weights the limit is min(1 - 1/log10(n), K_HAT_MAX). |
| `PSIS_MIN_WEIGHTS` | `5` | `binference.diagnostics` | Fewest importance weights `psis` takes. Smoothing fits a tail of more than four weights (see `PSIS_TAIL`), which needs at least 21: with fewer, unequal weights get k_hat = inf and are not smoothed. |
| `PSIS_TAIL` | `(0.2, 3)` | `binference.diagnostics` | The generalised Pareto is fitted to the ceil(min(a n, b sqrt(n))) largest of n weights, for (a, b) these. |
| `N_DRAWS` | `500` | `binference.results` | Population draws the per-object methods use by default. |
| `RHAT_MAX` | `1.01` | `binference.results` | Largest split R-hat that `PopulationResult.check` accepts by default. |
| `ESS_MIN_PER_CHAIN` | `100` | `binference.results` | Smallest bulk and tail ESS per chain that `PopulationResult.check` accepts by default. |
| `MIXING_MIN_DRAWS` | `8` | `binference.results` | Chains shorter than this many draws get no R-hat or ESS, and `PopulationResult.check` flags them, as it flags constant chains. |
| `EBFMI_MIN` | `0.3` | `binference.results` | `PopulationResult.check` warns when a NUTS chain's E-BFMI is below this. |
| `MAX_DEPTH_SHARE` | `0.05` | `binference.results` | `PopulationResult.check` warns when a larger share of NUTS iterations hit `max_depth`. |
| `SAMPLE_VARIANCE_MAX` | `1` | `binference.results` | `PopulationResult.check` warns when the summed Monte Carlo variance of likelihoods from samples exceeds this. |
| `INJECTIONS_MIN_RECOVERED` | `20` | `binference.results` | Fewest recovered injections per bin before a selection from injections widens the total enough that the prior pulls it low. |
| `INJECTIONS_SPARSE_SHARE_MAX` | `0.1` | `binference.results` | Largest share of the population allowed in bins with fewer recoveries than `INJECTIONS_MIN_RECOVERED`. |
| `EMPTY_SUPPORT_MAX` | `0.1` | `binference.results` | A bin whose data support is below this many objects is empty as far as the data tell. |
| `EMPTY_SHARE_MAX` | `0.1` | `binference.results` | Largest share of the population that a prior may put into bins the data leave empty (see `EMPTY_SUPPORT_MAX`). |

## Engines

| Name | Value | Module | What it controls |
|---|---|---|---|
| `_INIT_BUFFER` | `75` | `binference.engines._nuts_core` | Iterations of the first fast phase of Stan-style warm-up. |
| `_BASE_WINDOW` | `25` | `binference.engines._nuts_core` | Iterations of the first slow window of Stan-style warm-up; each next one is twice as long. |
| `_TERM_BUFFER` | `50` | `binference.engines._nuts_core` | Iterations of the last fast phase of Stan-style warm-up. |
| `_MAX_ENERGY_ERROR` | `1000` | `binference.engines._nuts_core` | A leapfrog step whose energy rose by more than this since the trajectory's start (or became non-finite) is a divergence. |
| `INTERIOR_START_ITER` | `50` | `binference.engines.base` | Most regularised EM steps of the start of Gibbs and of MAP's EM and L-BFGS paths when `init` is `None`. |
| `PROPOSAL_FACTOR` | `2` | `binference.engines.laplace` | Importance proposals per draw when `n_proposals` is `None` (at least `diagnostics.PSIS_MIN_WEIGHTS` in all, the fewest `diagnostics.psis` takes). |
| `EIGEN_FLOOR` | `1e-08` | `binference.engines.laplace` | Eigenvalues of a Hessian that is not positive definite are raised to this times the largest (at least one). |
| `_TARGET_ACCEPT` | `0.8` | `binference.engines.nuts` | `target_accept` when it is `None`, except for logistic priors. |
| `_TARGET_ACCEPT_LOGISTIC` | `0.9` | `binference.engines.nuts` | `target_accept` for logistic priors when it is `None`. |
| `_DENSE_MAX_DIM` | `500` | `binference.engines.nuts` | Up to this many dimensions, `metric="auto"` is dense for logistic priors and warm-up starts their metric from the curvature averaged over every chain's position; above it, `"auto"` is diagonal, the metric starts from the identity and the centring weights come from one chain's curvature. |
| `_CENTRING_MAX_SD` | `0.28` | `binference.engines.nuts` | Logistic priors stay non-centred when the median spread of the modes' log-scales given the field exceeds this. |
| `_GEOMETRY_ITER` | `25` | `binference.engines.nuts` | Warm-up iteration of the partial centring of logistic priors, or the first slow window's start if that is earlier. |
| `_DUAL_AVERAGING` | `(10, 0.05, 0.75)` | `binference.engines.nuts` | `t0`, `gamma` and `kappa` of the dual-averaging step-size adaptation. |
| `_ROUNDOFF` | `1000` | `binference.engines.optimize` | A MAP run that can no longer improve its objective in floating point is converged when its optimality gap is below this many times `tol`. |
| `_MIXSQP_START_ITER` | `10` | `binference.engines.optimize` | Regularised EM steps of mix-SQP's start when `init` is `None`. |

## Priors

| Name | Value | Module | What it controls |
|---|---|---|---|
| `_TINY` | `1e-300` | `binference.priors.base` | Floor of drawn fractions and rates, so that their logarithms stay finite. |
| `_DEFAULT_SPREAD` | `4` | `binference.priors.logistic` | Size of the half-normal prior on the standard deviation of the log-fractions around their trend that the default `scale` of `LogisticRandomWalk` keeps to on many bins. |
| `_KERNELS` | `{'rbf': (None, 1.3), 'matern52': (2.5, 1.8), 'matern32': (1.5, 2.2), 'matern12': (0.5, 8.5)}` | `binference.priors.logistic` | Smoothness `nu` (`None` for the RBF) and resolution factor `f` of each kernel of `LogisticGP`: `m` sines resolve length scales down to `f` times the box half-width over `m`. |
| `_BASIS_PER_BIN` | `4` | `binference.priors.logistic` | Most basis functions of `LogisticGP` per bin on each axis when `n_basis` is `None`. |
| `_MAX_BASIS` | `1024` | `binference.priors.logistic` | Most basis functions of `LogisticGP` in all when `n_basis` is `None`. |

## Inputs

| Name | Value | Module | What it controls |
|---|---|---|---|
| `DEFAULT_CHUNK` | `4096` | `binference._kernels` | Objects per block of the chunked likelihood kernels. |
| `MIN_EVIDENCE` | `1e-250` | `binference._kernels` | An object whose normalised evidence is below this is impossible. |
| `SPARSE_FILL` | `0.1` | `binference._kernels` | Likelihoods are stored sparse below this share of non-zero entries. |
| `BLOCK_NNZ` | `1048576` | `binference._kernels` | Stored entries per row block of a CSR likelihood matrix, whose products and label draws run block by block on as many threads as BLAS may use; a matrix with fewer than two blocks' entries is one block, run on the calling thread. |
| `MAX_ELEMENTS` | `4194304` | `binference._quadrature` | Most function values a quadrature evaluates in one call. |
| `EDGE_INSET` | `1e-09` | `binference._quadrature` | How far inside a cell, as a fraction of its width, the check rule reads its ends: a jump closer to an edge goes unseen, and one exactly on an edge reads as the inside value. |
| `CONFIRM_SHARE` | `0.9` | `binference._quadrature` | Share of a cell's largest point value that a cell holding that point must read for it to count as confirmed; below it, those cells are refined until one does. A function continuous at the point gets there as the cells shrink. |
| `MAX_GRADE` | `1` | `binference._quadrature` | A cell may be at most two to this power times as wide as the cell across one of its faces: a feature just past the face can fall between the points of a much wider cell. |
| `EVAL_BUDGET` | `16777216` | `binference._values` | Most values a density function returns per call when values are drawn (2**24 floats are 128 MB). |
| `DEFAULT_OVERSAMPLE` | `{1: 8, 2: 4}` | `binference.basis` | Quadrature cells per order-1 component and axis when `oversample` is `None`, by dimension (2 above two dimensions; order 0 takes 1). |
| `OUTSIDE_THRESHOLD` | `0.9` | `binference.likelihoods` | An object with more than this share of its likelihood outside the bins is mostly outside. |
| `OUTSIDE_SHARE` | `0.1` | `binference.likelihoods` | A warning is raised when more than this share of the objects are mostly outside the bins. |
| `FEW_SAMPLES_SHARE` | `0.1` | `binference.likelihoods` | `from_samples` warns when more than this share of the objects have fewer than `min_samples` effective samples. |
| `REPRESENTATION_SHARE` | `0.5` | `binference.likelihoods` | A warning is raised when more than this share of posterior rows sum to one only under the other `representation`. |
| `REPRESENTATION_RTOL` | `0.01` | `binference.likelihoods` | Relative tolerance within which a posterior row counts as summing to one. |
| `BLOCK_ENTRIES` | `1048576` | `binference.likelihoods` | Constructors build and store likelihoods in blocks of rows with at most this many entries (at least one row), so they hold the stored values and a few blocks. |
| `NORMALISED_TOL` | `0.002` | `binference.model` | A raw array warns that it may hold posteriors when every row sums to 1 within this: wide enough for single precision and for values rounded to three decimals. |
| `MIGRATION_ATOL` | `0.001` | `binference.response` | With `efficiency`, columns that sum to one within this are divided by their sum (a migration matrix off by rounding); a warning is raised for the others. |

## Selection

| Name | Value | Module | What it controls |
|---|---|---|---|
| `STEEP_RATIO` | `2` | `binference.selection` | A selection that changes by more than this factor between neighbouring bins raises a warning. |
| `S_FLOOR` | `1e-12` | `binference.selection` | Smallest detection probability a draw of an inferred selection takes. |

## Validation

| Name | Value | Module | What it controls |
|---|---|---|---|
| `SBC_MAX_BINS` | `20` | `binference.validation` | Most bins of an SBC rank histogram when `n_bins` is `None`. |
| `SBC_SIMULATIONS_PER_BIN` | `5` | `binference.validation` | Fewest simulations per bin of an SBC rank histogram when `n_bins` is `None`. |

<!-- defaults:end -->
