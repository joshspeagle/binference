# Catalogues larger than memory

All-sky surveys have $10^8$ to $10^9$ objects, and their table of likelihoods $L_{ik}$ does not
fit in memory. This design proposes how binference should fit them
([#265](https://github.com/joshspeagle/binference/issues/265)). It is not implemented yet.

Unless a table says otherwise, timings are from 2026-12-26 on a cloud virtual machine with 4
cores of an Intel Xeon at 2.3 GHz, 15 GB of memory and a virtual disk that reads 2 to 3 GB/s. The
scripts and their outputs are in
[`notes/review/experiments/265/`](https://github.com/joshspeagle/binference/tree/main/notes/review/experiments/265).

## Recommendation

A *pass* reads every object's likelihoods once. A catalogue on disk makes passes slow, so the
design keeps their number small.

1. **Hold likelihoods in batches.** A batch is a block of rows that is read from disk or built
   from the objects' measurements when it is needed. Looping over the batches then gives MAP,
   Laplace, NUTS, Gibbs and VB the same result as in memory, at one pass per evaluation of the
   likelihood.
2. **Fit from a summary.** Two to four passes replace the catalogue by the value, gradient and
   curvature of its log-likelihood near the mode, plus the few objects that this expansion
   describes poorly. NUTS and Laplace sample the summary in memory, at a cost that does not
   depend on the number of objects. One more pass bounds the error.
3. **Do not yet offer a sampler that estimates the gradient from a random subset at every step.**
   The summary gives the same saving without the noise of that estimate. Langevin dynamics was
   the only such sampler tested here.
   [#299](https://github.com/joshspeagle/binference/issues/299) covers samplers that tolerate the
   noise better.

## Memory today

`PopulationModel` holds the whole table, and every engine reads all of it at each step. On a
$100\times100$ grid with Gaussian errors of 2.4 cells, `from_gaussian(rtol=1e-4)` stores 329
entries per object, which is 4.0 kB. Building the table [needs about twice its
size](../guides/performance.md#memory), so 16 GB holds a fit to about two million objects.
Parallel NUTS chains can each hold a copy as well.

Vectors with one number per object also become large. The weights, the log-scales and the
evidences $L_i\cdot\rho$ take 24 GB at $10^9$ objects, so they too have to stay in batches.

Engines and results read the table and the weights directly in about 20 places. Sums over sparse
tables already run on threads over blocks of $2^{20}$ entries.

## Cost of a pass

One pass computes the log-likelihood and its gradient. The test catalogue has Gaussian errors of
2.4 cells on a $100\times100$ grid, with each object's likelihood cut to a $17\times17$ window
(289 entries). Four threads each take a batch of about $2^{20}$ entries, compute its sums, and
add them in batch order. The table gives the median of three passes. The files are more than
twice the size of memory.

| Source of the rows | Objects | File | Time | Time per entry | Memory |
|---|---|---|---|---|---|
| float64 values, int32 columns | $10^7$ | 34.7 GB | 16.5 s | 5.7 ns | 0.13 GB |
| float32 values, uint16 columns | $2\times10^7$ | 34.7 GB | 15.8 s | 2.7 ns | 0.17 GB |
| the same file, memory-mapped | $2\times10^7$ | 34.7 GB | 21.7 s | 3.8 ns | page cache |
| built from the measurements | $2\times10^7$ | none | 12.1 s | 2.1 ns | 0.82 GB, of which 0.64 GB is the measurements |

- **Exactness.** Rows built in batches give the log-likelihood of the stored float64 table to all
  printed digits. On $10^5$ objects held in memory, the package's own kernel and the batches give
  the same log-likelihood, and expected counts equal to $3\times10^{-16}$.
- **Compact storage.** The float32 file halves the reading time and changes the fit by $10^{-7}$
  posterior standard deviations at $10^6$ objects in the one-dimensional test below. Arithmetic
  stays in float64.
- **Rows built from measurements.** Building a Gaussian row on its window is faster than reading
  it from this disk and needs no file. The package's constructor evaluates all $10^4$ cells for
  every object and took about 1500 ns per stored entry on one thread. The window version took 9
  ns.

At $10^9$ objects with 300 entries each, the compact file holds 1.8 TB. The measured rate
extrapolates to 14 minutes per pass. The engines as they stand would need the following.

| Engine | Passes | At $10^9$ objects |
|---|---|---|
| NUTS, one chain of the fit in [#268](https://github.com/joshspeagle/binference/issues/268) | 180,000 | 4.7 years |
| Gibbs, 1500 default sweeps, with the chains sharing each pass | 1500 | 14 days, and more to draw labels |
| MAP by mix-SQP (Dirichlet priors with $\alpha_k\ge1$) | about 20 | 5 hours |
| MAP by L-BFGS (`LogisticGP`) | about 1600 | 2 weeks |
| VB, two test catalogues with 20 bins | 140, and over 10,000 | 1.4 days to over 3 months |
| MAP, NUTS or Laplace from a summary | 3 to 5 | 1 to 2 hours of passes |

The last row uses the times of the 35 GB test below, 20 s per fitting pass and 60 s for the check
pass, against 16 s for a plain pass.

## One interface for the data

A model holds one object for its likelihoods, and every engine and result asks that object for
sums. It has four methods: the log-likelihood with its expected counts at one population, the
log-likelihood at many populations, a draw of the label counts for Gibbs, and the curvature.
There are three implementations.

- **Table.** The arrays held today.
- **Batches.** The same block loop as today. A block is a view of the table, a read from a file
  or a call that builds rows.
- **Summary.** The expansion described below, plus the rows it keeps. It has no label counts, so
  Gibbs, VB and EM do not use it.

This change comes first and does not alter results. Without it, batches and the summary would
each need their own version of every engine.

## Storing and building batches

`Likelihoods` gains two constructors and two methods.

```python
lk = Likelihoods.from_batches(build, N)  # build(slice) returns the Likelihoods of those rows
lk.save("catalogue/")                    # one file per batch, float32 values by default
lk = Likelihoods.open("catalogue/")
for part in lk.batches():                # each part is an ordinary Likelihoods
    p = result.predict_proba(part)
```

- **Inputs.** `build` can call any existing constructor on a slice of the inputs, so every input
  type works without a second set of constructors.
- **Opening pass.** `N`, `nnz`, the total weight, the data support of each bin and a random
  subset come from one pass, which `save` makes while it writes.
- **Per-object values.** A batch keeps its objects' weights, log-scales and metadata. On the
  whole catalogue, attributes with one entry per object raise an error that points to
  `batches()`.
- **Per-object outputs.** The loop above covers all of them. Methods that take `idx=` read only
  the batches they need.
- **Reading.** Threads read batches directly into their own buffers, which was faster than
  memory-mapping.
- **Indices.** Columns are stored as uint16 below 65,536 bins, and as int32 above. Rows that are
  contiguous windows need one starting cell per object instead, which would make the file a third
  smaller.
- **Order.** Objects sorted by position give batches that touch few bins, and curvature then
  comes from dense products of small blocks. A sorted file has no random blocks, so the random
  subset is stored separately.

(ltm-tolerance)=
### Approximations must tighten with the number of objects

Truncating small entries shifts the fit by a fixed amount, while the posterior narrows as
$N^{-1/2}$. The shift in units of the posterior's width therefore grows as $N^{1/2}$. The table
gives the largest shift over 50 one-dimensional bins with errors of about one bin width.

| `rtol` | Shift at $10^6$ objects | Scaled to $10^9$ objects |
|---|---|---|
| $10^{-2}$ | 0.15 sd | 4.6 sd |
| $10^{-3}$ | 0.014 sd | 0.43 sd |
| $10^{-4}$ | 0.0015 sd | 0.05 sd |
| $10^{-6}$ | 0.00001 sd | 0.0005 sd |

The shift is about $0.015\,\mathtt{rtol}\sqrt N$ standard deviations here. Fits of any size
should warn when $\mathtt{rtol}\sqrt N$ exceeds 5.

## Fitting from a summary

### The expansion

The log-likelihood of the catalogue is $\ell(\rho)=\sum_i w_i\log(L_i\cdot\rho)$. Let $\rho_0$ be
a population near the mode, and let $u_i = L_i\cdot(\rho-\rho_0)/(L_i\cdot\rho_0)$ be the
relative change of object $i$'s evidence. Then $\log(1+u_i)=u_i-u_i^2/2+\dots$ gives

$$
\ell(\rho)\approx \ell(\rho_0)+g\cdot(\rho-\rho_0)-\tfrac12(\rho-\rho_0)^\top H(\rho-\rho_0),
$$

$$
g=\sum_i \frac{w_iL_i}{L_i\cdot\rho_0},\qquad
H=\sum_i \frac{w_iL_iL_i^\top}{(L_i\cdot\rho_0)^2}.
$$

One pass gives $\ell(\rho_0)$, $g$ and $H$. The prior, the selection term and the map from the
unconstrained coordinates to $\rho$ stay exact. The expansion is in $\rho$ itself, so it remains
valid where a bin's fraction approaches zero. A Gaussian approximation in log-ratios (the Laplace
engine) fails there.

The expansion improves with $N$ because the data determine each evidence more precisely, so the
$u_i$ shrink. Its error is $\sum_i w_iu_i^3/3$ to leading order, which falls as $N^{-1/2}$ for a
fixed population and grid. Drawing objects for $H$ ({ref}`below <ltm-kept>`) adds an error that
depends on the number drawn and does not fall with $N$.

For MAP, Laplace and NUTS, users choose it with one argument of `infer`, `likelihood="exact"` or
`"summary"`. The default is exact for a table and the summary for batches. An options object
(`Summary(leverage=0.001, draws=64, limit=0.1, ...)`) sets its thresholds. The result keeps the
full catalogue's model, so per-object outputs do not depend on the choice.

Quadratic expansions are an established tool for large data sets. {cite:t}`huggins2017` use them
as approximate sufficient statistics for generalised linear models, collected in one pass.
{cite:t}`bardenet2015` use a second-order expansion at the maximum as a proxy inside a
subsampling sampler. They find that subsampling performs well only where the posterior is close
to Gaussian.

(ltm-kept)=
### Objects kept exactly

Objects in nearly empty regions have large $u_i$, whatever the size of the catalogue. Their
leverage

$$
h_i=\frac{1}{W}\sum_k \frac{r_{ik}^2}{\rho_{0,k}},\qquad
r_{ik}=\frac{L_{ik}\rho_{0,k}}{L_i\cdot\rho_0},\qquad W=\sum_i w_i,
$$

is about the posterior variance of $u_i$ when each object's bin is known, and a lower estimate
when likelihoods overlap. It costs one more sparse product in the same pass. Objects with $h_i$
above a threshold stay in the summary as ordinary rows. At the maximum of the likelihood
$\sum_iw_ih_i\le K$, whatever $N$ is, so a threshold of 0.001 keeps at most $1000K$ objects. The
tests kept far fewer. The one with 20 million objects used 0.0003 and kept 18,500.

Leverage also sets which objects define $H$. Each object enters with probability
$\min(1, 20000\,h_i)$ and the inverse weight, so sparse regions keep all their objects and dense
ones a small share. This choice follows the coresets of {cite:t}`huggins2016`, which sample
objects by their influence. The test drew 1.9 of 20 million objects.

### Algorithm

1. Fit a random subset in memory and take its mode as $\rho_0$.
2. Make a pass at $\rho_0$ for $\ell$, $g$, the kept objects and the sample for $H$.
3. Find the mode of the summary with the exact prior, and move $\rho_0$ there.
4. Repeat steps 2 and 3 until the mode moves by a small part of the posterior's width. Halve a
   move that lowers the exact log-posterior.
5. Run NUTS, Laplace or L-BFGS on the summary.
6. Make a check pass.

This is the iteration of mix-SQP (sequential quadratic programming for mixture proportions),
which MAP uses for Dirichlet priors with $\alpha_k\ge1$, started from a subset and extended to
every prior. The two should become one routine, with non-negative least squares as the inner
solver for Dirichlet priors and L-BFGS for the others.

### Check

The last pass evaluates the exact log-likelihood at 64 posterior draws. Let $\sigma_\Delta$ be
the standard deviation over the draws of the exact minus the summary log-likelihood. Reweighting
the draws to the exact posterior moves any posterior mean by at most about $\sigma_\Delta$ of its
own standard deviation, by the Cauchy–Schwarz inequality. The result is marked approximate when
$\sigma_\Delta$ exceeds a limit (0.1 is proposed). A second fit can then keep more objects and
draw more for $H$.

### Accuracy

The test compares NUTS on the summary with NUTS on the exact likelihood, with 4 chains of 1000
draws each. Measurements are one-dimensional with one error size, so an exact fit to any number
of objects needs only a few thousand weighted rows. *Shift* is the largest difference of a bin's
posterior mean, in posterior standard deviations. Two exact runs with different seeds differ by
0.03 to 0.11, which is the resolution of the test.

The left pair of results tests the expansion alone, with $H$ summed over every object at the
exact mode and no object kept. The right group follows the whole algorithm, from a random subset
of 1% of the objects (at least 2000). It keeps objects with $h_i>0.001$ and samples $H$. The
check pass is not counted.

| Population, prior | Bins | Error (bins) | Objects | Expansion: $\sigma_\Delta$ | Shift | Algorithm: passes | Kept | $\sigma_\Delta$ | Shift |
|---|---|---|---|---|---|---|---|---|---|
| Two peaks, `Dirichlet(1)` | 20 | 1 | $10^4$ | 0.51 | 0.18 | 2 | 412 | 0.07 | 0.07 |
| | 30 | 1 | $10^5$ | 0.34 | 0.11 | 3 | 1135 | 0.09 | 0.07 |
| | 20 | 1 | $10^6$ | 0.07 | 0.08 | 3 | 0 | 0.08 | 0.08 |
| | 20 | 1 | $10^8$ | 0.01 | 0.08 | 3 | 0 | 0.04 | 0.11 |
| Two peaks, `LogisticGP()` | 30 | 1 | $10^5$ | 0.18 | 0.09 | 3 | 1090 | 0.05 | 0.05 |
| | 30 | 2 | $10^6$ | 0.05 | 0.05 | 3 | 0 | 0.05 | 0.04 |
| | 30 | 2 | $10^8$ | 0.01 | 0.04 | 3 | 0 | 0.06 | 0.04 |
| Steep, `Dirichlet(1)` | 20 | 0.5 | $10^5$ | 1.07 | 0.23 | 4 | 824 | 0.08 | 0.06 |
| | 20 | 1 | $10^6$ | 0.56 | 0.24 | 3 | 477 | 0.07 | 0.07 |
| | 20 | 0.5 | $10^7$ | 0.29 | 0.13 | 3 | 768 | 0.08 | 0.06 |

The two-peaked population has a floor of 5%. The steep one falls by five decades over the grid,
so some of its bins hold almost no objects. With the whole algorithm the standard deviations
agree to 7%, as they do between two exact runs. At $10^8$ objects most of $\sigma_\Delta$ comes
from the sampling of $H$.

(ltm-modes)=
### Passes to the mode

The table counts the passes until the largest error over the bins stays below 0.1 posterior
standard deviations. The subset holds 10% of the first catalogue and 1% of the others. Its mode
is 2 to 18 standard deviations away.

| Method | Two peaks, `Dirichlet(1)`, $10^6$, 20 bins | Steep, `Dirichlet(1)`, $10^8$, 20 bins | Two peaks, `LogisticGP()`, $10^8$, 30 bins |
|---|---|---|---|
| L-BFGS from the default start | 114 | 57 | 1610 |
| L-BFGS from the subset's mode | 72 | 151 | 1515 |
| Subset's mode, then the summary | 2 | 2 | 1 |
| Minibatch EM, error after 10 passes | 1.1 to 1.8 sd | 1.4 to 2.0 sd | not applicable |

For these Dirichlet priors MAP uses mix-SQP by default, which also works with the exact
curvature. It took 3 to 4 iterations after 10 EM steps on the first two catalogues, or about 20
passes. A start from the subset's mode was not tried there.

### A catalogue of 35 GB

The full route ran on $2\times10^7$ objects on a $100\times100$ grid under
`LogisticGP(n_basis=20)`, which has 403 sampled dimensions. #268 reports this fit with $10^5$
objects.

| Step | Time |
|---|---|
| Fit $2\times10^5$ objects in memory | 55 s |
| Three passes, each followed by the curvature and the summary's mode | 327 s |
| NUTS on the summary, 4 chains of 250 warm-up and 250 sampling draws | 1073 s |
| Check pass with 64 draws | 60 s |

- **Convergence of the mode.** It moved by 130, 10 and 0.24 posterior standard deviations,
  measured over all directions together. Finding the first mode took 178 s, because a 1% subset
  is a poor start. A larger subset is worth testing.
- **Sampling.** NUTS needed 39 gradients per draw, without divergences. The largest R-hat was
  1.06 and the smallest bulk ESS 53, so a real analysis needs a longer run.
- **Check.** $\sigma_\Delta$ was 0.08 with 18,500 objects kept ($h_i>0.0003$). An earlier run
  kept 3500 ($h_i>0.001$) and drew a quarter as many for $H$. It gave 0.18, above the proposed
  limit of 0.1, and sampled in 516 s. The two changes were not tested separately. Four times the
  draws halve the sampling error of $H$, which could explain most of the difference. Kept objects
  take most of each gradient's time, so more draws for $H$ is the cheaper change.
- **Truncation.** The windows drop entries up to about $10^{-3}$ of each row's largest, which is
  near the limit proposed above for this $N$.
- **Memory.** The process peaked at 6.3 GB, most of it for the objects drawn for $H$.

NUTS needed another starting metric. The engine raises eigenvalues of the curvature below
$10^{-6}$ of the largest to the smallest one above that. The largest here is $7\times10^7$, so
directions that only the prior constrains get too small a variance, and warm-up reached the
maximum tree depth of 10 by the fourth draw. The prototype uses the absolute eigenvalues, with a
floor of $10^{-3}$. Its first draws took 38 gradients on average.

The posterior mean differs from the true population by 1.9 standard deviations (root mean square
over the 4817 cells with more than 1000 objects). The check pass makes the summary an unlikely
cause. The 20 basis functions per axis cannot follow the true map, and the population varies
inside the cells (`misfit.py`). Large catalogues need finer grids and larger bases.

## Merging near-identical objects

Two objects with nearly the same measurement and error have nearly the same likelihood. The test
groups them on a grid of spacing $a$ in $(x/\sigma, \log\sigma)$, with one weighted row at each
group's mean.

| Objects | Inputs per object | $a$ | Rows left | Largest shift |
|---|---|---|---|---|
| $10^6$ | 2 (value, error) | 0.125 | 11,797 | 0.03 sd |
| $10^8$ | 2 | 0.125 | 21,509 | 0.25 sd |
| $10^8$ | 2 | 0.03125 | 246,206 | 0.02 sd |
| $10^6$ | 3 (two values, common error) | 0.25 | 97,104 | 0.08 sd |
| $10^6$ | 4 (two values, two errors) | 0.25 | 333,926 | 0.08 sd |

The error grows as $N^{1/2}$, by the argument {ref}`above <ltm-tolerance>`, and is second order
in $a$. Keeping it fixed for $D$ inputs per object needs a number of groups that grows as
$N^{D/4}$, which at $D=4$ is as fast as the catalogue. Merging therefore pays for one measured
value, or two with a common error. Passes are cheap in those cases and the summary covers them
without a growing error, so merging is not proposed now. Users can already group such objects
themselves and pass the counts as `weights`.

## What each engine does

| Engine | Catalogue in batches |
|---|---|
| MAP | The summary's steps 1 to 4 for every prior. The final pass gives the exact gradient, so convergence is checked on the whole catalogue. |
| NUTS, Laplace | On the summary, with the check pass. `likelihood="exact"` loops over the batches instead, at one pass per gradient, with a warning that states the expected time. |
| Gibbs | One exact pass per sweep, with a warning that states the expected time. Useful for a catalogue slightly larger than memory. |
| VB | One exact pass per iteration, with the same warning. With the default tolerance it had not converged after 10,000 iterations on one of the two test catalogues. |
| Bootstrap | Refused at first. One pass can later accumulate the gradients of many replicates. |
| `"auto"` | The summary with NUTS. |

The summary can also help catalogues that fit in memory. Its gradient reads the non-zero entries
of $H$, one for each pair of bins that some object covers. On the $100\times100$ grid there are
$1.1\times10^7$, as many as the entries of 33,000 objects. One gradient took 3 ms on one thread
for the 35 GB catalogue, and 26 ms with the 18,500 kept objects. In #268 the gradient over $10^5$
objects took 40 ms.

## Subsampling at every step

**MAP and VB.** Minibatch methods replace the sums over objects by estimates from a random subset
({cite:t}`hoffman2013` for VB). Minibatch EM is close to the update of stochastic variational
inference when every bin holds many objects. With 1000 subsets per pass and four choices of the
step size, it stayed more than one standard deviation from the mode after 10 passes
({ref}`table above <ltm-modes>`). Minibatch VB itself was not tested. No convergence check is
proposed for it, because the summary replaces it.

**NUTS.** {cite:t}`betancourt2015` shows that subsampling the data inside a Hamiltonian
trajectory destroys the efficient exploration that the method relies on.

**Stochastic-gradient Langevin dynamics.** With a random subset holding a share $m/N$ of the
catalogue, the noise of the gradient widens the posterior by a factor of about
$\sqrt{1+\varepsilon(1+N/m)/4}$ at step $\varepsilon$ in coordinates scaled so that the posterior
covariance is the identity. For $N/m=100$ the measured factors are 1.88, 1.22 and 1.13 at
$\varepsilon=0.1$, 0.02 and 0.01, where the formula gives 1.88, 1.23 and 1.12. The last of these
needs 4 passes per independent draw. For strongly log-concave posteriors,
{cite:t}`nagapetyan2017` show that a target accuracy costs about the same for every subset size
unless control variates (a cheap approximation of each term whose total is known) reduce the
noise. {cite:t}`baker2017` show that control variates make the cost independent of $N$ for
log-concave posteriors. The control variate is the second-order expansion that the summary
already uses.

**Samplers that tolerate noisy gradients.** {cite:t}`behroozi2026` reports that ray tracing,
which moves at constant speed, tolerates about 250 times more gradient variance than Hamiltonian
Monte Carlo at one step size on a Gaussian in 10,000 dimensions. {cite:t}`sommer2026` find that
gradient noise whose variance differs between directions biases microcanonical Langevin dynamics,
and that preconditioning reduces this bias. Neither was tested here.

**Gibbs.** Redrawing a random share of the labels before each draw of the population is exact,
and it needs one stored label per object. It does not reduce the reading. Redrawing all, 10% or
2% of the labels needed 23, 22 and 26 passes per effective draw (5000 objects, 10 bins).

## Several machines and GPUs

A pass is a sum over batches, so batches can be spread over processes, machines or devices, and
only $\ell$, $g$, the kept objects and the sample for $H$ return. A GPU backend (#268) can
implement the same per-batch kernel and receive one batch at a time, so data beyond device memory
need no other design. The work left on the summary is a product with the banded matrix $H$, sums
over the kept objects and the prior's transform. No GPU was available for these measurements.

## Limits

- Exact comparisons cover one-dimensional grids of 20 and 30 bins. The two-dimensional test has
  no exact reference and relies on the check pass and on the known true population.
- All errors in the tests are Gaussian and correctly described. Real error models are uncertain,
  and at $10^8$ objects their errors can exceed the statistical ones.
- An expansion around one mode misses other modes, which concentrations far below one can give.
  The check pass does not detect them, because its draws come from the summary.
- Joint models (a selection from injections, or a response tallied from simulations) change the
  rows with the parameters. A response has few rows and needs no summary. A selection from
  injections enters as $L_i\cdot(\rho\circ S)$, so the same expansion in $\rho\circ S$ should
  apply. It is untested.
- Rates (`GammaRates`) and fits with a selection were not tested.

## Implementation

1. Build narrow Gaussian rows on their window of bins. This is independent of the others.
2. One interface for the data, with the table as its first implementation.
3. The summary, for likelihoods in memory. It includes the change to the starting metric of NUTS.
4. Likelihoods in batches, with `save`, `open` and `batches`, for Gibbs, VB, per-object outputs
   and `likelihood="exact"`.
5. The summary over batches, and `"auto"`.
