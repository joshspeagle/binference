---
jupytext:
  text_representation:
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

# Engines in detail

Every {term}`engine` operates on the posterior of the {doc}`model <model>`. NUTS and Gibbs draw from it exactly, given
enough iterations. Laplace and mean-field VB approximate it, and the bootstrap answers a
different, frequentist question. {doc}`auto` describes how `method="auto"` chooses
between them, and the {doc}`engines guide <../guides/engines>` how to call them.

## NUTS

The No-U-Turn Sampler {cite:p}`hoffman2014,betancourt2017` samples the density of the
{term}`unconstrained coordinates <unconstrained coordinates>` $x$
([coordinates](priors.md#coordinates)). It is exact for every prior, and it is the last
candidate of `method="auto"`.

- **Trajectories.** It uses multinomial sampling along each trajectory and the
  generalised U-turn criterion, with Stan's extra checks across merged subtrees.
- **Starting points.** Chains start at the mode of the unconstrained density, plus
  Gaussian jitter. Chains can run in parallel processes. They then use the same random
  streams as a serial run.
- **Step size.** Dual averaging adapts the step size during {term}`warm-up` to a target
  acceptance statistic. The target is higher for logistic priors, whose hyperparameters
  make the geometry harder ([defaults](../reference/defaults.md#engines)).
- **Metric.** Warm-up follows Stan's windows: a fast phase, slow windows that double in
  length, and a final fast phase. Each slow window estimates the metric from the draws
  it holds. The metric is diagonal, or dense for logistic priors. The dense metric has a
  dimension limit in the [defaults](../reference/defaults.md#engines).
- **Curvature.** For logistic priors, early in warm-up the engine also starts the
  metric from the finite-difference curvature $H$ of the log density, up to the dense
  metric's dimension limit. Each later window
  then shrinks its estimate towards the previous metric. Simplex and rate priors keep
  Stan's adaptation unchanged: at single points their curvature is a poor guide to the
  scales of nearly empty bins.
- **Records.** Each run records its {term}`divergences <divergence>` and the share of
  iterations that reach the maximum {term}`tree depth`. It also records the
  {term}`E-BFMI` of each chain and the adapted step sizes ([validation](validation.md)).

### Partial centring

The whitened form of a logistic prior ([the logistic family](priors.md#the-logistic-family))
samples well when the data are weak. With strong data the posteriors of $s_j(\theta)$
and $\xi_j$ are strongly and non-linearly correlated. During warm-up NUTS
therefore re-parametrises each coefficient $c_j=s_j\xi_j$ as

$$
c_j=s_j^{\gamma_j}\zeta_j,\qquad\zeta_j\sim\mathcal N\big(0,s_j^{2(1-\gamma_j)}\big).
$$

This interpolates between the non-centred form ($\gamma_j=1$) and the centred form
($\gamma_j=0$). For a Gaussian likelihood with Fisher information $F_j$, the best choice
is $\gamma_j=1/(1+s_j^2F_j)$ {cite:p}`papaspiliopoulos2007,gorinova2020`. This equals
$1/(-H_{jj})$, with $H$ the Hessian of the log density in whitened coordinates. NUTS
estimates it from finite differences of the gradient at the chains' positions. The
posterior is unchanged; only the coordinates the sampler moves in change.

Centring is safe only where the data determine the scales $s_j$. Otherwise the centred
coordinates have a funnel of their own. With few modes per hyperparameter, such as a
handful of bins, the log-fractions $\eta$ constrain the hyperparameters weakly. NUTS
then keeps non-centred ($\gamma_j=1$) every mode whose scale depends on an inferred
hyperparameter. It does so when the median spread of $\log s_j$ given $\eta$ exceeds a
limit in the [defaults](../reference/defaults.md#engines). That spread comes
from the curvature of the log density in the hyperparameters at a fixed $\eta$. `info["centring"]`
holds the weights $\gamma_j$ used, and results are reported in the non-centred
coordinates.

**A known limitation:** on large grids, the E-BFMI of partially centred `LogisticGP`
fits falls below the limit of `check()` ([defaults](../reference/defaults.md#results-and-diagnostics)),
so `check()` warns. A longer warm-up does not raise it. The non-centred form keeps the
E-BFMI near one, but it mixes the hyperparameters 2 to 8 times slower. The two forms'
hyperparameter medians agreed to within 7% on three seeds on 16 × 16, with no consistent
sign. The figures below are from 3000 objects from
`mock_2d` on [0, 1]², at noise 0.5 / k, with the default basis, a dense metric, and two
chains of 300 warm-up iterations and 300 draws each.

| Grid | E-BFMI, partially centred | E-BFMI, non-centred | Hyperparameter ESS per second, partially centred | Hyperparameter ESS per second, non-centred |
|---|---|---|---|---|
| 8 × 8 | 0.53–0.60 | 0.93–0.97 | 6.0–9.6 | 1.3–1.4 |
| 12 × 12 | 0.36–0.37 | 0.82 | 1.8–1.9 | 0.4–0.8 |
| 16 × 16 | 0.19–0.21 | 0.97–1.02 | 1.3–1.5 | 0.2–0.6 |

Each range covers two seeds. A warm-up of 1000 iterations left the E-BFMI on 16 × 16 at
0.15–0.27. On 30 and 60 bins in 1-D, with 3000 objects, partial centring gave 3 to 7
times the non-centred hyperparameter ESS per second, at E-BFMI 0.42 to 1.03. With 300
objects the two forms were about equal. A smaller basis gives an easier fit on a grid,
as in the [two-dimensional tutorial](../tutorials/two-dimensions.md), but it changes the
prior ([the logistic family](priors.md#the-logistic-family)).
[Experiment scripts](https://github.com/joshspeagle/binference/tree/main/notes/review/experiments/222)

## Gibbs sampling

The data-augmentation sampler {cite:p}`tanner1987,diebolt1994` alternates two exact
conditional draws of the [augmented form](model.md#the-augmented-form):

1. every object's label, $k_i\mid\rho\sim\mathrm{Cat}\big(r_i(\rho)\big)$, as
   vectorised categorical draws;
2. the population given the counts $n$: $\rho\mid n\sim\mathrm{Dir}(\alpha+n)$ for a
   Dirichlet, a Dirichlet per node for a tree, and
   $\lambda_k\mid n\sim\mathrm{Gamma}(a_k+n_k,\,b_k+S_k)$ for rates.

With a selection on fractions, each iteration also draws the missed objects from their
negative-binomial and multinomial laws ([selection effects](model.md#selection-effects)).
A selection inferred from injections adds a third draw, each $S_k$ from its Beta
conditional given the detected and missed counts. An inferred response draws each column
from its Dirichlet conditional.

{term}`Gibbs` needs a {term}`conjugate prior` and integer weights. Its chains start from
draws of the population's conditional given the expected counts after a few regularised
EM steps. With `store_labels=True` it keeps joint draws of the labels.

### Mixing and missing information

Gibbs is exact, but its successive draws are correlated. The correlation grows with the
[missing information](point-estimates.md#missing-information) $f$. A draw of the
population depends on the labels and on the prior's concentrations, which act as objects
whose bins are known. Write $f_{\rm G}$ for the missing information with those objects
counted. It is the lag-one autocorrelation of the slowest direction. Under a Dirichlet
prior with total concentration $A$, $f_{\rm G}$ and the integrated
{term}`autocorrelation time` are about

$$
f_{\rm G}\approx f\,\frac{N}{N+A},\qquad \tau_{\rm int}\approx\frac{1+f_{\rm G}}{1-f_{\rm G}}.
$$

Likelihoods that say nothing about the bins have $f=1$, and there $\tau_{\rm int}$ is
exactly $1+2N/A$. For the other conjugate priors the concentrations enter
$I_c$ and $I_{\rm obs}$ in the same way.
{meth}`~binference.PopulationModel.gibbs_autocorrelation_time` computes $\tau_{\rm int}$.
It describes small moves around one point, best inside the simplex, such as the posterior
mean. With concentrations far below one the posterior is far from Gaussian: Gibbs can then
mix several times more slowly than predicted, and the time can come out infinite at the
mean.

$f$ rises towards one as the likelihoods widen compared with the bins (explainer
{ref}`explainer-v14`).

```{explainer} v14
Top: the missing information $f$ against the width of the likelihoods, in bins, for mock
catalogues of 500 objects in ten bins on $[0, 3]$, half of them from two peaks and half
uniform, one mock for each width. $f$ is taken at the mock's true population, which
occupies every bin; the dot marks the chosen width. Bottom: 400 iterations of a Gibbs
sampler (data augmentation under the default Dirichlet prior) started at that population,
for the bin whose trace has the largest lag-one autocorrelation. The readout gives $f$,
$f_{\rm G}$, the predicted $\tau_{\rm int}$ and the trace's lag-one autocorrelation.
$f_{\rm G}$ predicts the slowest direction; a single bin mixes somewhat faster.
```

The figure below shows longer runs, up to likelihoods one bin wide, on a different
mock: 1,000 objects in ten bins on $[0,1]$. Its
numbers therefore differ from those of explainer {ref}`explainer-v14` at the same widths.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  image:
    alt: >-
      Three stacked traces of one bin's fraction over 400 Gibbs iterations. At 0.1 bin
      widths the trace looks like independent noise. At 0.3 bin widths it wanders a
      little. At 1 bin width it drifts slowly up and down over hundreds of iterations.
  figure:
    caption: >-
      Gibbs traces of the slowest-mixing bin are shown for likelihoods 0.1, 0.3, and 1
      bin widths wide on 1,000 mock objects in ten bins on $[0,1]$ (first 400 of 4,000
      iterations of one chain). Each label gives the
      predicted autocorrelation time, at the most probable population in unconstrained
      coordinates, and the time measured on all 4,000 iterations. The prediction
      approximately predicts the slowest direction, not any one bin. A run of about 20
      autocorrelation times, as at 1 bin width, underestimates the measured time.
    name: fig-gibbs-traces
---
import warnings

import matplotlib.pyplot as plt
import numpy as np

import binference
from binference import Bins, PopulationModel
from binference.diagnostics import autocorr_time
from binference.engines import MAP, Gibbs

INK2 = plt.rcParams["xtick.color"]
K, N = 10, 1000
bins = Bins.linear(0.0, 1.0, K)
# every bin populated: half uniform, half the bimodal shape
rho = 0.5 / K + 0.5 * binference.simulate.population(bins, "bimodal")
marked = (0.1, 0.3, 1.0)
models = {
    w: PopulationModel(binference.simulate.mock_1d(N, bins, density=rho, noise=w / K, rng=1).likelihoods)
    for w in marked
}
predicted = {
    w: m.gibbs_autocorrelation_time(MAP(m, space="unconstrained").run().rho)
    for w, m in models.items()
}

fig, axes = plt.subplots(3, 1, sharex=True)
fig.set_figheight(6.0)
for ax, w in zip(axes, marked):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", binference.BinferenceWarning)
        chain = Gibbs(models[w], n_chains=1, n_warmup=100, rng=2).run(4000).chains[0]
    taus = [autocorr_time(chain[:, k]) for k in range(K)]
    k = int(np.argmax(taus))
    ax.plot(chain[:400, k], color="C0", lw=1.2)
    ax.set_title(
        f"{w:g} bin{'s' if w != 1 else ''}: " + r"$\tau_{\rm int}$"
        + f" predicted {predicted[w]:.0f}, "
        f"measured {taus[k]:.0f}",
        loc="left", color=INK2,
    )
    ax.set_ylabel(rf"$\rho_{{{k + 1}}}$")
axes[-1].set_xlabel("iteration")
plt.show()
```

## Laplace with importance sampling

The {term}`Laplace` engine fits a Gaussian in the unconstrained coordinates and corrects
it by {term}`importance sampling`.

1. L-BFGS finds the mode of the unconstrained density. This mode is always interior
   ([two modes](point-estimates.md#two-coordinate-systems-two-modes)).
2. Central differences of the exact gradient give the Hessian $H$ there. If $-H$ is not
   positive definite, its small eigenvalues are raised to a floor
   ([defaults](../reference/defaults.md#engines)) with a warning.
3. A multivariate Student-$t$ distribution with scale matrix $(-H)^{-1}$ draws
   $n_{\rm draw}$ proposals, by default a fixed multiple of the draws asked for. With
   `df` degrees of freedom its covariance is `df / (df - 2)` times its scale matrix.
   Its heavy tails make the correction more robust than a Gaussian proposal.
4. Pareto-smoothed importance sampling {cite:p}`vehtari2024` weights the proposals by
   the exact density, and systematic resampling turns them into draws.

The Pareto shape $\hat k$ of the weights says whether the correction is reliable. When
$\hat k$ reaches a threshold that depends on $n_{\rm draw}$
([defaults](../reference/defaults.md#results-and-diagnostics)), the result is flagged
{term}`approximate` and a warning names $\hat k$. `info["ess_importance"]` holds the
effective number of independent draws among the weighted proposals. In log-ratio
coordinates the posterior of a nearly empty bin has a long one-sided tail. The
correction therefore often fails with ten or more bins. The Laplace result is then a
fast summary of the well-populated bins, not a replacement for NUTS.

## Mean-field VB

{term}`Mean-field VB` {cite:p}`blei2017` approximates the posterior of the augmented
form by variational factors $q$, as $q(\rho)\prod_iq(k_i)$. Coordinate ascent
alternates two closed-form updates for a conjugate prior:

$$
q(k_i=k)\propto L_{ik}\exp\mathbb E_q[\log\rho_k],
\qquad
q(\rho)=\mathrm{Dir}\Big(\alpha+\sum_iw_i\,q(k_i)\Big),
$$

with the conjugate update of the other members of the family or of rates in place of the
Dirichlet. With a selection, binference sets the expected missed objects from the
current mean, a further approximation. Iterations stop when the largest change of the mean falls
below a tolerance relative to its largest value.

Factorising the labels from the population ignores exactly the coupling that broad
likelihoods create. Mean-field VB's intervals are therefore too narrow. In a slow test
with $f$ above 0.9, its standard deviations were less than half those of NUTS
([validation](validation.md#the-statistical-tests)). Every result is flagged approximate, with a warning.

## Bootstrap

The {term}`bootstrap` refits the most probable population to many resampled catalogues.
`scheme="nonparametric"` resamples objects with replacement, and `scheme="bayesian"`
reweights them with Dirichlet weights {cite:p}`rubin1981`.

- Integer weights count objects, so a row of weight 5 stands for five objects that are
  resampled one by one.
- For rates the number of objects is itself random: each object gets a Poisson(1) count
  or a Gamma(1) weight, so the total varies between replicates.
- Every replicate starts from an interior point. `info["n_not_converged"]` counts the
  replicates whose fit did not converge.

The draws are the sampling distribution of an estimator, not a posterior, so the result
is flagged approximate. It serves comparisons with frequentist intervals, as in unfolding
and empirical Bayes.
