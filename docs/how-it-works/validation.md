# Validation

Two complementary checks verify an inference result: single-run diagnostics test whether an engine explored its target posterior, and simulation-based calibration tests whether the full pipeline from likelihoods and prior to engine produces calibrated posteriors on average. The {doc}`checking guide <../guides/checking>` shows how to run them on
your own analysis.

## Diagnostics of one run

- **Convergence.** {term}`R-hat` compares the spread within chains with the spread
  between them. binference uses the rank-normalised split $\hat R$ {cite:p}`vehtari2021`,
  the larger of its bulk and folded versions.
- **Effective sample size.** The bulk {term}`ESS` measures how well the draws estimate
  the centre of a distribution. The tail ESS uses the indicators of two quantiles, which
  measures how well they estimate the tails ([defaults](../reference/defaults.md#results-and-diagnostics)).
- **Monte Carlo error.** The {term}`Monte Carlo standard error` of a posterior mean is
  its standard deviation divided by the square root of its ESS (`diagnostics.mcse`).
- **NUTS health.** A {term}`divergence` marks a region the sampler cannot explore.
  Iterations that hit the maximum {term}`tree depth` explore slowly. The {term}`E-BFMI`
  of a chain with energies $\mathcal E_s$ is
  $\sum_s(\mathcal E_s-\mathcal E_{s-1})^2/\sum_s(\mathcal E_s-\bar{\mathcal E})^2$; low
  values mean heavy tails or a funnel.
- **Importance sampling.** The Pareto shape $\hat k$ of the importance weights says
  whether the Laplace correction is reliable ([Laplace](engines.md#laplace-with-importance-sampling)).
- **Optimisation.** The [KKT gap](point-estimates.md#the-certificate) says how far a
  point estimate is from the optimum.

`result.check()` turns these into warnings; the
[checking guide](../guides/checking.md#diagnostics) lists what it flags, and the
[defaults](../reference/defaults.md#results-and-diagnostics) hold its thresholds.

Simulation checks whether the likelihoods, prior and engine produce calibrated
answers under a specified generator. If the generator shares the fitted model's
assumptions, the check assesses inference under those assumptions. To assess
likelihoods for real data, see the
[model assumptions](model.md#assumptions).

## Calibration

### Exact posteriors

For two or three bins, {func}`~binference.validation.exact_posterior` integrates
{eq}`eq-P` by quadrature over the simplex. It works for priors with a closed-form
density, with or without a selection. Any engine can then be compared with it.

### Simulation-based calibration

{term}`Simulation-based calibration <SBC>` {cite:p}`talts2018,modrak2025` repeats three
steps $n_{\rm sim}$ times:

1. draw a population from the prior;
2. simulate a catalogue from that population;
3. fit it, and record the rank of each true value among $n_{\rm draw}$ posterior draws.

If the pipeline is calibrated, every rank is uniform on $0,\dots,n_{\rm draw}$.
{func}`~binference.validation.sbc` ranks each fraction (or rate), and also the joint
log-likelihood of the true population. That last quantity is sensitive to errors in the
correlations between bins. The draws should be nearly independent: `sbc` warns when a
fit's smallest bulk ESS is below $n_{\rm draw}$, since correlated draws make the ranks
look over-dispersed.

Two tests check the ranks of each quantity for uniformity:

- **chi-square:** Pearson's test of the rank histogram, the more sensitive to errors of
  width;
- **ECDF** {cite:p}`sailynoja2022`: let $C_m$ be the number of ranks at most rank
  $m$. Each $C_m$ is binomial with $n_{\rm sim}$ trials and probability
  $(m+1)/(n_{\rm draw}+1)$. The statistic is the smallest two-sided binomial tail
  probability over $m$. Its p-value is computed exactly from the joint law of the
  counts; when its Bonferroni bound, $n_{\rm draw}$ times the statistic, is below
  $10^{-12}$, that bound is returned instead. This test is the more sensitive to bias.

If the pipeline is calibrated, the ranks are uniform over all simulations. They need not be
uniform within a group chosen by its true values, such as bins with small true fractions
([coverage](#coverage)).

`SBCResult.passed` applies a Bonferroni correction over the quantities and the tests.

### Coverage

{func}`~binference.validation.coverage` measures how often central
{term}`credible intervals <credible interval>` contain the truth, for each bin and for
any functional. With data simulated from the prior, Bayesian intervals have exactly their
nominal {term}`coverage` on average over the prior. `CoverageResult.stderr` gives the
binomial standard error of the nominal rate.

The guarantee does not hold for each true value on its own. For a given number of objects,
the lower end of a central interval stays above a positive value, even when the bin holds
no objects. An exact posterior therefore misses any true fraction below that value.
Intervals can cover a small true fraction less often than nominal. With a flat Dirichlet
prior, most of these misses have the true fraction below the interval. With a
concentration below one, as in `Dirichlet.reference()`, it can also lie above.

Compare coverage averaged over the prior with the nominal level. If you split it by true
fraction, some groups can fall short, such as the lowest one with a flat prior.

## The statistical tests

binference's slow tests (`pytest -m slow`, mostly in
[tests/test_slow.py](https://github.com/joshspeagle/binference/blob/main/tests/test_slow.py))
run these checks on the engines themselves. The {doc}`contributing guide
<../contributing>` says when CI runs them.

- **Simulation-based calibration.** SBC runs for NUTS and Gibbs with Dirichlet-family,
  random-walk and rate priors. It covers known and inferred selections, an inferred
  response, and the importance-corrected Laplace approximation. Most cases use four
  bins on $[0,1]$ and 40 objects with Gaussian errors of 0.2. Both rank tests must pass
  at a Bonferroni-corrected level of $10^{-3}$.
- **Negative controls.** These show that the checks can fail. SBC rejects a Gibbs
  pipeline whose posteriors are about 18% too narrow, and mean-field VB fails SBC.
- **Coverage.** The 68% and 95% Gibbs intervals of every bin and of the mean value
  cover the truth at their nominal rates. The tolerance is four binomial standard
  errors.
- **Geweke tests.** "Getting it right" tests {cite:p}`geweke2004` check that the Gibbs
  conditionals are exact, for the Dirichlet family and Gamma rates, with and without a
  selection. A Gibbs kernel that forgets the missed objects fails them.
- **Agreement between engines.** NUTS and Gibbs agree within a few Monte Carlo errors,
  also with an inferred selection or response. Four
  [benchmark](auto.md#the-benchmark-behind-the-rules) combinations are refitted against
  stored reference posteriors, and auto must pick the benchmark's engine.
- **Recovery and known biases.** Fits with an interim prior divided out, and with a
  selection on the truth, recover the true population with calibrated errors. Using
  posteriors as likelihoods is biased by more than eight posterior standard deviations
  ([likelihoods versus posteriors](model.md#likelihoods-versus-posteriors)). Mean-field
  VB's standard deviations are less than half those of NUTS when $f$ exceeds 0.9.

### Other NPMLE solvers

With the flat Dirichlet, the MAP estimate is the NPMLE on the grid
([the empirical Bayes tutorial](../tutorials/empirical-bayes.md)). A fast test,
[tests/test_golden.py](https://github.com/joshspeagle/binference/blob/main/tests/test_golden.py),
compares it with two other solvers on four problems. The other solvers' solutions are
stored with the scripts that wrote them, in `tests/data/golden/`.

- **mixsqp** {cite:p}`kim2020`: its own simulated normal scale mixture, and the
  Gaussian-location problem of REBayes's `GLmix` on REBayes's baseball data
  {cite:p}`brown2008`. REBayes
  needs a solver that is not free ([the software landscape](../fields/software.md#comparison)),
  so mixsqp solves that problem too. MAP matches the log-likelihood to $10^{-10}$
  relative, and the weights and fitted values to $10^{-5}$.
- **Empirikos**, with the Hypatia interior-point solver: Bichsel's Poisson claim counts
  and Beckett and Diaconis's thumbtack data. MAP's log-likelihood is never lower beyond
  round-off, and is at most $10^{-6}$ relative higher. Hypatia stops near, not at, the
  optimum, so its weights are not compared.

### Binning bias

One recovery test shows the [binning bias](model.md#binning-bias). It fits a continuous
bimodal population on six bins, with errors of 0.6 to 1.2 bin widths. At
$N=20\,000$ the error of the worst fraction exceeds four posterior standard deviations.
