"""Tests for binference.simulate and binference.validation (spec 9)."""

import warnings

import numpy as np
import pytest
from scipy import stats

import binference
from binference import Bins, Likelihoods
from binference import priors as P
from binference.engines import NUTS, Gibbs, Laplace
from binference.simulate import mock_1d, mock_2d, mock_categorical, mock_unfolding, population


def test_population_from_density_and_array():
    b = Bins.linear(0, 3, 30)
    rho = population(b, "bimodal")
    np.testing.assert_allclose(rho.sum(), 1.0)
    assert np.argmax(rho) < 15
    np.testing.assert_allclose(population(b, np.ones(30)), 1 / 30)
    with pytest.raises(ValueError):
        population(b, np.ones(3))
    with pytest.raises(ValueError):
        population(b, "lumpy")


def test_mock_1d_truth_consistency():
    mock = mock_1d(500, rng=1)
    lk, truth = mock
    assert lk.N == 500 and lk.K == 30
    np.testing.assert_array_equal(truth.counts, np.bincount(truth.labels, minlength=30))
    np.testing.assert_array_equal(mock.bins.index(truth.values), truth.labels)
    assert truth.n_drawn == 500
    assert set(mock.measurements) == {"mean", "sigma"}


def test_mock_1d_posteriors_round_trip():
    mock = mock_1d(200, interim="gaussian", rng=2)
    assert mock.posteriors.shape == (200, 30)
    np.testing.assert_allclose(mock.posteriors.sum(1), 1.0)
    rec = Likelihoods.from_table(mock.posteriors, mock.bins, interim=mock.interim)
    np.testing.assert_allclose(rec.toarray(), mock.likelihoods.toarray(), rtol=1e-8, atol=1e-12)


def test_mock_1d_samples():
    mock = mock_1d(50, interim="gaussian", samples_per_object=300, rng=3)
    assert mock.samples.shape == (50, 300)
    lk = Likelihoods.from_samples(mock.samples, mock.bins, mock.interim)
    # histogrammed likelihoods correlate with the exact ones
    a, b = lk.toarray().ravel(), mock.likelihoods.toarray().ravel()
    assert np.corrcoef(a, b)[0, 1] > 0.85


@pytest.mark.parametrize("kind", ["callable", "masses"])
def test_mock_1d_posteriors_and_samples_follow_the_interim_prior_given(kind):
    bins = Bins.linear(0, 3, 6)
    e = bins.edges[0]
    if kind == "callable":
        interim, Pi = (lambda z: np.exp(-2 * z)), -np.diff(np.exp(-2 * e))
    else:
        interim = Pi = np.arange(1.0, 7.0)  # masses: flat within each bin
    Pi = Pi / Pi.sum()
    mock = mock_1d(200, bins, noise=(0.1, 0.4), interim=interim, samples_per_object=200, rng=8)
    np.testing.assert_allclose(mock.interim, Pi, rtol=1e-6)
    post = mock.likelihoods.toarray() * Pi
    np.testing.assert_allclose(mock.posteriors, post / post.sum(1, keepdims=True), rtol=1e-6)
    # each object's samples fall in the bins with its exact posterior masses, from the
    # likelihood times the interim density on a fine grid in each bin
    z = e[:-1, None] + np.diff(e)[:, None] * (np.arange(2000) + 0.5) / 2000
    obs, sig = mock.measurements["mean"], mock.measurements["sigma"]
    dens = np.exp(-2 * z) if kind == "callable" else np.broadcast_to(Pi[:, None], z.shape)
    like = np.exp(-0.5 * ((z[None] - obs[:, None, None]) / sig[:, None, None]) ** 2)
    p = (like * dens).sum(-1)
    p /= p.sum(1, keepdims=True)
    counts = np.stack([np.bincount(bins.index(s), minlength=6) for s in mock.samples])
    S = mock.samples.shape[1]
    # sum over objects of multinomial counts: mean S sum_i p_ik, variance S sum_i p(1 - p)
    zscore = (counts.sum(0) - S * p.sum(0)) / np.sqrt(S * (p * (1 - p)).sum(0) + 1e-12)
    assert np.all(np.abs(zscore) < 4)


def test_mock_1d_samples_weigh_each_grid_step_by_its_width_on_unequal_bins():
    # without an interim prior the samples follow the likelihood, flat in u (here z); a
    # narrow bin's 50 steps are short and must carry little mass
    bins = Bins([0.0, 0.1, 3.0])
    mock = mock_1d(200, bins, density=[0.5, 0.5], noise=1.0, samples_per_object=500, rng=0)
    obs, sig = mock.measurements["mean"], mock.measurements["sigma"]
    cdf = stats.norm.cdf((bins.edges[0][:, None] - obs) / sig)
    p = (cdf[1] - cdf[0]) / (cdf[2] - cdf[0])  # each object's posterior mass in bin 0
    S = mock.samples.shape[1]
    zscore = ((mock.samples < 0.1).sum() - S * p.sum()) / np.sqrt(S * (p * (1 - p)).sum())
    assert abs(zscore) < 4


@pytest.mark.parametrize("interim", [None, np.arange(1.0, 6.0) / 15.0])
def test_mock_samples_are_flat_in_the_measure_coordinate_within_bins(interim):
    # the samples were flat in z within each bin, while binference reads a per-bin interim
    # (and Density.flat(), the default) flat in u: on log bins from_samples was biased
    bins = Bins.log(1.0, 10.0, 5)
    Pi = binference.Density.flat().masses(bins) if interim is None else interim
    mock = mock_1d(300, bins, noise=(1, 2), interim=interim, samples_per_object=2000, rng=0)
    np.testing.assert_allclose(mock.interim, Pi)
    # each object's posterior mass per bin: Pi_k times its likelihood averaged over u
    p = mock.likelihoods.toarray() * Pi
    p /= p.sum(1, keepdims=True)
    counts = np.stack([np.bincount(bins.index(s), minlength=5) for s in mock.samples])
    S = mock.samples.shape[1]
    # sum over objects of multinomial counts: mean S sum_i p_ik, variance S sum_i p(1 - p)
    zscore = (counts.sum(0) - S * p.sum(0)) / np.sqrt(S * (p * (1 - p)).sum(0))
    assert np.all(np.abs(zscore) < 4), zscore


def test_mock_categorical_names_a_class_vector_of_the_wrong_length():
    # numpy's "a and p must have same size" named neither argument
    for name, value in (("prevalence", [0.5, 0.5]), ("train_prior", [0.2, 0.8])):
        with pytest.raises(ValueError, match=f"{name} must have n_classes = 4"):
            mock_categorical(100, 4, rng=0, **{name: value})
    with pytest.raises(ValueError, match="summing to 0"):
        mock_categorical(100, 4, prevalence=np.zeros(4), rng=0)


def test_mock_selection_thins_each_bin_and_adds_the_outlier_fraction():
    S = np.linspace(1.0, 0.2, 30)
    f_out, N = 0.1, 20000
    mock = mock_1d(N, selection=S, outlier_fraction=f_out, rng=4)
    assert mock.likelihoods.selection.mode == "on_truth"
    t = mock.truth
    # observed bin fractions are rho_k S_k / (rho . S): binomial errors per bin
    p = t.rho * S / (t.rho @ S)
    z = (t.counts - N * p) / np.sqrt(N * p * (1 - p))
    assert np.all(np.abs(z) < 4), z
    # n_drawn is negative binomial: draws needed for N successes at rate rho . S
    q = t.rho @ S
    assert abs(t.n_drawn - N / q) < 4 * np.sqrt(N * (1 - q)) / q
    # outliers are replaced by U(0, 3) draws regardless of selection; an outlier lands
    # more than 5 sigma from its true value with probability p_far, an inlier never does
    obs, sig, v = mock.measurements["mean"], mock.measurements["sigma"], t.values
    near = np.minimum(v + 5 * sig, 3.0) - np.maximum(v - 5 * sig, 0.0)
    p_far = f_out * (1 - near / 3.0)
    n_far = np.sum(np.abs(obs - v) > 5 * sig)
    assert abs(n_far - p_far.sum()) < 4 * np.sqrt(np.sum(p_far * (1 - p_far)))


@pytest.mark.parametrize(
    ("mock", "bins"),
    [
        (mock_1d, Bins.linear(0, 3, 300)),
        (mock_2d, Bins.grid(np.linspace(0, 1, 41), np.linspace(0, 1, 41))),
    ],
)
def test_gaussian_mocks_store_their_likelihoods_as_from_gaussian_does(mock, bins):
    noise = (0.01, 0.02)  # a few per cent of the bins hold more than 1e-4 of the peak
    m = mock(200, bins, noise=noise, rtol=1e-4, rng=5)
    obs, sigma = m.measurements["mean"], m.measurements["sigma"]
    built = Likelihoods.from_gaussian(obs, bins, sigma, rtol=1e-4, warn_outside=False)
    assert m.likelihoods.is_sparse
    np.testing.assert_array_equal(m.likelihoods.toarray(), built.toarray())
    dense = mock(200, bins, noise=noise, sparse=False, rtol=1e-4, rng=5)
    assert not dense.likelihoods.is_sparse


def test_truncated_mock_likelihoods_leave_the_posteriors_alone():
    # an object beyond the interim prior's range keeps only bins where the prior is zero
    kwargs = {"interim": stats.uniform(0, 1.5), "rng": 3}
    truncated, full = mock_1d(200, rtol=1e-4, **kwargs), mock_1d(200, **kwargs)
    np.testing.assert_array_equal(truncated.posteriors, full.posteriors)
    assert np.sum(truncated.likelihoods.toarray() == 0) > np.sum(full.likelihoods.toarray() == 0)


def test_mock_posteriors_are_finite_far_from_the_interim_prior():
    bins = Bins.linear(0, 3, 30, mask=np.arange(30) != 1)
    kwargs = {"noise": (0.02, 0.05), "rng": 3}
    m = mock_1d(200, bins, interim=stats.uniform(0, 0.4), **kwargs)
    np.testing.assert_allclose(m.posteriors.sum(axis=1), 1.0)
    far = m.measurements["mean"] > 2  # tens of sigma beyond the prior, whose last bin is 2
    assert far.any() and np.all(m.posteriors[far].argmax(axis=1) == 2)
    one = mock_1d(200, bins, interim=stats.uniform(0, 0.1), **kwargs).posteriors
    assert np.all(one[:, 0] == 1.0)


def test_mock_2d_categorical_unfolding():
    m2 = mock_2d(300, rng=5)
    assert m2.likelihoods.K == 400 and m2.truth.values.shape == (300, 2)
    mc = mock_categorical(300, 3, rng=6)
    assert mc.likelihoods.bins.is_categorical
    np.testing.assert_allclose(mc.posteriors.sum(1), 1.0)
    mu = mock_unfolding(2000, rng=7)
    assert mu.likelihoods.selection.mode == "on_measurement"
    assert mu.response.matrix.shape == (25, 20)
    np.testing.assert_allclose(mu.likelihoods.W, mu.measurements["measured_counts"].sum())


def test_exact_posterior_conjugate():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 3, size=40)
    lk = Likelihoods(np.eye(3)[labels])
    ex = binference.validation.exact_posterior(lk, P.Dirichlet(2.0))
    a = 2.0 + np.bincount(labels, minlength=3)
    np.testing.assert_allclose(ex.mean, a / a.sum(), atol=1e-3)
    np.testing.assert_allclose(ex.weights.sum(), 1.0)
    lk2 = Likelihoods(np.eye(2)[labels % 2])
    ex2 = binference.validation.exact_posterior(lk2)
    a2 = 1.0 + np.bincount(labels % 2, minlength=2)
    np.testing.assert_allclose(ex2.mean, a2 / a2.sum(), atol=1e-4)
    with pytest.raises(ValueError):
        binference.validation.exact_posterior(Likelihoods(np.ones((3, 4))))
    with pytest.raises(ValueError):
        binference.validation.exact_posterior(lk, P.LogisticNormal())


def test_exact_posterior_quantiles_of_a_narrow_posterior_match_the_beta_marginal():
    # each value of the first fraction repeats at n_grid nodes. Interpolating between the
    # pooled nodes leaves 0.03 posterior SD here; snapping to the nodes left 0.12
    counts = np.array([600, 300, 100])
    ex = binference.validation.exact_posterior(Likelihoods(np.eye(3), weights=counts), n_grid=600)
    a = 1.0 + counts
    q = np.array([0.025, 0.16, 0.5, 0.84, 0.975])
    for k in range(3):
        truth = stats.beta(a[k], a.sum() - a[k])
        np.testing.assert_allclose(ex.quantile(q, k), truth.ppf(q), atol=0.05 * truth.std())


def test_the_extreme_exact_quantiles_are_the_outermost_nodes_with_weight():
    # rounding puts the sum of these weights above one
    lk = Likelihoods(np.eye(2), weights=np.array([600.0, 400.0]))
    ex = binference.validation.exact_posterior(lk)
    x = ex.points[ex.weights > 0, 0]
    np.testing.assert_array_equal(ex.quantile([0.0, 1.0], 0), [x.min(), x.max()])


def test_exact_posterior_refuses_a_prior_beside_a_model():
    # the prior was ignored: a model carries its own
    lk = Likelihoods(np.eye(3)[[0, 1, 2, 0]])
    with pytest.raises(ValueError, match="prior must be None"):
        binference.validation.exact_posterior(binference.PopulationModel(lk), P.Dirichlet(10.0))


def test_coverage_refuses_a_level_outside_zero_and_one_before_any_fit():
    # a level of 1.5 failed in np.quantile after the first fit, naming no argument
    with pytest.raises(ValueError, match="levels must be in"):
        binference.validation.coverage(None, None, levels=(0.5, 1.5))


def test_sbc_and_coverage_smoke():
    bins = Bins.linear(0, 1, 3)
    sim = binference.simulate.prior_predictive(P.Dirichlet(1.0), bins, n_objects=30, noise=0.2)

    def fit(lk, rng):
        return binference.infer(
            lk, method="gibbs", rng=rng, n_samples=200, n_warmup=50, n_chains=1, check=False
        )

    with pytest.warns(
        binference.ConvergenceWarning,
        match=r"In \d+ of 15 fits the smallest bulk ESS",
    ):
        res = binference.validation.sbc(sim, fit, n_simulations=15, n_draws=49, rng=1)
    assert res.ranks.shape == (15, 4)
    assert res.ranks.min() >= 0 and res.ranks.max() <= 49
    assert res.names[-1] == "loglike"
    assert res.pvalues().shape == (4,)
    assert res.histogram(5).sum(1).tolist() == [15] * 4
    assert isinstance(res.passed(), bool)
    with pytest.raises(ValueError, match="n_bins"):
        res.pvalues(n_bins=51)  # empty bins would make the statistic 0/0
    cov = binference.validation.coverage(
        sim,
        fit,
        n_simulations=10,
        levels=(0.5, 0.9),
        rng=2,
        functionals={"mean": lambda r: r @ bins.centers},
    )
    assert cov.coverage_rates().shape == (2, 4)
    assert cov.average().shape == (2,)
    assert cov.stderr().shape == (2, 1)
    with pytest.raises(ValueError, match="informative"):
        binference.simulate.prior_predictive(P.GammaRates(), bins)(np.random.default_rng(0))
    # the limit is a tunable; a prior expecting almost no objects fails instead of spinning
    with pytest.raises(ValueError, match="above max_objects"):  # about 4000
        binference.simulate.prior_predictive(P.GammaRates(1e4, 10.0), bins, max_objects=3e3)(
            np.random.default_rng(0)
        )
    with pytest.raises(ValueError, match="1000 populations"):
        binference.simulate.prior_predictive(P.GammaRates(1e4, 1e12), bins)(
            np.random.default_rng(0)
        )


DETECT = np.array([1.0, 0.6, 0.35, 0.2])


@pytest.mark.parametrize("mode", ["on_truth", "on_measurement"])
def test_prior_predictive_keeps_objects_in_proportion_to_the_selection(mode):
    # a near-uniform population measured almost exactly: the measured bin is the true
    # bin, so the observed counts are multinomial with p_k proportional to S_k
    bins, n = Bins.linear(0, 1, 4), 4000
    sim = binference.simulate.prior_predictive(
        P.Dirichlet(1e6), bins, n, noise=1e-4, selection=DETECT, selection_mode=mode
    )
    lk, rho = sim(np.random.default_rng(3))
    np.testing.assert_allclose(rho, 0.25, atol=0.002)
    assert lk.selection.mode == mode
    np.testing.assert_allclose(lk.selection.values, DETECT, atol=1e-3)
    counts = np.bincount(lk.toarray().argmax(axis=1), minlength=4)
    p = DETECT / DETECT.sum()
    assert np.all(np.abs(counts - n * p) < 4 * np.sqrt(n * p * (1 - p))), counts


def test_prior_predictive_selection_on_measurement_is_the_bin_average_keep_probability():
    # S_k = P(kept | true bin k): the measured value's bin (end bins extended) decides,
    # averaged over z uniform in the bin and sigma ~ U(0.05, 0.3); checked by Monte Carlo
    bins, noise = Bins.linear(0, 1, 4), (0.05, 0.3)
    sim = binference.simulate.prior_predictive(
        P.Dirichlet(1.0), bins, 10, noise=noise, selection=DETECT, selection_mode="on_measurement"
    )
    S = sim(np.random.default_rng(0))[0].selection.values
    rng, m = np.random.default_rng(1), 200_000
    for k in range(4):
        z = 0.25 * (k + rng.random(m))
        d = z + rng.uniform(*noise, m) * rng.standard_normal(m)
        kept = DETECT[np.clip(np.floor(d / 0.25).astype(int), 0, 3)]
        assert abs(kept.mean() - S[k]) < 4 * kept.std() / np.sqrt(m), (k, kept.mean(), S[k])


def test_prior_predictive_draws_a_poisson_number_of_objects_for_rates():
    # rates fixed near 100 per bin by a tight Gamma prior; N ~ Poisson(S . lambda)
    bins, S = Bins.linear(0, 1, 4), np.array([1.5, 1.0, 0.6, 0.3])
    sim = binference.simulate.prior_predictive(
        P.GammaRates(1e6, 1e4), bins, noise=0.1, selection=S, selection_mode="on_truth"
    )
    rng = np.random.default_rng(4)
    runs = [sim(rng) for _ in range(300)]
    n = np.array([lk.N for lk, _ in runs])
    lam = np.array([truth for _, truth in runs])
    np.testing.assert_allclose(lam, 100.0, rtol=0.005)  # the true rates, not fractions
    mean = float(S @ lam.mean(axis=0))
    assert abs(n.mean() - mean) < 4 * np.sqrt(mean / n.size)
    assert abs(n.var(ddof=1) / mean - 1) < 4 * np.sqrt(2 / (n.size - 1))  # Poisson dispersion
    lk = runs[0][0]
    assert lk.selection.scale == "exposure" and lk.selection.mode == "on_truth"
    np.testing.assert_array_equal(lk.selection.values, S)


def test_prior_predictive_validates_its_inputs():
    bins, pp = Bins.linear(0, 1, 4), binference.simulate.prior_predictive
    with pytest.raises(ValueError, match="selection_mode"):
        pp(P.Dirichlet(1.0), bins, selection=DETECT)
    with pytest.raises(ValueError, match="selection_mode"):
        pp(P.Dirichlet(1.0), bins, selection=DETECT, selection_mode="true")
    with pytest.raises(ValueError, match="without a selection"):
        pp(P.Dirichlet(1.0), bins, selection_mode="on_truth")
    with pytest.raises(ValueError, match="one value per bin"):
        pp(P.Dirichlet(1.0), bins, selection=[0.5, 0.5], selection_mode="on_truth")
    with pytest.raises(ValueError, match="must not exceed one"):
        pp(P.Dirichlet(1.0), bins, selection=[2.0, 1, 1, 1], selection_mode="on_truth")
    with pytest.raises(ValueError, match="n_objects must not be given"):
        pp(P.GammaRates(1.0, 1.0), bins, 50)
    with pytest.raises(ValueError, match="n_objects must be a positive integer"):
        pp(P.Dirichlet(1.0), bins, 0)
    with pytest.raises(ValueError, match="one-dimensional"):
        pp(P.Dirichlet(1.0), Bins.categories(3))


def test_sbc_p_values_of_uniform_ranks_reject_at_the_nominal_rate():
    # 50 possible ranks in 20 bins hold 2 or 3 ranks each; the chi-square test assumed equal
    # bins and rejected uniform ranks 9% of the time at 1% (audit G-1)
    rng = np.random.default_rng(0)
    p = [
        binference.validation.SBCResult(rng.integers(0, 50, size=(150, 1)), 49, ["x"]).pvalues()[0]
        for _ in range(1000)
    ]
    # 1000 replicates: the rejection rate has a Monte Carlo SD of about 0.003 at 1%
    assert np.mean(np.array(p) <= 0.01) < 0.025


def test_sbc_ecdf_p_value_is_the_null_probability_of_a_smaller_band_statistic():
    # the exact recursion against Monte Carlo of the statistic for uniform ranks
    rng = np.random.default_rng(3)
    S, M, R = 60, 9, 20000
    F = np.arange(1, M + 1) / (M + 1)
    c = np.arange(S + 1)
    tail = 2 * np.minimum(stats.binom.cdf(c, S, F[:, None]), stats.binom.sf(c - 1, S, F[:, None]))
    C_null = rng.multinomial(S, np.full(M + 1, 1 / (M + 1)), size=R).cumsum(1)[:, :-1]
    g_null = tail[np.arange(M), C_null].min(1)
    for a in (0.7, 1.0, 1.5):  # U-shaped, uniform and humped ranks
        ranks = rng.binomial(M, rng.beta(a, a, size=(S, 1)))
        p = binference.validation.SBCResult(ranks, M, ["x"]).pvalues(method="ecdf")[0]
        g = tail[np.arange(M), np.bincount(ranks[:, 0], minlength=M + 1).cumsum()[:-1]].min()
        p_mc = np.mean(g_null <= g)
        assert abs(p - p_mc) < 4 * np.sqrt(max(p * (1 - p), 1e-3) / R), (a, p, p_mc)
    # badly skewed ranks return the Bonferroni bound at once (the full recursion took 26 s)
    skewed = np.minimum(rng.geometric(0.3, size=(4000, 1)) - 1, 99)
    p = binference.validation.SBCResult(skewed, 99, ["x"]).pvalues(method="ecdf")[0]
    assert 0 <= p < 1e-12
    res = binference.validation.SBCResult(ranks, M, ["x"])
    with pytest.raises(ValueError, match="n_bins"):
        res.pvalues(5, method="ecdf")
    with pytest.raises(ValueError, match="method"):
        res.passed(method="ks")


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.2])
def test_the_exact_posterior_is_accurate_at_the_simplex_boundary(alpha):
    # one flat object and one-hot counts (20, 15, 0): the posterior is Dir(alpha + counts);
    # the midpoint grid missed the rho_3 mean by up to 0.6 SD and its lower tail entirely
    from scipy import stats

    rows = [np.ones(3)] + [np.eye(3)[0]] * 20 + [np.eye(3)[1]] * 15
    a = alpha + np.array([20.0, 15.0, 0.0])
    ex = binference.validation.exact_posterior(Likelihoods(np.array(rows)), P.Dirichlet(alpha))
    sd = np.sqrt(a * (a.sum() - a) / (a.sum() ** 2 * (a.sum() + 1)))
    np.testing.assert_allclose((ex.mean - a / a.sum()) / sd, 0.0, atol=0.01)
    if alpha >= 0.5:  # at 0.2 the 5% quantile is 6e-9 and its tail mass is 22% off
        q05 = stats.beta.ppf(0.05, a[2], a.sum() - a[2])
        np.testing.assert_allclose(ex.weights[ex.points[:, 2] < q05].sum(), 0.05, atol=0.005)


def test_counts_and_factors_refuse_non_integer_and_boolean_values():

    bins = Bins.linear(0.0, 1.0, 4)
    lk = Likelihoods(np.ones((6, 4)), bins)
    model = binference.PopulationModel(lk)
    assert Gibbs(model, n_chains=2.0, thin=2.0, chunk=4.0).thin == 2
    assert P.LogisticGP(n_basis=4.0).bind(bins).n_active == 4
    for bad in (0, 1.5, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="thin"):
            Gibbs(model, thin=bad)
        with pytest.raises(ValueError, match="n_chains"):
            NUTS(model, n_chains=bad)
        with pytest.raises(ValueError, match="n_jobs"):
            NUTS(model, n_jobs=bad)
        with pytest.raises(ValueError, match="n_proposals"):
            Laplace(model, n_proposals=bad)
        with pytest.raises(ValueError, match="n_basis"):
            P.LogisticGP(n_basis=bad)
        with pytest.raises(ValueError, match="n_objects"):
            binference.simulate.prior_predictive(P.Dirichlet(1.0), bins, n_objects=bad)
        with pytest.raises(ValueError, match="n_validation"):
            mock_categorical(n_validation=bad)
        with pytest.raises(ValueError, match="n_bins"):
            binference.Response.from_labelled([0.1, 0.5, 0.9], [0, 1, 0], n_bins=bad)
    res = Gibbs(model, n_chains=1, n_warmup=0, rng=0).run(2)
    with pytest.raises(ValueError, match="n_hist"):
        binference.plotting.plot_corner(res, n_hist=1.5)
    with pytest.raises(ValueError, match="alpha"):
        P.Dirichlet(True)


def test_passed_by_default_requires_both_tests_each_corrected_for_the_other(monkeypatch):
    ranks = np.tile(np.arange(100), (5, 1)).T
    res = binference.validation.SBCResult(ranks=ranks, names=list("abcde"), n_draws=99)
    values = {"chisquare": np.full(5, 0.5), "ecdf": np.full(5, 0.5)}
    monkeypatch.setattr(
        binference.validation.SBCResult,
        "pvalues",
        lambda self, n_bins=None, *, method="chisquare": values[method],
    )
    assert res.passed(alpha=0.01)
    values["ecdf"] = np.full(5, 0.0015)  # between alpha / 10 and alpha / 5
    assert res.passed(alpha=0.01) and not res.passed(alpha=0.01, method="ecdf")
    values["ecdf"] = np.full(5, 0.0005)  # below alpha / 10: one test is enough to fail
    assert not res.passed(alpha=0.01) and res.passed(alpha=0.01, method="chisquare")
    values["ecdf"], values["chisquare"] = values["chisquare"], values["ecdf"]
    assert not res.passed(alpha=0.01)
    with pytest.raises(ValueError, match='"both"'):
        res.passed(method="ks")


def test_sbc_ranks_rates_for_rate_models():
    bins = Bins.linear(0, 1, 3)

    def simulate(rng):
        lam = rng.gamma(20.0, 1.0, size=3)
        n = rng.poisson(lam)
        z = np.concatenate([rng.uniform(k / 3, (k + 1) / 3, c) for k, c in enumerate(n)])
        lk = Likelihoods.from_gaussian(z + 0.05 * rng.standard_normal(z.size), bins, 0.05)
        return lk, lam

    def fit(lk, rng):
        return binference.infer(lk, P.GammaRates(20.0, 1.0), method="gibbs", rng=rng, n_chains=1,
                            n_warmup=50, n_samples=100, check=False)  # fmt: skip

    with warnings.catch_warnings():  # short chains: a few fits have an ESS below n_draws
        warnings.simplefilter("ignore", binference.ConvergenceWarning)
        res = binference.validation.sbc(simulate, fit, n_simulations=20, n_draws=19, rng=0)
    # ranks of rates are spread out; ranking fractions against rates would pile them at 0
    assert res.ranks[:, :3].mean() == pytest.approx(9.5, abs=3.0)
