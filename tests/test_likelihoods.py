"""Tests for binference.Likelihoods and its constructors (spec 3.4-3.5, 4.2; R-INPUT-*)."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats

import binference
from binference import Bins, Likelihoods, PopulationModel, Response
from binference.warnings import InputWarning


def test_basic_construction_and_scales():
    L = np.array([[1.0, 2.0, 4.0], [0.0, 3.0, 1.0]])
    lk = Likelihoods(L)
    assert lk.N == 2 and lk.K == 3 and len(lk) == 2
    assert lk.bins.is_categorical
    np.testing.assert_allclose(lk.values.max(axis=1), 1.0)
    np.testing.assert_allclose(lk.toarray() * np.exp(lk.log_scale)[:, None], L)
    np.testing.assert_allclose(lk.weights, 1.0)
    assert lk.W == 2.0
    assert lk.nnz == 5
    assert "Likelihoods(N=2" in repr(lk)


def test_sparse_input_matches_dense():
    L = np.array([[1.0, 0.0, 4.0], [0.0, 3.0, 1.0], [2.0, 2.0, 0.0]])
    a = Likelihoods(L)
    b = Likelihoods(sp.csr_array(L))
    assert b.is_sparse
    np.testing.assert_allclose(b.toarray(), a.toarray())
    np.testing.assert_allclose(b.log_scale, a.log_scale)
    np.testing.assert_allclose(a.to_sparse().toarray(), a.toarray())
    np.testing.assert_allclose(b.to_dense().toarray(), a.toarray())


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, -1.0]]),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.array([1.0, 2.0]),
        np.array([[1.0]]),
    ],
)
def test_invalid_values(bad):
    with pytest.raises(ValueError):
        Likelihoods(bad)


def test_empty_rows_raise_or_drop():
    L = np.array([[1.0, 2.0], [0.0, 0.0], [3.0, 1.0]])
    with pytest.raises(ValueError, match="zero likelihood"):
        Likelihoods(L)
    with pytest.warns(InputWarning, match="Dropping"):
        lk = Likelihoods(L, drop_empty=True)
    assert lk.N == 2
    np.testing.assert_array_equal(lk.meta["dropped"], [1])


def test_dense_sparse_and_log_inputs_normalise_alike_around_an_empty_row():
    L = np.array([[1.0, 0.0, 4.0], [0.0, 0.0, 0.0], [2.0, 2.0, 0.5]])
    S = sp.csr_array(L)
    with pytest.warns(InputWarning, match="Dropping"):
        dense = Likelihoods(L, drop_empty=True)
    with pytest.warns(InputWarning, match="Dropping"):
        sparse = Likelihoods(S, drop_empty=True)
    with pytest.warns(InputWarning, match="Dropping"), np.errstate(divide="ignore"):
        logged = Likelihoods.from_log(np.log(L), drop_empty=True)
    np.testing.assert_array_equal(S.toarray(), L)  # the caller's matrix is left alone
    np.testing.assert_array_equal(dense.toarray(), [[0.25, 0.0, 1.0], [1.0, 1.0, 0.25]])
    np.testing.assert_array_equal(sparse.toarray(), dense.toarray())
    np.testing.assert_allclose(logged.toarray(), dense.toarray(), rtol=1e-15)
    np.testing.assert_array_equal(sparse.log_scale, dense.log_scale)


def test_weights_validation():
    L = np.ones((3, 2))
    with pytest.raises(ValueError):
        Likelihoods(L, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        Likelihoods(L, weights=[1.0, 0.0, 1.0])
    assert Likelihoods(L, weights=2.0).W == 6.0


def test_from_log_stable():
    logL = np.array([[-1e4, -1e4 + 1.0], [0.0, -np.inf]])
    lk = Likelihoods.from_log(logL)
    np.testing.assert_allclose(lk.toarray()[0], [np.exp(-1.0), 1.0])
    np.testing.assert_allclose(lk.toarray()[1], [1.0, 0.0])
    np.testing.assert_allclose(lk.log_scale, [-1e4 + 1.0, 0.0])
    with pytest.raises(ValueError):
        Likelihoods.from_log(np.array([[np.nan, 0.0]]))


def test_mass_vs_density_representation():
    bins = Bins([0.0, 1.0, 3.0])  # unequal widths
    dens = np.array([[2.0, 1.0]])
    mass = dens * bins.volumes
    a = Likelihoods(dens, bins, representation="density")
    b = Likelihoods(mass, bins, representation="mass")
    np.testing.assert_allclose(a.toarray(), b.toarray())
    with pytest.raises(ValueError):
        Likelihoods(dens, bins, representation="per-bin")


def test_a_table_must_say_whether_it_holds_likelihoods_or_posteriors():
    bins = Bins.linear(0, 1, 3)
    with pytest.raises(ValueError, match="Say what the input is"):
        Likelihoods.from_table(np.ones((2, 3)), bins)
    with pytest.raises(ValueError, match="not both"):
        Likelihoods.from_table(np.ones((2, 3)), bins, kind="likelihood", interim="flat")


def test_from_table_removes_the_interim_prior(rng):
    bins = Bins([0.0, 0.5, 1.0, 2.0, 4.0])
    L = rng.uniform(0.1, 1.0, size=(20, 4))
    pi = np.array([0.1, 0.2, 0.3, 0.4])
    P = L * pi
    P /= P.sum(axis=1, keepdims=True)
    lk = Likelihoods.from_table(P, bins, interim=pi, interim_representation="mass")
    ratio = lk.toarray() / L
    np.testing.assert_allclose(ratio / ratio[:, :1], 1.0, rtol=1e-12)
    # density representations give the same result
    lk2 = Likelihoods.from_table(
        P / bins.volumes,
        bins,
        interim=pi / bins.volumes,
        representation="density",
        interim_representation="density",
    )
    np.testing.assert_allclose(lk2.toarray(), lk.toarray(), rtol=1e-12)
    # a callable density that is constant within bins gives the same masses
    dens = pi / bins.volumes
    lk3 = Likelihoods.from_table(P, bins, interim=lambda z: dens[bins.index(z)])
    np.testing.assert_allclose(lk3.toarray(), lk.toarray(), rtol=1e-10)
    # "flat" means masses proportional to bin volumes
    lk4 = Likelihoods.from_table(P, bins, interim="flat")
    expected = P / bins.volumes
    np.testing.assert_allclose(lk4.toarray(), expected / expected.max(1, keepdims=True))


def test_from_table_with_a_zero_interim_prior():
    bins = Bins.linear(0, 1, 3)
    with pytest.raises(ValueError, match="interim prior is zero"):
        Likelihoods.from_table(np.array([[0.5, 0.5, 0.0]]), bins, interim=[0.0, 0.5, 0.5])
    lk = Likelihoods.from_table(np.array([[0.0, 0.5, 0.5]]), bins, interim=[0.0, 0.5, 0.5])
    np.testing.assert_allclose(lk.toarray(), [[0.0, 1.0, 1.0]])


def test_representation_warning_on_unequal_bins():
    bins = Bins([0.0, 0.1, 1.0])
    dens = np.array([[5.0, 0.5555555555555556]])  # integrates to one as a density
    with pytest.warns(InputWarning, match="density"):
        Likelihoods.from_table(dens, bins, interim="flat", representation="mass")


@pytest.mark.filterwarnings("ignore:A Dirichlet with one concentration:binference.InputWarning")
def test_unequal_bins_representation_matters():
    """Unequal bins: the right representation recovers the population, the wrong one biases it."""
    rng = np.random.default_rng(0)
    bins = Bins([0.0, 0.2, 0.4, 1.0, 2.0])
    rho = np.array([0.1, 0.2, 0.3, 0.4])
    mock = binference.simulate.mock_1d(20000, bins, density=rho, noise=0.15, rng=rng)
    good = binference.infer(mock.likelihoods, method="map").rho
    np.testing.assert_allclose(good, rho, atol=0.025)
    # declaring bin-averaged likelihoods as masses divides columns by the volumes,
    # which biases the population when PDFs straddle bins of unequal width
    bad_lk = Likelihoods(mock.likelihoods.toarray(), bins, representation="mass")
    bad = binference.infer(bad_lk, method="map").rho
    assert np.max(np.abs(bad - rho)) > 0.08


def test_from_samples_histogram_and_meta(rng):
    bins = Bins.linear(0, 1, 4)
    samples = [rng.uniform(0, 1, 400), rng.uniform(0.0, 0.5, 300), np.array([0.1, 0.2, 1.5])]
    with pytest.warns(InputWarning):  # every object has fewer than 500 samples
        lk = Likelihoods.from_samples(samples, bins, "flat", min_samples=500)
    assert lk.N == 3
    assert lk.meta["source"] == "samples"
    np.testing.assert_allclose(lk.meta["n_eff"], [400, 300, 2])  # samples inside the bins
    np.testing.assert_allclose(lk.meta["outside_fraction"][2], 1 / 3)
    # object 1 has no samples above 0.5
    np.testing.assert_allclose(lk.toarray()[1, 2:], 0.0)


def test_from_samples_flat_vs_interim(rng):
    bins = Bins([0.0, 1.0, 3.0])
    samples = rng.uniform(0, 3, size=(5, 40000))
    lk = Likelihoods.from_samples(samples, bins, "flat")
    # uniform samples under a flat interim prior -> flat likelihood (up to Monte Carlo noise)
    np.testing.assert_allclose(lk.toarray(), 1.0, atol=0.05)
    lk_s = Likelihoods.from_samples(samples, bins, "flat", sparse=True)
    assert lk_s.is_sparse
    # with weights
    lk_w = Likelihoods.from_samples(samples, bins, "flat", sample_weights=np.ones_like(samples))
    np.testing.assert_allclose(lk_w.toarray(), lk.toarray())


def test_from_samples_2d(rng):
    bins = Bins.grid([0, 0.5, 1.0], [0, 0.5, 1.0])
    s = rng.uniform(0, 1, size=(3, 500, 2))
    lk = Likelihoods.from_samples(s, bins, "flat")
    assert lk.K == 4 and lk.N == 3


def test_from_gaussian_exact_1d():
    bins = Bins([0.0, 0.3, 1.0, 1.2])
    mu = np.array([0.5, 0.1])
    sig = np.array([0.2, 0.05])
    lk = Likelihoods.from_gaussian(mu, bins, sig)
    e = bins.edges[0]
    mass = stats.norm.cdf(e[None, 1:], mu[:, None], sig[:, None]) - stats.norm.cdf(
        e[None, :-1], mu[:, None], sig[:, None]
    )
    expected = mass / bins.volumes
    expected /= expected.max(axis=1, keepdims=True)
    # (binference's tail computation is more accurate than CDF differences, which underflow)
    np.testing.assert_allclose(lk.toarray(), expected, rtol=1e-9, atol=1e-60)


def test_from_gaussian_far_tails_are_finite():
    bins = Bins.linear(0, 1, 5)
    with pytest.warns(InputWarning, match="outside the bins"):
        lk = Likelihoods.from_gaussian([40.0], bins, [0.1])
    assert lk.meta["outside_fraction"][0] == 1.0
    assert np.all(np.isfinite(lk.log_scale))
    assert np.argmax(lk.toarray()[0]) == 4


def test_from_gaussian_2d_is_product():
    bins = Bins.grid([0, 0.5, 1.0], [0, 0.3, 1.0])
    mu = np.array([[0.2, 0.6]])
    sig = np.array([[0.1, 0.2]])
    lk = Likelihoods.from_gaussian(mu, bins, sig)
    ax = Likelihoods.from_gaussian(mu[:, 0], Bins([0, 0.5, 1.0]), sig[:, 0]).toarray()[0]
    ay = Likelihoods.from_gaussian(mu[:, 1], Bins([0, 0.3, 1.0]), sig[:, 1]).toarray()[0]
    expected = np.outer(ax, ay).ravel()
    np.testing.assert_allclose(lk.toarray()[0], expected / expected.max(), rtol=1e-9)
    # per-axis shared sigma broadcasts
    lk2 = Likelihoods.from_gaussian(mu, bins, np.array([0.1, 0.2]))
    np.testing.assert_allclose(lk2.toarray(), lk.toarray())
    with pytest.raises(ValueError):
        Likelihoods.from_gaussian(mu, bins, [[0.0, 0.1]])


def test_distributions_match_gaussian():
    bins = Bins([0.0, 0.3, 1.0, 1.2])
    mu, sig = np.array([0.5, 0.1]), np.array([0.2, 0.05])
    a = Likelihoods.from_gaussian(mu, bins, sig)
    b = Likelihoods.from_density(
        [stats.norm(m, s) for m, s in zip(mu, sig, strict=True)], bins, kind="likelihood"
    )
    np.testing.assert_allclose(b.toarray(), a.toarray(), rtol=1e-9, atol=1e-60)

    class OnlyLogpdf:
        def __init__(self, d):
            self.d = d

        def logpdf(self, x):
            return self.d.logpdf(x)

    c = Likelihoods.from_density(
        [OnlyLogpdf(stats.norm(m, s)) for m, s in zip(mu, sig, strict=True)],
        bins,
        kind="likelihood",
        tol=1e-6,
    )
    np.testing.assert_allclose(c.toarray(), a.toarray(), rtol=1e-5, atol=1e-8)
    with pytest.raises(ValueError):
        Likelihoods.from_density([stats.norm(0, 1)], bins, kind="posterior")


def test_function_quadrature_converges():
    bins = Bins([0.0, 0.3, 1.0, 1.2])
    mu, sig = np.array([0.5, 0.1]), np.array([0.2, 0.05])
    a = Likelihoods.from_gaussian(mu, bins, sig)

    def f(z):
        return stats.norm.logpdf(z[None, :], mu[:, None], sig[:, None])

    b = Likelihoods.from_density(f, bins, kind="likelihood", n_sub=16, log=True)
    np.testing.assert_allclose(b.toarray(), a.toarray(), rtol=1e-4, atol=1e-8)
    c = Likelihoods.from_density(lambda z: np.exp(f(z)), bins, kind="likelihood", tol=1e-6)
    np.testing.assert_allclose(c.toarray(), a.toarray(), rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize(
    ("f", "expected"),
    [
        (lambda z: np.where(z < 0.26, 1.0, 0.2), [1.0, (0.01 + 0.24 * 0.2) / 0.25, 0.2, 0.2]),
        # a box that no Gauss-Legendre point reads, within 4.7% of the edge on both sides
        (lambda z: np.where(np.abs(z - 0.25) < 0.005, 1.0, 0.0), [1.0, 1.0, 0.0, 0.0]),
    ],
)
def test_a_bounded_density_is_checked_for_jumps_near_bin_edges(f, expected):
    # bin averages relative to the largest, within twice tol: the error estimate is the
    # rules' disagreement. max_depth=14: the box's average is 0.02 of its height, so tol
    # relative to that average needs two more refinements at its jumps than the default
    bins = Bins.linear(0, 1, 4)
    lk = Likelihoods.from_density(
        lambda z: f(z)[None], bins, kind="likelihood", bounded=True, max_depth=14
    )
    masses = binference.Density.from_function(f, bounded=True).masses(bins, max_depth=14)
    np.testing.assert_allclose(lk.toarray()[0], expected, atol=2e-3)
    np.testing.assert_allclose(masses / masses.max(), expected, atol=2e-3)


@pytest.mark.parametrize("on_basis", [False, True])
def test_a_bounded_posterior_and_its_interim_prior_get_the_same_check(on_basis):
    # posteriors equal to their interim prior: the likelihood they leave is flat
    step = lambda z: np.where(z < 0.26, 1.0, 0.2)  # noqa: E731
    bins = Bins.linear(0, 1, 4)
    bins = binference.Basis(bins) if on_basis else bins  # flat components on the bins
    lk = Likelihoods.from_density(lambda z: step(z)[None], bins, interim=step, bounded=True)
    np.testing.assert_allclose(lk.toarray()[0], 1.0, atol=2e-3)


def test_a_row_only_the_jump_check_reads_stops_below_tol_of_its_bin_and_warns():
    # a slab on a bin face that no 5-point Gauss point reaches before max_depth: its cells
    # stop once below tol of their bin (about 60,000 points), not at max_depth (7.7M)
    from binference._quadrature import bin_log_average

    n_points = []

    def logf(z):
        n_points.append(len(z))
        with np.errstate(divide="ignore"):
            return np.log(np.abs(z[:, 0] - 0.25) < 1e-6)[None]

    bins = Bins.grid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    with pytest.warns(InputWarning, match="too narrow to resolve"):
        out = bin_log_average(logf, bins, jumps=True)
    assert np.isneginf(out).all() and sum(n_points) < 500_000


def test_from_binned():
    R = np.array([[0.7, 0.1], [0.2, 0.6], [0.05, 0.2]])  # columns sum < 1 (efficiency)
    counts = np.array([10, 0, 3])
    lk = Likelihoods.from_binned(Response(R, Bins.categories(2)), counts=counts)
    assert lk.N == 2
    np.testing.assert_allclose(lk.weights, [10, 3])
    np.testing.assert_allclose(lk.toarray(), R[[0, 2]] / R[[0, 2]].max(1, keepdims=True))
    assert lk.selection.mode == "on_measurement"
    np.testing.assert_allclose(lk.selection.values, R.sum(0))
    full = Response(R / R.sum(0), Bins.categories(2))
    assert Likelihoods.from_binned(full, counts=counts).selection is None
    by_value = Likelihoods.from_binned(full, values=[0] * 10 + [2] * 3)
    np.testing.assert_allclose(by_value.weights, [10, 3])


def test_classifier_posteriors_divide_out_the_training_prior():
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    pi = np.array([0.8, 0.2])
    lk = Likelihoods.from_table(p, Bins.categories(["a", "b"]), interim=pi)
    expected = p / pi
    np.testing.assert_allclose(lk.toarray(), expected / expected.max(1, keepdims=True))


def test_compress_preserves_inference():
    L = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 1.0, 1.0], [2.0, 4.0, 6.0]])
    lk = Likelihoods(L)
    c = lk.compress()
    assert c.N == 2
    np.testing.assert_allclose(np.sort(c.weights), [1.0, 3.0])
    rho = np.array([0.2, 0.3, 0.5])
    m1 = binference.PopulationModel(lk)
    m2 = binference.PopulationModel(c)
    assert m1.log_likelihood(rho) == pytest.approx(m2.log_likelihood(rho), rel=1e-12)
    assert lk.subset([0, 2]).compress() is not None


def test_subset_getitem_with_weights():
    lk = Likelihoods(np.ones((4, 2)) + np.arange(4)[:, None] * np.array([0.0, 1.0]))
    s = lk[1:3]
    assert s.N == 2
    w = lk.with_weights([1, 2, 3, 4])
    np.testing.assert_allclose(w.subset([3]).weights, [4.0])


def test_selection_requires_mode():
    with pytest.raises(ValueError, match="selection_mode"):
        Likelihoods(np.ones((2, 2)), selection=[0.5, 1.0])
    lk = Likelihoods(np.ones((2, 2)), selection=[0.5, 1.0], selection_mode="on_truth")
    assert lk.selection.mode == "on_truth"
    assert lk.with_selection(None).selection is None
    with pytest.raises(ValueError):
        Likelihoods(np.ones((2, 2)), selection=[0.0, 1.0], selection_mode="on_truth")
    with pytest.raises(ValueError):
        binference.Selection([0.5, 1.0], mode="maybe")


def test_stack_one_em_step():
    bins = Bins.linear(0, 1, 3)
    lk = Likelihoods(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]), bins)
    np.testing.assert_allclose(lk.stack(), [0.25, 0.5, 0.25])


def test_to_sparse_does_not_modify_the_original():
    lk = Likelihoods(np.random.default_rng(0).random((4, 5)) ** 3).to_sparse()
    before, nnz = lk.toarray().copy(), lk.nnz
    model = PopulationModel(lk)
    L_before = model._L.toarray().copy()
    lk.to_sparse(rtol=0.2)
    np.testing.assert_array_equal(lk.toarray(), before)
    assert lk.nnz == nnz
    np.testing.assert_array_equal(model._L.toarray(), L_before)
    M = sp.csr_array(np.random.default_rng(1).random((3, 4)))
    data = M.data.copy()
    Likelihoods(M)
    np.testing.assert_array_equal(M.data, data)


def test_an_array_interim_on_unequal_bins_needs_its_representation():
    bins = Bins.log(0.05, 5.0, 12)
    rng = np.random.default_rng(4)
    z = rng.uniform(0.1, 4.0, 200)
    c = bins.centers
    like = stats.norm.pdf(c[None, :], z[:, None], 0.1 * (1 + z[:, None]))
    prior_density = 1.0 / c  # interim prior density at the bin centres
    post_density = like * prior_density
    post_density /= (post_density * bins.volumes).sum(axis=1, keepdims=True)
    with pytest.raises(ValueError, match="ambiguous"):
        Likelihoods.from_table(post_density, bins, interim=prior_density, representation="density")
    lk = Likelihoods.from_table(
        post_density,
        bins,
        interim=prior_density,
        representation="density",
        interim_representation="density",
    )
    expected = Likelihoods(like, bins)
    np.testing.assert_allclose(lk.toarray(), expected.toarray(), rtol=1e-8, atol=1e-12)


def test_per_object_meta_follows_subsets_and_drops():
    bins = Bins.linear(0, 1, 5)
    samples = [np.r_[np.full(30, 0.5)], np.full(30, 7.0), np.linspace(0.1, 0.9, 40)]
    with pytest.warns(InputWarning):
        lk = Likelihoods.from_samples(samples, bins, "flat", drop_empty=True, min_samples=1)
    assert lk.N == 2 and lk.meta["n_eff"].shape == (2,)
    g = Likelihoods.from_gaussian(np.array([0.2, 0.5, 0.8]), bins, 0.1)
    assert g[1:].meta["gaussian_mean"].shape == (2, 1)
    assert "gaussian_mean" not in Likelihoods(np.ones((3, 5)), bins).compress().meta


# ---------------------------------------------------------------- storage (#263)
def _constructors(rng):
    """One build per constructor, each a function of its storage options."""
    b1, blog = Bins.linear(0, 10, 40), Bins.log(1, 100, 30)
    grid = Bins.grid(np.linspace(0, 1, 21), np.linspace(0, 1, 16))
    mu, sig = rng.uniform(-1, 11, 60), rng.uniform(0.05, 2, 60)
    mu2 = rng.uniform(0, 1, (40, 2))
    cov = np.array([[0.01, 0.006], [0.006, 0.01]])
    table = rng.random((50, 40)) ** 6
    samples = rng.normal(5, 1, (30, 200))
    R = np.eye(30) * 0.8 + np.eye(30, k=1) * 0.1 + np.eye(30, k=-1) * 0.1
    response = Response(R, Bins.linear(0, 1, 30))
    counts = rng.integers(1, 5, 30)
    return {
        "gaussian": lambda **o: Likelihoods.from_gaussian(mu, b1, sig, **o),
        "gaussian on a log measure": lambda **o: Likelihoods.from_gaussian(
            mu + 20, blog, 3.0, **o
        ),
        "gaussian on a grid": lambda **o: Likelihoods.from_gaussian(mu2, grid, 0.05, **o),
        "correlated gaussian": lambda **o: Likelihoods.from_gaussian(mu2[:8], grid, cov=cov, **o),
        "distributions": lambda **o: Likelihoods.from_density(
            [stats.norm(m, s) for m, s in zip(mu, sig, strict=True)], b1, kind="likelihood", **o
        ),
        "posterior function": lambda **o: Likelihoods.from_density(
            lambda z: stats.norm.pdf(z[None, :], mu[:, None], 1.0), blog, interim="flat", **o
        ),
        "table": lambda **o: Likelihoods.from_table(
            table, Bins.log(1, 100, 40), kind="likelihood", representation="mass", **o
        ),
        "posterior table": lambda **o: Likelihoods.from_table(table, b1, interim="flat", **o),
        "log table": lambda **o: Likelihoods.from_log(np.log(table), b1, **o),
        "samples": lambda **o: Likelihoods.from_samples(samples, b1, kind="likelihood", **o),
        "binned": lambda **o: Likelihoods.from_binned(response, counts=counts, **o),
    }


@pytest.mark.parametrize("name", list(_constructors(np.random.default_rng(0))))
def test_every_constructor_gives_the_same_likelihoods_in_blocks_and_in_either_storage(
    name, monkeypatch
):
    build = _constructors(np.random.default_rng(0))[name]
    whole = build(sparse=False)
    monkeypatch.setattr(binference.likelihoods, "BLOCK_ENTRIES", 100)  # a few rows a block
    blocks = build(sparse=True)
    assert blocks.is_sparse and not whole.is_sparse
    np.testing.assert_array_equal(blocks.toarray(), whole.toarray())
    np.testing.assert_array_equal(blocks.log_scale, whole.log_scale)
    if "outside_fraction" in whole.meta:
        np.testing.assert_allclose(
            blocks.meta["outside_fraction"], whole.meta["outside_fraction"], atol=1e-14
        )


def _dense(a):
    return a.toarray() if sp.issparse(a) else a


@pytest.mark.parametrize("name", ["gaussian on a grid", "posterior table", "samples"])
def test_rtol_drops_exactly_the_entries_below_rtol_times_the_row_maximum(name):
    build = _constructors(np.random.default_rng(1))[name]
    exact, cut = build(), build(rtol=0.05)
    L = exact.toarray()
    np.testing.assert_array_equal(cut.toarray(), np.where(L >= 0.05, L, 0.0))
    np.testing.assert_array_equal(cut.toarray().max(axis=1), 1.0)
    np.testing.assert_array_equal(cut.log_scale, exact.log_scale)
    # per-object metadata comes from the values before truncation
    for key in ("outside_fraction", "sample_sum"):
        if key in exact.meta:
            np.testing.assert_array_equal(_dense(cut.meta[key]), _dense(exact.meta[key]))


def test_sparse_none_stores_sparse_only_below_the_fill_limit():
    bins = Bins.linear(0, 10, 200)
    mean = np.linspace(1, 9, 30)
    assert not Likelihoods.from_gaussian(mean, bins, 0.1).is_sparse  # smooth: no zeros
    stored = []
    for rtol in (1e-2, 1e-8):  # 6% and 12% of the entries kept
        fill = Likelihoods.from_gaussian(mean, bins, 0.1, rtol=rtol, sparse=False).nnz / 6000
        stored.append(Likelihoods.from_gaussian(mean, bins, 0.1, rtol=rtol).is_sparse)
        assert stored[-1] == (fill < 0.1)
    assert stored == [True, False]
    assert Likelihoods.from_gaussian(mean, bins, 0.1, sparse=True).is_sparse
    # a sparse table stays sparse, whatever its fill
    table = sp.csr_array(np.ones((3, 4)))
    assert Likelihoods.from_table(table, Bins.linear(0, 1, 4), kind="likelihood").is_sparse


def test_a_sparse_build_holds_the_stored_entries_and_a_block_not_the_dense_table(monkeypatch):
    import tracemalloc

    monkeypatch.setattr(binference.likelihoods, "BLOCK_ENTRIES", 2**15)  # 256 kB a block
    edges = np.linspace(0, 1, 61)
    bins = Bins.grid(edges, edges)
    mean = np.random.default_rng(2).uniform(0, 1, (3000, 2))
    dense = 8 * mean.shape[0] * bins.K  # 86 MB
    tracemalloc.start()
    try:
        lk = Likelihoods.from_gaussian(mean, bins, 1 / 60, rtol=1e-4)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert lk.is_sparse and lk.nnz < 0.03 * mean.shape[0] * bins.K
    assert peak < 8e6 < dense / 10


@pytest.mark.parametrize("n_wide", [20, 2500])  # the total stays sparse, or turns dense
def test_blocks_of_mixed_fill_give_the_dense_values_whichever_storage_the_total_picks(
    n_wide, monkeypatch
):
    import tracemalloc

    monkeypatch.setattr(binference.likelihoods, "BLOCK_ENTRIES", 2**15)
    edges = np.linspace(0, 1, 61)
    bins = Bins.grid(edges, edges)
    mean = np.random.default_rng(3).uniform(0, 1, (3000, 2))
    sigma = np.where(np.arange(3000) < n_wide, 0.5, 1 / 60)  # wide rows fill their blocks
    whole = Likelihoods.from_gaussian(mean, bins, sigma, rtol=1e-4, sparse=False)
    tracemalloc.start()
    try:
        lk = Likelihoods.from_gaussian(mean, bins, sigma, rtol=1e-4)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert lk.is_sparse == (n_wide == 20)
    np.testing.assert_array_equal(lk.toarray(), whole.toarray())
    np.testing.assert_array_equal(lk.log_scale, whole.log_scale)
    if lk.is_sparse:  # the filled block is held, never the dense table
        assert peak < 8 * 3000 * bins.K / 4


@pytest.mark.parametrize("rtol", [-0.1, np.nan, 1.5])
def test_rtol_outside_zero_to_one_raises_naming_rtol(rtol):
    bins = Bins.linear(0, 1, 4)
    with pytest.raises(ValueError, match="rtol"):
        Likelihoods.from_gaussian([0.5], bins, 0.1, rtol=rtol)
    with pytest.raises(ValueError, match="rtol"):
        Likelihoods.from_table(np.ones((2, 4)), bins, kind="likelihood", rtol=rtol)
    with pytest.raises(ValueError, match="rtol"):
        Likelihoods(np.ones((2, 4)), bins).to_sparse(rtol=rtol)
    with pytest.raises(ValueError, match="sparse"):
        Likelihoods.from_gaussian([0.5], bins, 0.1, sparse="yes")
