"""method="auto", the default of infer: one test per rule (DECISIONS #88)."""

import ast
from pathlib import Path

import numpy as np
import pytest

import binference
from binference import Bins, Likelihoods
from binference import inference as inf
from binference import priors as P
from binference.engines import NUTS

from .conftest import ignore_few_recoveries, selection_mock
from .test_injections import _problem


def _lk(width, n=400, K=10, seed=1):
    # values drawn uniformly within bins, Gaussian errors `width` bins wide
    bins = Bins.linear(0.0, 1.0, K)
    rho = binference.simulate.population(bins, "bimodal")
    return binference.simulate.mock_1d(n, bins, density=rho, noise=width / K, rng=seed).likelihoods


def _plan(lk, prior=None, **kw):
    return [
        key for key, _, _ in inf.Auto(binference.PopulationModel(lk, prior), **kw).candidates()
    ]


class _ShortNUTS(NUTS):
    def __init__(self, model, **kw):
        super().__init__(model, **{"n_chains": 1, "n_warmup": 50, **kw})


@pytest.fixture
def short_nuts(monkeypatch):
    monkeypatch.setitem(inf.METHODS, "nuts", _ShortNUTS)


def test_auto_is_the_default_and_records_its_choice():
    res = binference.infer(_lk(0.3), rng=0, check=False)
    assert res.method == res.info["auto_method"] == "gibbs"
    assert "missing information" in res.info["auto_reason"]
    # deciding whether to extend the run computed the diagnostics; the result keeps them
    assert "diagnostics" in res._cache


@pytest.mark.parametrize(("alpha", "width", "target"), [(1.0, 0.6, 300), (5.0, 0.5, 1000)])
def test_gibbs_runs_as_long_as_the_target_ess_needs(alpha, width, target):
    model = binference.PopulationModel(_lk(width), P.Dirichlet(alpha))
    f = model.missing_information(binference.infer(model, method="map").rho)
    assert 0.9 < f <= 0.98  # where the default 1000 draws fall short
    # 1.2: a margin, since a run that stores labels is never extended
    mode = binference.infer(model, method="map", space="unconstrained").rho
    n = int(np.ceil(1.2 * target * model.gibbs_autocorrelation_time(mode) / 2))
    assert inf.Auto(model, n_chains=2, target_ess=target).candidates()[0][2] == n
    res = binference.infer(model, rng=0, n_chains=2, target_ess=target)
    assert res.diagnostics["ess_bulk"].min() >= target
    if alpha == 5.0:  # leaving the prior out of the prediction overshoots more than threefold
        assert res.diagnostics["ess_bulk"].min() < 2 * target


def test_broad_likelihoods_leave_gibbs_and_a_failed_laplace_check_goes_to_nuts(short_nuts):
    lk = _lk(3.0)
    assert _plan(lk) == ["laplace", "nuts"]  # f > 0.98: Gibbs would mix too slowly
    assert _plan(lk, max_gibbs_missing=0.99999, max_gibbs_draws=10**7)[0] == "gibbs"
    res = binference.infer(lk, P.Dirichlet(0.1), rng=0, n_samples=50, check=False)
    assert res.method == "nuts" and res.info["auto_reason"].endswith(
        "; the Laplace importance check failed"
    )


def test_gibbs_that_the_prior_makes_fast_enough_runs_when_laplace_fails():
    # the likelihoods alone put the missing information above 0.98; with the prior's 20
    # pseudo-counts it is 0.96, and Gibbs reaches the target ESS
    lk = _lk(1.0, n=300, K=20)
    auto = inf.Auto(binference.PopulationModel(lk))
    plan = auto.candidates()
    assert auto._map[1] > 0.98 and [key for key, _, _ in plan] == ["laplace", "gibbs", "nuts"]
    res = binference.infer(lk, rng=0)  # a warning is an error here
    assert res.method == "gibbs" and res.info["auto_reason"].endswith("with the prior counted")
    assert res.info["auto_reason"].startswith("Laplace goes before Gibbs (missing information 1.")
    assert res.diagnostics["ess_bulk"].min() >= 400
    # labels, which only Gibbs draws, no longer need method="gibbs"
    assert binference.infer(lk, rng=0, store_labels=True, check=False).method == "gibbs"


def test_the_reason_names_the_rule_that_left_gibbs_out(short_nuts):
    # Gibbs takes n_warmup and n_chains (Laplace does not), but would mix too slowly
    lk = _lk(3.0)
    res = binference.infer(lk, rng=0, n_samples=50, n_warmup=50, n_chains=1, check=False)
    assert res.method == "nuts" and res.info["auto_reason"].startswith(
        "Gibbs would mix too slowly (missing information 0.987 with the prior counted"
    )
    auto = inf.Auto(binference.PopulationModel(lk), max_gibbs_missing=0.9999, max_gibbs_draws=1500)
    assert auto._plan(None)[1][0].startswith("Gibbs would need")


def test_laplace_is_kept_when_its_importance_check_passes():
    res = binference.infer(_lk(1.0, n=1000, K=20), P.PolyaTree(power=2.0), rng=0)
    assert res.method == "laplace" and not res.approximate
    assert res.info["ess_importance"] >= 400


def test_laplace_kept_without_passing_its_check_is_flagged_approximate():
    # very large inputs, or the only candidate left (df is a Laplace option)
    lk = _lk(1.0, n=1000, K=20)
    for kw in ({"max_nnz": 1}, {"df": 4}):
        # k-hat passes (PolyaTree), but no importance ESS reaches 1e9: auto flags and warns
        with pytest.warns(binference.ApproximationWarning, match="importance ESS") as rec:
            res = binference.infer(lk, P.PolyaTree(power=2.0), rng=0, target_ess=1e9, **kw)
        assert len(rec) == 1 and res.method == "laplace" and res.approximate
        assert "importance ESS is below" in res.info["auto_reason"]
        # k-hat fails: Laplace flags and warns itself, and auto adds nothing
        with pytest.warns(binference.ApproximationWarning) as rec:
            res = binference.infer(lk, P.Dirichlet(0.1), rng=0, **kw)
        assert len(rec) == 1 and res.method == "laplace" and res.approximate
        if "max_nnz" in kw:
            assert "likelihood entries" in res.info["auto_reason"]


def test_engine_options_rule_out_the_engines_that_do_not_take_them(short_nuts):
    lk = _lk(0.3)
    assert _plan(lk, n_warmup=100) == ["gibbs", "nuts"]
    assert _plan(lk, target_accept=0.9) == ["nuts"]
    assert _plan(lk, df=4) == ["laplace"]
    res = binference.infer(
        lk, P.LogisticRandomWalk(), rng=0, n_samples=50, target_accept=0.9, check=False
    )
    assert res.info["auto_reason"] == "the only engine that takes these options"
    with pytest.raises(ValueError, match="None of the engines"):
        binference.infer(lk, df=4, target_accept=0.9)
    # an option no engine takes, such as a misspelt one, is named as unknown
    with pytest.raises(ValueError, match=r"No engine takes the options \['nnz_limit'\]"):
        binference.infer(lk, nnz_limit=1e8)


def test_a_hopeless_laplace_trial_stops_after_its_first_thousand_proposals(monkeypatch):
    from binference.engines import Laplace

    calls = []
    run = Laplace.run
    monkeypatch.setattr(
        Laplace, "run", lambda self, n: calls.append(self.n_proposals) or run(self, n)
    )
    model = binference.PopulationModel(_lk(3.0), P.Dirichlet(0.1))
    res, reason = inf.Auto(model)._try(Laplace(model, rng=0), 4000)
    assert res is None and reason == "the Laplace importance check failed"
    assert calls == [1000]


@pytest.mark.filterwarnings("ignore::binference.ApproximationWarning")
def test_laplace_finds_its_mode_once_per_engine(monkeypatch):
    from binference.engines import Laplace

    engine = Laplace(binference.PopulationModel(_lk(1.0)), rng=0)
    first = engine.run(100)
    monkeypatch.setattr(Laplace, "_find_mode_and_eigen", lambda self: pytest.fail("refound"))
    assert np.array_equal(engine.run(100).info["mode"], first.info["mode"])


def test_auto_works_on_basis_likelihoods(short_nuts):
    # the missing information is taken on the component weights, not the bin fractions
    bins = Bins.linear(0.0, 1.0, 6)
    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 1.0, 300)
    basis = binference.Basis(bins, order=1, resolution=2)
    lk = binference.Likelihoods.from_gaussian(z + rng.normal(0, 0.1, 300), basis, 0.1)
    res = binference.infer(lk, rng=0, n_samples=50, check=False)
    assert res.info["auto_method"] in ("gibbs", "laplace", "nuts")


@pytest.mark.parametrize("n_samples", [0, -5, 2.5, "10"])
def test_infer_refuses_an_n_samples_that_is_not_a_positive_integer(n_samples):
    with pytest.raises(ValueError, match="n_samples must be a positive integer"):
        binference.infer(_lk(0.3), method="gibbs", n_samples=n_samples, n_warmup=1)
    with pytest.raises(ValueError, match="n_samples must be a positive integer"):
        inf.Auto(binference.PopulationModel(_lk(0.3))).run(n_samples)


def test_options_only_gibbs_takes_name_the_rule_that_left_gibbs_out():
    # Gibbs alone takes thin, and its missing information (0.99) rules it out
    with pytest.raises(ValueError, match=r"Only Gibbs takes all of \['thin'\], but Gibbs would"):
        inf.Auto(binference.PopulationModel(_lk(3.0)), thin=2).run()


def test_auto_and_engine_options_are_checked_by_name_when_auto_is_made():
    model = binference.PopulationModel(_lk(0.3))
    for kw, name in (
        ({"target_ess": 0}, "target_ess"),
        ({"max_gibbs_missing": 1.0}, "max_gibbs_missing"),
        ({"max_nnz": -1}, "max_nnz"),
        ({"df": 0}, "df"),  # an engine's option, checked by the engine auto makes (#174)
        ({"init": [0.5, 0.5]}, "init"),
    ):
        with pytest.raises(ValueError, match=name):
            inf.Auto(model, **kw)


def test_auto_reads_init_as_fractions_like_gibbs(short_nuts):
    lk = _lk(0.3)
    v = np.arange(1.0, 11.0) / 55.0
    # NUTS alone (target_accept) runs from fractions
    res = binference.infer(lk, init=v, target_accept=0.8, rng=0, n_samples=5, check=False)
    assert res.method == "nuts"
    model = binference.PopulationModel(lk)
    auto = inf.Auto(model, init=v)
    np.testing.assert_array_equal(auto._make("gibbs").init, v)
    np.testing.assert_allclose(model.to_value(auto._make("nuts").init_x), v)


def test_laplace_draws_as_many_as_four_chains_would():
    res = binference.infer(_lk(1.0, n=1000, K=20), P.PolyaTree(power=2.0), rng=0, n_samples=300)
    assert res.method == "laplace" and res.n_draws == 1200


def test_laplace_mode_and_covariance_are_copies_and_follow_the_step():
    from binference.engines import Laplace

    engine = Laplace(binference.PopulationModel(_lk(1.0), P.PolyaTree(power=2.0)), rng=0)
    _, cov, _ = engine.mode_and_covariance()
    cov *= 2
    np.testing.assert_array_equal(engine.mode_and_covariance()[1] * 2, cov)
    engine.step = 1e-4
    engine.mode_and_covariance()
    assert engine._eigen[0] == 1e-4  # found again for the new step


@ignore_few_recoveries
def test_a_gibbs_run_is_extended_until_it_meets_the_target_ess_and_r_hat():
    # a selection inferred jointly mixes more slowly than the default 1000 draws allow
    lk, sel = _problem()
    res = binference.infer(lk, selection=sel, rng=0, target_ess=600)
    d = res.diagnostics
    assert res.method == "gibbs" and res.chains.shape[1] > 1000
    assert min(np.min(d["ess_bulk"]), np.min(d["ess_bulk_selection"])) >= 600
    assert max(np.max(d["rhat"]), np.max(d["rhat_selection"])) <= 1.01


def test_gibbs_gives_way_when_it_cannot_mix_within_its_draw_limit(short_nuts):
    lk, sel = _problem()
    res = binference.infer(
        lk, selection=sel, rng=0, target_ess=600, max_gibbs_draws=1100, check=False
    )
    assert res.method != "gibbs" and res.info["auto_reason"].startswith("Gibbs mixed too slowly")


def test_gibbs_is_not_tried_when_its_run_would_pass_the_draw_limit():
    assert _plan(_lk(3.0), max_gibbs_missing=0.9999, max_gibbs_draws=1500)[0] == "laplace"


def test_gibbs_as_the_only_candidate_is_kept_and_says_it_did_not_mix():
    lk, sel = _problem()
    # chunk is a Gibbs option only, so Gibbs is the last candidate
    res = binference.infer(
        lk, selection=sel, rng=0, target_ess=600, max_gibbs_draws=1100, chunk=512, check=False
    )
    assert (
        res.method == "gibbs" and "did not mix within max_gibbs_draws" in res.info["auto_reason"]
    )


def test_a_gibbs_run_that_stores_labels_keeps_its_length():
    lk, sel = _problem()
    res = binference.infer(
        lk, selection=sel, rng=0, target_ess=600, store_labels=True, check=False
    )
    assert res.method == "gibbs" and res.chains.shape[1] == 1000


def test_auto_keeps_the_map_it_computed_as_the_best_fit():
    lk = _lk(0.3)
    res = binference.infer(lk, rng=0, n_samples=50, check=False)
    assert res.info["auto_method"] == "gibbs" and "best" in res._cache
    model = binference.PopulationModel(lk)
    np.testing.assert_allclose(res.best.value, binference.infer(model, method="map").value)


def test_tests_outside_this_file_name_the_engine_they_run():
    # left to auto, a reference fit can run the engine it is compared with (DECISIONS #118)
    for path in Path(__file__).parent.glob("test_*.py"):
        if path.name != "test_auto.py":
            for node in ast.walk(ast.parse(path.read_text())):
                f = getattr(node, "func", None)
                if getattr(f, "attr", getattr(f, "id", None)) == "infer":
                    named = any(k.arg in ("method", None) for k in node.keywords)
                    assert named, f"{path.name}:{node.lineno} leaves the engine to auto"


def test_auto_checks_the_convergence_of_the_engine_it_ran():
    with pytest.warns(binference.ConvergenceWarning, match="R-hat|ESS"):
        binference.infer(_lk(0.3), method="auto", rng=0, n_samples=20, store_labels=True)


def test_n_samples_under_auto_is_a_minimum_that_gibbs_extends_past():
    res = binference.infer(_lk(0.3), rng=0, n_samples=50, check=False)
    assert res.method == "gibbs"
    assert res.chains.shape[1] > 50
    assert np.min(res.diagnostics["ess_bulk"]) >= 400


def test_n_samples_above_the_projected_length_is_kept():
    auto = inf.Auto(binference.PopulationModel(_lk(0.3)), max_gibbs_draws=100_000)
    plan = {key: n for key, _, n in auto.candidates(n_samples=50_000)}
    assert plan["gibbs"] == 50_000


def test_gibbs_gives_way_above_max_gibbs_draws_even_with_n_samples():
    auto = inf.Auto(binference.PopulationModel(_lk(0.3)), max_gibbs_draws=10)
    assert "gibbs" not in [key for key, _, _ in auto.candidates(n_samples=5)]


def test_auto_takes_its_extension_and_probe_settings_as_arguments():
    model = binference.PopulationModel(_lk(0.3))
    with pytest.raises(ValueError, match="probe_draws"):
        inf.Auto(model, probe_draws=0)
    with pytest.raises(ValueError, match="extend_target"):
        inf.Auto(model, extend_target=-1.0)
    assert inf.Auto(model, probe_proposals=200).probe_proposals == 200


def test_a_stored_label_run_keeps_the_length_asked_for():
    res = binference.infer(
        _lk(0.3), method="auto", n_samples=50, store_labels=True, rng=0, check=False
    )
    assert res.chains.shape[1] == 50


def test_a_joint_run_too_short_for_an_ess_is_extended_rather_than_crashing():
    rng = np.random.default_rng(1)
    truth, measured = Bins.linear(0, 1, 3), Bins.linear(-0.2, 1.2, 8)
    zt = rng.uniform(0, 1, 2000)
    response = binference.Response.from_simulation(
        zt, zt + rng.normal(0, 0.1, 2000), truth, measured
    )
    z = rng.uniform(0, 1, 400)
    observed = np.clip(z + rng.normal(0, 0.1, 400), -0.19, 1.19)
    lk = Likelihoods.from_binned(response, values=observed)
    res = binference.infer(lk, rng=0, n_samples=3, method="auto", check=False)
    assert res.chains.shape[1] > 3


@pytest.mark.parametrize(
    ("kw", "name"),
    [
        ({"probe_proposals": 0.5}, "probe_proposals"),
        ({"probe_proposals": 3}, "probe_proposals"),
        ({"probe_draws": 1.5}, "probe_draws"),
        ({"max_gibbs_draws": 1.5}, "max_gibbs_draws"),
    ],
)
def test_auto_refuses_counts_that_are_not_usable_integers(kw, name):
    with pytest.raises(ValueError, match=name):
        inf.Auto(binference.PopulationModel(_lk(0.3)), **kw)


def test_auto_accepts_an_uppercase_method_name():
    lk = selection_mock()
    res = binference.infer(lk, method="AUTO", n_samples=20, rng=0, check=False)
    assert res.info["auto_method"] == res.method
