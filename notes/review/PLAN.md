# Plan

**Current position:** 0.3.0 is released (#239, #225 closed 2026-11-27). Work since then comes from downstream use at catalogue scale: sparse construction (#263) and threaded sparse kernels (#264) are merged, and so are storage options for the mocks (#269), a fix to exact quantiles (#275) and two documentation corrections (#270, #276); the larger-than-memory design (#265) is written (`docs/design/larger-than-memory.md`). The walkthrough's phases and the teardown (DECISIONS #106) are finished; their record is `LOG.md` and `DECISIONS.md`, and their material is archived at commit `3c12aa3` by #227 (DECISIONS #135).

## Stages to 0.3.0

The stages below track the work agreed in #225. Stage 4 follows the earlier stages.

| Stage | Issue | Item | Status |
|---|---|---|---|
| 0 Record the plan | #226 | This plan, the split of #221, the questions cross-referenced | done (#240) |
| 1 Clean-up (no behaviour change) | #227 | Fold the walkthrough notes into the docs, then archive them | done (#242, #243, #244) |
| | #228 | A contributor set-up that works outside Josh's machine | done (#241) |
| | #229 | Tests grouped by module, not by the review that added them | done (#245) |
| | #230 | Split `results.py` along its seams, if the split is clean (optional) | done (#246): no split, value drawing moved out |
| | #231 | Public-repository hygiene: conduct, security, DOI, the old name | done (#247) |
| 2 API and defaults | #204 | Derived totals under a flat Dirichlet | done (#252) |
| | #232 | Every prior takes its geometry from the bins' measure | done (#251) |
| | #233 | Samples constructor: kind and smoothing | done (#253) |
| | #234 | Selection draws: parameters only, or averaging as an opt-in | done (#249) |
| | #235 | `GeneralizedDirichlet` from a target mean; Pólya tree split points | done (#250) |
| 3 Samplers | #222 | NUTS on `LogisticGP` with large grids; ships if its acceptance is met, otherwise documented as a known limitation | done (#254): not met, documented; dense metric to 500 dimensions |
| 4 Release | #77 | Golden values against mixsqp, REBayes and Empirikos, tried in a cloud session first | done (#255): mixsqp and Empirikos; REBayes's problem through mixsqp |
| | #238 | Review of the public API and the policy for breaking changes | done (#256): options keyword-only, policy in `CONTRIBUTING.md`; renames in #257 |
| | #257 | Renames from the API review (no shims before 1.0) | done (#258) |
| | #248 | Audit suspected duplicate tests | done (#261) |
| | #218 | Document and verify qp posterior inputs | done (#260) |
| | #239 | Docs pass and first beta release | done (#262): v0.3.0 released |
| | #225 | Reconcile the release tracker | done |

## After 0.3.0: catalogue scale

| Issue | Item | Status |
|---|---|---|
| #263 | Sparse, chunked construction for every likelihood constructor | done (#266, DECISIONS #152) |
| #264 | Sparse kernels in row blocks on threads | done (#267, DECISIONS #153) |
| #269 | Storage options on the Gaussian mocks | done (#278, DECISIONS #154) |
| #265 | Catalogues larger than memory (design) | done (DECISIONS #166); its five parts become issues |

## After 0.3.0: corrections

| Issue | Item | Status |
|---|---|---|
| #275 | Exact quantiles with tied quadrature nodes | done (#277) |
| #276 | Stated accuracy of the default `LogisticGP` box | done (#279, DECISIONS #155) |
| #270 | Coverage of small true fractions explained in the docs | done (#279) |
| #280 | Exact quantiles at 0 and 1 independent of rounding | done (DECISIONS #156) |
| #281 | Finite `mock_1d` posteriors far from the interim prior | done (DECISIONS #157) |
| #282 | `binning_bias` keeps the likelihoods' storage options | done (DECISIONS #158) |
| #284 | `from_gaussian` accurate for objects much narrower than a log bin | done (DECISIONS #159) |
| #286 | Narrow peaks kept across bin edges in every adaptive bin average | done (DECISIONS #160) |
| #271 | `PolyaTree` interval coverage where the population is steep | done (DECISIONS #161) |
| #272 | Gibbs's run length counts the prior | done (DECISIONS #162) |
| #273 | `LogisticRandomWalk`'s default `scale` prior scaled to the grid | done (DECISIONS #163) |
| #274 | Warning when the prior fills bins without data | done (DECISIONS #164) |

## Deferred ideas

The scope review closed #61, #215, #216, #217, #219, #220, #236 and #237
as not planned. The closing comments record the evidence or requirements
that would justify revisiting each idea. The design specification's
roadmap preserves the N-D tree, flow, JAX and hierarchical-model proposals.
Further integrations from #218 can be scoped around a downstream use case.
