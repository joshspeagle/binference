"""Per-object likelihoods over bins: the main input to binference."""

from __future__ import annotations

import functools
import inspect
import pickle
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy import special

from . import _kernels as kern
from ._quadrature import bin_log_average
from ._utils import (
    check_nonnegative,
    check_positive,
    check_positive_weights,
    chunk_slices,
    frozen,
    is_integer_array,
    read_only,
    warn,
)
from .basis import Basis, as_basis
from .bins import Bins
from .density import (
    Density,
    Representation,
    _dist_log_masses,
    _dist_logpdf,
    _equal_volumes,
    _has_cdf,
    _has_pdf,
    _is_distribution,
    _log_nonneg,
    _public_family,
    log_interval_masses,
)
from .measure import Measure
from .response import Response
from .selection import Selection, _as_selection, _on_basis
from .warnings import ApproximationWarning, InputWarning

__all__ = ["Likelihoods"]

InterimPrior = Any  # anything Density.coerce accepts


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _csr_row_max(L: sp.csr_array) -> np.ndarray:
    n = L.shape[0]
    out = np.zeros(n)
    counts = np.diff(L.indptr)
    nz = counts > 0
    if L.data.size:
        starts = L.indptr[:-1][nz]
        out[nz] = np.maximum.reduceat(L.data, starts)
    return out


def _scale_columns(values, factors: np.ndarray):
    if sp.issparse(values):
        values = sp.csr_array(values).copy()
        values.data = values.data * factors[values.indices]
        return values
    return np.asarray(values, dtype=float) * factors


def _interim_masses(
    interim: InterimPrior,
    bins: Bins,
    representation: Representation | None = None,
    tol: float = 1e-3,
    max_depth: int = 12,
    n_sub: int | None = None,
    bounded: bool = False,
) -> np.ndarray:
    """Normalised interim-prior mass per bin."""
    return Density.coerce(interim, representation, bounded=bounded).masses(
        bins, tol=tol, max_depth=max_depth, n_sub=n_sub
    )


def _check_kind(kind: Any, interim: Any) -> bool:
    """Whether the input is a posterior; exactly one of ``kind`` and ``interim`` must be given."""
    if kind not in (None, "likelihood"):
        raise ValueError(
            f"kind must be 'likelihood' (pass interim= for posteriors); got {kind!r}."
        )
    if (kind is None) == (interim is None):
        raise ValueError(
            "Say what the input is: kind='likelihood' for likelihoods, or interim=<prior> for "
            "posteriors computed under that prior (not both)."
        )
    return interim is not None


def _check_weights(weights: Any, n: int, fractional_weights: bool) -> np.ndarray:
    """Positive integer multiplicities, or any positive weights if ``fractional_weights`` (#1)."""
    w = check_positive_weights(weights, n)
    if not is_integer_array(w):
        if not fractional_weights:
            raise ValueError(
                "weights are integer multiplicities; pass fractional_weights=True "
                "for a weighted pseudo-likelihood."
            )
        warn(
            "Non-integer weights define a pseudo-likelihood: the posterior is not a proper "
            "posterior and its uncertainties are not calibrated.",
            InputWarning,
        )
    return w


def _divide_interim(P: Any, Pi: np.ndarray, what: str) -> Any:
    """Columns of ``P`` divided by the interim masses ``Pi``; refuses mass where ``Pi`` is zero."""
    zero = Pi <= 0
    if np.any(zero) and np.any(np.asarray(P.sum(axis=0)).ravel()[zero] > 0):
        raise ValueError(
            f"{what} have mass in bins where the interim prior is zero; "
            "the interim prior must be positive wherever they are."
        )
    return _scale_columns(P, np.where(zero, 0.0, 1.0 / np.where(zero, 1.0, Pi)))


def _group_rows(keys: list) -> tuple[np.ndarray, np.ndarray]:
    # (first row of each distinct key, group of every row), groups in order of first appearance
    ids: dict = {}
    first: list[int] = []
    group = np.empty(len(keys), dtype=np.intp)
    for i, k in enumerate(keys):
        group[i] = g = ids.setdefault(k, len(ids))
        if g == len(first):
            first.append(i)
    return np.array(first, dtype=np.intp), group


def _common(weights, selection, selection_mode, drop_empty, fractional_weights) -> dict[str, Any]:
    # the keyword arguments every constructor passes on to Likelihoods
    return {
        "weights": weights,
        "selection": selection,
        "selection_mode": selection_mode,
        "drop_empty": drop_empty,
        "fractional_weights": fractional_weights,
    }


def _one_family(dists: list[Any]) -> Any:
    """``dists``, frozen SciPy distributions of one family, as one frozen distribution whose
    parameters are columns over them; ``None`` when they are not of one family."""
    family = _public_family(dists[0])
    keys = sorted(getattr(dists[0], "kwds", {}))
    if family is None or not all(
        type(getattr(d, "dist", None)) is type(family)
        and len(d.args) == len(dists[0].args)
        and sorted(d.kwds) == keys
        and all(np.ndim(x) == 0 for x in (*d.args, *d.kwds.values()))
        for d in dists
    ):
        return None
    args = [np.array(a, dtype=float)[:, None] for a in zip(*(d.args for d in dists), strict=True)]
    kwds = {k: np.array([d.kwds[k] for d in dists], dtype=float)[:, None] for k in keys}
    return family(*args, **kwds)


def _rows_logpdf(dists: list[Any], ndim: int) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """``f(z, r)``: log density of distribution ``r[p]`` at the points ``z[p]``."""
    one = _one_family(dists) if ndim == 1 else None
    if one is not None:  # one call for all
        return lambda z, r: one.dist.logpdf(
            z, *(a[r] for a in one.args), **{k: v[r] for k, v in one.kwds.items()}
        )

    def logpdf(z, r):
        # each distribution receives its points as (n,) or (n, ndim), as everywhere else
        out = np.empty(z.shape[:2])
        for i in np.unique(r):
            sel = r == i
            pts = z[sel].reshape(-1, ndim) if ndim > 1 else z[sel].ravel()
            out[sel] = _dist_logpdf(dists[i], pts).reshape(out[sel].shape)
        return out

    return logpdf


def _correlated_gaussian(mu, C, bins, tol, max_depth) -> tuple[np.ndarray, np.ndarray]:
    """Log bin averages (in u) and log bin masses (in z) of multivariate normal likelihoods."""
    try:
        chol = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        raise ValueError("cov must be symmetric positive definite for every object.") from None
    inv_chol = np.linalg.inv(chol)  # whitening: y = L^-1 (z - mu)
    log_norm = -np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    log_norm -= 0.5 * bins.ndim * np.log(2 * np.pi)
    logf = partial(_log_mvn_rows, mu=mu, inv_chol=inv_chol, log_norm=log_norm)
    lam, vec = np.linalg.eigh(C)
    split = partial(_narrow_split, mu=mu, vec=vec, sd=np.sqrt(lam), tol=tol)
    quad = {"rows": mu.shape[0], "tol": tol, "max_depth": max_depth, "must_split": split}
    log_avg = bin_log_average(logf, bins, **quad)
    if all(m == Measure.linear() for m in bins.measures):
        return log_avg, log_avg + np.log(bins.volumes)
    # the masses only feed the outside fraction, so a looser tolerance is enough
    log_z = bin_log_average(logf, bins, coordinate="z", **{**quad, "tol": max(tol, 1e-2)})
    return log_avg, log_z + np.log(bins.volumes)


def _narrow_split(z_lo, z_hi, r, mu, vec, sd, tol) -> np.ndarray:
    # must_split for Gaussians with principal axes vec and sds sd (ascending). Every
    # quadrature rule can miss a Gaussian narrower than the cell, so a cell wider than twice
    # the narrowest sd is split if it may hold more mass than tol^2. The cell's mass is at
    # most the probability that the Gaussian's projection on each principal axis falls in
    # the cell's projected interval, which the 1-D CDF gives exactly.
    V, s = vec[r], sd[r]  # (P, d, d) eigenvectors in columns, (P, d) principal sds
    centre = np.einsum("pdk,pd->pk", V, 0.5 * (z_lo + z_hi) - mu[r]) / s
    half = np.einsum("pdk,pd->pk", np.abs(V), 0.5 * (z_hi - z_lo)) / s
    near, far = np.maximum(np.abs(centre) - half, 0.0), np.abs(centre) + half
    with np.errstate(divide="ignore"):
        log_bound = np.log(special.ndtr(-near) - special.ndtr(-far) + (near == 0) * 0.5)
    wide = (z_hi - z_lo).max(axis=1) > 2 * s[:, 0]
    return wide & (log_bound.min(axis=1) > 2 * np.log(tol))


def _log_mvn_rows(z, r, mu, inv_chol, log_norm) -> np.ndarray:
    # log N(z[p] | mu[r[p]], C[r[p]]) for points z of shape (P, M, ndim)
    y = (z - mu[r][:, None, :]) @ np.swapaxes(inv_chol[r], 1, 2)
    return log_norm[r][:, None] - 0.5 * (y**2).sum(axis=-1)


def _log_gauss_rows(z: np.ndarray, r: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    m, s = mu[r, None], sig[r, None]
    return -0.5 * ((z - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)


# DECISIONS #64
#: An object with more than this share of its likelihood outside the bins is mostly
#: outside.
OUTSIDE_THRESHOLD = 0.9
#: A warning is raised when more than this share of the objects are mostly outside the
#: bins.
OUTSIDE_SHARE = 0.1
#: ``from_samples`` warns when more than this share of the objects have fewer than
#: ``min_samples`` effective samples.
FEW_SAMPLES_SHARE = 0.1
#: A warning is raised when more than this share of posterior rows sum to one only under
#: the other ``representation``.
REPRESENTATION_SHARE = 0.5
#: Relative tolerance within which a posterior row counts as summing to one.
REPRESENTATION_RTOL = 1e-2
#: Constructors build and store likelihoods in blocks of rows with at most this many
#: entries (at least one row), so they hold the stored values and a few blocks.
BLOCK_ENTRIES = 2**20


def _record_outside(lk: Likelihoods, outside: np.ndarray, enabled: bool) -> None:
    """Store each object's mass fraction outside the active bins, and warn if many lose most."""
    _attach_per_object(lk, outside_fraction=outside)
    outside, threshold = lk.meta["outside_fraction"], OUTSIDE_THRESHOLD
    many = outside > threshold
    if enabled and outside.size and many.mean() > OUTSIDE_SHARE:
        warn(
            f"{int(many.sum())} of {outside.size} objects have more than {threshold:.0%} of "
            "their likelihood mass outside the bins (see meta['outside_fraction']); "
            "consider wider bins.",
            InputWarning,
        )


def _outside(log_inside: np.ndarray) -> np.ndarray:
    return -np.expm1(np.minimum(log_inside, 0.0))


# ----------------------------------------------------------------------------
# main class
# ----------------------------------------------------------------------------
def _project_values(norm: Any, log_scale: np.ndarray, M: Any) -> tuple[Any, np.ndarray]:
    # likelihoods flat in the cells of a grid (the rows of M) as likelihoods of the
    # basis components: L_ik = sum_q L_iq M_qk (DECISIONS #76)
    norm, extra = _normalise_linear(norm @ M)
    return norm, log_scale + extra


def _accepts_basis(within_bins: bool, exact: Callable[[dict], bool] | None = None) -> Callable:
    """Let a constructor take a :class:`Basis` for ``bins``.

    The constructor runs on the basis's quadrature cells when the input has
    information within bins, on its reporting bins otherwise, and the result
    is moved onto the components with :meth:`Likelihoods.on_basis`; when
    ``exact(arguments)`` holds, the constructor receives the basis itself and
    returns likelihoods of the components. The selection is attached last. An
    identity basis with no finer quadrature cells is its plain bins.
    """

    def wrap(f: Callable) -> Callable:
        sig = inspect.signature(f)

        @functools.wraps(f)
        def constructor(cls, *args: Any, **kwargs: Any) -> Likelihoods:
            bound = sig.bind(cls, *args, **kwargs)
            basis = bound.arguments.get("bins")
            if isinstance(basis, Basis) and basis.is_plain:
                basis = bound.arguments["bins"] = basis.bins
            if not isinstance(basis, Basis):
                return f(*bound.args, **bound.kwargs)
            sel = bound.arguments.pop("selection", None)
            mode = bound.arguments.pop("selection_mode", None)
            direct = exact is not None and exact(bound.arguments)
            if not direct:
                bound.arguments["bins"] = basis.grid if within_bins else basis.bins
            interim = bound.arguments.get("interim")
            if within_bins and interim is not None:
                rep = bound.arguments.pop("interim_representation", None)
                dens = Density.coerce(interim, rep, bounded=bound.arguments.get("bounded", False))
                if dens._values is not None:  # per reporting bin: flat in u within each
                    g, k = basis.grid, basis.grid_to_bins
                    share = g.u_volumes / basis.bins.u_volumes[k]
                    dens = Density.from_masses(dens.masses(basis.bins)[k] * share)
                bound.arguments["interim"] = dens
            lk = f(*bound.args, **bound.kwargs)
            lk = lk._copy(basis=basis) if direct else lk.on_basis(basis)
            return lk.with_selection(sel, mode)

        return constructor

    return wrap


class Likelihoods:
    r"""Bin-averaged per-object likelihoods :math:`L_{ik} \propto p(d_i \mid k_i = k)`.

    This container holds the ``(N, K)`` matrix of likelihoods of every object
    for every bin, together with the :class:`~binference.Bins`, optional object
    weights, an optional selection function, and provenance metadata. Rows
    are stored normalised to a maximum of one (their scales never affect
    inference on the population); the per-row log-scales are kept so that
    absolute log-likelihoods (evidences, cross-validation scores) can be
    recovered.

    Use the ``from_*`` constructors to convert posteriors (with their interim
    prior), posterior samples, analytic measurement models, response
    matrices or classifier outputs into likelihoods. See :doc:`/guides/inputs/index`
    for the conventions.

    Parameters
    ----------
    values : array_like or sparse matrix, shape (N, K)
        Non-negative likelihood values. Rows with all zeros are invalid.
    bins : Bins or Basis, optional
        The support. Defaults to ``Bins.categories(K)``. With a
        :class:`~binference.Basis` the values are per reporting bin (the
        likelihood taken as flat within each) and are projected onto its
        components.
    representation : {"density", "mass"}
        Values per unit volume (``"density"``) or integrated over each bin
        (``"mass"``). ``"density"`` (default): each value is the likelihood evaluated in (or
        averaged over) the bin. ``"mass"``: each value is the likelihood
        *integrated* over the bin (e.g. CDF differences); it is divided by the
        bin volume. The distinction only matters for unequal bin volumes.
    weights : array_like, shape (N,), optional
        Positive integer multiplicities: an object with weight 3 counts as three
        identical objects (as produced by :meth:`compress`).
    fractional_weights : bool
        Allow non-integer weights. They define a weighted pseudo-likelihood,
        not the likelihood of any data set, so posteriors from it are not
        proper posteriors; a warning says so.
    selection : array_like (K,), callable or Selection, optional
        Detection probability (or exposure) per bin, used by models unless
        overridden; see :doc:`/guides/selection`.
    selection_mode : {"on_measurement", "on_truth"}, optional
        Whether the selection acts on the measurement or on the truth; required with
        an array or callable ``selection``. ``"on_measurement"``: objects are
        selected on their measured data (or the likelihoods already include the
        detection probability); ``"on_truth"``: they are detected with a
        probability that depends on their true value. See
        :class:`~binference.selection.Selection`.
    drop_empty : bool
        Drop all-zero rows with a warning instead of raising.
    log : bool
        If True, ``values`` are log-likelihoods (``-inf`` allowed).

    Examples
    --------
    >>> import numpy as np, binference
    >>> bins = binference.Bins.linear(0, 1, 4)
    >>> lk = binference.Likelihoods(np.array([[1, 2, 1, 0], [0, 1, 3, 1.0]]), bins)
    >>> lk.N, lk.K
    (2, 4)
    """

    # DECISIONS #76, #1

    def __init__(
        self,
        values: Any,
        bins: Bins | None = None,
        *,
        representation: Representation = "density",
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        drop_empty: bool = False,
        log: bool = False,
        fractional_weights: bool = False,
    ) -> None:
        self._setup(
            _table_rows(values, log),
            bins,
            representation=representation,
            sparse=sp.issparse(values),  # stored as given
            weights=weights,
            selection=selection,
            selection_mode=selection_mode,
            drop_empty=drop_empty,
            fractional_weights=fractional_weights,
        )

    # ------------------------------------------------------------- internals
    @classmethod
    def _build(cls, rows: _Rows, bins: Bins | Basis | None, **options: Any) -> Likelihoods:
        """Likelihoods from ``rows``, with the options of :meth:`_setup`."""
        lk = cls.__new__(cls)
        lk._setup(rows, bins, **options)
        return lk

    def _setup(
        self,
        rows: _Rows,
        bins: Bins | Basis | None,
        *,
        representation: Representation = "density",
        sparse: bool | None = None,
        rtol: float = 0.0,
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        drop_empty: bool = False,
        fractional_weights: bool = False,
    ) -> None:
        # the constructor's work after reading the input: rows stored by _store
        if representation not in ("density", "mass"):
            raise ValueError(
                f"representation must be 'density' or 'mass'; got {representation!r}."
            )
        meta: dict[str, Any] = {"source": "values", "representation": representation}
        bins = Bins.categories(rows.k) if bins is None else bins
        if not isinstance(bins, Bins | Basis):
            raise TypeError("bins must be a binference.Bins or Basis instance.")
        basis = as_basis(bins)
        if basis.K != rows.k:
            raise ValueError(f"values have K={rows.k} columns but bins have K={basis.K}.")
        weights = _check_weights(weights, rows.n, fractional_weights)
        if representation == "mass":
            inv_vol = 1.0 / np.asarray(basis.bins.volumes, dtype=float)

            def per_volume(norm: Any, log_scale: np.ndarray) -> tuple[Any, np.ndarray]:
                norm, extra = _normalise_linear(_scale_columns(norm, inv_vol))
                return norm, log_scale + extra

            rows = _map_rows(rows, per_volume)
        norm, log_scale = _store(rows, sparse, rtol)
        if not basis.is_identity:
            norm, log_scale = _project_values(norm, log_scale, basis.matrix)
        sel = _as_selection(selection, selection_mode, basis)
        self._init_from_parts(norm, log_scale, basis, weights, sel, meta, drop_empty)

    def _init_from_parts(self, norm, log_scale, basis, weights, selection, meta, drop_empty=False):
        empty = ~np.isfinite(log_scale)
        if np.any(empty):
            bad = np.flatnonzero(empty)
            if not drop_empty:
                raise ValueError(
                    f"{bad.size} object(s) have zero likelihood in every bin (first: {bad[:5]}). "
                    "Check that the bins cover the data, or pass drop_empty=True."
                )
            warn(f"Dropping {bad.size} object(s) with zero likelihood in every bin.", InputWarning)
            keep = ~empty
            norm = _take_rows(norm, keep)
            log_scale = log_scale[keep]
            weights = weights[keep]
            meta = _slice_per_object({**meta, "dropped": bad}, keep)
        if norm.shape[0] == 0:
            raise ValueError("Likelihoods need at least one object.")
        self._values = frozen(norm)
        self._log_scale = read_only(log_scale)
        self._weights = read_only(weights)
        if selection is not None and not isinstance(selection, Selection):
            raise TypeError("internal error: selection must be a Selection object")
        self._selection = selection
        self._basis = basis
        self.meta = dict(meta)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # pickling and deepcopy rebuild writable arrays: freeze them again
        self.__dict__.update(state)
        for name in ("_values", "_log_scale", "_weights"):
            frozen(getattr(self, name))

    def _copy(self, **changes: Any) -> Likelihoods:
        # a new object sharing every part not in ``changes``
        parts = {
            "norm": self._values,
            "log_scale": self._log_scale,
            "basis": self._basis,
            "weights": self._weights,
            "selection": self._selection,
            "meta": self.meta,
        }
        obj = Likelihoods.__new__(Likelihoods)
        obj._init_from_parts(**{**parts, **changes})
        return obj

    # ------------------------------------------------------------ properties
    @property
    def values(self):
        """Row-normalised likelihood matrix (dense ndarray or sparse CSR array)."""
        return self._values

    @property
    def log_scale(self) -> np.ndarray:
        """Per-object log normalisation: ``log L_ik = log values_ik + log_scale_i``."""
        return self._log_scale

    @property
    def basis(self) -> Basis:
        """The :class:`~binference.Basis` whose components the columns are.

        :attr:`bins` are its components and ``basis.bins`` the reporting bins. Plain
        bins are the identity basis, for which the two are the same.
        """
        return self._basis

    @property
    def bins(self) -> Bins:
        """The :class:`~binference.Bins` the likelihoods are defined over."""
        return self._basis.components

    @property
    def weights(self) -> np.ndarray:
        """Per-object weights ``(N,)``."""
        return self._weights

    @property
    def selection(self) -> Selection | None:
        """Selection function attached to the data, if any.

        See :class:`~binference.Selection`.
        """
        return self._selection

    @property
    def N(self) -> int:
        """Number of objects (rows)."""
        return int(self._values.shape[0])

    @property
    def K(self) -> int:
        """Number of bins (columns)."""
        return int(self._values.shape[1])

    @property
    def W(self) -> float:
        """Total weight ``sum_i w_i`` (the effective number of objects)."""
        return float(self._weights.sum())

    @property
    def is_sparse(self) -> bool:
        """Whether values are stored as a sparse CSR array."""
        return sp.issparse(self._values)

    @property
    def nnz(self) -> int:
        """Number of stored (non-zero) entries."""
        if self.is_sparse:
            return int(self._values.nnz)
        return int(np.count_nonzero(self._values))

    def __len__(self) -> int:
        return self.N

    @property
    def shape(self) -> tuple[int, int]:
        """``(N, K)``; with ``len`` and row indexing, it lets scikit-learn split objects."""
        return (self.N, self.K)

    def __repr__(self) -> str:
        store = "sparse" if self.is_sparse else "dense"
        extra = "" if self._selection is None else f", selection={self._selection.mode!r}"
        w = "" if np.all(self._weights == 1) else f", W={self.W:g}"
        where = f"bins={self.bins!r}" if self._basis.is_plain else f"basis={self._basis!r}"
        return f"Likelihoods(N={self.N}, K={self.K}, {store}{w}{extra}, {where})"

    def __getitem__(self, idx: Any) -> Likelihoods:
        return self.subset(idx)

    # --------------------------------------------------------------- methods
    def toarray(self) -> np.ndarray:
        """Dense copy of the row-normalised values."""
        if self.is_sparse:
            return self._values.toarray()
        return np.array(self._values)

    def to_dense(self) -> Likelihoods:
        """Copy with dense storage."""
        return self._copy(norm=self.toarray())

    def to_sparse(self, rtol: float = 0.0) -> Likelihoods:
        """Copy with sparse CSR storage, dropping entries below ``rtol`` (relative to row max).

        Parameters
        ----------
        rtol : float, optional
            Entries below this fraction of their row's maximum are dropped; in
            ``[0, 1]``, and the maximum itself is always kept.
        """
        norm, _ = _store(_table_rows(self._values), True, rtol)  # copies: never in place
        return self._copy(norm=norm)

    def subset(self, idx: Any) -> Likelihoods:
        """Rows ``idx`` (any NumPy index) as a new object.

        Parameters
        ----------
        idx : int, slice, array_like of int or bool
            Rows to keep.
        """
        rows = np.arange(self.N)[idx]
        rows = np.atleast_1d(rows)
        vals = self._values[rows]
        return self._copy(
            norm=vals,
            log_scale=self._log_scale[rows],
            weights=self._weights[rows],
            meta=_slice_per_object({**self.meta, "subset_of": self.N}, rows),
        )

    def with_weights(self, weights: Any, *, fractional_weights: bool = False) -> Likelihoods:
        """Copy with new object weights.

        Parameters
        ----------
        weights : array_like (N,)
            Integer multiplicity of each object.
        fractional_weights : bool, optional
            Accept non-integer weights, which give a pseudo-likelihood.
        """
        return self._copy(weights=_check_weights(weights, self.N, fractional_weights))

    def with_selection(self, selection: Any, selection_mode: str | None = None) -> Likelihoods:
        """Copy with a (new) selection function attached.

        Parameters
        ----------
        selection : array_like (K,), callable, Selection or None
            Detection probability or exposure per bin; ``None`` removes the selection.
        selection_mode : {"on_measurement", "on_truth"}, optional
            Whether the new selection acts on the measurement or on the truth; required
            with an array or callable ``selection``.
        """
        sel = _as_selection(selection, selection_mode, self._basis)
        return self._copy(selection=sel)

    def on_basis(self, basis: Basis) -> Likelihoods:
        """These likelihoods, on ``basis.bins`` or its quadrature cells ``basis.grid``,
        as likelihoods of the components of ``basis``.

        The likelihood is taken as flat within each of its bins, so
        :math:`L_{ik} = \\sum_q L_{iq} A_{qk}` with :math:`A` the components'
        masses in those bins; constructors that know the likelihood within bins
        (:meth:`from_gaussian`, :meth:`from_density`, :meth:`from_samples`) do
        this on the quadrature cells when given the :class:`~binference.Basis`
        directly. A selection is carried over to the components.

        Parameters
        ----------
        basis : Basis
            Basis whose ``bins`` or ``grid`` these likelihoods are on.
        """
        if not isinstance(basis, Basis):
            raise TypeError("basis must be a binference.Basis instance.")
        if not self._basis.is_plain:
            raise ValueError("These likelihoods are already on a basis.")
        if basis.is_plain and self.bins == basis.bins:
            return self  # plain bins are already their own identity basis
        if self.bins == basis.bins:
            M = basis.matrix
        elif self.bins == basis.grid:
            M = basis.grid_masses
        else:
            raise ValueError("The basis must be built on these likelihoods' bins.")
        norm, log_scale = _project_values(self._values, self._log_scale, M)
        sel = None if self._selection is None else _on_basis(self._selection, basis, M)
        meta = {k: v for k, v in self.meta.items() if k != "interim_prior_masses"}
        return self._copy(
            norm=norm,
            log_scale=log_scale,
            basis=basis,
            selection=sel,
            meta=meta,
        )

    def compress(self, decimals: int | None = None) -> Likelihoods:
        """Merge identical rows into weighted rows.

        Rows are compared after row normalisation, optionally rounded to
        ``decimals``. Weights add and log-scales are combined, so total absolute
        log-likelihoods are preserved exactly when ``decimals`` is None; with
        rounding, each group is represented by its first row. Inference on the
        population is unchanged; Gibbs sampling then draws multinomial counts
        per unique row. Sparse storage stays sparse. Always returns a new object.

        Parameters
        ----------
        decimals : int, optional
            Round rows to this many decimals before merging; ``None`` merges exact
            duplicates.
        """
        V = self._values
        if sp.issparse(V):
            V = sp.csr_array(V)
            K = V
            if decimals is not None:  # entries that round to zero leave the key, as when dense
                K = V.copy()
                K.data = np.round(K.data, decimals)
                K.eliminate_zeros()
            keys = [
                (K.indices[a:b].tobytes(), K.data[a:b].tobytes())
                for a, b in zip(K.indptr[:-1], K.indptr[1:], strict=True)
            ]
        else:
            key = V if decimals is None else np.round(V, decimals)
            keys = [row.tobytes() for row in np.ascontiguousarray(key)]
        first, inverse = _group_rows(keys)
        n = first.size
        w = np.bincount(inverse, weights=self._weights, minlength=n)
        ls = np.bincount(inverse, weights=self._weights * self._log_scale, minlength=n)
        meta = {k: v for k, v in self.meta.items() if k not in _PER_OBJECT_KEYS}
        meta["compressed_from"] = self.N
        return self._copy(norm=V[first], log_scale=ls / w, weights=w, meta=meta)

    def stack(
        self,
        interim: InterimPrior | None = None,
        *,
        interim_representation: Representation | None = None,
    ) -> np.ndarray:
        """Naive "stacked" population estimate: the weighted mean of per-object posteriors.

        Posteriors are formed under ``interim``: by default the interim
        prior the likelihoods were built with (so the stack reproduces the
        input posteriors), else a population flat in the measure coordinate
        (:meth:`Density.flat`). Stacking is exactly one
        EM step from the interim prior, not the maximum-likelihood population;
        it is biased toward the interim prior and broadened by the measurement
        noise, and is provided for comparison only. Its distance from the
        optimum is ``PopulationModel(lk).kkt_gap(lk.stack())``. With a
        :class:`~binference.Basis` it is over the components (``lk.basis.to_bins``
        maps it to the bins, as ``plot(stack=...)`` does), under a flat interim
        prior unless ``interim`` is given.

        Parameters
        ----------
        interim : Density, "flat", callable, distribution or array_like (K,), optional
            Prior the stacked posteriors are formed under, an array one value per
            column (per component on a basis); ``None`` uses the input's interim prior.
        interim_representation : {"mass", "density"}, optional
            Whether an array ``interim`` holds masses or densities.
        """
        if interim is None:
            Pi = self.meta.get("interim_prior_masses")
            if Pi is None:
                Pi = Density.flat().masses(self.bins)
        else:
            Pi = _interim_masses(interim, self.bins, interim_representation)
        P = _scale_columns(self._values, Pi)
        tot = np.asarray(P.sum(axis=1)).ravel()
        if np.any(tot <= 0):
            rows = np.flatnonzero(tot <= 0)[:5].tolist()
            raise ValueError(
                f"Rows {rows} have no support where the interim prior is positive, so their "
                "posteriors are undefined."
            )
        P = (sp.diags_array(1.0 / tot) @ P) if sp.issparse(P) else P / tot[:, None]
        out = np.asarray(P.T @ self._weights).ravel()
        return out / out.sum()

    def log_evidence_terms(self, rho: np.ndarray) -> np.ndarray:
        r"""Per-object absolute log marginal likelihoods :math:`\log(L_i\cdot\rho)`, unweighted.

        Parameters
        ----------
        rho : ndarray (K,)
            Population fractions.
        """
        s = np.asarray(self._values @ np.asarray(rho, dtype=float)).ravel()
        with np.errstate(divide="ignore"):
            return np.log(s) + self._log_scale

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_log(
        cls,
        log_values: Any,
        bins: Bins | None = None,
        *,
        sparse: bool | None = None,
        rtol: float = 0.0,
        **kwargs: Any,
    ) -> Likelihoods:
        """Build from log-likelihoods (``-inf`` marks zero likelihood).

        Parameters
        ----------
        log_values : array_like, shape (N, K)
            Log-likelihoods.
        bins : Bins or Basis, optional
            The support; ``None`` gives categories.
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` stores them sparse when fewer than 10% of the entries
            are non-zero (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest value, in
            ``[0, 1]``; ``0`` keeps every entry exactly.
        **kwargs
            Further arguments of :class:`Likelihoods`.
        """
        rows = _table_rows(log_values, log=True)
        lk = cls._build(rows, bins, sparse=sparse, rtol=rtol, **kwargs)
        lk.meta["source"] = "log_values"
        return lk

    @classmethod
    @_accepts_basis(within_bins=False)
    def from_table(
        cls,
        values: Any,
        bins: Bins,
        *,
        kind: Literal["likelihood"] | None = None,
        interim: InterimPrior | None = None,
        representation: Representation | None = None,
        interim_representation: Representation | None = None,
        log: bool = False,
        sparse: bool | None = None,
        rtol: float = 0.0,
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        drop_empty: bool = False,
        fractional_weights: bool = False,
    ) -> Likelihoods:
        r"""Likelihoods from a table of per-object values on the bins.

        Say what the table holds: ``kind="likelihood"`` for likelihoods, or
        ``interim=`` for posteriors computed under that interim prior. Posteriors
        are converted with :math:`L_{ik} \propto P_{ik} / \Pi_k`, where
        :math:`P_{ik}` is the posterior mass of object *i* in bin *k* and
        :math:`\Pi_k` the interim prior's mass; using posteriors as likelihoods
        would count the interim prior twice.

        Parameters
        ----------
        values : array_like or sparse matrix, shape (N, K)
            Non-negative values (rows need not be normalised).
        bins : Bins or Basis
            The bins the values are tabulated on.
            With a :class:`~binference.Basis`, likelihoods of its components.
        kind : {"likelihood"}, optional
            The values are likelihoods. Exactly one of ``kind`` and ``interim``.
        interim : Density, "flat", callable, distribution or array_like (K,), optional
            The prior the posteriors were computed with, read by
            :meth:`Density.coerce`.
        representation : {"mass", "density"}, optional
            Values per bin (``"mass"``) or at or averaged over the bin
            (``"density"``). Defaults to ``"density"`` for likelihoods and
            ``"mass"`` for posteriors, their usual forms.
        interim_representation : {"mass", "density"}, optional
            How an array ``interim`` is read. Required for arrays on bins of
            unequal volume, where the two readings differ.
        log : bool, optional
            The values are logarithms (``-inf`` allowed; dense only).
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` keeps a sparse table sparse, and stores a dense one
            sparse when fewer than 10% of the entries are non-zero
            (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest likelihood, in
            ``[0, 1]``; ``0`` keeps every entry exactly.
        weights : array_like (N,), optional
            Integer multiplicity of each object; ``None`` gives every object weight one.
        selection : array_like (K,), callable or Selection, optional
            Detection probability or exposure per bin; ``None`` means no selection.
        selection_mode : {"on_measurement", "on_truth"}, optional
            Whether the selection acts on the measurement or on the truth; required with
            an array or callable ``selection``.
        drop_empty : bool, optional
            Drop objects with zero likelihood in every bin, with a warning, instead of
            raising.
        fractional_weights : bool, optional
            Accept non-integer weights, which give a pseudo-likelihood.
        """
        # DECISIONS #76
        posterior = _check_kind(kind, interim)
        if representation is None:
            representation = "mass" if posterior else "density"
        if representation not in ("mass", "density"):
            raise ValueError(
                f"representation must be 'mass' or 'density'; got {representation!r}."
            )
        rows = _table_rows(values, log)
        if posterior:
            if rows.k != bins.K:
                raise ValueError(f"values have {rows.k} columns but bins have K={bins.K}.")
            if not log:  # the check reads row sums, so it needs the values at their own scale
                raw = values if sp.issparse(values) else np.asarray(values, dtype=float)
                _check_posterior_representation(
                    raw, np.asarray(bins.volumes, dtype=float), representation
                )
        if sparse is None and sp.issparse(values):
            sparse = True  # stored dense, a sparse table could need far more memory
        tail = _common(weights, selection, selection_mode, drop_empty, fractional_weights)
        return cls._from_rows(
            rows,
            bins,
            interim=interim if posterior else None,
            representation=representation,
            interim_representation=interim_representation,
            sparse=sparse,
            rtol=rtol,
            **tail,
        )

    @classmethod
    def _from_rows(
        cls,
        rows: _Rows,
        bins: Bins,
        *,
        interim: InterimPrior | None,
        representation: Representation,
        interim_representation: Representation | None = None,
        **options: Any,
    ) -> Likelihoods:
        """:meth:`from_table` on ``rows``: likelihoods, or posteriors with ``interim``;
        ``options`` as for :meth:`_setup`."""
        if interim is None:
            lk = cls._build(rows, bins, representation=representation, **options)
            lk.meta["source"] = "table"
            return lk
        vol = np.asarray(bins.volumes, dtype=float)
        Pi = _interim_masses(interim, bins, interim_representation)

        def likelihoods(P: Any, _: np.ndarray) -> tuple[Any, np.ndarray]:
            if representation == "density":
                P = _scale_columns(P, vol)
            return _normalise_linear(_divide_interim(P, Pi, "Posteriors"))

        lk = cls._build(_map_rows(rows, likelihoods), bins, **options)
        lk.meta.update(source="posteriors", representation=representation, interim_prior_masses=Pi)
        return lk

    @classmethod
    @_accepts_basis(within_bins=True)
    def from_samples(
        cls,
        samples: Any,
        bins: Bins,
        interim: InterimPrior | None = None,
        *,
        kind: Literal["likelihood"] | None = None,
        smooth: Literal["kde"] | None = None,
        bandwidth: float | Literal["silverman"] = "silverman",
        sample_weights: Any = None,
        interim_representation: Representation | None = None,
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        sparse: bool | None = None,
        rtol: float = 0.0,
        drop_empty: bool = False,
        fractional_weights: bool = False,
        min_samples: int = 20,
        floor: float = 0.0,
        keep_samples: bool = True,
        warn_outside: bool = True,
    ) -> Likelihoods:
        r"""Build likelihoods from per-object posterior samples.

        One Monte Carlo estimator, :math:`\hat L_{ik} \propto \frac1S \sum_s
        \omega_s\,\mathbb 1[z_s \in B_k]\,T'(z_s) / \pi(z_s)`, averaged over each bin
        in the measure coordinate:

        * when the interim prior is known only per bin (``"flat"``, masses or
          densities) this is the weighted count divided by the interim mass,
          :math:`L_{ik} \propto c_{ik} / \Pi_k`;
        * when it can be evaluated at points (a function or a distribution) each
          sample is weighted by :math:`T'(z_s)/\pi(z_s)`, which is exact when the
          interim prior varies within bins.

        Samples drawn from a likelihood are samples under ``Density.flat("z")``.
        The per-object effective number of samples inside the bins and the
        fraction outside are stored in ``meta``; the sums behind the estimator
        are kept so that :meth:`sample_variance` can measure its Monte Carlo
        error at a fitted population.

        Parameters
        ----------
        samples : array_like or sequence of arrays
            For 1-D bins: an ``(N, S)`` array or a list of ``N`` 1-D arrays
            (ragged allowed). For N-D grids: ``(N, S, ndim)`` or a list of
            ``(S_i, ndim)`` arrays.
        bins : Bins or Basis
            Target bins (grids only).
            With a :class:`~binference.Basis`, likelihoods of its components.
        interim : Density, "flat", callable, distribution or array_like (K,), optional
            Prior under which the samples were drawn, read by
            :meth:`Density.coerce`. There is deliberately no default: samples
            drawn under an informative prior must have it divided out. Give this or
            ``kind``.
        kind : {"likelihood"}, optional
            Samples drawn in proportion to each object's likelihood, the same as
            ``interim=Density.flat("z")``.
        smooth : {"kde"}, optional
            Spread each sample over the bins by a Gaussian kernel in the measure coordinate,
            reflected at the ends of the range, instead of counting it in its bin (1-D bins
            only). The samples guide gives its measured gains and costs.
            :meth:`sample_variance` and :meth:`PopulationResult.sample_values` still use the
            samples themselves.
        bandwidth : float or "silverman", optional
            The kernel's standard deviation in the measure coordinate with ``smooth="kde"``:
            a number for every object, or Silverman's rule per object (the default).
        interim_representation : {"mass", "density"}, optional
            How an array ``interim`` is read (see :meth:`from_table`).
        sample_weights : array_like or sequence of arrays, optional
            Importance weights for the samples (same layout as ``samples``).
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` stores them sparse when fewer than 10% of the entries
            are non-zero (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest likelihood, in
            ``[0, 1]``; ``0`` keeps every entry exactly. The sums kept for
            :meth:`sample_variance` keep every entry.
        min_samples : int
            Warn if more than 10% of the objects have fewer effective samples
            inside the bins than this.
        floor : float
            Pseudo-samples added to every object, spread over the bins in
            proportion to the interim prior: a Dirichlet floor that keeps bins no
            sample reached from having zero likelihood. Off by default.
        keep_samples : bool
            Keep the samples inside the bins and their weights, so that
            :meth:`PopulationResult.sample_values` resamples them within the drawn
            bin; ``False`` saves that copy of the samples.
        warn_outside : bool
            Warn when many objects have most of their samples outside the bins
            (see :meth:`from_gaussian`).
        weights : array_like (N,), optional
            Integer multiplicity of each object; ``None`` gives every object weight one.
        selection : array_like (K,), callable or Selection, optional
            Detection probability or exposure per bin; ``None`` means no selection.
        selection_mode : {"on_measurement", "on_truth"}, optional
            Whether the selection acts on the measurement or on the truth; required with
            an array or callable ``selection``.
        drop_empty : bool, optional
            Drop objects with zero likelihood in every bin, with a warning, instead of
            raising.
        fractional_weights : bool, optional
            Accept non-integer weights, which give a pseudo-likelihood.
        """
        # DECISIONS #31, #76, #77, #50, #145
        if _check_kind(kind, interim) is False:
            interim = Density.flat("z")
        if bins.is_categorical:
            raise ValueError("from_samples needs ordered (grid) bins.")
        if smooth not in (None, "kde"):
            raise ValueError(f"smooth must be None or 'kde'; got {smooth!r}.")
        if bandwidth != "silverman" if isinstance(bandwidth, str) else np.ndim(bandwidth) != 0:
            raise ValueError(f"bandwidth must be 'silverman' or one number; got {bandwidth!r}.")
        if not isinstance(bandwidth, str):
            check_positive(bandwidth, "bandwidth")
        if smooth is None and bandwidth != "silverman":
            raise ValueError("bandwidth needs smooth='kde'.")
        if smooth is not None and (bins.ndim > 1 or bins.is_masked):
            raise ValueError("smooth='kde' needs 1-D bins without a mask.")
        if not floor >= 0:
            raise ValueError(f"floor must be non-negative; got {floor}.")
        _check_storage(sparse, rtol)
        flat, obj_ids, idx, sw, n_obj = _bin_samples(samples, bins, sample_weights)
        density = Density.coerce(interim, interim_representation)
        Pi = density.masses(bins)
        du = bins.u_volumes
        inside = idx >= 0
        rows, cols, sw_in = obj_ids[inside], idx[inside], sw[inside]
        # weight each sample by T'(z) / pi(z); a per-bin prior is flat in u within bins
        log_pi = density._log_pointwise()
        if log_pi is None:
            with np.errstate(divide="ignore"):
                log_pi_u = np.log(Pi[cols] / du[cols])
        else:
            zz = flat[inside].reshape(-1, bins.ndim)
            log_pi_u = np.asarray(log_pi(zz[:, 0] if bins.ndim == 1 else zz), dtype=float).ravel()
            for d, m in enumerate(bins.measures):
                with np.errstate(divide="ignore", invalid="ignore"):  # NaN at an edge: below
                    log_jac = m.log_jacobian(zz[:, d])
                if not np.all(np.isfinite(log_jac)):
                    raise ValueError(
                        f"Samples fall where the slope of {m!r} is infinite, zero or undefined, "
                        "as at an edge of its domain."
                    )
                log_pi_u -= log_jac
        if not np.all(np.isfinite(log_pi_u)):
            raise ValueError("Samples fall where the interim density is zero or undefined.")
        # rows are rescaled to counts below, so shift each object's log weights to max 0
        shift = np.full(n_obj, -np.inf)
        np.maximum.at(shift, rows, -log_pi_u)
        w = sw_in * np.exp(-log_pi_u - shift[rows])
        # sum the weights and their squares per (object, bin) entry with one sort
        entry, inv = np.unique(rows * bins.K + cols, return_inverse=True)
        s1, s2 = np.bincount(inv, weights=w), np.bincount(inv, weights=w**2)
        er, ec = np.divmod(entry, bins.K)
        shape = (n_obj, bins.K)
        n_samples = np.bincount(obj_ids, weights=sw, minlength=n_obj)
        inside_w = np.bincount(rows, weights=sw_in, minlength=n_obj)
        outside = 1.0 - inside_w / np.where(n_samples > 0, n_samples, 1.0)
        n_eff = _ess(
            np.bincount(er, weights=s1, minlength=n_obj),
            np.bincount(er, weights=s2, minlength=n_obj),
        )
        # scale each row to counts: sum_k S1_k Pi_k = number of samples inside, so the
        # floor is in pseudo-samples whatever the scale of sample_weights
        n_inside = np.bincount(rows, minlength=n_obj)

        def to_counts(M):  # the row scale with sum_k M_k Pi_k = samples inside
            tot = M @ Pi
            return n_inside / np.where(tot > 0, tot, 1.0)

        S1 = sp.csr_array((s1 / du[ec], (er, ec)), shape=shape)
        scale = to_counts(S1)
        S1 = sp.diags_array(scale) @ S1
        S2 = sp.diags_array(scale**2) @ sp.csr_array((s2 / du[ec] ** 2, (er, ec)), shape=shape)
        if smooth is None:
            est = S1 if floor == 0 else S1.toarray() + floor  # proportional to bin averages
        else:  # kernel masses per bin in place of the counts; S1 and S2 keep the noise
            u = bins.measures[0].forward(flat[inside].reshape(-1))
            h = _silverman(u, rows, w, n_eff) if bandwidth == "silverman" else bandwidth
            est = _kde_masses(u, rows, w, n_obj, bins.u_edges[0], h) / du
            est *= to_counts(est)[:, None]
            est += floor
        short = n_eff < min_samples
        if short.mean() > FEW_SAMPLES_SHARE:
            warn(
                f"{int(short.sum())} of {n_obj} objects have fewer than {min_samples} effective "
                "samples inside the bins; their likelihoods will be noisy (more samples, wider "
                "bins or floor= help).",
                InputWarning,
            )
        lk = cls._build(
            _table_rows(est),
            bins,
            sparse=sparse,
            rtol=rtol,
            **_common(weights, selection, selection_mode, drop_empty, fractional_weights),
        )
        lk.meta.update(source="samples", interim_prior_masses=Pi)
        _attach_per_object(
            lk,
            n_eff=n_eff,
            sample_sum=S1,
            sample_sq=S2,
            sample_count=np.bincount(obj_ids, minlength=n_obj),
        )
        lk.meta["sample_floor"] = float(floor)
        if keep_samples:  # sorted by object and bin, each object's weights summing to one
            key = rows.astype(np.int64) * bins.K + cols
            order = np.argsort(key, kind="stable")
            tot = np.bincount(rows, weights=w, minlength=n_obj)
            share = np.divide(w, tot[rows], out=np.zeros_like(w), where=tot[rows] > 0)
            G = np.cumsum(share[order])
            zs = flat[inside].reshape(-1, bins.ndim)[order]
            _keep_within(lk, n_obj, "samples", bins.K, key[order], zs, G)
        _record_outside(lk, outside, warn_outside)
        return lk

    def sample_variance(self, rho: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""Monte Carlo error of likelihoods built by :meth:`from_samples`, at fractions ``rho``.

        Returns the per-object relative variance :math:`V_i(\rho)` of the
        estimate of :math:`L_i\cdot\rho` and the effective number of samples
        under ``rho``. Summed over objects, :math:`\sum_i V_i` is about twice the
        downward bias it puts in the total log-likelihood (Jensen); values above about one
        call for more samples.

        Parameters
        ----------
        rho : array_like (K,)
            Population fractions.
        """
        # DECISIONS #31
        if "sample_sum" not in self.meta:
            raise ValueError("sample_variance needs likelihoods built by from_samples.")
        a = np.asarray(rho, dtype=float).ravel()
        if a.shape != (self.K,):
            raise ValueError(f"rho must have length K={self.K}.")
        b = self._basis  # back to the cells the samples were binned on
        on_grid = self.meta["sample_sum"].shape[1] == b.grid.K
        a = (b.grid_masses if on_grid else b.matrix) @ a
        m = np.asarray(self.meta["sample_sum"] @ a).ravel()
        q = np.asarray(self.meta["sample_sq"] @ a**2).ravel()
        est = (
            m + self.meta.get("sample_floor", 0.0) * a.sum()
        )  # the floor carries no sampling error
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.where(est > 0, (q - m**2 / self.meta["sample_count"]) / est**2, np.inf)
        return np.maximum(var, 0.0), _ess(m, q)

    @classmethod
    @_accepts_basis(
        within_bins=True,
        # independent axes on an unmasked grid: projected one axis at a time
        exact=lambda a: a.get("cov") is None and not a["bins"].bins.is_masked,
    )
    def from_gaussian(
        cls,
        mean: Any,
        bins: Bins,
        sigma: Any = None,
        *,
        cov: Any = None,
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        drop_empty: bool = False,
        fractional_weights: bool = False,
        tol: float = 1e-3,
        max_depth: int = 12,
        sparse: bool | None = None,
        rtol: float = 0.0,
        warn_outside: bool = True,
    ) -> Likelihoods:
        r"""Likelihoods for Gaussian measurements :math:`d_i \sim \mathcal N(z, \sigma_i^2)`.

        Bin averages are exact CDF differences (stable in the far tails) on
        axes with a linear measure; on other axes the likelihood is averaged
        uniformly in the measure coordinate by adaptive quadrature to ``tol``
        with at most ``max_depth`` refinements (see :meth:`from_density`). For
        N-D grids, measurement errors are independent per axis (``mean`` and
        ``sigma`` of shape ``(N, ndim)``) unless ``cov`` gives each object's full
        covariance; correlated Gaussians are averaged over each bin by adaptive
        cubature in log space, to ``tol``, in any number of dimensions.
        Each object's fraction of mass outside the active bins is recorded in
        ``meta["outside_fraction"]``; ``warn_outside`` warns when more than 10% of
        the objects have more than 90% of their mass outside.

        Parameters
        ----------
        mean : array_like, shape (N,) or (N, ndim)
            Measured values.
        bins : Bins or Basis
            Grid bins.
            With a :class:`~binference.Basis`, likelihoods of its components.
        sigma : float or array_like, shape (N,) or (N, ndim)
            Measurement uncertainties (strictly positive).
        cov : array_like, shape (ndim, ndim) or (N, ndim, ndim), optional
            Full covariance matrices (symmetric positive definite), in place of
            ``sigma``.
        tol : float, optional
            Tolerance of the adaptive quadrature, relative to each object's largest bin
            average.
        max_depth : int, optional
            Most refinements of the adaptive quadrature.
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` stores them sparse when fewer than 10% of the entries
            are non-zero (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest likelihood, in
            ``[0, 1]``; ``0`` keeps every entry exactly. The table is built in blocks of
            rows, so with ``rtol > 0`` and sparse storage it never needs ``8NK`` bytes.
        warn_outside : bool, optional
            Warn when many objects have most of their likelihood outside the bins.
        weights : array_like (N,), optional
            Integer multiplicity of each object; ``None`` gives every object weight one.
        selection : array_like (K,), callable or Selection, optional
            Detection probability or exposure per bin; ``None`` means no selection.
        selection_mode : {"on_measurement", "on_truth"}, optional
            Whether the selection acts on the measurement or on the truth; required with
            an array or callable ``selection``.
        drop_empty : bool, optional
            Drop objects with zero likelihood in every bin, with a warning, instead of
            raising.
        fractional_weights : bool, optional
            Accept non-integer weights, which give a pseudo-likelihood.
        """
        # DECISIONS #25, #76
        basis = as_basis(bins)  # evaluated on its quadrature cells, returned per component
        bins, grid = basis.components, basis.grid
        if bins.is_categorical:
            raise ValueError("from_gaussian needs ordered (grid) bins.")
        if (sigma is None) == (cov is None):
            raise ValueError("Pass exactly one of sigma and cov.")
        mu = np.asarray(mean, dtype=float)
        if bins.ndim == 1 and (mu.ndim <= 1 or (mu.ndim == 2 and mu.shape[1] == 1)):
            mu = mu.reshape(-1, 1)
        if mu.ndim != 2 or mu.shape[1] != bins.ndim:
            shapes = "(N,) or (N, 1)" if bins.ndim == 1 else f"(N, {bins.ndim})"
            raise ValueError(f"mean must have shape {shapes}; got {np.shape(mean)}.")
        if not np.all(np.isfinite(mu)):
            raise ValueError("mean must be finite.")
        _check_storage(sparse, rtol)
        tail = _common(weights, selection, selection_mode, drop_empty, fractional_weights)
        N = mu.shape[0]
        # kept so that binning_bias can rebuild the likelihoods on a basis
        options = {"tol": tol, "max_depth": max_depth, "sparse": sparse, "rtol": rtol}
        log_inside = np.empty(N)  # each object's log mass in the active bins, before rtol
        if cov is not None:
            nd = bins.ndim
            C = np.asarray(cov, dtype=float)
            if C.shape == (nd, nd):
                C = np.broadcast_to(C, (N, nd, nd))
            if C.shape != (N, nd, nd):
                raise ValueError(
                    f"cov must have shape ({nd}, {nd}) or (N, {nd}, {nd}); got {np.shape(cov)}."
                )
            var = np.diagonal(C, axis1=1, axis2=2)
            if not np.all(np.isfinite(C)) or np.any(var <= 0):
                raise ValueError("cov must be finite with strictly positive variances.")
            scale = np.sqrt(var[:, :, None] * var[:, None, :])
            if np.any(np.abs(C - np.swapaxes(C, 1, 2)) > 1e-10 * scale):
                raise ValueError("cov must be symmetric for every object.")
            if np.any(np.abs(C) * (1 - np.eye(nd)) > 1e-12 * scale):  # correlated: cubature

                def correlated(sl: slice) -> tuple[np.ndarray, np.ndarray]:
                    logL, log_mass = _correlated_gaussian(mu[sl], C[sl], bins, tol, max_depth)
                    log_inside[sl] = special.logsumexp(log_mass, axis=1)
                    return _normalise_log(logL)

                rows = _Rows(N, bins.K, correlated)
                lk = cls._build(rows, bins, sparse=sparse, rtol=rtol, **tail)
                lk.meta.update(source="gaussian")
                _attach_per_object(lk, gaussian_mean=mu, gaussian_cov=np.array(C))
                lk.meta["gaussian_options"] = options
                _record_outside(lk, _outside(log_inside), warn_outside)
                return lk
            sigma = np.sqrt(var)  # independent axes (correlations below 1e-12): exact
        sig = np.asarray(sigma, dtype=float)
        if sig.ndim == 1 and bins.ndim > 1:
            if sig.shape[0] == mu.shape[0] == bins.ndim:
                raise ValueError(
                    f"sigma of length {bins.ndim} is ambiguous with N = ndim = {bins.ndim}: pass "
                    "shape (N, 1) for one sigma per object or (1, ndim) for one per axis."
                )
            if sig.shape[0] == mu.shape[0]:
                sig = sig[:, None]  # one sigma per object (shared across axes)
            elif sig.shape[0] == bins.ndim:
                sig = sig[None, :]  # one sigma per axis (shared across objects)
            else:
                raise ValueError("sigma has an incompatible shape.")
        elif sig.ndim == 1:
            sig = sig[:, None]
        try:
            sig = np.broadcast_to(sig, mu.shape)
        except ValueError:
            raise ValueError(f"sigma cannot be broadcast to shape {mu.shape}.") from None
        if not np.all(np.isfinite(sig)) or np.any(sig <= 0):
            raise ValueError("sigma must be finite and strictly positive.")
        # per axis: exact log masses, and bin averages (in u on non-linear measures),
        # summed over the axes of each active bin; with a basis the averages on the
        # quadrature cells are projected onto the axis's component factors
        factors = None if grid is bins else basis.axis_masses(grid)

        def independent(sl: slice) -> tuple[np.ndarray, np.ndarray]:
            logL = log_mass = 0.0
            for d, (e, m, j, mu_d, sig_d) in enumerate(
                zip(grid.edges, grid.measures, bins.cell_index, mu[sl].T, sig[sl].T, strict=True)
            ):
                x = (e[None, :] - mu_d[:, None]) / sig_d[:, None]
                lm = log_interval_masses(
                    special.log_ndtr(x), special.log_ndtr(-x), 0.5 * special.erf(x / np.sqrt(2))
                )
                if m == Measure.linear():
                    avg = lm - np.log(np.diff(e))[None, :]
                else:
                    avg = bin_log_average(
                        partial(_log_gauss_rows, mu=mu_d, sig=sig_d),
                        Bins(e, measure=m),
                        rows=mu_d.size,
                        tol=tol,
                        max_depth=max_depth,
                        must_split=partial(
                            _narrow_split,
                            mu=mu_d[:, None],
                            vec=np.ones((mu_d.size, 1, 1)),
                            sd=sig_d[:, None],
                            tol=tol,
                        ),
                    )
                if factors is not None:
                    top = np.max(avg, axis=1, keepdims=True)
                    top = np.where(np.isfinite(top), top, 0.0)
                    with np.errstate(divide="ignore"):
                        avg = np.log(np.asarray(np.exp(avg - top) @ factors[d])) + top
                    lm, j_mass = special.logsumexp(lm, axis=1, keepdims=True), slice(None)  # total
                else:
                    j_mass = j
                logL = logL + avg[:, j]
                log_mass = log_mass + lm[:, j_mass]
            log_inside[sl] = special.logsumexp(log_mass, axis=1)
            return _normalise_log(logL)

        lk = cls._build(_Rows(N, bins.K, independent), bins, sparse=sparse, rtol=rtol, **tail)
        lk.meta.update(source="gaussian")
        # kept so that true values can be drawn from the likelihood within bins
        _attach_per_object(lk, gaussian_mean=mu, gaussian_sigma=np.array(sig))
        lk.meta["gaussian_options"] = options
        _record_outside(lk, _outside(log_inside), warn_outside)
        return lk

    @classmethod
    @_accepts_basis(within_bins=True)
    def from_density(
        cls,
        density: Callable[[np.ndarray], np.ndarray] | Sequence[Any],
        bins: Bins,
        *,
        kind: Literal["likelihood"] | None = None,
        interim: InterimPrior | None = None,
        interim_representation: Representation | None = None,
        log: bool = False,
        tol: float = 1e-3,
        max_depth: int = 12,
        n_sub: int | None = None,
        bounded: bool = False,
        sparse: bool | None = None,
        rtol: float = 0.0,
        weights: Any = None,
        selection: Any = None,
        selection_mode: str | None = None,
        drop_empty: bool = False,
        fractional_weights: bool = False,
        warn_outside: bool = True,
    ) -> Likelihoods:
        """Likelihoods from per-object densities over the bin coordinate.

        ``density`` is either a vectorised function, where ``density(points)``
        returns an ``(N, M)`` array of values (log-values with ``log=True``) at
        ``M`` points of shape ``(M,)`` (1-D) or ``(M, ndim)``, or a sequence of
        distribution objects with ``logpdf``, ``pdf``, ``logcdf`` or ``cdf``
        (e.g. frozen ``scipy.stats``). Say what they are: ``kind="likelihood"``
        or ``interim=`` for posteriors, as in :meth:`from_table`.

        Likelihoods are averaged over each bin uniformly in the measure
        coordinate, the within-bin population shape; posteriors are integrated
        over each bin in ``z`` and divided by the interim prior's bin masses.
        On 1-D bins, distributions with a ``cdf`` are integrated exactly where
        the result is a mass (posteriors, or likelihoods on a linear measure),
        in log space so that far tails keep their precision.

        Other integrals use adaptive quadrature: each bin is refined until the
        estimated error is below ``tol``, splitting cells at most ``max_depth`` times;
        ``n_sub`` instead fixes ``n_sub`` Gauss-Legendre points per bin and axis. A
        jump in the outer 4.7% of a cell, or a peak narrower than the spacing of the
        points, can fall between them and be missed without a warning: pass
        ``bounded=True`` for a bounded density, such as a box, or put bin edges at the
        jumps.
        Distributions with a ``cdf`` on 1-D bins give exact bin masses, for posteriors
        and for likelihoods on bins linear in z, and the fraction of each one's mass
        outside the active bins is recorded in ``meta["outside_fraction"]`` (see
        :meth:`from_gaussian` for ``warn_outside``).

        Parameters
        ----------
        density : callable or sequence of distributions
            Per-object densities of ``z``, as above.
        bins : Bins or Basis
            Grid bins.
            With a :class:`~binference.Basis`, likelihoods of its components.
        kind : {"likelihood"}, optional
            The densities are likelihoods. Exactly one of ``kind`` and ``interim``.
        interim : Density, "flat", callable, distribution or array_like (K,), optional
            The prior the posteriors were computed with, read by
            :meth:`Density.coerce`.
        interim_representation : {"mass", "density"}, optional
            How an array ``interim`` is read (see :meth:`from_table`).
        log : bool, optional
            The function returns logarithms.
        tol : float, optional
            Tolerance of the adaptive quadrature, relative to each object's largest bin
            average (bin mass for posteriors).
        max_depth : int, optional
            Most refinements of the adaptive quadrature.
        n_sub : int, optional
            Fixed Gauss-Legendre points per bin and axis in place of adaptive quadrature.
        bounded : bool, optional
            The densities, and an ``interim`` given as a function, are bounded: each cell
            is also checked against Lobatto's 5-point rule read just inside its edges,
            which sees a jump the Gauss points miss, as for a selection function. A cell
            then reads 13/8 the points in 1-D, a jump takes about log2(1 / tol)
            refinements, and an integrable singularity on an edge would refine to
            ``max_depth``. Ignored with ``n_sub``.
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` stores them sparse when fewer than 10% of the entries
            are non-zero (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest likelihood, in
            ``[0, 1]``; ``0`` keeps every entry exactly. Distributions are integrated
            in blocks of rows, so with ``rtol > 0`` and sparse storage the table never
            needs ``8NK`` bytes; a function returns every row at once, so its table does.
        weights : array_like (N,), optional
            Integer multiplicity of each object; ``None`` gives every object weight one.
        selection : array_like (K,), callable or Selection, optional
            Detection probability or exposure per bin; ``None`` means no selection.
        selection_mode : {"on_measurement", "on_truth"}, optional
            Whether the selection acts on the measurement or on the truth; required with
            an array or callable ``selection``.
        drop_empty : bool, optional
            Drop objects with zero likelihood in every bin, with a warning, instead of
            raising.
        fractional_weights : bool, optional
            Accept non-integer weights, which give a pseudo-likelihood.
        warn_outside : bool, optional
            Warn when many objects have most of their likelihood outside the bins
            (distributions with a ``cdf`` on 1-D bins).
        """
        if bins.is_categorical:
            raise ValueError("from_density needs grid bins.")
        posterior = _check_kind(kind, interim)
        interim_z = None  # read before it is reduced to bin masses below
        if posterior and bins.ndim == 1:
            interim_z = _interim_at_points(Density.coerce(interim, interim_representation), bins)
        quad = {
            "coordinate": "z" if posterior else "measure",
            "tol": tol,
            "max_depth": max_depth,
            "n_sub": n_sub,
            "jumps": bounded,
        }
        _check_storage(sparse, rtol)
        log_inside = None
        if callable(density):  # it returns every row at once, so they are averaged together
            logf = density if log else (lambda z: _log_nonneg(density(z)))
            rows = _table_rows(bin_log_average(logf, bins, **quad), log=True)
        else:
            dists = list(density) if isinstance(density, Iterable) else []
            if not dists or not all(_is_distribution(d) for d in dists):
                raise TypeError(
                    "density must be a function or a sequence of distributions (a list of one "
                    "for a single object)."
                )
            if bins.ndim == 1 and all(_has_cdf(d) for d in dists):
                log_inside = np.empty(len(dists))
            exact = log_inside is not None and (posterior or bins.measures[0] == Measure.linear())
            if not exact and not all(_has_pdf(d) for d in dists):
                raise TypeError(
                    "Distributions need a logpdf or pdf here: a cdf gives exact bin masses only "
                    "for posteriors or likelihoods on 1-D bins with a linear measure."
                )

            def block(sl: slice) -> tuple[np.ndarray, np.ndarray]:
                part = dists[sl]
                if log_inside is not None:
                    one = _one_family(part)
                    if one is None:
                        log_mass = np.stack([_dist_log_masses(d, bins.edges[0]) for d in part])
                    else:  # one call for all
                        log_mass = _dist_log_masses(one, bins.edges[0])
                    log_mass = log_mass[:, bins.cell_index[0]]
                    log_inside[sl] = special.logsumexp(log_mass, axis=1)
                if exact:
                    log_avg = log_mass - np.log(bins.volumes)  # exact
                else:
                    log_avg = bin_log_average(
                        _rows_logpdf(part, bins.ndim), bins, rows=len(part), **quad
                    )
                return _normalise_log(log_avg)

            rows = _Rows(len(dists), bins.K, block)
        if posterior:  # the interim prior gets the same quadrature as the values
            interim = Density.from_masses(
                _interim_masses(
                    interim, bins, interim_representation, tol, max_depth, n_sub, bounded
                )
            )
        lk = cls._from_rows(
            rows,
            bins,
            interim=interim if posterior else None,
            representation="density",
            sparse=sparse,
            rtol=rtol,
            **_common(weights, selection, selection_mode, drop_empty, fractional_weights),
        )
        lk.meta["source"] = "density"
        if bins.ndim == 1:  # the likelihood at points, for value draws (DECISIONS #50)
            if callable(density):
                _keep_within(lk, rows.n, "rows", rows.n, density, log, interim_z)
            elif all(_has_pdf(d) for d in dists):
                _keep_within(lk, len(dists), "dists", dists, interim_z)
        if log_inside is not None:
            _record_outside(lk, _outside(log_inside), warn_outside)
        return lk

    @classmethod
    def from_binned(
        cls,
        response: Response,
        *,
        counts: Any = None,
        values: Any = None,
        sparse: bool | None = None,
        rtol: float = 0.0,
        fractional_weights: bool = False,
    ) -> Likelihoods:
        r"""Binned measurements: counts per measured bin, or measured values, and a response.

        Every object measured in bin :math:`j` has likelihood row
        :math:`R_{j\cdot}` (:class:`Response`), and rows are weighted by the
        counts. The truth bins are the response's. The efficiency (the column
        sums of :math:`R`) becomes the selection function in ``"on_measurement"`` mode,
        because the rows already include it. For a response tallied from events,
        which is inferred with the population, the rows and the efficiency are its
        posterior means, so a measured bin without tallied events still has a row.
        This covers unfolding (a detector
        response) and classifier outputs binned by score
        (:meth:`Response.from_labelled`).

        Parameters
        ----------
        response : Response
            The response of the measurement.
        counts : array_like (J,), optional
            Observed objects per measured bin (integers).
        values : array_like, optional
            Measured value of each object, binned by :meth:`Response.index`;
            values outside the measured bins are left out with a warning. Give exactly one of
            ``counts`` and ``values``.
        sparse : bool, optional
            Store the likelihoods as a sparse CSR array (``True``) or a dense array
            (``False``). ``None`` stores them sparse when fewer than 10% of the entries
            are non-zero (``_kernels.SPARSE_FILL``), counted after ``rtol``.
        rtol : float, optional
            Drop entries below this fraction of their row's largest likelihood, in
            ``[0, 1]``; ``0`` keeps every entry exactly. The efficiency keeps every
            entry.
        fractional_weights : bool
            Accept non-integer (for example weighted) counts, which give a
            pseudo-likelihood.
        """
        # DECISIONS #81, #29
        if not isinstance(response, Response):
            raise TypeError(
                f"response must be a binference.Response; got {type(response).__name__}."
            )
        if (counts is None) == (values is None):
            raise ValueError("Give exactly one of counts= and values=.")
        J = response.measured_bins.K
        if values is not None:
            j = response.index(values)
            if np.any(j < 0):
                warn(
                    f"{int(np.count_nonzero(j < 0))} values lie outside the measured bins and "
                    "are left out.",
                    InputWarning,
                )
            c = np.bincount(j[j >= 0], minlength=J).astype(float)
        else:
            c = np.asarray(counts, dtype=float).ravel()
            if c.shape != (J,):
                raise ValueError(f"counts must have one entry per measured bin (J={J}).")
            check_nonnegative(c, "counts")
            if not fractional_weights and not is_integer_array(c):
                raise ValueError(
                    "counts must be integers; pass fractional_weights=True for weighted counts, "
                    "which give a pseudo-likelihood."
                )
        keep = c > 0
        if not keep.any():
            raise ValueError("counts are all zero: there are no observed objects.")
        rows = response._rows()
        dead = np.flatnonzero(keep & (rows.sum(axis=1) <= 0))
        if dead.size:
            raise ValueError(
                f"Measured bin(s) {dead[:5].tolist()} hold observed objects, but the response "
                "gives them zero probability from every truth bin: remove those bins' counts, "
                "or give the response a row there (a response tallied from events and left "
                "uncertain, not .fixed(), has one)."
            )
        lk = cls._build(
            _table_rows(rows[keep]),
            response.truth_bins,
            sparse=sparse,
            rtol=rtol,
            weights=c[keep],
            selection=response._selection(),
            fractional_weights=fractional_weights,
        )
        lk.meta.update(source=f"binned, response from {response.origin}", response=response)
        _attach_per_object(lk, measured_bin=np.flatnonzero(keep))
        return lk


# ----------------------------------------------------------------------------
# module-level helpers used by the class
# ----------------------------------------------------------------------------
#: ``meta`` entries holding one value per object (row); they follow subsets and
#: dropped rows, and are discarded when rows are merged by ``compress``.
_PER_OBJECT_KEYS = (
    "n_eff",
    "outside_fraction",
    "gaussian_mean",
    "gaussian_sigma",
    "gaussian_cov",
    "value_row",
    "sample_sum",
    "sample_sq",
    "sample_count",
    "measured_bin",
)


def _take_rows(v: Any, rows: Any) -> Any:
    # rows of a dense or sparse per-object array, by index or boolean mask
    return sp.csr_array(v)[np.arange(v.shape[0])[rows]] if sp.issparse(v) else np.asarray(v)[rows]


def _slice_per_object(meta: dict[str, Any], rows: Any) -> dict[str, Any]:
    out = dict(meta)
    for key in _PER_OBJECT_KEYS:
        if key in out:
            out[key] = _take_rows(out[key], rows)
    return out


class _WithinBin:
    """Within-bin data for :meth:`PopulationResult.sample_values`. They
    pickle when they can; a function that cannot (a lambda density) pickles as empty, with
    a warning, so that a model can still be sent elsewhere, and its value draws fall back
    to flat."""

    # DECISIONS #50

    __slots__ = ("data",)

    def __init__(self, data: Any = None) -> None:
        self.data = data

    def __reduce__(self):
        if self.data is not None and self.data[0] != "samples":  # arrays always pickle
            try:
                pickle.dumps(self.data)
            except (pickle.PicklingError, AttributeError, TypeError):
                warn(
                    "The within-bin data cannot be pickled (e.g. a lambda density), so the "
                    "copy's value draws are flat within bins.",
                    ApproximationWarning,
                )
                return _WithinBin, ()
        return _WithinBin, (self.data,)


def _keep_within(lk: Likelihoods, n: int, kind: str, *data: Any) -> None:
    """Keep the within-bin information of ``n`` input rows, indexed by the input row
    (``meta["value_row"]`` maps the surviving rows to it)."""
    # DECISIONS #50
    lk.meta["within"] = _WithinBin((kind, *data))
    _attach_per_object(lk, value_row=np.arange(n))


def _interim_at_points(density: Density, bins: Bins) -> tuple:
    """What :func:`_log_interim` reads: the density, and its log in ``u`` per bin of the
    1-D ``bins`` when it is known only per bin (flat in ``u`` within each)."""
    if density._log_pointwise() is not None:
        return density, None, bins
    with np.errstate(divide="ignore"):
        return density, np.log(density.masses(bins) / bins.u_volumes), bins


def _log_interim(interim: tuple | None, z: np.ndarray) -> Any:
    """The log interim density in ``z`` at the points ``z`` (any shape), up to a constant
    per bin; 0 without one (likelihoods)."""
    if interim is None:
        return 0.0
    density, log_u, bins = interim
    x = np.ravel(z)
    if log_u is None:
        out = density._log_pointwise()(x)
    else:
        out = log_u[np.maximum(bins.index(x), 0)] + bins.measures[0].log_jacobian(x)
    return np.reshape(out, np.shape(z))


def _attach_per_object(lk: Likelihoods, **arrays: Any) -> None:
    """Store per-object arrays aligned with the rows that survived ``drop_empty``."""
    dropped = lk.meta.get("dropped")
    for key, arr in arrays.items():
        keep = np.ones(arr.shape[0], dtype=bool)
        if dropped is not None:
            keep[dropped] = False
        lk.meta[key] = _take_rows(arr, keep)


def _normalise_linear(values: Any):
    """Validate non-negative values and normalise rows to max 1."""
    if sp.issparse(values):
        L = sp.csr_array(values, dtype=float, copy=True)  # do not modify the caller's matrix
        L.sum_duplicates()
        check_nonnegative(L.data, "Likelihood values")
        L.eliminate_zeros()
        if L.ndim != 2:
            raise ValueError("values must be 2-D.")
        if L.shape[1] < 2:
            raise ValueError("Need at least two bins (K >= 2).")
        rmax = _csr_row_max(L)
        with np.errstate(divide="ignore"):
            log_scale = np.log(rmax)
        # in place on the copy, dividing so each row's largest is exactly one (a product
        # with the reciprocal can leave 1 - 2^-53); rows without entries have nothing to scale
        L.data /= np.repeat(np.where(rmax > 0, rmax, 1.0), np.diff(L.indptr))
        return L, log_scale
    L = np.array(values, dtype=float)
    if L.ndim != 2:
        raise ValueError("values must be a 2-D array of shape (N, K).")
    if L.shape[1] < 2:
        raise ValueError("Need at least two bins (K >= 2).")
    check_nonnegative(L, "Likelihood values")
    rmax = L.max(axis=1)
    with np.errstate(divide="ignore"):
        log_scale = np.log(rmax)
    safe = np.where(rmax > 0, rmax, 1.0)
    L /= safe[:, None]
    return L, log_scale


def _normalise_log(log_values: Any):
    """Validate log-likelihoods and exponentiate stably (row max -> 1)."""
    if sp.issparse(log_values):
        raise TypeError("Log-likelihoods must be dense; pass linear values for sparse input.")
    lv = np.array(log_values, dtype=float)
    if lv.ndim != 2:
        raise ValueError("log values must be a 2-D array of shape (N, K).")
    if lv.shape[1] < 2:
        raise ValueError("Need at least two bins (K >= 2).")
    if np.any(np.isnan(lv)) or np.any(lv == np.inf):
        raise ValueError("Log-likelihoods must not contain NaN or +inf.")
    m = lv.max(axis=1)  # finite, or -inf for a row of zeros
    with np.errstate(invalid="ignore"):  # -inf - -inf in those rows, zeroed below
        L = np.exp(np.subtract(lv, m[:, None], out=lv), out=lv)
    L[np.isinf(m)] = 0.0
    return L, m


class _Rows(NamedTuple):
    """An ``(n, k)`` table built in blocks: ``block(rows)``, for a slice of rows, returns
    their values normalised to a largest value of one in each row and their log scales,
    as a fresh array that :func:`_store` may truncate in place."""

    n: int
    k: int
    block: Callable[[slice], tuple[Any, np.ndarray]]


def _map_rows(rows: _Rows, f: Callable[[Any, np.ndarray], tuple[Any, np.ndarray]]) -> _Rows:
    """``rows`` with ``f(values, log_scale)`` applied to each block."""
    inner = rows.block
    return rows._replace(block=lambda sl: f(*inner(sl)))


def _table_rows(values: Any, log: bool = False) -> _Rows:
    """The rows of the table ``values`` (log-values if ``log``) of shape ``(N, K)``."""
    t = sp.csr_array(values) if sp.issparse(values) else np.asarray(values, dtype=float)
    normalise = _normalise_log if log else _normalise_linear
    if t.ndim != 2 or t.shape[1] < 2:
        normalise(t)  # raises the error for this shape
    n = t.shape[0]
    return _Rows(n, t.shape[1], lambda sl: normalise(t if sl.stop - sl.start == n else t[sl]))


def _check_storage(sparse: Any, rtol: Any) -> None:
    if sparse not in (None, True, False):
        raise ValueError(f"sparse must be True, False or None; got {sparse!r}.")
    if not 0.0 <= rtol <= 1.0:
        raise ValueError(f"rtol must lie in [0, 1]; got {rtol}.")


def _store(rows: _Rows, sparse: bool | None, rtol: float) -> tuple[Any, np.ndarray]:
    """Build ``rows`` a block at a time, drop entries below ``rtol`` (of their row's
    largest, which is one), and store them: as a CSR array if ``sparse``, dense if not,
    and with ``sparse=None`` as CSR when fewer than ``kern.SPARSE_FILL`` of the entries
    are left. Returns the values and the rows' log scales."""
    # DECISIONS #152. Memory: with sparse=False the dense table and a block; otherwise the
    # blocks as stored (CSR, or dense where a block is filled) until the total fill
    # decides, so a sparse result never allocates the dense table
    _check_storage(sparse, rtol)  # to_sparse and Likelihoods() reach here unchecked
    dense, parts, scales, nnz = None, [], [], 0
    for sl in chunk_slices(rows.n, max(1, BLOCK_ENTRIES // max(rows.k, 1))):
        norm, log_scale = rows.block(sl)
        scales.append(log_scale)
        if rtol > 0:
            entries = norm.data if sp.issparse(norm) else norm
            entries[entries < rtol] = 0.0
            if sp.issparse(norm):
                norm.eliminate_zeros()
        if sparse is False:
            if sl.stop - sl.start == rows.n and not sp.issparse(norm):
                dense = norm  # one dense block: the table itself
            else:
                if dense is None:
                    dense = np.empty((rows.n, rows.k))
                dense[sl] = norm.toarray() if sp.issparse(norm) else norm
            continue
        count = norm.nnz if sp.issparse(norm) else np.count_nonzero(norm)
        nnz += count
        block_sparse = sparse or count < kern.SPARSE_FILL * norm.shape[0] * rows.k
        if block_sparse:
            parts.append(sp.csr_array(norm))
        else:
            parts.append(norm.toarray() if sp.issparse(norm) else norm)
    log_scale = np.concatenate(scales)
    if sparse is False:
        return dense, log_scale
    if sparse is None and nnz >= kern.SPARSE_FILL * rows.n * rows.k:  # dense after all
        if len(parts) == 1:
            part = parts[0]
            return (part.toarray() if sp.issparse(part) else part), log_scale
        dense, start = np.empty((rows.n, rows.k)), 0
        for i, part in enumerate(parts):
            stop = start + part.shape[0]
            dense[start:stop] = part.toarray() if sp.issparse(part) else part
            parts[i], start = None, stop  # freed as the table fills
        return dense, log_scale
    for i, part in enumerate(parts):  # one block at a time, to bound memory
        if not sp.issparse(part):
            parts[i] = sp.csr_array(part)
    return (parts[0] if len(parts) == 1 else sp.csr_array(sp.vstack(parts))), log_scale


def _check_posterior_representation(P, vol: np.ndarray, representation: str) -> None:
    """Warn if declared posterior masses look like densities (or vice versa)."""
    if _equal_volumes(vol):
        return  # representation cannot affect inference with equal volumes
    # sums of the values read as masses, and as densities integrated over bins
    if sp.issparse(P):
        as_mass = np.asarray(P.sum(axis=1)).ravel()
        as_dens = np.asarray(P @ vol).ravel()
    else:
        as_mass = P.sum(axis=1)
        as_dens = P @ vol
    if representation == "mass":
        sums, alt, other = as_mass, as_dens, "density"
    else:
        sums, alt, other = as_dens, as_mass, "mass"
    mismatched = ~np.isclose(sums, 1.0, rtol=REPRESENTATION_RTOL)
    looks_other = np.isclose(alt, 1.0, rtol=REPRESENTATION_RTOL)
    if np.mean(mismatched & looks_other) > REPRESENTATION_SHARE:
        warn(
            f"Most posterior rows integrate to one only if interpreted as '{other}' values; "
            f"did you mean representation='{other}'? "
            "(Bins have unequal volumes, so this matters.)",
            InputWarning,
        )


def _ess(tot: np.ndarray, tot2: np.ndarray) -> np.ndarray:
    # effective number of samples from the sums of the weights and of their squares
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot2 > 0, tot**2 / tot2, 0.0)


def _silverman(u: np.ndarray, rows: np.ndarray, w: np.ndarray, n_eff: np.ndarray) -> np.ndarray:
    """Silverman's bandwidth, ``0.9 min(sd, IQR / 1.34) n_eff^(-1/5)``, per sample's object,
    from the weighted samples ``u`` of each object (``rows`` ascending, every row present
    in ``n_eff``)."""
    n_obj = n_eff.size
    p = w / np.bincount(rows, weights=w, minlength=n_obj)[rows]
    mean = np.bincount(rows, weights=p * u, minlength=n_obj)
    sd = np.sqrt(np.bincount(rows, weights=p * (u - mean[rows]) ** 2, minlength=n_obj))
    lo, hi = u.min(), u.max()
    order = np.argsort(rows + (u - lo) / ((hi - lo) * 1.001 or 1.0), kind="stable")
    c = np.cumsum(p[order])  # each non-empty object's shares fill (k, k + 1]
    occupied = np.unique(rows)
    at = np.searchsorted(c, np.arange(occupied.size)[:, None] + [0.25, 0.75])
    q = u[order][np.minimum(at, u.size - 1)]
    iqr = np.zeros(n_obj)
    iqr[occupied] = (q[:, 1] - q[:, 0]) / 1.34
    spread = np.where(iqr > 0, np.minimum(sd, iqr), sd)
    return np.maximum(0.9 * spread * np.maximum(n_eff, 1.0) ** -0.2, (hi - lo) * 1e-6)[rows]


def _kde_masses(
    u: np.ndarray, rows: np.ndarray, w: np.ndarray, n_obj: int, edges: np.ndarray, h: Any
) -> np.ndarray:
    """``(n_obj, K)`` masses of Gaussian kernels of width ``h`` at the samples ``u`` (in the
    measure coordinate) with weights ``w``, reflected at the ends of ``edges``; ``rows``
    ascend."""
    lo, hi = edges[0], edges[-1]
    h = np.broadcast_to(np.asarray(h, dtype=float), u.shape)

    def cell(centre, width):
        return np.diff(special.ndtr((edges - centre[:, None]) / width[:, None]), axis=1)

    out = np.zeros((n_obj, edges.size - 1))
    for c in chunk_slices(u.size, max(1, 2**22 // edges.size)):
        uc, hc = u[c], h[c]
        m = cell(uc, hc)
        for edge in (lo, hi):  # reflections, only for samples within reach of an end
            near = np.abs(uc - edge) < 8 * hc
            if near.any():
                m[near] += cell(2 * edge - uc[near], hc[near])
        r = rows[c]  # ascending: add each object's run of samples into its row
        starts = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
        out[r[starts]] += np.add.reduceat(m * w[c, None], starts, axis=0)
    return out


def _bin_samples(samples: Any, bins: Bins, sample_weights: Any):
    """Flatten per-object samples and map them to bin indices."""
    ndim = bins.ndim
    if isinstance(samples, np.ndarray) and samples.dtype != object:
        arr = np.asarray(samples, dtype=float)
        if ndim == 1:
            if arr.ndim != 2:
                raise ValueError("For 1-D bins, samples must have shape (N, S).")
            n_obj, S = arr.shape
            flat = arr.reshape(-1)
        else:
            if arr.ndim != 3 or arr.shape[2] != ndim:
                raise ValueError(f"For {ndim}-D grids, samples must have shape (N, S, {ndim}).")
            n_obj, S = arr.shape[:2]
            flat = arr.reshape(-1, ndim)
        obj_ids = np.repeat(np.arange(n_obj), S)
        if sample_weights is None:
            sw = np.ones(n_obj * S)
        else:
            sw = np.asarray(sample_weights, dtype=float).reshape(-1)
            if sw.size != n_obj * S:
                raise ValueError("sample_weights must match the layout of samples.")
    else:
        seq = list(samples)
        n_obj = len(seq)
        arrays = [
            np.asarray(s, dtype=float).reshape(-1)
            if ndim == 1
            else np.asarray(s, dtype=float).reshape(-1, ndim)
            for s in seq
        ]
        sizes = np.array([a.shape[0] for a in arrays])
        if np.any(sizes == 0):
            raise ValueError("Every object needs at least one sample.")
        flat = np.concatenate(arrays, axis=0)
        obj_ids = np.repeat(np.arange(n_obj), sizes)
        if sample_weights is None:
            sw = np.ones(flat.shape[0])
        else:
            sws = [np.asarray(s, dtype=float).reshape(-1) for s in sample_weights]
            if [len(s) for s in sws] != sizes.tolist():
                raise ValueError("sample_weights must match the layout of samples.")
            sw = np.concatenate(sws)
    if not np.all(np.isfinite(flat)):
        raise ValueError(
            "samples must be finite; give objects with different numbers of samples as a list "
            "of arrays rather than padding with NaN."
        )
    check_nonnegative(sw, "sample_weights")
    return flat, obj_ids, bins.index(flat), sw, n_obj
