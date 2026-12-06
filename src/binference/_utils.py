"""Small internal helpers: random-number handling, validation and progress."""

from __future__ import annotations

import functools
import os
import sys
import warnings
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

RNGLike = int | np.random.Generator | np.random.SeedSequence | None

#: frames under this directory are skipped, so warnings point at the caller's line
PACKAGE_DIR = (os.path.dirname(os.path.abspath(__file__)) + os.sep,)


def warn(message: str, category: type[Warning]) -> None:
    """Issue a warning attributed to the first line outside the package."""
    warnings.warn(message, category, skip_file_prefixes=PACKAGE_DIR)


def frozen(a: Any) -> Any:
    """``a`` made read-only (a dense array, or the arrays of a sparse CSR matrix)."""
    for arr in (a.data, a.indices, a.indptr) if hasattr(a, "indptr") else (a,):
        arr.setflags(write=False)
    return a


def read_only(a: Any, dtype: Any = float) -> np.ndarray | None:
    """``a`` as an array (of ``dtype``; ``None`` keeps its own) that cannot be changed in
    place: reused only when it is already read-only and owns its data (a read-only view
    could still change through its base), else a read-only copy; ``None`` stays ``None``."""
    if a is None:
        return None
    a = np.asarray(a, dtype=dtype)
    return a if not a.flags.writeable and a.base is None else frozen(a.copy())


class SetOnce:
    """Base of the immutable classes: each slot is set once, when the object is made."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        slots: list[str] = []
        for c in type(self).__mro__:
            slots.extend(getattr(c, "__slots__", ()))
        if name in slots and not hasattr(self, name):
            object.__setattr__(self, name, value)
        else:
            raise AttributeError(f"{type(self).__name__} objects are immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} objects are immutable.")


def check_positive_integers(value: Any, name: str, n: int = 1) -> tuple[int, ...]:
    """``value``, one for all ``n`` axes or one per axis, as ``n`` positive integers (an
    integral float is accepted)."""
    try:
        a = np.asarray(value)
        v = np.broadcast_to(a, (n,))
        if a.dtype.kind != "b" and all(float(x).is_integer() and x >= 1 for x in v):
            return tuple(int(x) for x in v)
    except (TypeError, ValueError):
        pass
    per_axis = f", or one per axis ({n})" if n > 1 else ""
    raise ValueError(f"{name} must be a positive integer{per_axis}; got {value!r}.")


def as_generator(rng: RNGLike = None) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator` following SPEC 7.

    Parameters
    ----------
    rng : None, int, SeedSequence or Generator
        ``None`` draws fresh entropy from the OS; an ``int`` or
        :class:`~numpy.random.SeedSequence` seeds a new generator; a
        :class:`~numpy.random.Generator` is used as is (and therefore advanced).
    """
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None or isinstance(rng, int | np.integer | np.random.SeedSequence):
        return np.random.default_rng(rng)
    if isinstance(rng, np.random.RandomState):
        raise TypeError(
            "Legacy numpy.random.RandomState objects are not supported; pass an int seed "
            "or a numpy.random.Generator (e.g. numpy.random.default_rng(seed))."
        )
    raise TypeError(f"Cannot interpret {type(rng).__name__} as a random number generator.")


def cpu_count() -> int:
    """The cores this process may use (CPU affinity, e.g. under a batch scheduler)."""
    return os.process_cpu_count() or 1


@functools.cache
def _threadpools():
    # threadpoolctl's controllers of the thread pools loaded when first asked
    from threadpoolctl import ThreadpoolController

    return ThreadpoolController()


def thread_limit() -> int:
    """The threads this process's numerical kernels may use: the BLAS pools' limit in
    force (``OMP_NUM_THREADS``, ``threadpool_limits``, a parallel chain's share), at most
    :func:`cpu_count`; one where no thread pool is visible to ``threadpoolctl``."""
    libs = _threadpools().lib_controllers
    # the BLAS pools' limit (another runtime, e.g. a single-threaded OpenMP, does not cap
    # it); where no BLAS pool is visible (e.g. Accelerate), every reported limit counts
    blas = [lib.num_threads for lib in libs if lib.user_api == "blas"]
    limits = [max(blas)] if blas else [lib.num_threads for lib in libs]
    if not limits:  # no limit to honour: run on one thread rather than oversubscribe
        return 1
    return max(1, min([cpu_count(), *limits]))


def spawn(rng: np.random.Generator, n: int) -> list[np.random.Generator]:
    """Independent child generators (one per chain)."""
    return list(rng.spawn(n))


def chunk_slices(n: int, chunk: int | None) -> Iterator[slice]:
    """Yield slices covering ``range(n)`` in blocks of at most ``chunk``."""
    if chunk is None or chunk <= 0 or chunk >= n:
        yield slice(0, n)
        return
    for start in range(0, n, chunk):
        yield slice(start, min(start + chunk, n))


def check_positive_weights(weights: Any, n: int) -> np.ndarray:
    """Validate per-object weights (default ones)."""
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=float)
    if w.ndim == 0:
        w = np.full(n, float(w))
    if w.shape != (n,):
        raise ValueError(f"weights must have shape ({n},); got {w.shape}.")
    return check_positive(w, "weights")


def check_positive(value: Any, name: str) -> np.ndarray:
    """``value`` as a float array, after checking that it is finite and strictly positive."""
    return _check_sign(value, name, positive=True)


def check_nonnegative(value: Any, name: str) -> np.ndarray:
    """``value`` as a float array, after checking that it is finite and non-negative."""
    return _check_sign(value, name, positive=False)


def _check_sign(value: Any, name: str, positive: bool) -> np.ndarray:
    got = ""
    try:
        raw = np.asarray(value)
        got = f"; got {value!r}" if raw.ndim == 0 else ""
        a = np.asarray(raw, dtype=float)
        ok = (
            raw.dtype.kind != "b"
            and np.all(np.isfinite(a))
            and np.all(a > 0 if positive else a >= 0)
        )
    except (TypeError, ValueError):  # not numbers: name the argument, not NumPy's cast
        ok = False
    if not ok:
        what = "strictly positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {what}{got}.")
    return a


def is_integer_array(x: np.ndarray, atol: float = 1e-12) -> bool:
    """True if every entry of ``x`` is (numerically) an integer."""
    return bool(np.all(np.abs(x - np.round(x)) <= atol))


def progress(
    iterable: Iterable, total: int | None = None, desc: str = "", enable: bool = False
) -> Iterable:
    """Wrap an iterable with a progress bar (tqdm if available) when ``enable``."""
    if not enable:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - depends on environment
        return _TextProgress(iterable, total=total, desc=desc)
    return tqdm(iterable, total=total, desc=desc)


class _TextProgress:  # pragma: no cover - cosmetic
    """Minimal text progress reporting to stderr (no dependencies)."""

    def __init__(self, iterable: Iterable, total: int | None, desc: str) -> None:
        self.iterable = iterable
        self.total = total
        self.desc = desc

    def __iter__(self) -> Iterator:
        step = max(1, (self.total or 100) // 20)
        for i, item in enumerate(self.iterable):
            if i % step == 0:
                frac = f"{i}/{self.total}" if self.total else str(i)
                sys.stderr.write(f"\r{self.desc} {frac}")
                sys.stderr.flush()
            yield item
        sys.stderr.write("\n")
