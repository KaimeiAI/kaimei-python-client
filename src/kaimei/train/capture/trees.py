"""Internals of models without gradients: boosted trees round by round, and scikit-learn's iterative estimators.

- **Trees** (XGBoost, LightGBM): the boosting adapters already log each round's ``tree/gain``, ``tree/depth``,
  ``tree/leaves`` and ``tree/round_time``. At ``detail="standard"`` and up, :class:`TreeGain` adds the matrix
  ``layers/tree_gain``: columns are features, and each row (on the capture schedule: every round to 10, then every
  10th to round 500, then every 50th) holds the split gain the rounds since the previous row added, by feature, so
  no round's gain is left out.
- **scikit-learn** (``SGD*``, ``Perceptron``, ``PassiveAggressive*``, MLPs, any estimator with ``coef_`` or
  ``coefs_``): :class:`SklearnEngine` records ``layers/coef_norm`` (columns ``coef`` and ``intercept``, or an MLP's
  ``layers.<i>.coef`` and ``layers.<i>.intercept``, as its module tree names them) after each ``partial_fit`` on the
  schedule, and after a ``fit``; at ``"full"`` the coefficients' distributions (``dist/weight/<tensor>``) too.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .internals import ENGINES, Schedule, emit, level, now_ms, select


class TreeGain:
    """Split gain by feature over boosting rounds, as ``layers/tree_gain`` rows."""

    def __init__(self, run: Any, features: Optional[Sequence[str]] = None) -> None:
        self.run = run
        self.features: List[str] = list(features or [])
        self.pending: Dict[str, float] = {}
        self.schedule = Schedule()
        self.rounds = 0

    def add(self, gains: Dict[str, float], step: int) -> None:
        """One round's gain by feature; a row goes to the run when the round is a capture round."""
        self.rounds += 1
        for name, gain in gains.items():
            if name not in self.features:
                self.features.append(name)
            self.pending[name] = self.pending.get(name, 0.0) + float(gain)
        if not self.schedule.due(self.rounds) or not self.features:
            return
        columns = list(self.features)
        values = [self.pending.get(name, 0.0) for name in columns]
        self.pending = {}
        when = now_ms()
        emit(self.run, lambda: {"matrices": [("layers/tree_gain", columns, int(step), when, values)]})


_tree_gains: "weakref.WeakKeyDictionary[Any, Tuple[Any, TreeGain]]" = weakref.WeakKeyDictionary()


def tree_gain(run: Any, booster: Any, features: Optional[Sequence[str]] = None) -> Optional[TreeGain]:
    """The :class:`TreeGain` of this run and booster (a new booster starts a new one), or None below
    ``detail="standard"``."""
    if run is None or level(getattr(run, "detail", None)) < 1:
        return None
    found = _tree_gains.get(run)
    if found is not None and found[0]() is booster:
        return found[1]
    gain = TreeGain(run, features)
    try:
        _tree_gains[run] = (weakref.ref(booster), gain)
    except TypeError:
        return gain
    return gain


# --- scikit-learn ------------------------------------------------------------------------------------------------------


def coefficient_tensors(estimator: Any) -> List[Tuple[str, Any]]:
    """An estimator's coefficient arrays, named as its module tree names them."""
    import numpy as np

    out: List[Tuple[str, Any]] = []
    coefs = getattr(estimator, "coefs_", None)
    intercepts = getattr(estimator, "intercepts_", None)
    if coefs is not None and intercepts is not None:
        for index, (coef, intercept) in enumerate(zip(coefs, intercepts)):
            out.append((f"layers.{index}.coef", np.asarray(coef, dtype=np.float64)))
            out.append((f"layers.{index}.intercept", np.asarray(intercept, dtype=np.float64)))
        return out
    coef = getattr(estimator, "coef_", None)
    if coef is not None:
        try:
            out.append(("coef", np.asarray(coef, dtype=np.float64)))
        except (TypeError, ValueError):
            return out
        intercept = getattr(estimator, "intercept_", None)
        if intercept is not None:
            out.append(("intercept", np.atleast_1d(np.asarray(intercept, dtype=np.float64))))
    return out


class SklearnEngine:
    """``layers/coef_norm`` (and at ``"full"`` coefficient distributions) of one estimator, after each
    ``partial_fit`` on the schedule and after each ``fit``."""

    def __init__(self, run: Any, model: Any, *, detail: Optional[str] = None, layers: Any = None, every: Optional[int] = None, **_ignored: Any) -> None:
        self.run = run
        self.model = model
        self.level = level(detail if detail is not None else getattr(run, "detail", None))
        self.layers = layers
        self.schedule = Schedule(every)
        self.calls = 0
        self.capture()

    def watched_again(self) -> None:
        """A new ``fit`` of a watched estimator (``warm_start``): capture it."""
        self.capture()

    def partial_fit(self) -> None:
        self.calls += 1
        if self.schedule.due(self.calls):
            self.capture()

    def capture(self, step: Optional[int] = None) -> None:
        import numpy as np

        if self.level < 1:
            return
        tensors = coefficient_tensors(self.model)
        if not tensors:
            return
        chosen = select([name for name, _a in tensors], self.layers, 10_000)
        tensors = [tensors[i] for i in chosen]
        at = int(self.run.step if step is None else step)
        when = now_ms()
        names = [name for name, _a in tensors]
        norms = [float(np.linalg.norm(a)) if np.all(np.isfinite(a)) else math.nan for _n, a in tensors]
        arrays = [a.copy() for _n, a in tensors] if self.level >= 2 else []

        def resolve() -> Dict[str, list]:
            from .._values import distribution

            dists = []
            for name, array in zip(names, arrays):
                quantiles, hist = distribution(array, hist=True)
                dists.append((f"dist/weight/{name}", at, when, quantiles, hist))
            return {"matrices": [("layers/coef_norm", names, at, when, norms)], "dists": dists}

        emit(self.run, resolve)

    def close(self) -> None:
        pass


def sklearn_partial_fit(run: Any, estimator: Any) -> None:
    """For the scikit-learn adapter: after each ``partial_fit``, the estimator's engine (made on the first) captures
    on its schedule."""
    if run is None or level(getattr(run, "detail", None)) < 1:
        return
    for engine in ENGINES.of(run):
        if isinstance(engine, SklearnEngine) and engine.model is estimator:
            engine.partial_fit()
            return
    if not coefficient_tensors(estimator):
        return
    engine = SklearnEngine(run, estimator)
    engine.calls = 1
    ENGINES.add(run, engine)


__all__ = ["SklearnEngine", "TreeGain", "coefficient_tensors", "sklearn_partial_fit", "tree_gain"]
