"""scikit-learn: wrapped ``fit`` and ``partial_fit``.

With ``kaimei.autolog()``, the outermost ``fit`` of a model (anything that predicts, and pipelines and searches; a
lone scaler is not a training run) is recorded: its parameters as config, fit time and final figures in the summary,
and the curves the estimator keeps: ``loss_curve_`` (``train/loss``) and ``validation_scores_`` (``val/score``) of
the MLPs, ``train_score_`` and ``oob_improvement_`` of gradient boosting, ``train_score_``/``validation_score_`` of
histogram gradient boosting. An MLP's layers become its module tree. Fits nested inside it (a pipeline's steps, a
search's candidates) are not recorded again.

``*SearchCV`` also gives one run per candidate, grouped, with the candidate's parameters as config and its
cross-validated scores (``val/<scorer>``, ``train/<scorer>``) and ranks. ``cross_validate`` (and so
``cross_val_score``), ``cross_val_predict``, ``learning_curve``, ``validation_curve`` and ``permutation_test_score``
are one run each, not one per fold: the estimator's parameters as config, each fold's scores as ``val/<scorer>`` (and
``train/<scorer>``) at its fold's step, their means in the summary. ``partial_fit`` logs into the open run: one step
per call, with ``train/loss`` when the estimator keeps ``loss_``.

Without a run open, each recorded ``fit`` is a run of its own.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from typing import Any, Dict, List, Optional

from .._util import json_safe
from . import DEFAULTS, Patches, end_run, ensure_run

_patches = Patches()
_lock = threading.Lock()
_active = 0
DRIVER = "sklearn"
#: Functions of ``sklearn.model_selection`` that fit clones of an estimator, fold by fold: one run each.
META = ("cross_validate", "cross_val_score", "cross_val_predict", "learning_curve", "validation_curve", "permutation_test_score")


def _enter() -> bool:
    global _active
    with _lock:
        _active += 1
        return _active == 1


def _leave() -> None:
    global _active
    with _lock:
        _active = max(0, _active - 1)


def _is_search(estimator: Any) -> bool:
    return hasattr(estimator, "cv_results_") or type(estimator).__name__.endswith("SearchCV")


def _worth_a_run(estimator: Any) -> bool:
    if _is_search(estimator):
        return True
    return any(hasattr(estimator, name) for name in ("predict", "fit_predict", "predict_proba", "score_samples"))


def _number(value: Any) -> Optional[float]:
    try:
        if isinstance(value, bool) or value is None:
            return None
        number = float(value)
        return number
    except (TypeError, ValueError):
        return None


def record(run: Any, estimator: Any, seconds: float) -> None:
    """What a finished ``fit`` leaves on the estimator, into ``run``."""
    name = type(estimator).__name__
    try:
        params = estimator.get_params(deep=False)
    except Exception:  # noqa: BLE001
        params = {}
    run.config.update({"estimator": name, "params": json_safe(params)})
    run._patch({"environment": {"framework": "sklearn"}})
    summary: Dict[str, Any] = {"fit_time_seconds": seconds}
    for attribute in ("n_iter_", "best_loss_", "best_validation_score_", "oob_score_", "n_features_in_", "loss_"):
        value = _number(getattr(estimator, attribute, None))
        if value is not None:
            summary[attribute.rstrip("_")] = value
    if _is_search(estimator):
        for attribute in ("best_score_", "best_index_"):
            value = _number(getattr(estimator, attribute, None))
            if value is not None:
                summary[attribute.rstrip("_")] = value
        if getattr(estimator, "best_params_", None) is not None:
            summary["best_params"] = json_safe(estimator.best_params_)
    run.summary.update(summary)
    curves: Dict[str, Any] = {}
    histogram = name.startswith("HistGradientBoosting")
    if getattr(estimator, "loss_curve_", None) is not None:
        curves["train/loss"] = estimator.loss_curve_
    if getattr(estimator, "validation_scores_", None) is not None:
        curves["val/score"] = estimator.validation_scores_
    if getattr(estimator, "train_score_", None) is not None and len(estimator.train_score_):
        curves["train/score" if histogram else "train/loss"] = estimator.train_score_
    if histogram and getattr(estimator, "validation_score_", None) is not None and len(estimator.validation_score_):
        curves["val/score"] = estimator.validation_score_
    if getattr(estimator, "oob_improvement_", None) is not None:
        curves["train/oob_improvement"] = estimator.oob_improvement_
    start = run.step
    longest = 0
    for key, values in curves.items():
        series = [v for v in (_number(item) for item in values)]
        for offset, value in enumerate(series):
            if value is not None:
                run._log_internal({key: value}, step=start + offset)
        longest = max(longest, len(series))
    if longest:
        run._advance_step(start + longest)
    if hasattr(estimator, "coefs_"):
        run.watch(estimator)
    run._remember_model(estimator)
    run._probe_hook("epoch-eval", estimator, run.step)


def candidates(parent: Any, search: Any) -> List[Any]:
    """One run per candidate of a finished search, grouped under the search."""
    from ..run import Run

    results = getattr(search, "cv_results_", None)
    if not results or "params" not in results:
        return []
    count = len(results["params"])
    group = parent.group or f"{type(search).__name__}-{parent.id[4:12]}"
    if parent.group is None:
        parent.group = group
        parent._patch({"group": group})
    base = type(getattr(search, "estimator", search)).__name__
    uploader = getattr(parent, "_uploader", None)
    options: Dict[str, Any] = {
        key: value for key, value in DEFAULTS.items() if key in ("project", "client", "api_key", "base_url")
    }
    options.update(
        sync=parent.sync,
        dir=str(parent.dir.parent),
        group=group,
        job_type="search-candidate",
        source="autolog",
        framework="sklearn",
        parent_run_id=parent.id,
        console=False,
        hardware=False,
        environment=False,
        make_current=False,
        quiet=True,
    )
    if uploader is not None:
        options["client"] = uploader.client
    project = options.pop("project", parent.project)
    made = []
    for index in range(count):
        try:
            run = Run(project, name=f"{base}-{index}", config=json_safe(results["params"][index]), **options)
        except Exception:  # noqa: BLE001
            continue
        values: Dict[str, Any] = {}
        summary: Dict[str, Any] = {}
        for key, column in results.items():
            if key == "params" or key.startswith("param_"):
                continue
            value = _number(column[index]) if hasattr(column, "__getitem__") else None
            if value is None:
                continue
            if key.startswith("mean_test_"):
                values[f"val/{key[len('mean_test_'):]}"] = value
            elif key.startswith("mean_train_"):
                values[f"train/{key[len('mean_train_'):]}"] = value
            elif key.startswith(("rank_", "std_", "mean_fit_time", "mean_score_time", "std_fit_time")):
                summary[key] = value
        if values:
            run._log_internal(values, step=0)
        if summary:
            run.summary.update(summary)
        run.finish(wait=False)
        made.append(run)
    return made


def _make_fit(original: Any) -> Any:
    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not _worth_a_run(self):
            return original(self, *args, **kwargs)
        outermost = _enter()
        try:
            if not outermost:
                # A pipeline's step or a search's candidate: the outer fit is the run.
                return original(self, *args, **kwargs)
            run, owned = ensure_run("sklearn", name=type(self).__name__)
            began = time.perf_counter()
            try:
                result = original(self, *args, **kwargs)
            except BaseException as exc:
                end_run(run, owned, exc)
                raise
            if run is not None:
                try:
                    record(run, self, time.perf_counter() - began)
                    if _is_search(self):
                        candidates(run, self)
                except Exception:  # noqa: BLE001
                    pass
            end_run(run, owned)
            return result
        finally:
            _leave()

    return fit


def record_folds(run: Any, function: str, estimator: Any, result: Any, seconds: float) -> None:
    """What a cross-validation function returned, into ``run``."""
    try:
        params = estimator.get_params(deep=False)
    except Exception:  # noqa: BLE001
        params = {}
    run.config.update({"estimator": type(estimator).__name__, "params": json_safe(params), "validation": function})
    run._patch({"environment": {"framework": "sklearn"}})
    summary: Dict[str, Any] = {"fit_time_seconds": seconds}
    start = run.step
    folds = 0
    scores = result if isinstance(result, dict) else {"test_score": result} if function == "cross_val_score" else {}
    for key, column in scores.items():
        if isinstance(column, (str, bytes, dict)) or not hasattr(column, "__len__"):
            continue
        values = [v for v in (_number(item) for item in column) if v is not None]
        if not values or len(values) != len(column):
            continue
        summary[f"{key}_mean"] = sum(values) / len(values)
        prefix = "val/" if key.startswith("test_") else "train/" if key.startswith("train_") else None
        if prefix is None:
            continue
        name = key.split("_", 1)[1]
        for fold, value in enumerate(values):
            run._log_internal({prefix + name: value}, step=start + fold)
        folds = max(folds, len(values))
    if function == "permutation_test_score" and isinstance(result, tuple) and len(result) == 3:
        for key, value in (("score", result[0]), ("pvalue", result[2])):
            number = _number(value)
            if number is not None:
                summary[key] = number
    run.summary.update(summary)
    if folds:
        run._advance_step(start + folds)


def _make_meta(function: str) -> Any:
    def make(original: Any) -> Any:
        def meta(*args: Any, **kwargs: Any) -> Any:
            outermost = _enter()
            try:
                if not outermost:
                    return original(*args, **kwargs)
                estimator = args[0] if args else kwargs.get("estimator")
                label = type(estimator).__name__ if estimator is not None else "estimator"
                run, owned = ensure_run("sklearn", name=f"{label}-{function}")
                began = time.perf_counter()
                try:
                    result = original(*args, **kwargs)
                except BaseException as exc:
                    end_run(run, owned, exc)
                    raise
                if run is not None:
                    try:
                        record_folds(run, function, estimator, result, time.perf_counter() - began)
                    except Exception:  # noqa: BLE001
                        pass
                end_run(run, owned)
                return result
            finally:
                _leave()

        return meta

    return make


def _make_partial(original: Any) -> Any:
    def partial_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _active:
            return original(self, *args, **kwargs)
        began = time.perf_counter()
        result = original(self, *args, **kwargs)
        try:
            from ..run import current_run

            run = current_run()
            if run is not None and not run.finished and run._driver in (None, DRIVER):
                values: Dict[str, Any] = {"perf/step_time": time.perf_counter() - began}
                loss = _number(getattr(self, "loss_", None))
                if loss is not None:
                    values["train/loss"] = loss
                step = run.step
                run._log_internal(values, step=step)
                from ..capture.trees import sklearn_partial_fit

                sklearn_partial_fit(run, self)  # layers/coef_norm on the capture schedule
                run._advance_step(step + 1, driver=DRIVER)
                run._remember_model(self)
                run._probe_hook("epoch-eval", self, step)
        except Exception:  # noqa: BLE001
            pass
        return result

    return partial_fit


def patch_module(module: Any) -> None:
    try:
        from sklearn.base import BaseEstimator
    except Exception:  # noqa: BLE001
        return
    if module.__name__ in ("sklearn.model_selection", "sklearn.model_selection._validation"):
        # Both: code that imported a function before autolog() calls the module's own (cross_val_score calls
        # cross_validate there), code that imports it after gets the package's.
        for function in META:
            if isinstance(vars(module).get(function), types.FunctionType):
                _patches.wrap(module, function, _make_meta(function))
    for value in list(vars(module).values()):
        if not isinstance(value, type) or not issubclass(value, BaseEstimator):
            continue
        if value.__module__ != module.__name__:
            continue
        for name, make in (("fit", _make_fit), ("partial_fit", _make_partial)):
            raw = vars(value).get(name)
            if isinstance(raw, types.FunctionType):
                _patches.wrap(value, name, make)
            elif callable(getattr(raw, "fn", None)) and hasattr(raw, "check"):
                # ``available_if``: wrap the function inside, so the method stays as available as it was.
                _patches.wrap(raw, "fn", make)


def enable(module: str) -> None:
    loaded = sys.modules.get(module)
    if loaded is not None:
        patch_module(loaded)


def disable() -> None:
    _patches.restore()


__all__ = ["candidates", "disable", "enable", "patch_module", "record"]
