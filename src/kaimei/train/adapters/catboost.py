"""CatBoost: ``KaimeiCallback``, a callback object for ``fit(callbacks=[...])``.

::

    from kaimei.train.adapters.catboost import KaimeiCallback

    model.fit(train_pool, eval_set=valid_pool, callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds it to every ``fit`` of ``CatBoost``, ``CatBoostClassifier``, ``CatBoostRegressor`` and
``CatBoostRanker``. Each iteration logs the learn metrics as ``train/<metric>`` and the evaluation set's as
``valid/<metric>`` (several sets keep their names). A stop asked for in the dashboard ends training after the
iteration. Under ``autolog`` the iterations the model was made with are the run's expected length, unless you gave
one. CatBoost runs callbacks on CPU training only.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from . import Patches, argument, as_list, end_run, ensure_run, eval_prefixes, with_argument

_patches = Patches()
DRIVER = "catboost"


def _iterations(model: Any) -> Optional[int]:
    """The iterations ``model`` was asked for, under any of CatBoost's names for them; None when it was asked for
    none (it then trains its default number)."""
    try:
        params = model.get_params()
    except Exception:  # noqa: BLE001
        return None
    for name in ("iterations", "num_boost_round", "n_estimators", "num_trees"):
        value = params.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


class KaimeiCallback:
    """Learn and evaluation metrics per iteration, into a Kaimei run."""

    def __init__(self, run: Any = None, **run_options: Any) -> None:
        self._run = run
        self._owned = False
        self._options = run_options
        self._last = time.perf_counter()

    def after_iteration(self, info: Any) -> bool:
        if self._run is None or self._run.finished:
            self._run, self._owned = ensure_run("catboost", **self._options)
            if self._run is not None:
                self._run._patch({"environment": {"framework": "catboost"}})
        run = self._run
        if run is None:
            return True
        try:
            metrics = getattr(info, "metrics", None) or {}
            prefixes = eval_prefixes([str(name) for name in metrics])
            values: Dict[str, Any] = {}
            for data, by_metric in metrics.items():
                for metric, history in (by_metric or {}).items():
                    if history:
                        values[f"{prefixes[str(data)]}/{metric}"] = float(history[-1])
            now = time.perf_counter()
            values["tree/round_time"] = now - self._last
            self._last = now
            step = int(info.iteration) - 1 if int(info.iteration) > 0 else 0
            run._log_internal(values, step=step)
            run._advance_step(step + 1, driver=DRIVER)
        except Exception:  # noqa: BLE001
            pass
        return not run.stop_requested

    def _done(self, error: Any = None) -> None:
        run = self._run
        if run is None:
            return
        run._release_driver(DRIVER)
        if self._owned:
            end_run(run, True, error)
            self._owned = False
            self._run = None


def enable(module: str) -> None:
    import catboost

    def make(original: Any) -> Any:
        def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
            run, owned = ensure_run("catboost")
            ours = KaimeiCallback(run=run)

            def add(given: Any) -> Any:
                callbacks = as_list(given)
                if any(isinstance(item, KaimeiCallback) for item in callbacks):
                    return callbacks
                return callbacks + [ours]

            call_args, call_kwargs = (self, *args), kwargs
            try:
                call_args, call_kwargs = with_argument(original, call_args, kwargs, "callbacks", add)
            except Exception:  # noqa: BLE001
                pass
            if run is not None and argument(original, call_args, call_kwargs, "init_model") is None:
                # The iterations asked for are the run's expected length (an iteration is a step), unless it was
                # given one. A model left at CatBoost's default number, or going on from another model, says none.
                run._expect_steps(_iterations(self) or 0)
            try:
                result = original(*call_args, **call_kwargs)
            except BaseException as exc:
                if run is not None:
                    run._release_driver(DRIVER)
                end_run(run, owned, exc)
                raise
            if run is not None:
                run._release_driver(DRIVER)
                try:
                    best = self.get_best_iteration()
                    if best is not None:
                        run.summary.update({"best_iteration": int(best)})
                except Exception:  # noqa: BLE001
                    pass
            end_run(run, owned)
            return result

        return fit

    for name in ("CatBoost", "CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker"):
        owner = getattr(catboost, name, None)
        if owner is not None and "fit" in vars(owner):
            _patches.wrap(owner, "fit", make)


def disable() -> None:
    _patches.restore()


__all__ = ["KaimeiCallback", "disable", "enable"]
