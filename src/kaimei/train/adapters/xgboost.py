"""XGBoost: ``KaimeiCallback``, a ``TrainingCallback``.

::

    from kaimei.train.adapters.xgboost import KaimeiCallback

    booster = xgboost.train(params, dtrain, 500, evals=[(dtrain, "train"), (dval, "valid")],
                            callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds it to every ``xgboost.train`` (the scikit-learn API trains through it too). Each round
logs every evaluation set's metrics (``train/logloss``, ``valid/logloss``; with several other sets their own names)
and the new round's trees: ``tree/gain`` (total split gain), ``tree/depth``, ``tree/leaves`` and ``tree/round_time``,
and at ``detail="standard"`` and up the gain by feature (``layers/tree_gain``, see ``capture.trees``). A stop asked
for in the dashboard ends training after the round. Under ``autolog`` the rounds asked for (``num_boost_round``) are
the run's expected length, unless you gave one.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

from .._util import json_safe
from . import Patches, argument, as_list, end_run, ensure_run, eval_prefixes, with_argument

_patches = Patches()
_built: Dict[str, Any] = {}
DRIVER = "xgboost"


def tree_stats(model: Any, iteration: int, by_feature: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """The trees one round added: summed split gain, deepest leaf and number of leaves (and, into ``by_feature``,
    the gain of each split feature)."""
    try:
        layer = model[iteration : iteration + 1]
        dumps = layer.get_dump(dump_format="json", with_stats=True)
    except Exception:  # noqa: BLE001 - linear boosters, packed cross-validation boosters
        return {}
    gain = 0.0
    depth = leaves = 0
    for text in dumps:
        stack = [(json.loads(text), 0)]
        while stack:
            node, level = stack.pop()
            if "leaf" in node:
                leaves += 1
                depth = max(depth, level)
            else:
                gain += float(node.get("gain", 0.0))
                if by_feature is not None:
                    feature = str(node.get("split"))
                    by_feature[feature] = by_feature.get(feature, 0.0) + float(node.get("gain", 0.0))
                stack.extend((child, level + 1) for child in node.get("children", []))
    return {"tree/gain": gain, "tree/depth": float(depth), "tree/leaves": float(leaves)}


def callback_class() -> Any:
    if "callback" in _built:
        return _built["callback"]
    from xgboost.callback import TrainingCallback

    class KaimeiCallback(TrainingCallback):  # type: ignore[misc, valid-type]
        """Per-round evaluation metrics and tree statistics, into a Kaimei run."""

        def __init__(self, run: Any = None, tree_stats: bool = True, **run_options: Any) -> None:
            super().__init__()
            self._run = run
            self._owned = False
            self._options = run_options
            self._tree_stats = tree_stats
            self._last = time.perf_counter()

        def before_training(self, model: Any) -> Any:
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("xgboost", **self._options)
            run = self._run
            if run is not None:
                run._advance_step(run.step, driver=DRIVER)
                run._remember_model(model)
                run._patch({"environment": {"framework": "xgboost"}})
                try:
                    config = json.loads(model.save_config())
                    learner = config.get("learner", {})
                    params = dict(learner.get("learner_train_param", {}))
                    params.update(learner.get("gradient_booster", {}).get("tree_train_param", {}))
                    objective = learner.get("objective", {}).get("name")
                    if objective:
                        params["objective"] = objective
                    run.config.update({"xgboost": json_safe(params)})
                except Exception:  # noqa: BLE001
                    pass
            self._last = time.perf_counter()
            return model

        def after_iteration(self, model: Any, epoch: int, evals_log: Any) -> bool:
            run = self._run
            if run is None:
                return False
            try:
                values: Dict[str, Any] = {}
                prefixes = eval_prefixes(list(evals_log.keys()))
                for data, metrics in evals_log.items():
                    for metric, history in metrics.items():
                        if not history:
                            continue
                        last = history[-1]
                        values[f"{prefixes[data]}/{metric}"] = float(last[0] if isinstance(last, tuple) else last)
                now = time.perf_counter()
                values["tree/round_time"] = now - self._last
                self._last = now
                gains: Dict[str, float] = {}
                if self._tree_stats:
                    values.update(tree_stats(model, epoch, gains))
                run._log_internal(values, step=epoch)
                if gains:
                    from ..capture.trees import tree_gain

                    tracker = tree_gain(run, model)
                    if tracker is not None:
                        tracker.add(gains, epoch)
                run._advance_step(epoch + 1, driver=DRIVER)
                run._probe_hook("epoch-eval", model, epoch)
            except Exception:  # noqa: BLE001
                pass
            return bool(run.stop_requested)

        def after_training(self, model: Any) -> Any:
            run = self._run
            if run is not None:
                try:
                    best: Dict[str, Any] = {}
                    if getattr(model, "best_iteration", None) is not None:
                        best["best_iteration"] = int(model.best_iteration)
                    if getattr(model, "best_score", None) is not None:
                        best["best_score"] = float(model.best_score)
                    if best:
                        run.summary.update(best)
                except Exception:  # noqa: BLE001
                    pass
                run._release_driver(DRIVER)
                if self._owned:
                    end_run(run, True)
                    self._owned = False
                    self._run = None
            return model

    _built["callback"] = KaimeiCallback
    return KaimeiCallback


def enable(module: str) -> None:
    import xgboost

    callback = callback_class()

    def make(original: Any) -> Any:
        def train(*args: Any, **kwargs: Any) -> Any:
            run, owned = ensure_run("xgboost")
            ours = callback(run=run)
            if run is not None:
                # The rounds asked for are the run's expected length (a round is a step), unless it was given one.
                run._expect_steps(argument(original, args, kwargs, "num_boost_round") or 0)

            def add(given: Any) -> Any:
                callbacks = as_list(given)
                if any(isinstance(item, callback) for item in callbacks):
                    return callbacks
                return callbacks + [ours]

            call_args, call_kwargs = args, kwargs
            try:
                call_args, call_kwargs = with_argument(original, args, kwargs, "callbacks", add)
            except Exception:  # noqa: BLE001
                pass
            try:
                booster = original(*call_args, **call_kwargs)
            except BaseException as exc:
                end_run(run, owned, exc)
                raise
            end_run(run, owned)
            return booster

        return train

    modules = [xgboost, getattr(xgboost, "training", None), getattr(xgboost, "sklearn", None)]
    for owner in modules:
        if owner is not None and hasattr(owner, "train"):
            _patches.wrap(owner, "train", make)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name == "KaimeiCallback":
        return callback_class()
    raise AttributeError(name)


__all__ = ["callback_class", "disable", "enable", "tree_stats"]
