"""LightGBM: ``KaimeiCallback``.

::

    from kaimei.train.adapters.lightgbm import KaimeiCallback

    booster = lightgbm.train(params, train_set, 500, valid_sets=[train_set, valid_set],
                             valid_names=["train", "valid"], callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds it to every ``lightgbm.train`` (the scikit-learn API trains through it too). Each
iteration logs every evaluation set's metrics (``train/binary_logloss``, ``valid/binary_logloss``) and the new
trees' ``tree/gain``, ``tree/depth``, ``tree/leaves`` and ``tree/round_time``, and at ``detail="standard"`` and up the
gain by feature (``layers/tree_gain``, see ``capture.trees``). A stop asked for in the dashboard ends training the way
early stopping does. The iteration training is to end at is the run's expected length, unless you gave one.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from .._util import json_safe
from . import Patches, as_list, end_run, ensure_run, eval_prefixes, with_argument

_patches = Patches()
DRIVER = "lightgbm"


def tree_stats(model: Any, iteration: int, by_feature: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """The trees one iteration added: summed split gain, deepest leaf and number of leaves (and, into
    ``by_feature``, the gain of each split feature)."""
    try:
        dump = model.dump_model(num_iteration=1, start_iteration=iteration)
    except Exception:  # noqa: BLE001 - cross-validation boosters
        return {}
    names = dump.get("feature_names") or []
    gain = 0.0
    depth = leaves = 0
    for info in dump.get("tree_info", []):
        leaves += int(info.get("num_leaves", 0))
        stack = [(info.get("tree_structure") or {}, 0)]
        while stack:
            node, level = stack.pop()
            if "split_gain" in node:
                gain += float(node.get("split_gain") or 0.0)
                if by_feature is not None:
                    index = node.get("split_feature")
                    feature = str(names[index]) if isinstance(index, int) and index < len(names) else str(index)
                    by_feature[feature] = by_feature.get(feature, 0.0) + float(node.get("split_gain") or 0.0)
                for side in ("left_child", "right_child"):
                    if side in node:
                        stack.append((node[side], level + 1))
            else:
                depth = max(depth, level)
    return {"tree/gain": gain, "tree/depth": float(depth), "tree/leaves": float(leaves)}


class KaimeiCallback:
    """A LightGBM callback (called after each iteration) that logs into a Kaimei run."""

    order = 25
    before_iteration = False

    def __init__(self, run: Any = None, tree_stats: bool = True, **run_options: Any) -> None:
        self._run = run
        self._owned = False
        self._options = run_options
        self._tree_stats = tree_stats
        self._last = time.perf_counter()
        self._params_seen = False

    def __call__(self, env: Any) -> None:
        if self._run is None or self._run.finished:
            self._run, self._owned = ensure_run("lightgbm", **self._options)
            self._last = time.perf_counter()
            if self._run is not None:
                self._run._patch({"environment": {"framework": "lightgbm"}})
        run = self._run
        if run is None:
            return
        if not self._params_seen:
            self._params_seen = True
            try:  # the parameters it trains with, as XGBoost's adapter records its own
                params = {k: v for k, v in dict(env.params or {}).items() if not callable(v)}
                if params:
                    run.config.update({"lightgbm": json_safe(params)})
            except Exception:  # noqa: BLE001
                pass
            # Where its iterations end is the run's expected length (an iteration is a step), unless it was given one.
            run._expect_steps(getattr(env, "end_iteration", None) or 0)
        try:
            values: Dict[str, Any] = {}
            results = list(env.evaluation_result_list or [])
            prefixes = eval_prefixes([str(item[0]) for item in results])
            for item in results:
                values[f"{prefixes[str(item[0])]}/{item[1]}"] = float(item[2])
            now = time.perf_counter()
            values["tree/round_time"] = now - self._last
            self._last = now
            gains: Dict[str, float] = {}
            if self._tree_stats:
                values.update(tree_stats(env.model, env.iteration, gains))
            run._log_internal(values, step=int(env.iteration))
            if gains:
                from ..capture.trees import tree_gain

                tracker = tree_gain(run, env.model)
                if tracker is not None:
                    tracker.add(gains, int(env.iteration))
            run._advance_step(int(env.iteration) + 1, driver=DRIVER)
            run._remember_model(env.model)
            run._probe_hook("epoch-eval", env.model, int(env.iteration))
        except Exception:  # noqa: BLE001
            pass
        last = int(env.iteration) + 1 >= int(env.end_iteration)
        if run.stop_requested:
            import lightgbm

            self._done()
            raise lightgbm.callback.EarlyStopException(int(env.iteration), list(env.evaluation_result_list or []))
        if last:
            self._done()

    def _done(self) -> None:
        run = self._run
        if run is None:
            return
        run._release_driver(DRIVER)
        if self._owned:
            end_run(run, True)
            self._owned = False
            self._run = None


def enable(module: str) -> None:
    import lightgbm

    def make(original: Any) -> Any:
        def train(*args: Any, **kwargs: Any) -> Any:
            run, owned = ensure_run("lightgbm")
            ours = KaimeiCallback(run=run)

            def add(given: Any) -> Any:
                callbacks = as_list(given)
                if any(isinstance(item, KaimeiCallback) for item in callbacks):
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
            if run is not None:
                run._release_driver(DRIVER)
                try:
                    if getattr(booster, "best_iteration", 0):
                        run.summary.update({"best_iteration": int(booster.best_iteration)})
                except Exception:  # noqa: BLE001
                    pass
            end_run(run, owned)
            return booster

        return train

    for owner in (lightgbm, getattr(lightgbm, "engine", None), getattr(lightgbm, "sklearn", None)):
        if owner is not None and hasattr(owner, "train"):
            _patches.wrap(owner, "train", make)


def disable() -> None:
    _patches.restore()


__all__ = ["KaimeiCallback", "disable", "enable", "tree_stats"]
