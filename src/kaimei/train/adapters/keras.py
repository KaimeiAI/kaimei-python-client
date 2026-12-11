"""Keras 3 (any backend) and tf.keras: ``KaimeiCallback``.

::

    from kaimei.train.adapters.keras import KaimeiCallback

    model.fit(x, y, validation_data=(xv, yv), epochs=10, callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds it to every ``fit``. Batch logs become ``train/<metric>`` at each step; epoch-end
validation becomes ``val/<metric>`` (Keras's ``val_`` prefix), the epoch's training averages
``train/epoch_<metric>``, the epoch ``axis/epoch``, and the optimizer's learning rate ``opt/lr``. The model's layers
become its module tree, and a fit's batches times its epochs the run's expected length (unless you gave one, or
Keras can't count the batches). A stop asked for in the dashboard sets ``model.stop_training``.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional

from . import Patches, as_list, end_run, ensure_run, numeric, with_argument

_patches = Patches()
_built: Dict[str, Any] = {}
DRIVER = "keras"


def _keras(module: str) -> Any:
    return sys.modules.get(module) or __import__(module)


def _learning_rate(model: Any) -> Optional[float]:
    optimizer = getattr(model, "optimizer", None)
    lr = getattr(optimizer, "learning_rate", None) if optimizer is not None else None
    if lr is None:
        return None
    try:
        if callable(lr) and not hasattr(lr, "numpy") and optimizer is not None:
            lr = lr(optimizer.iterations)
        if hasattr(lr, "numpy"):
            lr = lr.numpy()
        return float(lr)
    except Exception:  # noqa: BLE001
        try:
            import numpy as np

            return float(np.asarray(lr))
        except Exception:  # noqa: BLE001
            return None


def _steps_per_execution(model: Any) -> int:
    """Batches in one call of the model's train function (0 when it can't be told, or changes as it goes)."""
    value = getattr(model, "steps_per_execution", None)
    try:
        if value is None:
            return 1
        return int(value.numpy() if hasattr(value, "numpy") else value)
    except Exception:  # noqa: BLE001 - "auto", or a variable that can't be read here
        return 0


def callback_class(module: str = "keras") -> Any:
    if module in _built:
        return _built[module]
    keras = _keras(module)

    class KaimeiCallback(keras.callbacks.Callback):  # type: ignore[misc, name-defined]
        """Sends a Keras ``fit``'s batch and epoch logs to a Kaimei run."""

        def __init__(self, run: Any = None, **run_options: Any) -> None:
            super().__init__()
            self._run = run
            self._owned = False
            self._options = run_options
            self._step = 0
            self._planned = False

        def on_train_begin(self, logs: Any = None) -> None:
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("keras", **self._options)
            run = self._run
            if run is None:
                return
            self._planned = False
            self._step = run.step
            run._advance_step(self._step, driver=DRIVER)
            run._patch({"environment": {"framework": "keras"}})
            run.watch(self.model)
            optimizer = getattr(self.model, "optimizer", None)
            if optimizer is not None:
                config: Dict[str, Any] = {"optimizer": type(optimizer).__name__}
                lr = _learning_rate(self.model)
                if lr is not None:
                    config["learning_rate"] = lr
                run.config.update(config)

        def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
            run = self._run
            if run is None or self._planned:
                return
            self._planned = True
            try:
                # Once a fit, at its first epoch (which says where it starts: initial_epoch): the steps it has to
                # come, when Keras knows an epoch's batches and each batch is one step here (one batch an execution).
                params = self.params or {}
                steps, epochs = params.get("steps"), params.get("epochs")
                if steps and epochs and int(epochs) > int(epoch) and _steps_per_execution(self.model) == 1:
                    run._expect_steps(self._step + int(steps) * (int(epochs) - int(epoch)))
            except Exception:  # noqa: BLE001
                pass

        def on_train_batch_end(self, batch: int, logs: Any = None) -> None:
            run = self._run
            if run is None:
                return
            values = {f"train/{key}": value for key, value in (logs or {}).items() if numeric(value)}
            if values:
                run._log_internal(values, step=self._step)
            self._step += 1
            run._advance_step(self._step, driver=DRIVER)
            if run._probes:
                run._probe_hook("step", self.model, self._step)
            if run.stop_requested:
                self.model.stop_training = True

        def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
            run = self._run
            if run is None:
                return
            values: Dict[str, Any] = {}
            for key, value in (logs or {}).items():
                if not numeric(value):
                    continue
                if key.startswith("val_"):
                    values["val/" + key[len("val_") :]] = value
                elif key == "learning_rate":
                    values["opt/lr"] = value
                else:
                    values[f"train/epoch_{key}"] = value
            if "opt/lr" not in values:
                lr = _learning_rate(self.model)
                if lr is not None:
                    values["opt/lr"] = lr
            values["axis/epoch"] = epoch + 1
            at = max(self._step - 1, 0)
            run._log_internal(values, step=at)
            run.event("epoch", step=at, epoch=epoch + 1)
            run._probe_hook("epoch-eval", self.model, at)
            if run.stop_requested:
                self.model.stop_training = True

        def on_train_end(self, logs: Any = None) -> None:
            run = self._run
            if run is None:
                return
            run._release_driver(DRIVER)
            if self._owned:
                end_run(run, True)
                self._owned = False
                self._run = None

    _built[module] = KaimeiCallback
    return KaimeiCallback


def enable(module: str) -> None:
    keras = _keras(module)
    callback = callback_class(module)

    def add(given: Any) -> Any:
        callbacks = as_list(given)
        if not any(isinstance(item, callback) for item in callbacks):
            callbacks.append(callback())
        return callbacks

    def make(original: Any) -> Any:
        def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
            call_args, call_kwargs = (self, *args), kwargs
            try:
                call_args, call_kwargs = with_argument(original, call_args, kwargs, "callbacks", add)
            except Exception:  # noqa: BLE001
                pass
            return original(*call_args, **call_kwargs)

        return fit

    _patches.wrap(keras.Model, "fit", make)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name == "KaimeiCallback":
        module = "keras" if "keras" in sys.modules or "tf_keras" not in sys.modules else "tf_keras"
        return callback_class(module)
    raise AttributeError(name)


__all__ = ["callback_class", "disable", "enable"]
