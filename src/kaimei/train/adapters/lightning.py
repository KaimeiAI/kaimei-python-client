"""PyTorch Lightning: ``KaimeiLogger`` (everything Lightning logs, hyperparameters, checkpoints) and
``KaimeiCallback`` (steps, learning rates, epochs, validation, the module tree, and stopping on request).

::

    from kaimei.train.adapters.lightning import KaimeiCallback, KaimeiLogger

    trainer = L.Trainer(logger=KaimeiLogger(project="credit-risk"), callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds both to every ``Trainer``. Metric names stay as you log them (``val_loss`` is read as
validation, as ``val/loss`` is); Lightning's ``epoch`` becomes ``axis/epoch``. A stop asked for in the dashboard sets
``trainer.should_stop``. The run's expected length is the trainer's ``estimated_stepping_batches`` (unless you gave
one). Works with ``lightning`` and the older ``pytorch_lightning`` package.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Dict, Mapping, Optional

from .._util import json_safe
from . import Patches, end_run, ensure_run, numeric, participate

_patches = Patches()
_classes: Dict[str, Any] = {}
DRIVER = "lightning"


def _package(module: str) -> Any:
    name = "lightning.pytorch" if module.startswith("lightning") else "pytorch_lightning"
    return sys.modules.get(name) or __import__(name, fromlist=["Trainer"])


def classes(module: str = "lightning.pytorch") -> Dict[str, Any]:
    """``KaimeiLogger`` and ``KaimeiCallback`` built on ``module``'s base classes."""
    if module in _classes:
        return _classes[module]
    pl = _package(module)
    loggers = __import__(f"{pl.__name__}.loggers.logger", fromlist=["Logger"])
    utilities = __import__(f"{pl.__name__}.utilities", fromlist=["rank_zero_only"])
    base_logger = loggers.Logger
    rank_zero_experiment = loggers.rank_zero_experiment
    rank_zero_only = utilities.rank_zero_only

    class KaimeiLogger(base_logger):  # type: ignore[misc, valid-type]
        """A Lightning logger that writes to a Kaimei run (the open one, or one it starts with ``run_options``)."""

        def __init__(self, project: Optional[str] = None, *, run: Any = None, **run_options: Any) -> None:
            super().__init__()
            self._run = run
            self._owned = False
            self._options = dict(run_options, project=project) if project is not None else dict(run_options)

        @property
        def name(self) -> str:
            return "kaimei"

        @property
        def version(self) -> str:
            return str(self.experiment.id) if self.experiment is not None else ""

        @property
        @rank_zero_experiment
        def experiment(self) -> Any:
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("lightning", **self._options)
            return self._run

        @rank_zero_only
        def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None:
            run = self.experiment
            if run is None:
                return
            if hasattr(params, "__dict__") and not isinstance(params, Mapping):
                params = vars(params)
            run.config.update(json_safe(dict(params or {})))

        @rank_zero_only
        def log_metrics(self, metrics: Mapping[str, Any], step: Optional[int] = None) -> None:
            run = self.experiment
            if run is None:
                return
            values = {key: value for key, value in metrics.items() if numeric(value)}
            epoch = values.pop("epoch", None)
            if epoch is not None:
                values["axis/epoch"] = epoch
            run._log_internal(values, step=step)

        @rank_zero_only
        def after_save_checkpoint(self, checkpoint_callback: Any) -> None:
            run = self.experiment
            if run is None:
                return
            payload = {
                "path": str(getattr(checkpoint_callback, "best_model_path", "") or "") or None,
                "monitor": getattr(checkpoint_callback, "monitor", None),
            }
            score = getattr(checkpoint_callback, "best_model_score", None)
            if score is not None:
                try:
                    payload["best_score"] = float(score)
                except Exception:  # noqa: BLE001
                    pass
            run.event("checkpoint", **payload)

        @rank_zero_only
        def finalize(self, status: str) -> None:
            if self._owned and self._run is not None:
                end_run(self._run, True, None if status in ("success", "finished") else RuntimeError(status))
                self._owned = False

    class KaimeiCallback(pl.Callback):  # type: ignore[misc, name-defined]
        """Steps, learning rates, epochs and validation in the run; ``trainer.should_stop`` when it is asked to stop."""

        def __init__(self, run: Any = None) -> None:
            super().__init__()
            self._run = run
            self._owned = False
            #: On the other ranks: an engine taking part in a sharded model's captures (see adapters.participate).
            self._participant: Any = None

        def _target(self, trainer: Any) -> Any:
            for logger in getattr(trainer, "loggers", None) or []:
                if isinstance(logger, KaimeiLogger):
                    return logger.experiment
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("lightning")
            return self._run

        def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
            if getattr(trainer, "global_rank", 0) != 0:
                # Rank 0 records, and a sharded model's captures all-reduce over every rank: this one takes part.
                if self._participant is None:
                    self._participant = participate(pl_module)
                return
            run = self._target(trainer)
            if run is None:
                return
            run._advance_step(int(trainer.global_step), driver=DRIVER)
            run.watch(pl_module)
            run._patch({"environment": {"framework": "lightning"}})
            hparams = getattr(pl_module, "hparams", None)
            if hparams:
                run.config.update(json_safe(dict(hparams)))

        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            if getattr(trainer, "global_rank", 0) != 0:
                return
            run = self._run if self._run is not None else self._target(trainer)
            if run is None:
                return
            try:
                # The run's length, as the trainer counts it now that its loaders are set up: the batches that step
                # the optimizer (max_steps, or an epoch's batches over gradient accumulation, times max_epochs). The
                # run's steps are the trainer's global_step, which counts the same with one optimizer it steps itself.
                if getattr(pl_module, "automatic_optimization", True) and len(trainer.optimizers) <= 1:
                    total = trainer.estimated_stepping_batches
                    if math.isfinite(total) and total > 0:
                        run._expect_steps(int(total))
            except Exception:  # noqa: BLE001
                pass

        def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
            run = self._run if self._run is not None else self._target(trainer)
            if run is None or getattr(trainer, "global_rank", 0) != 0:
                return
            step = int(trainer.global_step)
            values: Dict[str, Any] = {}
            for index, optimizer in enumerate(getattr(trainer, "optimizers", None) or []):
                groups = getattr(optimizer, "param_groups", None) or []
                for number, group in enumerate(groups):
                    lr = group.get("lr")
                    if lr is None:
                        continue
                    name = "opt/lr" if len(groups) == 1 else f"opt/lr/group{number}"
                    values[name if index == 0 else f"{name}/opt{index}"] = lr
            if values and step % 10 == 0:
                run._log_internal(values, step=step)
            run._advance_step(step, driver=DRIVER)
            if run._probes:
                run._probe_hook("step", pl_module, step)
            if run.stop_requested:
                trainer.should_stop = True

        def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            run = self._run if self._run is not None else self._target(trainer)
            if run is not None and getattr(trainer, "global_rank", 0) == 0:
                run.event("epoch", step=int(trainer.global_step), epoch=int(trainer.current_epoch))
                run._probe_hook("epoch", pl_module, int(trainer.global_step))
                if run.stop_requested:
                    trainer.should_stop = True

        def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
            run = self._run if self._run is not None else self._target(trainer)
            if run is None or getattr(trainer, "sanity_checking", False) or getattr(trainer, "global_rank", 0) != 0:
                return
            metrics = {k: v for k, v in (trainer.callback_metrics or {}).items() if str(k).startswith(("val", "valid"))}
            run.event("eval", step=int(trainer.global_step), metrics=json_safe(_floats(metrics)))
            run._probe_hook("eval", pl_module, int(trainer.global_step))

        def _leave(self) -> None:
            if self._participant is not None:
                self._participant.close()
                self._participant = None

        def on_fit_end(self, trainer: Any, pl_module: Any) -> None:
            self._leave()
            run = self._run
            if run is not None:
                run._release_driver(DRIVER)
            if self._owned:
                end_run(run, True)
                self._owned = False

        def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
            self._leave()
            run = self._run
            if run is not None:
                run._release_driver(DRIVER)
            if self._owned:
                end_run(run, True, exception)
                self._owned = False

    _classes[module] = {"KaimeiLogger": KaimeiLogger, "KaimeiCallback": KaimeiCallback}
    return _classes[module]


def _floats(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in metrics.items():
        try:
            out[str(key)] = float(value)
        except Exception:  # noqa: BLE001
            continue
    return out


def enable(module: str) -> None:
    built = classes(module)
    trainer_class = _package(module).Trainer
    logger_class, callback_class = built["KaimeiLogger"], built["KaimeiCallback"]

    def make(original: Any) -> Any:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            try:
                given = kwargs.get("callbacks")
                callbacks = [] if given is None else list(given) if isinstance(given, (list, tuple)) else [given]
                if not any(isinstance(item, callback_class) for item in callbacks):
                    callbacks.append(callback_class())
                kwargs["callbacks"] = callbacks
            except Exception:  # noqa: BLE001
                pass
            original(self, *args, **kwargs)
            try:
                # Lightning sets up the loggers it was asked for (or its default); Kaimei's joins them.
                loggers = list(self.loggers)
                if not any(isinstance(item, logger_class) for item in loggers):
                    self.loggers = loggers + [logger_class()]
            except Exception:  # noqa: BLE001
                pass

        return __init__

    _patches.wrap(trainer_class, "__init__", make)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name in ("KaimeiLogger", "KaimeiCallback"):
        module = "lightning.pytorch" if "lightning.pytorch" in sys.modules or "pytorch_lightning" not in sys.modules else "pytorch_lightning"
        return classes(module)[name]
    raise AttributeError(name)


__all__ = ["classes", "disable", "enable"]
