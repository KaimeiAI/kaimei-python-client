"""Hugging Face Transformers (and TRL, PEFT and sentence-transformers, which use its ``Trainer``): ``KaimeiCallback``.

::

    from kaimei.train.adapters.transformers import KaimeiCallback

    trainer = Trainer(model=model, args=args, ..., callbacks=[KaimeiCallback()])

``kaimei.autolog()`` adds it to every ``Trainer``. The trainer's logs map to Kaimei's keys: ``loss`` →
``train/loss``, ``learning_rate`` → ``opt/lr``, ``grad_norm`` → ``opt/grad_norm``, ``epoch`` → ``axis/epoch``,
``eval_*`` → ``eval/*``, ``test_*`` → ``test/*``; the end-of-training figures (``train_runtime``, ``total_flos``,
the average ``train_loss``) go to the summary. The training arguments and model config become the run's config
(tokens masked), the model its module tree, the trainer's ``max_steps`` the run's expected length (unless you gave
one). A stop asked for in the dashboard sets ``should_training_stop``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from .._util import json_safe
from . import Patches, end_run, ensure_run, numeric, participate

_patches = Patches()
_built: Dict[str, Any] = {}
DRIVER = "transformers"
_RENAMED = {"loss": "train/loss", "learning_rate": "opt/lr", "grad_norm": "opt/grad_norm", "epoch": "axis/epoch"}
_SUMMARY = {
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "total_flos",
    "train_loss",
}


def map_logs(logs: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Trainer log keys → ``{"series": {...}, "summary": {...}}``."""
    series: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for key, value in logs.items():
        if not numeric(value):
            continue
        if key in _SUMMARY:
            summary[key] = value
        elif key in _RENAMED:
            series[_RENAMED[key]] = value
        elif key.startswith("eval_"):
            series["eval/" + key[len("eval_") :]] = value
        elif key.startswith("test_"):
            series["test/" + key[len("test_") :]] = value
        elif "/" in key:
            series[key] = value
        else:
            series["train/" + key] = value
    return {"series": series, "summary": summary}


def callback_class() -> Any:
    if "callback" in _built:
        return _built["callback"]
    from transformers import TrainerCallback

    class KaimeiCallback(TrainerCallback):  # type: ignore[misc, valid-type]
        """Sends a Hugging Face ``Trainer``'s logs, evaluations and checkpoints to a Kaimei run."""

        def __init__(self, run: Any = None, **run_options: Any) -> None:
            self._run = run
            self._owned = False
            self._options = run_options
            #: On the other ranks: an engine taking part in a sharded model's captures (see adapters.participate).
            self._participant: Any = None

        def _ready(self, state: Any) -> Any:
            if not getattr(state, "is_world_process_zero", True):
                return None
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("transformers", **self._options)
            return self._run

        def on_train_begin(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is None:
                if model is not None and self._participant is None and not getattr(state, "is_world_process_zero", True):
                    # Rank 0 records, and a sharded model's captures all-reduce over every rank: this one takes part.
                    self._participant = participate(model, self._options)
                return control
            run._advance_step(int(state.global_step), driver=DRIVER)
            # The run's length: the trainer's own count of its optimizer steps (unless the run was given one).
            run._expect_steps(getattr(state, "max_steps", None) or 0)
            run._patch({"environment": {"framework": "transformers"}})
            try:
                run.config.update(json_safe(args.to_dict()))
            except Exception:  # noqa: BLE001
                pass
            config = getattr(model, "config", None)
            if config is not None and hasattr(config, "to_dict"):
                try:
                    run.config.update({"model_config": json_safe(config.to_dict())})
                except Exception:  # noqa: BLE001
                    pass
            if model is not None:
                run.watch(model)
            return control

        def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is None or not logs:
                return control
            mapped = map_logs(dict(logs))
            norm = mapped["series"].get("opt/grad_norm")
            if getattr(args, "fp16", False) and isinstance(norm, float) and not math.isfinite(norm):
                # fp16 trains through a GradScaler: an infinite or NaN norm is its overflow (the step is skipped and
                # the scale lowered), healthy mixed precision, not a non-finite gradient to report. As the PyTorch
                # adapter does for a plain loop (found end to end).
                del mapped["series"]["opt/grad_norm"]
            if mapped["series"]:
                run._log_internal(mapped["series"], step=int(state.global_step))
            if mapped["summary"]:
                run.summary.update(mapped["summary"])
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is None:
                return control
            run._advance_step(int(state.global_step), driver=DRIVER)
            if run._probes:
                run._probe_hook("step", kwargs.get("model"), int(state.global_step))
            if run.stop_requested:
                control.should_training_stop = True
            return control

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is not None and state.epoch is not None:
                epoch = float(state.epoch)
                run.event("epoch", step=int(state.global_step), epoch=int(epoch) if epoch.is_integer() else epoch)
                run._probe_hook("epoch", kwargs.get("model"), int(state.global_step))
                if run.stop_requested:
                    control.should_training_stop = True
            return control

        def on_evaluate(self, args: Any, state: Any, control: Any, metrics: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is not None and metrics:
                run.event("eval", step=int(state.global_step), metrics=json_safe(map_logs(metrics)["series"]))
            if run is not None:
                run._probe_hook("eval", kwargs.get("model"), int(state.global_step))
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            run = self._ready(state)
            if run is not None:
                run.event(
                    "checkpoint",
                    step=int(state.global_step),
                    label=f"checkpoint-{state.global_step}",
                    best=getattr(state, "best_model_checkpoint", None),
                )
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if self._participant is not None:
                self._participant.close()
                self._participant = None
            run = self._run
            if run is not None:
                run._release_driver(DRIVER)
                if self._owned:
                    end_run(run, True)
                    self._owned = False
                    self._run = None
            return control

    _built["callback"] = KaimeiCallback
    return KaimeiCallback


def enable(module: str) -> None:
    import transformers

    callback = callback_class()

    def make(original: Any) -> Any:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            try:
                handler = self.callback_handler
                if not any(isinstance(item, callback) for item in handler.callbacks):
                    self.add_callback(callback())
            except Exception:  # noqa: BLE001
                pass

        return __init__

    _patches.wrap(transformers.Trainer, "__init__", make)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name == "KaimeiCallback":
        return callback_class()
    raise AttributeError(name)


__all__ = ["callback_class", "disable", "enable", "map_logs"]
