"""Hugging Face Accelerate: ``KaimeiTracker``, a ``GeneralTracker`` for ``Accelerator(log_with=...)``.

::

    from kaimei.train.adapters.accelerate import KaimeiTracker

    accelerator = Accelerator(log_with=KaimeiTracker(project="credit-risk"))
    accelerator.init_trackers("credit-risk", config={"lr": 3e-4})   # the config
    accelerator.log({"train/loss": loss}, step=step)                # every value
    accelerator.end_training()                                      # finishes the run it started

With ``kaimei.autolog()`` and a run open, ``Accelerator.log`` and ``init_trackers`` also reach it when no Kaimei tracker
was given.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .._util import json_safe
from . import Patches, end_run, ensure_run, numeric

_patches = Patches()
_built: Dict[str, Any] = {}


def tracker_class() -> Any:
    if "tracker" in _built:
        return _built["tracker"]
    from accelerate.tracking import GeneralTracker

    class KaimeiTracker(GeneralTracker):  # type: ignore[misc, valid-type]
        """Everything sent to the tracker goes to a Kaimei run (the open one, or one it starts)."""

        name = "kaimei"
        requires_logging_directory = False
        main_process_only = True

        def __init__(self, project: Optional[str] = None, *, run: Any = None, **run_options: Any) -> None:
            super().__init__()
            self._run = run
            self._owned = False
            self._options = dict(run_options, project=project) if project is not None else dict(run_options)

        @property
        def tracker(self) -> Any:
            if self._run is None or self._run.finished:
                self._run, self._owned = ensure_run("accelerate", **self._options)
            return self._run

        def store_init_configuration(self, values: Dict[str, Any]) -> None:
            run = self.tracker
            if run is not None:
                run.config.update(json_safe(dict(values or {})))

        def log(self, values: Dict[str, Any], step: Optional[int] = None, **kwargs: Any) -> None:
            run = self.tracker
            if run is None:
                return
            run.log({k: v for k, v in values.items() if numeric(v) or isinstance(v, str)}, step=step)

        def finish(self) -> None:
            if self._owned and self._run is not None:
                end_run(self._run, True)
                self._owned = False

    _built["tracker"] = KaimeiTracker
    return KaimeiTracker


def enable(module: str) -> None:
    from accelerate import Accelerator

    tracker = tracker_class()

    def has_ours(accelerator: Any) -> bool:
        return any(isinstance(item, tracker) for item in getattr(accelerator, "trackers", None) or [])

    def make_log(original: Any) -> Any:
        def log(self: Any, values: Dict[str, Any], step: Optional[int] = None, log_kwargs: Any = None) -> Any:
            result = original(self, values, step=step, log_kwargs=log_kwargs or {})
            try:
                from ..run import current_run

                run = current_run()
                if run is not None and not has_ours(self) and getattr(self, "is_main_process", True):
                    run.log({k: v for k, v in (values or {}).items() if numeric(v)}, step=step)
            except Exception:  # noqa: BLE001
                pass
            return result

        return log

    def make_init(original: Any) -> Any:
        def init_trackers(self: Any, project_name: str, config: Any = None, init_kwargs: Any = None) -> Any:
            result = original(self, project_name, config=config, init_kwargs=init_kwargs or {})
            try:
                from ..run import current_run

                run = current_run()
                if run is not None and config and not has_ours(self):
                    run.config.update(json_safe(dict(config)))
            except Exception:  # noqa: BLE001
                pass
            return result

        return init_trackers

    _patches.wrap(Accelerator, "log", make_log)
    _patches.wrap(Accelerator, "init_trackers", make_init)


def disable() -> None:
    _patches.restore()


def __getattr__(name: str) -> Any:
    if name == "KaimeiTracker":
        return tracker_class()
    raise AttributeError(name)


__all__ = ["disable", "enable", "tracker_class"]
