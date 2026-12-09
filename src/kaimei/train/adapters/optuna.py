"""Optuna: one run per trial, grouped by study.

With ``kaimei.autolog()``, ``Study.optimize`` runs each trial inside a run of its own (name ``trial-<n>``, group the
study's name, job type ``trial``), current for that trial's thread, so whatever the objective logs or trains goes
there. ``trial.report(value, step)`` logs ``objective`` (its goal is the study's direction); the trial's parameters
become the config, its value the summary; a pruned trial ends ``stopped``, a failed one ``failed``.

Without autolog, wrap the objective yourself: ``study.optimize(kaimei.train.adapters.optuna.track(objective))``.

To see the study as a Kaimei sweep, make one whose ``parameters`` are empty (Optuna chooses the values) and link the
trials to it: ``track(objective, sweep=kaimei.sweep({"method": "bayes", "metric": {"name": "value", "goal":
"minimize"}, "parameters": {}}))``, or ``kaimei.autolog(sweep=...)``. Each trial's values become its config, so the
sweep lists them with each trial's value.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from .._util import json_safe
from . import DEFAULTS, Patches

_patches = Patches()


def track(objective: Callable[[Any], Any], **run_options: Any) -> Callable[[Any], Any]:
    """``objective`` with each call made into a run of its own."""

    def tracked(trial: Any) -> Any:
        from ..run import Run, current_run, exit_info, thread_run

        study = getattr(trial, "study", None)
        parent = current_run()
        # autolog()'s options, but not those a trial's run sets itself (its name, group and job type).
        shared = (
            "project", "client", "api_key", "base_url", "dir", "sync", "environment", "code", "console", "detail", "sweep"
        )
        options: Dict[str, Any] = {key: value for key, value in DEFAULTS.items() if key in shared}
        options.update(run_options)
        options.setdefault("source", "autolog")
        options.setdefault("hardware", False)
        options.setdefault("quiet", True)
        if parent is not None:
            options.setdefault("parent_run_id", parent.id)
            options.setdefault("sync", parent.sync)
            uploader = getattr(parent, "_uploader", None)
            if uploader is not None:
                options.setdefault("client", uploader.client)
        project = options.pop("project", parent.project if parent is not None else None)
        group = getattr(study, "study_name", None)
        try:
            run = Run(
                project,
                name=f"trial-{trial.number}",
                group=group,
                job_type="trial",
                make_current=False,
                **options,
            )
        except Exception:  # noqa: BLE001 - tracking must never stop the study
            return objective(trial)
        try:
            directions = getattr(study, "directions", None) or []
            if len(directions) == 1:
                run.define("objective", goal="max" if "MAXIMIZE" in str(directions[0]).upper() else "min")
        except Exception:  # noqa: BLE001
            pass
        try:
            with thread_run(run):
                value = objective(trial)
        except BaseException as exc:
            run.config.update(json_safe(dict(trial.params)))
            pruned = type(exc).__name__ == "TrialPruned"
            if pruned:
                run.finish("stopped", wait=False)
            else:
                run.finish("failed", wait=False, _exit=exit_info(type(exc), exc, exc.__traceback__))
            raise
        run.config.update(json_safe(dict(trial.params)))
        if isinstance(value, (int, float)):
            run.summary.update({"value": float(value)})
        elif isinstance(value, (list, tuple)):
            run.summary.update({"values": json_safe(list(value))})
        run.finish(wait=False)
        return value

    return tracked


def enable(module: str) -> None:
    import optuna

    def make_optimize(original: Any) -> Any:
        def optimize(self: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
            return original(self, track(func), *args, **kwargs)

        return optimize

    def make_report(original: Any) -> Any:
        def report(self: Any, value: Any, step: Any) -> Any:
            result = original(self, value, step)
            try:
                from ..run import current_run

                run = current_run()
                if run is not None and not run.finished:
                    run._log_internal({"objective": float(value)}, step=int(step))
                    run._advance_step(max(run.step, int(step) + 1))
            except Exception:  # noqa: BLE001
                pass
            return result

        return report

    _patches.wrap(optuna.study.Study, "optimize", make_optimize)
    _patches.wrap(optuna.trial.Trial, "report", make_report)


def disable() -> None:
    _patches.restore()


__all__ = ["disable", "enable", "track"]
