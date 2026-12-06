"""Aim runs: ``kaimei import aim ./path/to/repo`` (the folder holding ``.aim``; ``aim`` installed).

Each run brings its name, experiment (the project unless ``--project`` says otherwise), hyperparameters (config),
tags, start and end, and every metric point with its step and time. A metric's context names its series: ``loss``
with ``{"subset": "train"}`` is ``train/loss``, other contexts add their values in key order. Aim's
``__system__`` metrics land under Kaimei's ``system/`` names.
"""

from __future__ import annotations

import functools
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .._util import json_safe
from . import Importer, Item, Point, SourceRun, epoch_ms, number, system_key


def metric_key(name: str, context: Dict[str, Any]) -> str:
    if name.startswith("__system__"):
        return system_key(name[len("__system__") :].lstrip("_:"))
    parts: List[str] = []
    subset = context.get("subset")
    if subset is not None:
        parts.append(str(subset))
    parts.extend(str(context[k]) for k in sorted(context) if k != "subset")
    return "/".join([*parts, name]) if parts else name


def _series(metric: Any) -> Tuple[Sequence[Any], Sequence[Any], Sequence[Any]]:
    """``(steps, values, timestamps)`` of an Aim metric, across Aim versions."""
    data = getattr(metric, "data", None)
    stamps: Sequence[Any]
    if data is not None and hasattr(data, "items_list"):
        steps, rest = data.items_list()
        values = rest[0] if isinstance(rest, (list, tuple)) and rest else rest
        stamps = rest[2] if isinstance(rest, (list, tuple)) and len(rest) > 2 else [None] * len(steps)
        return list(steps), list(values), list(stamps)
    steps, values = metric.values.sparse_numpy()
    stamps = [None] * len(steps)
    if hasattr(metric, "timestamps"):
        try:
            stamps = metric.timestamps.values_numpy()
        except Exception:  # noqa: BLE001
            pass
    return list(steps), list(values), list(stamps)


class AimImporter(Importer):
    """An Aim repository through ``aim.Repo``."""

    tool = "aim"

    def __init__(self, path: str, *, project: Optional[str] = None, repo: Any = None, **_ignored: Any) -> None:
        super().__init__(os.path.normcase(os.path.abspath(os.path.expanduser(path))))
        self.path = path
        self.project = project
        self._repo = repo

    def repo(self) -> Any:
        if self._repo is None:
            try:
                from aim import Repo
            except ImportError as exc:
                raise RuntimeError("Importing from Aim needs the aim package: pip install aim") from exc
            self._repo = Repo(self.path)
        return self._repo

    def runs(self) -> Iterator[SourceRun]:
        for run in self.repo().iter_runs():
            yield self._source(run)

    def _source(self, run: Any) -> SourceRun:
        try:
            hparams = dict(run["hparams"] or {})
        except Exception:  # noqa: BLE001
            hparams = {}
        tags = [getattr(t, "name", t) for t in (getattr(getattr(run, "props", None), "tags", None) or getattr(run, "tags", None) or [])]
        active = bool(getattr(run, "active", False))
        return SourceRun(
            tool=self.tool,
            id=str(run.hash),
            name=getattr(run, "name", None) or str(run.hash),
            project=self.project or getattr(run, "experiment", None) or "aim",
            config=json_safe(hparams),
            tags=[str(t) for t in tags],
            notes=getattr(run, "description", None) or None,
            status="stopped" if active else "finished",
            started_at=epoch_ms(getattr(run, "creation_time", None)),
            ended_at=epoch_ms(getattr(run, "end_time", None)),
            items=functools.partial(self._items, run),
            skip="still running in Aim (import it again when it ends)" if active else None,
        )

    def _items(self, run: Any) -> Iterator[Item]:
        for metric in run.metrics():
            context = metric.context.to_dict() if hasattr(metric.context, "to_dict") else dict(metric.context or {})
            key = metric_key(str(metric.name), context)
            steps, values, stamps = _series(metric)
            for step, value, stamp in zip(steps, values, stamps):
                found = number(value)
                if found is not None:
                    yield Point(key, int(step), found, epoch_ms(stamp))


__all__ = ["AimImporter", "metric_key"]
