"""ClearML tasks: ``kaimei import clearml PROJECT`` (``clearml`` installed and configured, as for ``clearml-init``).

Each task brings its parameters (config, as ``Section/name``), tags, comment, status, start and end, and every
reported scalar (``title/series``, or ``title`` when the two are the same) at its iteration; ClearML's
``:monitor:`` hardware graphs land under Kaimei's ``system/`` names. ClearML keeps no time per scalar point, so
points take the task's start time. Its artifacts are listed (names, sizes, URLs), not copied.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, Iterator, List, Optional

from .._util import log
from . import File, Importer, Item, Pace, Point, SourceRun, dumps, epoch_ms, number, system_key

STATUS = {"completed": "finished", "closed": "finished", "published": "finished", "failed": "failed", "stopped": "stopped"}


def _scalar_key(title: str, series: str) -> str:
    if title.startswith(":monitor:"):
        return system_key(series.replace(" ", "_").replace("%", "percent"))
    return title if series in (title, "") else f"{title}/{series}"


class ClearMLImporter(Importer):
    """A ClearML project through ``clearml.Task``."""

    tool = "clearml"

    def __init__(self, project: str, *, task_class: Any = None, rate: Optional[float] = 5.0, include_running: bool = False, **_ignored: Any) -> None:
        super().__init__(project)
        self.project = project
        self.pace = Pace(rate)
        self.include_running = include_running
        self._tasks = task_class

    def task_class(self) -> Any:
        if self._tasks is None:
            try:
                from clearml import Task
            except ImportError as exc:
                raise RuntimeError("Importing from ClearML needs the clearml package: pip install clearml") from exc
            self._tasks = Task
        return self._tasks

    def runs(self) -> Iterator[SourceRun]:
        for task in self.pace.call(self.task_class().get_tasks, project_name=self.project) or []:
            yield self._source(task)

    def _source(self, task: Any) -> SourceRun:
        raw_status = str(self.pace.call(task.get_status) if hasattr(task, "get_status") else getattr(task, "status", "completed")).lower()
        status = STATUS.get(raw_status, "finished")
        data = getattr(task, "data", None)
        params: Dict[str, Any] = {}
        try:
            for key, value in dict(self.pace.call(task.get_parameters) or {}).items():
                found = number(value) if isinstance(value, str) and value.strip() else None
                params[str(key)] = found if found is not None else value
        except Exception as exc:  # noqa: BLE001
            log.debug("Kaimei: reading ClearML parameters failed: %s", exc)
        started = epoch_ms(getattr(data, "started", None))
        running = raw_status in ("in_progress", "queued", "created")
        tags = list(getattr(data, "tags", None) or (task.get_tags() if hasattr(task, "get_tags") else []) or [])
        return SourceRun(
            tool=self.tool,
            id=str(task.id),
            name=getattr(task, "name", None) or str(task.id),
            project=self.project,
            url=_url(task),
            config=params,
            tags=[str(t) for t in tags],
            notes=getattr(task, "comment", None) or getattr(data, "comment", None) or None,
            status="stopped" if running else status,
            started_at=started,
            ended_at=epoch_ms(getattr(data, "completed", None)) or epoch_ms(getattr(data, "last_update", None)),
            items=functools.partial(self._items, task, started),
            skip="still running in ClearML (import it again when it ends, or pass --include-running)" if running and not self.include_running else None,
        )

    def _items(self, task: Any, started: Optional[int]) -> Iterator[Item]:
        try:
            scalars = self.pace.call(task.get_reported_scalars, max_samples=0, x_axis="iter")
        except TypeError:
            scalars = self.pace.call(task.get_reported_scalars)
        for title, by_series in dict(scalars or {}).items():
            for series, points in dict(by_series or {}).items():
                key = _scalar_key(str(title), str(series))
                for x, y in zip(points.get("x") or [], points.get("y") or []):
                    value = number(y)
                    step = number(x)
                    if value is not None:
                        yield Point(key, int(step) if step is not None else 0, value, started)
        listed: List[Dict[str, Any]] = []
        for name, artifact in dict(getattr(task, "artifacts", None) or {}).items():
            listed.append({"name": name, "size": getattr(artifact, "size", None), "url": getattr(artifact, "url", None), "type": getattr(artifact, "type", None)})
        if listed:
            yield File("clearml-artifacts.json", kind="other", key="imported/files", content=dumps(listed), content_type="application/json")


def _url(task: Any) -> Optional[str]:
    try:
        return str(task.get_output_log_web_page())
    except Exception:  # noqa: BLE001
        return None


__all__ = ["ClearMLImporter"]
