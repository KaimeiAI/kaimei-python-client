"""Runs from CSV or JSON Lines: ``kaimei import csv PATH`` (``jsonl`` is the same importer).

The layout, for anything another tool can export:

**One file is one run** (named after the file). Its rows are either

- *wide*: a row per step. ``step`` (or ``_step``, ``global_step``, ``iteration``, ``iter``; without one, the row's
  position) and optionally a time (``time``, ``timestamp``, ``_timestamp``, ``wall_time``: epoch seconds, epoch
  milliseconds or ISO-8601); every other numeric column is a series. JSON Lines rows may nest
  (``{"train": {"loss": 0.3}}`` is ``train/loss``); or
- *long*: a point per row, with columns ``key`` (or ``metric``, ``name``, ``attribute``, ``path``), ``value``, and
  optionally ``step`` and a time. A ``run`` column (or ``run_id``, ``experiment``, ``sys/id``) splits one long file
  into several runs.

**A folder is several runs**:

- ``runs.csv`` or ``runs.jsonl`` (optional): a row per run. ``id`` (or ``run``, ``run_id``, ``sys/id``), ``name``,
  ``project``, ``group``, ``job_type``, ``tags`` (a JSON list, or ``;``-separated), ``notes``, ``status``
  (finished, failed, crashed, stopped), ``started_at``, ``ended_at``, ``config`` and ``summary`` (JSON objects).
  Any other column, or ``config.<name>`` and ``summary.<name>`` columns, go in the config and summary.
- ``metrics.csv`` / ``metrics.jsonl``: long, with a ``run`` column; and/or one ``<run id>.csv`` / ``.jsonl`` per run
  (wide or long).
- ``events.jsonl`` (optional): ``{"run", "kind", "step", "time", "payload"}`` lines (``kind`` as in Kaimei: epoch,
  eval, checkpoint, note, ...).

Points keep their own times; a point with none takes its run's ``started_at``.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .._util import files_inside
from . import Event, Importer, Item, Point, SourceRun, epoch_ms, flatten, number

STEP_COLUMNS = ("step", "_step", "global_step", "iteration", "iter", "trainer/global_step")
TIME_COLUMNS = ("time", "timestamp", "_timestamp", "wall_time", "absolute_time", "time_ms")
KEY_COLUMNS = ("key", "metric", "name", "attribute", "path", "series")
RUN_COLUMNS = ("run", "run_id", "experiment", "sys/id", "id")
SKIP_COLUMNS = {"epoch_time", "_runtime", "runtime", "relative_time"}
RUN_FIELDS = ("id", "name", "project", "group", "job_type", "tags", "notes", "status", "started_at", "ended_at", "config", "summary")


def read_rows(path: Path) -> Iterator[Dict[str, Any]]:
    """Rows of a CSV or JSON Lines file as dicts (CSV cells stay text; JSON keeps its types)."""
    if path.suffix.lower() in (".jsonl", ".ndjson", ".json"):
        with open(path, encoding="utf-8") as handle:
            if path.suffix.lower() == ".json":
                loaded = json.load(handle)
                for row in loaded if isinstance(loaded, list) else [loaded]:
                    if isinstance(row, dict):
                        yield row
                return
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
        return
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            yield {k: v for k, v in row.items() if k is not None}


def _first(row: Dict[str, Any], names: Sequence[str]) -> Tuple[Optional[str], Any]:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return name, row[name]
    return None, None


def is_long(columns: Iterable[str]) -> bool:
    names = set(columns)
    return "value" in names and any(name in names for name in KEY_COLUMNS)


def wide_points(rows: Iterable[Dict[str, Any]], fallback_time: Optional[int] = None) -> Iterator[Point]:
    for index, row in enumerate(rows):
        flat = flatten(row) if any(isinstance(v, dict) for v in row.values()) else row
        step_name, step_value = _first(flat, STEP_COLUMNS)
        step = number(step_value)
        at = int(step) if step is not None else index
        time_name, time_value = _first(flat, TIME_COLUMNS)
        when = epoch_ms(time_value) if time_name else fallback_time
        for key, value in flat.items():
            if key in (step_name, time_name) or key in SKIP_COLUMNS or key in RUN_COLUMNS or str(key).startswith("_"):
                continue
            found = number(value)
            if found is not None:
                yield Point(str(key), at, found, when)


def long_points(rows: Iterable[Dict[str, Any]], fallback_time: Optional[int] = None) -> Iterator[Point]:
    counters: Dict[str, int] = {}
    for row in rows:
        _name, key = _first(row, KEY_COLUMNS)
        value = number(row.get("value"))
        if key is None or value is None:
            continue
        key = str(key)
        step = number(_first(row, STEP_COLUMNS)[1])
        if step is None:
            step = counters.get(key, 0)
        counters[key] = int(step) + 1
        time_name, time_value = _first(row, TIME_COLUMNS)
        yield Point(key, int(step), value, epoch_ms(time_value) if time_name else fallback_time)


def file_points(path: Path, fallback_time: Optional[int] = None) -> Iterator[Point]:
    rows = read_rows(path)
    first = next(rows, None)
    if first is None:
        return
    chained = _chain(first, rows)
    yield from (long_points(chained, fallback_time) if is_long(first) else wide_points(chained, fallback_time))


def _chain(first: Dict[str, Any], rest: Iterator[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    yield first
    yield from rest


def _json_or_text(value: Any, text: bool = False) -> Any:
    """A cell's value: JSON objects and lists parsed; with ``text`` (a CSV cell), numbers and booleans too."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    if text and isinstance(value, str):
        stripped = value.strip()
        if stripped in ("True", "true", "False", "false"):
            return stripped.lower() == "true"
        for kind in (int, float):
            try:
                return kind(stripped)
            except ValueError:
                continue
    return value


def run_fields(row: Dict[str, Any], text: bool = False) -> Dict[str, Any]:
    """A ``runs.*`` row as :class:`SourceRun` fields (``text``: the row is CSV, whose cells are all text)."""
    _name, run_id = _first(row, ("id", "run", "run_id", "sys/id"))
    config: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    given_config = _json_or_text(row.get("config"))
    if isinstance(given_config, dict):
        config.update(given_config)
    given_summary = _json_or_text(row.get("summary"))
    if isinstance(given_summary, dict):
        summary.update(given_summary)
    for key, value in row.items():
        if key in RUN_FIELDS or key in ("run", "run_id", "sys/id") or value in (None, ""):
            continue
        if key.startswith("config."):
            config[key[len("config.") :]] = _json_or_text(value, text)
        elif key.startswith("summary."):
            summary[key[len("summary.") :]] = _json_or_text(value, text)
        else:
            config[key] = _json_or_text(value, text)
    tags = _json_or_text(row.get("tags"))
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(";") if t.strip()]
    status = str(row.get("status") or "finished").lower()
    return {
        "id": str(run_id) if run_id is not None else None,
        "name": row.get("name") or None,
        "project": row.get("project") or None,
        "group": row.get("group") or None,
        "job_type": row.get("job_type") or None,
        "tags": list(tags or []),
        "notes": row.get("notes") or None,
        "status": status if status in ("finished", "failed", "crashed", "stopped") else "finished",
        "started_at": epoch_ms(row.get("started_at")),
        "ended_at": epoch_ms(row.get("ended_at")),
        "config": config,
        "summary": summary,
    }


def _times(points: Iterable[Point]) -> Tuple[Optional[int], Optional[int]]:
    times = [p.time for p in points if p.time is not None]
    return (min(times), max(times)) if times else (None, None)


class FilesImporter(Importer):
    """CSV and JSON Lines in the layout above."""

    tool = "csv"

    def __init__(self, path: str, *, project: Optional[str] = None, tool: Optional[str] = None, **_ignored: Any) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} doesn't exist.")
        super().__init__(os.path.normcase(str(self.path)))
        self.project = project
        if tool:
            self.tool = tool

    def runs(self) -> Iterator[SourceRun]:
        if self.path.is_file():
            yield from self._from_file(self.path)
            return
        yield from self._from_folder(self.path)

    def _from_file(self, path: Path) -> Iterator[SourceRun]:
        first = next(read_rows(path), None)
        if first is None:
            return
        _name, _value = _first(first, RUN_COLUMNS)
        if is_long(first) and _name is not None:
            for run_id in self._run_ids(path, _name):
                yield self._source({"id": run_id}, lambda r=run_id, n=_name: self._long_for(path, n, r))
            return
        yield self._source({"id": path.stem, "name": path.stem}, lambda: file_points(path))

    def _run_ids(self, path: Path, column: str) -> List[str]:
        seen: Dict[str, None] = {}
        for row in read_rows(path):
            value = row.get(column)
            if value not in (None, ""):
                seen[str(value)] = None
        return list(seen)

    def _long_for(self, path: Path, column: str, run_id: str) -> Iterator[Point]:
        return long_points(row for row in read_rows(path) if str(row.get(column)) == run_id)

    def _source(self, fields: Dict[str, Any], points: Any, events: Sequence[Event] = ()) -> SourceRun:
        fields = {k: v for k, v in fields.items() if v is not None}
        run_id = str(fields.pop("id"))
        started = fields.pop("started_at", None)
        ended = fields.pop("ended_at", None)

        def items() -> Iterator[Item]:
            for point in points():
                if point.time is None and started is not None:
                    point.time = started
                yield point
            yield from events

        return SourceRun(
            tool=self.tool,
            id=run_id,
            name=fields.pop("name", None) or run_id,
            project=fields.pop("project", None) or self.project,
            started_at=started,
            ended_at=ended,
            items=items,
            **fields,
        )

    def _from_folder(self, folder: Path) -> Iterator[SourceRun]:
        # Files of the folder itself, and links that stay inside it: a link out of it is never read.
        found = dict(files_inside(folder, folder, recursive=False))
        described: Dict[str, Dict[str, Any]] = {}
        for name in ("runs.jsonl", "runs.csv", "runs.json"):
            if name in found:
                for row in read_rows(found[name]):
                    fields = run_fields(row, text=name.endswith(".csv"))
                    if fields["id"]:
                        described[fields["id"]] = fields
        events: Dict[str, List[Event]] = {}
        if "events.jsonl" in found:
            for row in read_rows(found["events.jsonl"]):
                run_id = str(_first(row, RUN_COLUMNS)[1])
                payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
                step = number(row.get("step"))
                events.setdefault(run_id, []).append(
                    Event(str(row.get("kind") or "custom"), int(step or 0), dict(payload or {}), epoch_ms(row.get("time")))
                )
        shared = [found[n] for n in ("metrics.jsonl", "metrics.csv") if n in found]
        per_run = {
            os.path.splitext(name)[0]: path
            for name, path in sorted(found.items())
            if os.path.splitext(name)[1].lower() in (".csv", ".jsonl")
            and os.path.splitext(name)[0] not in ("runs", "metrics", "events")
        }
        ids = list(dict.fromkeys([*described, *per_run]))
        for path in shared:
            first = next(read_rows(path), None)
            column = _first(first or {}, RUN_COLUMNS)[0]
            if column:
                ids.extend(i for i in self._run_ids(path, column) if i not in ids)
        for run_id in ids:
            fields = dict(described.get(run_id) or {"id": run_id})

            def points(run_id: str = run_id) -> Iterator[Point]:
                for path in shared:
                    first = next(read_rows(path), None)
                    column = _first(first or {}, RUN_COLUMNS)[0]
                    if column:
                        yield from long_points(row for row in read_rows(path) if str(row.get(column)) == run_id)
                if run_id in per_run:
                    yield from file_points(per_run[run_id])

            yield self._source(fields, points, events.get(run_id, ()))


__all__ = ["FilesImporter", "file_points", "long_points", "read_rows", "run_fields", "wide_points"]
