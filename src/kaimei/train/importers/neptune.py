"""Neptune runs, from the exports customers took before Neptune's hosted service closed in March 2026:
``kaimei import neptune ./neptune-export``.

Two layouts are read (CSV or JSON Lines for the series):

1. **A folder per run** (``<export>/<project>/<run id>/`` or ``<export>/<run id>/``), as written by fetching a run's
   fields and each series' values (``run.fetch()`` and ``run[path].fetch_values()``):

   - ``run.json`` (or ``fields.json`` / ``metadata.json``): the run's fields, nested (``{"sys": {"id": ...}}``) or
     flat (``{"sys/id": ...}``). ``sys/id``, ``sys/name``, ``sys/creation_time``, ``sys/ping_time`` (or
     ``sys/modification_time``), ``sys/tags``, ``sys/description`` and ``sys/failed`` describe the run;
     ``source_code/*`` becomes its environment; every other single value is config.
   - ``series/<field path>.csv`` (or ``.jsonl``): one series each, with columns ``step``, ``value`` and
     ``timestamp`` (epoch seconds or milliseconds, or ISO-8601). ``series/train/loss.csv`` is ``train/loss``.
     ``monitoring/<id>/cpu``, ``memory`` and ``gpu_<i>``... become Kaimei's ``system/`` series.

2. **Tables** (what ``neptune_query`` / ``neptune-fetcher`` return, saved as CSV in long form): ``metrics.csv`` with
   columns ``experiment`` (or ``run``, ``sys/id``), ``attribute`` (or ``path``), ``step``, ``value`` and
   ``absolute_time`` (or ``timestamp``), and optionally ``runs.csv`` with a row of fields per run (``sys/id``,
   ``sys/name``, ``sys/creation_time``, ..., every other column config).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .._util import files_inside, inside
from . import Importer, Item, Point, SourceRun, epoch_ms, flatten, number, system_key
from .files import KEY_COLUMNS, RUN_COLUMNS, _first, _json_or_text, long_points, read_rows

FIELD_FILES = ("run.json", "fields.json", "metadata.json")
SERIES_SUFFIXES = (".csv", ".jsonl")


def _series_key(path: str) -> str:
    key = path
    match = re.match(r"^monitoring/[^/]+/(.+)$", key)
    if match:
        rest = match.group(1)
        gpu = re.match(r"^gpu_(\d+)(?:_(memory))?$", rest)
        if gpu:
            return f"system/gpu{gpu.group(1)}/{'memory_percent' if gpu.group(2) else 'util'}"
        return system_key(rest)
    return key


def _series_points(path: Path, key: str) -> Iterator[Point]:
    for index, row in enumerate(read_rows(path)):
        value = number(row.get("value"))
        if value is None:
            continue
        step = number(row.get("step"))
        when = epoch_ms(row.get("timestamp") if row.get("timestamp") not in (None, "") else row.get("absolute_time"))
        yield Point(key, int(step) if step is not None else index, value, when)


def describe(fields: Dict[str, Any], fallback_id: str) -> Dict[str, Any]:
    """Neptune's fields as SourceRun fields."""
    flat = flatten(fields)
    tags = flat.get("sys/tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in re.split(r"[;,]", tags) if t.strip()]
    failed = flat.get("sys/failed")
    config: Dict[str, Any] = {}
    environment: Dict[str, Any] = {}
    for key, value in flat.items():
        if key.startswith(("sys/", "monitoring/")) or isinstance(value, (list, dict)) and key != "sys/tags":
            continue
        if key.startswith("source_code/"):
            environment[key[len("source_code/") :]] = value
        else:
            config[key] = value
    return {
        "id": str(flat.get("sys/id") or flat.get("sys/custom_run_id") or fallback_id),
        "name": flat.get("sys/name") or None,
        "notes": flat.get("sys/description") or None,
        "tags": [str(t) for t in tags],
        "status": "failed" if failed in (True, "True", "true", 1) else "finished",
        "started_at": epoch_ms(flat.get("sys/creation_time")),
        "ended_at": epoch_ms(flat.get("sys/ping_time") or flat.get("sys/modification_time")),
        "config": config,
        "environment": environment,
    }


class NeptuneImporter(Importer):
    """A Neptune export in either layout above."""

    tool = "neptune"

    def __init__(self, path: str, *, project: Optional[str] = None, **_ignored: Any) -> None:
        self.root = Path(path).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} doesn't exist.")
        super().__init__(os.path.normcase(str(self.root)))
        self.project = project

    def runs(self) -> Iterator[SourceRun]:
        # Files inside the export only: a link out of it is never read (see kaimei.train._util.inside).
        listed = files_inside(self.root, self.root) if self.root.is_dir() else []
        folders = sorted({(self.root / name).parent for name, _path in listed if name.rsplit("/", 1)[-1] in FIELD_FILES})
        if folders:
            for folder in folders:
                yield self._folder_run(folder)
            return
        yield from self._table_runs()

    def _folder_run(self, folder: Path) -> SourceRun:
        fields: Dict[str, Any] = {}
        for name in FIELD_FILES:
            found = inside(self.root, folder / name)
            if found is not None and found.is_file():
                fields = json.loads(found.read_text(encoding="utf-8"))
                break
        described = describe(fields, folder.name)
        project = self.project or (folder.parent.name if folder.parent != self.root.parent and folder.parent != self.root else None)
        series = inside(self.root, folder / "series")
        series_root = folder / "series" if series is not None and series.is_dir() else folder

        def items() -> Iterator[Item]:
            for name, path in files_inside(self.root, series_root):
                stem, suffix = os.path.splitext(name)
                if suffix.lower() in SERIES_SUFFIXES and name.rsplit("/", 1)[-1] not in FIELD_FILES:
                    yield from _series_points(path, _series_key(stem))

        return SourceRun(tool=self.tool, project=project or self.root.name, items=items, **described)

    def _table_runs(self) -> Iterator[SourceRun]:
        tables = [self.root] if self.root.is_file() else [
            path
            for name, path in files_inside(self.root, self.root, recursive=False)
            if os.path.splitext(name)[1].lower() in SERIES_SUFFIXES and not name.startswith("runs")
        ]
        described: Dict[str, Dict[str, Any]] = {}
        for name in ("runs.csv", "runs.jsonl", "runs.json"):
            folder = self.root if self.root.is_dir() else self.root.parent
            found = inside(folder, folder / name)
            if found is not None and found.is_file():
                for row in read_rows(found):
                    cells = {k: _json_or_text(v, text=name.endswith(".csv")) for k, v in row.items() if v not in (None, "")}
                    fields = describe(cells, str(_first(row, RUN_COLUMNS)[1]))
                    described[fields["id"]] = fields
        seen: Dict[str, List[Path]] = {}
        for table in tables:
            first: Dict[str, Any] = next(read_rows(table), {})
            column = _first(first, RUN_COLUMNS)[0]
            if column is None or not any(name in first for name in KEY_COLUMNS):
                continue
            for row in read_rows(table):
                run_id = str(row.get(column))
                if table not in seen.setdefault(run_id, []):
                    seen[run_id].append(table)
        for run_id in list(dict.fromkeys([*described, *seen])):
            fields = dict(described.get(run_id) or describe({}, run_id))

            def items(run_id: str = run_id) -> Iterator[Item]:
                for table in seen.get(run_id, []):
                    column = str(_first(next(read_rows(table), {}), RUN_COLUMNS)[0])
                    for point in long_points(row for row in read_rows(table) if str(row.get(column)) == run_id):
                        point.key = _series_key(point.key)
                        yield point

            yield SourceRun(tool=self.tool, project=self.project or self.root.stem, items=items, **fields)


__all__ = ["NeptuneImporter", "describe"]
