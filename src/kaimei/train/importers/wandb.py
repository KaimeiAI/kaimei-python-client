"""W&B runs: ``kaimei import wandb ENTITY/PROJECT`` (or ``ENTITY/PROJECT/RUN_ID`` for one run).

Read through W&B's public API (``wandb.Api``) with your own W&B key (``WANDB_API_KEY``, ``wandb login``, or
``--source-key``); Kaimei's servers never see it. Each run brings its config, summary, tags, notes, group and job
type, its full, unsampled history (``scan_history``: every logged number at its own step and time; W&B histograms
become distributions), its system metrics (under Kaimei's ``system/`` names, at the step the run was at), and the
list of its files and logged artifacts (names, sizes and digests; the files themselves stay in W&B). Requests are
paced (``--rate``, 10 a second by default) and W&B's rate limits are waited out.
"""

from __future__ import annotations

import bisect
import functools
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .._util import json_safe, log
from . import (
    Distribution,
    File,
    Importer,
    Item,
    Pace,
    Point,
    SourceRun,
    dumps,
    epoch_ms,
    flatten,
    number,
    system_key,
)
from .tensorboard import buckets_distribution

STATES = {"finished": "finished", "failed": "failed", "crashed": "crashed", "killed": "stopped", "running": "running", "preempted": "stopped"}
SYSTEM_SAMPLES = 100_000


def _config(raw: Any) -> Dict[str, Any]:
    """W&B's config, with its ``{"value": ..., "desc": ...}`` wrappers and internal keys removed."""
    out: Dict[str, Any] = {}
    for key, value in dict(raw or {}).items():
        if str(key).startswith("_"):
            continue
        if isinstance(value, dict) and set(value) <= {"value", "desc"} and "value" in value:
            value = value["value"]
        out[str(key)] = value
    return out


def _raw_summary(run: Any) -> Dict[str, Any]:
    summary = getattr(run, "summary", None)
    raw = getattr(summary, "_json_dict", None)
    if raw is None:
        try:
            raw = dict(summary or {})
        except Exception:  # noqa: BLE001
            raw = {}
    return dict(raw)


def _summary(run: Any) -> Dict[str, Any]:
    return {k: v for k, v in _raw_summary(run).items() if not str(k).startswith("_")}


def _histogram(value: Dict[str, Any]) -> Optional[Tuple[List[float], Any]]:
    """W&B's ``{"_type": "histogram", "bins": [edges], "values": [counts]}`` as quantiles and a 64-bin histogram."""
    bins = value.get("bins") or []
    counts = value.get("values") or []
    if len(bins) == len(counts) + 1 and counts:
        return buckets_distribution([float(b) for b in bins[:-1]], [float(b) for b in bins[1:]], [float(c) for c in counts])
    if value.get("packedBins") and counts:
        packed = value["packedBins"]
        start, size = float(packed.get("min", 0.0)), float(packed.get("size", 1.0))
        edges = [start + size * i for i in range(len(counts) + 1)]
        return buckets_distribution(edges[:-1], edges[1:], [float(c) for c in counts])
    return None


class WandbImporter(Importer):
    """A W&B project (or one run) through ``wandb.Api``."""

    tool = "wandb"

    def __init__(
        self,
        path: str,
        *,
        api: Any = None,
        source_key: Optional[str] = None,
        rate: Optional[float] = 10.0,
        include_running: bool = False,
        filters: Optional[Dict[str, Any]] = None,
        page_size: int = 1000,
        **_ignored: Any,
    ) -> None:
        parts = [p for p in path.strip("/").split("/") if p]
        if len(parts) not in (2, 3):
            raise ValueError("A W&B source is ENTITY/PROJECT, or ENTITY/PROJECT/RUN_ID for one run.")
        super().__init__("/".join(parts[:2]))
        self.entity, self.project = parts[0], parts[1]
        self.only = parts[2] if len(parts) == 3 else None
        self.pace = Pace(rate)
        self.include_running = include_running
        self.filters = filters
        self.page_size = page_size
        self._api = api
        self._key = source_key or os.environ.get("WANDB_API_KEY")

    def api(self) -> Any:
        if self._api is None:
            from ...compat.wandb import _load_real

            real = _load_real()
            if real is None or not hasattr(real, "Api"):
                raise RuntimeError("Importing from W&B needs the wandb package: pip install wandb")
            options: Dict[str, Any] = {"timeout": 60}
            if self._key:
                options["api_key"] = self._key
            self._api = real.Api(**options)
        return self._api

    def runs(self) -> Iterator[SourceRun]:
        api = self.api()
        if self.only:
            found = [self.pace.call(api.run, f"{self.entity}/{self.project}/{self.only}")]
        else:
            found = self.pace.call(api.runs, f"{self.entity}/{self.project}", filters=self.filters, per_page=50)
        for run in found:
            yield self._source(run)

    def _source(self, run: Any) -> SourceRun:
        state = STATES.get(str(getattr(run, "state", "finished")).lower(), "finished")
        started = epoch_ms(getattr(run, "created_at", None))
        metadata = dict(getattr(run, "metadata", None) or {})
        environment: Dict[str, Any] = {}
        for key in ("os", "python", "host", "program", "codePath", "gpu", "gpu_count", "cpu_count", "executable", "args"):
            if metadata.get(key) is not None:
                environment[key] = json_safe(metadata[key])
        git = metadata.get("git") or {}
        if git:
            environment["git"] = {"commit": git.get("commit"), "remote": git.get("remote")}
        runtime = number(_raw_summary(run).get("_runtime"))
        ended = epoch_ms(getattr(run, "heartbeat_at", None)) or ((started + int(runtime * 1000)) if started and runtime else None)
        skip = None
        if state == "running" and not self.include_running:
            skip = "still running in W&B (import it again when it ends, or pass --include-running)"
        return SourceRun(
            tool=self.tool,
            id=str(run.id),
            name=getattr(run, "name", None) or str(run.id),
            project=self.project,
            url=getattr(run, "url", None),
            config=_config(getattr(run, "config", None)),
            summary=_summary(run),
            tags=list(getattr(run, "tags", None) or []),
            notes=getattr(run, "notes", None) or None,
            group=getattr(run, "group", None) or None,
            job_type=getattr(run, "job_type", None) or None,
            status="stopped" if state == "running" else state,
            started_at=started,
            ended_at=ended,
            environment=environment,
            items=functools.partial(self._items, run),
            skip=skip,
        )

    def _items(self, run: Any) -> Iterator[Item]:
        steps: List[int] = []
        times: List[int] = []
        rows = self.pace.call(run.scan_history, page_size=self.page_size)
        for row in rows:
            step = int(number(row.get("_step")) or 0)
            when = epoch_ms(row.get("_timestamp"))
            if when is not None:
                steps.append(step)
                times.append(when)
            for key, value in flatten({k: v for k, v in row.items() if not str(k).startswith("_")}).items():
                if isinstance(value, dict):
                    if value.get("_type") == "histogram":
                        made = _histogram(value)
                        if made is not None:
                            yield Distribution(key, step, made[0], made[1], when)
                    continue
                found = number(value) if not isinstance(value, str) else None
                if found is not None:
                    yield Point(key, step, found, when)
        yield from self._system(run, steps, times)
        yield from self._files(run)

    def _system(self, run: Any, steps: List[int], times: List[int]) -> Iterator[Item]:
        try:
            rows = self.pace.call(run.history, stream="system", pandas=False, samples=SYSTEM_SAMPLES)
        except Exception as exc:  # noqa: BLE001 - a run without system metrics still imports
            log.debug("Kaimei: W&B system metrics of %s: %s", getattr(run, "id", "?"), exc)
            return
        order = sorted(zip(times, steps))
        moments = [t for t, _s in order]
        for row in rows or []:
            when = epoch_ms(row.get("_timestamp"))
            if when is None:
                continue
            index = bisect.bisect_right(moments, when) - 1
            step = order[index][1] if index >= 0 else 0
            for key, value in row.items():
                if str(key).startswith("_"):
                    continue
                found = number(value)
                if found is not None:
                    yield Point(system_key(str(key)), step, found, when)

    def _files(self, run: Any) -> Iterator[Item]:
        listed: List[Dict[str, Any]] = []
        try:
            for item in self.pace.call(run.files):
                listed.append(
                    {
                        "name": getattr(item, "name", None),
                        "size": getattr(item, "size", None),
                        "mimetype": getattr(item, "mimetype", None),
                        "updated_at": str(getattr(item, "updated_at", "") or "") or None,
                        "url": getattr(item, "url", None),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            log.debug("Kaimei: listing W&B files failed: %s", exc)
        artifacts: List[Dict[str, Any]] = []
        try:
            for artifact in self.pace.call(run.logged_artifacts):
                artifacts.append(
                    {
                        "name": getattr(artifact, "name", None),
                        "type": getattr(artifact, "type", None),
                        "version": getattr(artifact, "version", None),
                        "size": getattr(artifact, "size", None),
                        "digest": getattr(artifact, "digest", None),
                        "aliases": list(getattr(artifact, "aliases", None) or []),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            log.debug("Kaimei: listing W&B artifacts failed: %s", exc)
        if listed or artifacts:
            yield File("wandb-files.json", kind="other", key="imported/files", content=dumps({"files": listed, "artifacts": artifacts}), content_type="application/json")


__all__ = ["WandbImporter"]
