"""Comet experiments: ``kaimei import comet WORKSPACE/PROJECT`` (``comet_ml`` installed; ``COMET_API_KEY`` or
``--source-key``).

Each experiment brings its parameters (config), tags, start and end, every metric point with its step and time
(Comet's ``sys.*`` hardware metrics under Kaimei's ``system/`` names), its "others" as the summary, and its asset
list (names and sizes; the files stay in Comet).
"""

from __future__ import annotations

import functools
import os
from typing import Any, Dict, Iterator, List, Optional

from .._util import log
from . import File, Importer, Item, Pace, Point, SourceRun, dumps, epoch_ms, number, system_key


def _metric_key(name: str) -> str:
    """Comet's hardware metrics (``sys.cpu.percent.avg``, ``sys.gpu.0.gpu_utilization``) under ``system/``."""
    if not name.startswith("sys."):
        return name
    rest = name[len("sys.") :]
    if rest.startswith("cpu.percent"):
        return "system/cpu_percent"
    if rest.startswith(("ram.percent", "memory.percent")):
        return "system/memory_percent"
    return system_key(rest)


class CometImporter(Importer):
    """A Comet project through ``comet_ml.API``."""

    tool = "comet"

    def __init__(self, path: str, *, api: Any = None, source_key: Optional[str] = None, rate: Optional[float] = 5.0, **_ignored: Any) -> None:
        parts = [p for p in path.strip("/").split("/") if p]
        if len(parts) != 2:
            raise ValueError("A Comet source is WORKSPACE/PROJECT.")
        super().__init__("/".join(parts))
        self.workspace, self.project = parts
        self.pace = Pace(rate)
        self._api = api
        self._key = source_key or os.environ.get("COMET_API_KEY")

    def api(self) -> Any:
        if self._api is None:
            try:
                from comet_ml import API
            except ImportError as exc:
                raise RuntimeError("Importing from Comet needs the comet_ml package: pip install comet_ml") from exc
            self._api = API(api_key=self._key) if self._key else API()
        return self._api

    def runs(self) -> Iterator[SourceRun]:
        for experiment in self.pace.call(self.api().get_experiments, self.workspace, project_name=self.project) or []:
            yield self._source(experiment)

    def _source(self, experiment: Any) -> SourceRun:
        metadata: Dict[str, Any] = dict(self.pace.call(experiment.get_metadata) or {})
        key = str(getattr(experiment, "id", None) or getattr(experiment, "key", None) or metadata.get("experimentKey"))
        params: Dict[str, Any] = {}
        for item in self.pace.call(experiment.get_parameters_summary) or []:
            name = item.get("name")
            if name is not None:
                value = item.get("valueCurrent", item.get("valueMax"))
                found = number(value) if isinstance(value, str) else None
                params[str(name)] = found if found is not None and str(value).strip() not in ("",) else value
        others: Dict[str, Any] = {}
        try:
            for item in self.pace.call(experiment.get_others_summary) or []:
                if item.get("name") is not None:
                    others[str(item["name"])] = item.get("valueCurrent")
        except Exception:  # noqa: BLE001
            pass
        running = bool(metadata.get("running"))
        crashed = bool(metadata.get("hasCrashed"))
        return SourceRun(
            tool=self.tool,
            id=key,
            name=getattr(experiment, "name", None) or metadata.get("experimentName") or key,
            project=self.project,
            url=getattr(experiment, "url", None),
            config=params,
            summary=others,
            tags=list(self.pace.call(experiment.get_tags) or []),
            status="crashed" if crashed else "stopped" if running else "finished",
            started_at=epoch_ms(metadata.get("startTimeMillis")),
            ended_at=epoch_ms(metadata.get("endTimeMillis")),
            items=functools.partial(self._items, experiment),
            skip="still running in Comet (import it again when it ends)" if running else None,
        )

    def _items(self, experiment: Any) -> Iterator[Item]:
        for metric in self.pace.call(experiment.get_metrics) or []:
            value = number(metric.get("metricValue"))
            name = metric.get("metricName")
            if value is None or name is None:
                continue
            step = number(metric.get("step"))
            yield Point(_metric_key(str(name)), int(step) if step is not None else 0, value, epoch_ms(metric.get("timestamp")))
        assets: List[Dict[str, Any]] = []
        try:
            for asset in self.pace.call(experiment.get_asset_list) or []:
                assets.append({"name": asset.get("fileName"), "size": asset.get("fileSize"), "type": asset.get("type"), "step": asset.get("step")})
        except Exception as exc:  # noqa: BLE001
            log.debug("Kaimei: listing Comet assets failed: %s", exc)
        if assets:
            yield File("comet-assets.json", kind="other", key="imported/files", content=dumps(assets), content_type="application/json")


__all__ = ["CometImporter"]
