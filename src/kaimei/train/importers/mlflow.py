"""MLflow runs: ``kaimei import mlflow ./mlruns`` or ``kaimei import mlflow https://mlflow.example.com``.

A local ``mlruns`` folder (MLflow's file store) is read directly, with no MLflow installed: experiments, runs,
params, tags, the full history of every metric (``metrics/<key>``: ``timestamp value step`` lines) and the
artifacts (files up to 16 MB are copied, larger ones listed). Only what lies inside the folder is read: an
``artifact_uri`` elsewhere (or on another host), and links out of the folder, are left alone, so a shared folder
can't have your own files uploaded. A tracking server is read through its REST API
(``/api/2.0/mlflow/...``) with ``MLFLOW_TRACKING_TOKEN`` or ``MLFLOW_TRACKING_USERNAME``/``PASSWORD``: the same,
with artifacts listed. MLflow's system metrics (``system/cpu_utilization_percentage``, ...) land under Kaimei's
``system/`` names. Runs still running are left for a later import; deleted ones are not imported. Each experiment
becomes a project of the same name unless ``--project`` says otherwise; a child run keeps its parent.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import unquote, urlparse

from .._util import files_inside, inside, log
from . import (
    File,
    Importer,
    Item,
    Pace,
    Point,
    RateLimited,
    SourceRun,
    dumps,
    epoch_ms,
    number,
    system_key,
)

STATUS = {
    "1": "running", "RUNNING": "running", "2": "running", "SCHEDULED": "running",
    "3": "finished", "FINISHED": "finished", "4": "failed", "FAILED": "failed", "5": "stopped", "KILLED": "stopped",
}
NOTE_TAG = "mlflow.note.content"
PARENT_TAG = "mlflow.parentRunId"
NAME_TAG = "mlflow.runName"
COPY_BYTES = 16 * 1024 * 1024


def read_meta(path: Path) -> Dict[str, Any]:
    """The flat ``key: value`` YAML MLflow writes in ``meta.yaml`` (no YAML library needed)."""
    out: Dict[str, Any] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        if not line or line.startswith((" ", "-", "#")) or ":" not in line:
            continue
        key, _, raw = line.partition(":")
        value = raw.strip()
        if value in ("", "null", "~"):
            out[key.strip()] = None
        elif value[:1] in "'\"" and value[-1:] == value[:1]:
            out[key.strip()] = value[1:-1].replace("''", "'")
        elif value.lstrip("-").isdigit():
            out[key.strip()] = int(value)
        elif value in ("[]", "{}"):
            out[key.strip()] = [] if value == "[]" else {}
        else:
            out[key.strip()] = value
    return out


def _system(key: str) -> str:
    return system_key(key) if key.startswith("system/") else key


def _files_under(root: Path, folder: Path) -> Iterator[Tuple[str, Path]]:
    """Files under ``folder``, never through a link out of the mlruns folder ``root``."""
    yield from files_inside(root, folder)


def _artifact_dir(meta: Dict[str, Any], run_dir: Path, root: Path) -> Optional[Path]:
    """The run's artifacts: where its ``artifact_uri`` says when that is inside the mlruns folder ``root``, else its
    own ``artifacts`` folder. A URI elsewhere (``file:///home/you``, ``file://host/share``, a UNC path) is never
    looked at: a shared folder could otherwise have your own files read and uploaded, and on Windows looking at
    ``\\\\host\\share`` sends your credentials to that host. Nor is one with a backslash, on any system: MLflow writes
    ``file:`` URIs with ``/``, and on Linux ``\\\\host\\share`` would be read as a file name in the folder."""
    uri = str(meta.get("artifact_uri") or "")
    if uri.startswith("file:"):
        parsed = urlparse(uri)
        path = unquote(parsed.path)
        if os.name == "nt" and path[:1] == "/" and path[2:3] == ":":
            path = path[1:]
        on_this_machine = parsed.netloc in ("", "localhost") and bool(path) and "\\" not in path
        candidate = inside(root, path) if on_this_machine else None
        if candidate is not None and candidate.is_dir():
            return candidate
    local = inside(root, run_dir / "artifacts")
    return local if local is not None and local.is_dir() else None


def _read_tree(root: Path, folder: Path) -> Dict[str, str]:
    """``params/`` or ``tags/``: one file per key (keys with ``/`` are folders)."""
    out: Dict[str, str] = {}
    for name, path in _files_under(root, folder):
        try:
            out[name] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
    return out


def _folders(root: Path, folder: Path) -> List[Path]:
    """The folders in ``folder`` with a ``meta.yaml`` (experiments, or runs), links out of ``root`` left out."""
    found = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    for name in names:
        child = inside(root, folder / name)
        meta = inside(root, folder / name / "meta.yaml")
        if child is not None and child.is_dir() and meta is not None and meta.is_file():
            found.append(folder / name)
    return found


class MlflowImporter(Importer):
    """A local ``mlruns`` folder, or a tracking server's REST API."""

    tool = "mlflow"

    def __init__(
        self,
        target: str,
        *,
        experiments: Optional[Sequence[str]] = None,
        token: Optional[str] = None,
        rate: Optional[float] = 10.0,
        include_running: bool = False,
        client: Any = None,
        **_ignored: Any,
    ) -> None:
        self.remote = target.startswith(("http://", "https://", "databricks"))
        if self.remote:
            super().__init__(target.rstrip("/"))
            self.base = target.rstrip("/")
        else:
            path = Path(target[len("file:") :] if target.startswith("file:") else target).expanduser().resolve()
            if not path.is_dir():
                raise FileNotFoundError(f"{path} is not an mlruns folder.")
            super().__init__(os.path.normcase(str(path)))
            self.root = path
        self.wanted = [str(e) for e in experiments or []]
        self.token = token or os.environ.get("MLFLOW_TRACKING_TOKEN")
        self.pace = Pace(rate)
        self.include_running = include_running
        self._http = client

    def runs(self) -> Iterator[SourceRun]:
        if self.remote:
            yield from self._remote_runs()
        else:
            yield from self._local_runs()

    def _keep(self, experiment_id: str, name: Optional[str]) -> bool:
        return not self.wanted or experiment_id in self.wanted or (name is not None and name in self.wanted)

    # --- a local mlruns folder ------------------------------------------------------------------------------------

    def _local_runs(self) -> Iterator[SourceRun]:
        for experiment in _folders(self.root, self.root):
            meta = read_meta(experiment / "meta.yaml")
            if meta.get("lifecycle_stage") == "deleted":
                continue
            experiment_id = str(meta.get("experiment_id") if meta.get("experiment_id") is not None else experiment.name)
            name = meta.get("name")
            if not self._keep(experiment_id, name):
                continue
            for run_dir in _folders(self.root, experiment):
                made = self._local_run(run_dir, experiment_id, name)
                if made is not None:
                    yield made

    def _local_run(self, run_dir: Path, experiment_id: str, experiment: Optional[str]) -> Optional[SourceRun]:
        meta = read_meta(run_dir / "meta.yaml")
        if meta.get("lifecycle_stage") == "deleted":
            return None
        run_id = str(meta.get("run_id") or meta.get("run_uuid") or run_dir.name)
        params = _read_tree(self.root, run_dir / "params")
        tags = _read_tree(self.root, run_dir / "tags")
        status = STATUS.get(str(meta.get("status")), "finished")
        artifacts = _artifact_dir(meta, run_dir, self.root)

        def items() -> Iterator[Item]:
            for key, path in _files_under(self.root, run_dir / "metrics"):
                yield from _metric_lines(_system(key), path)
            if artifacts is not None:
                listed: List[Dict[str, Any]] = []
                for name, path in _files_under(self.root, artifacts):
                    size = path.stat().st_size
                    listed.append({"path": name, "size": size})
                    if size <= COPY_BYTES:
                        yield File(name, kind="artifact", key=f"artifacts/{name}", path=path)
                if listed:
                    yield File("mlflow-artifacts.json", kind="other", key="imported/artifacts", content=dumps(listed), content_type="application/json")

        return self._source(run_id, experiment_id, experiment, meta, params, tags, status, items)

    # --- a tracking server ------------------------------------------------------------------------------------------

    def _client(self) -> Any:
        if self._http is None:
            import httpx

            headers = {"User-Agent": "kaimei-import"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            elif os.environ.get("MLFLOW_TRACKING_USERNAME"):
                pair = f"{os.environ['MLFLOW_TRACKING_USERNAME']}:{os.environ.get('MLFLOW_TRACKING_PASSWORD', '')}"
                headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
            self._http = httpx.Client(base_url=self.base, headers=headers, timeout=60.0)
        return self._http

    def _call(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        def once() -> Dict[str, Any]:
            response = self._client().request(method, path, **kwargs)
            if response.status_code == 429 or response.status_code >= 500:
                after = response.headers.get("Retry-After")
                raise RateLimited(f"MLflow answered {response.status_code}", float(after) if after else None, response.status_code)
            if response.status_code >= 400:
                raise RuntimeError(f"MLflow refused {method} {path}: HTTP {response.status_code} {response.text[:300]}")
            return response.json() if response.content else {}

        return self.pace.call(once)

    def _pages(self, method: str, path: str, field: str, body: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        token = None
        while True:
            payload = dict(body, page_token=token) if token else dict(body)
            if method == "GET":
                data = self._call("GET", path, params=payload)
            else:
                data = self._call("POST", path, json=payload)
            yield from data.get(field) or []
            token = data.get("next_page_token")
            if not token:
                return

    def _experiments(self) -> List[Dict[str, Any]]:
        try:
            return list(self._pages("POST", "/api/2.0/mlflow/experiments/search", "experiments", {"max_results": 1000}))
        except RuntimeError:
            # MLflow before 1.28 lists experiments instead.
            return list(self._call("GET", "/api/2.0/mlflow/experiments/list").get("experiments") or [])

    def _remote_runs(self) -> Iterator[SourceRun]:
        for experiment in self._experiments():
            if experiment.get("lifecycle_stage") == "deleted":
                continue
            experiment_id = str(experiment.get("experiment_id"))
            name = experiment.get("name")
            if not self._keep(experiment_id, name):
                continue
            body = {"experiment_ids": [experiment_id], "max_results": 1000, "run_view_type": "ACTIVE_ONLY"}
            for found in self._pages("POST", "/api/2.0/mlflow/runs/search", "runs", body):
                info = found.get("info") or {}
                data = found.get("data") or {}
                run_id = str(info.get("run_id") or info.get("run_uuid"))
                params = {p["key"]: p.get("value") for p in data.get("params") or [] if "key" in p}
                tags = {t["key"]: t.get("value") for t in data.get("tags") or [] if "key" in t}
                keys = sorted({m["key"] for m in data.get("metrics") or [] if "key" in m})
                status = STATUS.get(str(info.get("status")), "finished")

                def items(run_id: str = run_id, keys: List[str] = keys) -> Iterator[Item]:
                    for key in keys:
                        for metric in self._pages(
                            "GET", "/api/2.0/mlflow/metrics/get-history", "metrics",
                            {"run_id": run_id, "metric_key": key, "max_results": 25000},
                        ):
                            value = number(metric.get("value"))
                            if value is not None:
                                yield Point(_system(key), int(metric.get("step") or 0), value, epoch_ms(int(metric.get("timestamp") or 0)) or None)
                    listed = self._artifacts(run_id)
                    if listed:
                        yield File("mlflow-artifacts.json", kind="other", key="imported/artifacts", content=dumps(listed), content_type="application/json")

                yield self._source(run_id, experiment_id, name, info, params, tags, status, items)

    def _artifacts(self, run_id: str, path: str = "", depth: int = 0) -> List[Dict[str, Any]]:
        try:
            data = self._call("GET", "/api/2.0/mlflow/artifacts/list", params={"run_id": run_id, **({"path": path} if path else {})})
        except Exception as exc:  # noqa: BLE001 - a server whose artifacts are elsewhere still has its metrics
            log.debug("Kaimei: listing MLflow artifacts failed: %s", exc)
            return []
        out: List[Dict[str, Any]] = []
        for item in data.get("files") or []:
            if item.get("is_dir") and depth < 8:
                out.extend(self._artifacts(run_id, item.get("path", ""), depth + 1))
            elif not item.get("is_dir"):
                out.append({"path": item.get("path"), "size": item.get("file_size")})
        return out

    # --- both ---------------------------------------------------------------------------------------------------------

    def _source(
        self,
        run_id: str,
        experiment_id: str,
        experiment: Optional[str],
        info: Dict[str, Any],
        params: Dict[str, Any],
        tags: Dict[str, Any],
        status: str,
        items: Any,
    ) -> SourceRun:
        name = info.get("run_name") or tags.get(NAME_TAG) or run_id
        environment = {
            key[len("mlflow.") :]: value
            for key, value in tags.items()
            if key.startswith("mlflow.source.") or key in ("mlflow.user",)
        }
        plain_tags = [f"{k}={v}" if v not in (None, "") else k for k, v in tags.items() if not k.startswith("mlflow.")]
        url = f"{self.base}/#/experiments/{experiment_id}/runs/{run_id}" if self.remote else None
        skip = None
        if status == "running" and not self.include_running:
            skip = "still running in MLflow (import it again when it ends, or pass --include-running)"
        return SourceRun(
            tool=self.tool,
            id=run_id,
            name=str(name),
            project=experiment or f"mlflow-{experiment_id}",
            url=url,
            config={key: _value(value) for key, value in params.items()},
            tags=plain_tags,
            notes=tags.get(NOTE_TAG) or None,
            status="stopped" if status == "running" else status,
            started_at=epoch_ms(info.get("start_time")),
            ended_at=epoch_ms(info.get("end_time")),
            environment={"mlflow": environment, "experiment_id": experiment_id} if environment else {"experiment_id": experiment_id},
            parent=tags.get(PARENT_TAG) or None,
            items=items,
            skip=skip,
        )


def _value(text: Any) -> Any:
    """A param as the value it reads as: MLflow stores every param as text."""
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    if stripped in ("True", "False"):
        return stripped == "True"
    for kind in (int, float):
        try:
            return kind(stripped)
        except ValueError:
            continue
    if stripped[:1] in "[{":
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return text


def _metric_lines(key: str, path: Path) -> Iterator[Point]:
    """``timestamp value step`` lines (older files: ``timestamp value``)."""
    try:
        handle = open(path, encoding="utf-8")
    except OSError:
        return
    with handle:
        for index, line in enumerate(handle):
            parts = line.split()
            if len(parts) < 2:
                continue
            value = number(parts[1])
            if value is None:
                continue
            step = int(parts[2]) if len(parts) > 2 and parts[2].lstrip("-").isdigit() else index
            yield Point(key, step, value, epoch_ms(int(parts[0])) if parts[0].isdigit() else None)


__all__ = ["MlflowImporter", "read_meta"]
