"""Runs from other tools: ``kaimei import <source> ...`` (and ``kaimei tensorboard`` for live mirroring).

Each source run is read on this machine with the customer's own credentials, written into a run journal with its
original timestamps (``source: "import"``, ``imported_from``), and uploaded by the same uploader as every other
run, so an import is resumable and each batch is stored once. A state file under the journal root
(``imports/<tool>-<scope>.json``) records how far each run got; importing again skips runs already copied (and,
when the state file is gone, runs Kaimei already holds: an imported run's id is derived from its source). Sources
are read politely: at most ``rate`` requests a second, and their rate limits are waited out.

| Source | Module | Reads |
|---|---|---|
| W&B | :mod:`.wandb` | ``wandb.Api``: runs, config, summary, full history (``scan_history``), system metrics, files |
| MLflow | :mod:`.mlflow` | a tracking server's REST API, or a local ``mlruns`` folder |
| TensorBoard | :mod:`.tensorboard` | event files |
| Neptune | :mod:`.neptune` | exports taken before its March 2026 shutdown (JSON and CSV) |
| Comet, ClearML, Aim | :mod:`.comet`, :mod:`.clearml`, :mod:`.aim` | their SDKs |
| CSV, JSON Lines | :mod:`.files` | the documented layout (see the module) |
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from ..._http import DEFAULT_BASE_URL
from .._util import (
    atomic_write_json,
    iso,
    journal_root,
    json_safe,
    log,
    new_writer_id,
    read_json,
    wire_float,
)
from ..journal import (
    FILES_DIR,
    T_FILE,
    T_FINISH,
    T_ITEMS,
    JournalWriter,
    dists_record,
    json_record,
    scalars_record,
    write_manifest,
)

if TYPE_CHECKING:
    from ...client import Kaimei

SOURCES = ("wandb", "mlflow", "tensorboard", "neptune", "comet", "clearml", "aim", "csv", "jsonl")
STATUSES = ("finished", "failed", "crashed", "stopped")
RECORD_POINTS = 1000
STATE_DIR = "imports"
#: Run files larger than this are listed, not copied.
MAX_FILE_BYTES = 16 * 1024 * 1024

# --- what an importer yields --------------------------------------------------------------------------------------


@dataclass
class Point:
    """One scalar point: ``time`` in epoch milliseconds (None: the importer fills in the run's start)."""

    key: str
    step: int
    value: float
    time: Optional[int] = None


@dataclass
class Distribution:
    key: str
    step: int
    quantiles: List[float]
    hist: Any
    time: Optional[int] = None


@dataclass
class Event:
    kind: str
    step: int
    payload: Dict[str, Any] = field(default_factory=dict)
    time: Optional[int] = None


@dataclass
class File:
    """A run file: ``content`` bytes, or ``path`` to read. ``kind`` is a run-file kind (media, text, table, artifact,
    other)."""

    name: str
    kind: str = "other"
    key: Optional[str] = None
    step: Optional[int] = None
    content: Optional[bytes] = None
    path: Optional[Path] = None
    content_type: str = "application/octet-stream"
    time: Optional[int] = None


Item = Union[Point, Distribution, Event, File]


@dataclass
class SourceRun:
    """One run of another tool. ``items`` is called once, when the run is copied, and yields its points, distributions,
    events and files in any order (each series' points in step order)."""

    tool: str
    id: str
    name: Optional[str] = None
    project: Optional[str] = None
    url: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    notes: Optional[str] = None
    group: Optional[str] = None
    job_type: Optional[str] = None
    status: str = "finished"
    started_at: Optional[int] = None
    ended_at: Optional[int] = None
    framework: Optional[str] = None
    environment: Dict[str, Any] = field(default_factory=dict)
    parent: Optional[str] = None
    items: Callable[[], Iterable[Item]] = lambda: ()
    #: Left out of this import (with why): a run still going, for one.
    skip: Optional[str] = None


class Importer:
    """A source of runs. ``scope`` names what is imported (a W&B project path, a folder), so the same runs imported
    again map to the same Kaimei runs."""

    tool = ""

    def __init__(self, scope: str) -> None:
        self.scope = scope

    def runs(self) -> Iterator[SourceRun]:
        raise NotImplementedError


# --- politeness ----------------------------------------------------------------------------------------------------


class Pace:
    """At most ``rate`` calls a second to a source, and its rate limits waited out with backoff."""

    def __init__(self, rate: Optional[float] = 10.0, tries: int = 6, sleep: Callable[[float], None] = time.sleep) -> None:
        self.interval = 1.0 / rate if rate and rate > 0 else 0.0
        self.tries = tries
        self.sleep = sleep
        self._last = 0.0
        self._lock = threading.Lock()
        self.waited = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.perf_counter()  # monotonic too, and fine-grained: before 3.13, Windows' monotonic moves in 15.6 ms ticks
            due = self._last + self.interval
            if due > now:
                self.sleep(due - now)
                self.waited += due - now
            self._last = max(now, due)

    def call(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """``function(*args, **kwargs)``, paced, and tried again after a rate limit or a server error."""
        for attempt in range(self.tries):
            self.wait()
            try:
                return function(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - a source SDK's own error types are unknown here
                delay = retry_delay(exc, attempt)
                if delay is None or attempt == self.tries - 1:
                    raise
                log.info("Kaimei: the source asked to slow down (%s); waiting %.1f s.", exc, delay)
                self.sleep(delay)
                self.waited += delay
        raise RuntimeError("unreachable")


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: Optional[float] = None, status: int = 429) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status = status


def retry_delay(exc: BaseException, attempt: int) -> Optional[float]:
    """How long to wait before trying ``exc``'s call again, or None when it isn't worth trying again."""
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    text = str(exc).lower()
    limited = status == 429 or "429" in text or "rate limit" in text or "too many requests" in text
    server = isinstance(status, int) and status >= 500 or any(f" {code}" in text for code in ("500", "502", "503", "504"))
    if not (limited or server or isinstance(exc, (ConnectionError, TimeoutError))):
        return None
    after = getattr(exc, "retry_after", None)
    if after is None and response is not None:
        try:
            after = float(response.headers.get("Retry-After"))
        except (TypeError, ValueError, AttributeError):
            after = None
    if after:
        return min(float(after), 300.0)
    return min(60.0, 0.5 * 2 ** attempt) * random.uniform(0.8, 1.2)


# --- times and names -------------------------------------------------------------------------------------------------


def epoch_ms(value: Any) -> Optional[int]:
    """Epoch milliseconds from epoch seconds, epoch milliseconds, a datetime or an ISO-8601 string."""
    if value is None or value == "":
        return None
    if hasattr(value, "timestamp") and callable(value.timestamp):
        try:
            if getattr(value, "tzinfo", None) is None and hasattr(value, "replace"):
                from datetime import timezone

                value = value.replace(tzinfo=timezone.utc)
            return int(value.timestamp() * 1000)
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            return None
        if number > 1e14:  # microseconds
            return int(number / 1000)
        if number > 1e11:
            return int(number)
        return int(number * 1000)
    text = str(value).strip()
    try:
        return epoch_ms(float(text))
    except ValueError:
        pass
    from datetime import datetime, timezone

    cleaned = text.replace("Z", "+00:00").replace(" ", "T", 1)
    cleaned = re.sub(r"(\.\d{6})\d+", r"\1", cleaned)
    try:
        moment = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp() * 1000)


def run_id_for(tool: str, scope: str, source_id: str) -> str:
    """The Kaimei run id an imported run always gets, so importing it again finds the same run."""
    return "run_" + hashlib.sha256(f"import:{tool}:{scope}:{source_id}".encode("utf-8")).hexdigest()[:20]


def flatten(data: Any, prefix: str = "", sep: str = "/") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}{sep}{key}" if prefix else str(key)
            if isinstance(value, dict) and value and not str(value.get("_type", "")):
                out.update(flatten(value, name, sep))
            else:
                out[name] = value
    else:
        out[prefix] = data
    return out


def number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in ("nan", "inf", "+inf", "-inf", "infinity", "-infinity"):
            return float(text.lower().replace("infinity", "inf"))
        try:
            return float(text)
        except ValueError:
            return None
    if hasattr(value, "item"):
        try:
            return float(value.item())
        except (TypeError, ValueError):
            return None
    return None


_SYSTEM = (
    (re.compile(r"^(?:system[./])?(?:cpu|cpu_utilization_percentage|cpu\.percent|cpu_percent)$"), "system/cpu_percent"),
    (re.compile(r"^(?:system[./])?(?:memory|system_memory_usage_percentage|memory_percent|proc\.memory\.percent)$"), "system/memory_percent"),
    (re.compile(r"^(?:system[./])?gpu[._/]?(\d+)[._/](?:gpu|utilization_percentage|gpu_utilization|util)$"), "system/gpu{0}/util"),
    (re.compile(r"^(?:system[./])?gpu[._/]?(\d+)[._/](?:memory|memory_usage_percentage|memoryallocated|memory_percent)$"), "system/gpu{0}/memory_percent"),
    (re.compile(r"^(?:system[./])?gpu[._/]?(\d+)[._/](?:temp|temperature|temp_c)$"), "system/gpu{0}/temp_c"),
    (re.compile(r"^(?:system[./])?gpu[._/]?(\d+)[._/](?:powerwatts|power_usage_watts|power_w|power)$"), "system/gpu{0}/power_w"),
)


def system_key(name: str) -> str:
    """A tool's hardware metric under Kaimei's ``system/`` names where one matches; else ``system/`` and its name."""
    low = name.lower()
    for pattern, target in _SYSTEM:
        match = pattern.match(low)
        if match:
            return target.format(*match.groups())
    rest = re.sub(r"^(system|sys|monitoring)[./]", "", name)
    return "system/" + rest.replace(".", "/")


# --- writing a journal -------------------------------------------------------------------------------------------------


class JournalOut:
    """Writes one imported run into a journal directory: points in records of 1,000, files, then the finish."""

    def __init__(self, directory: Path, create: Dict[str, Any], start_ms: Optional[int]) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format": 1,
            "run_id": create["id"],
            "writer": new_writer_id(),
            "rank": 0,
            "world_size": 1,
            "host": "import",
            "sync": create["sync"],
            "created_at": iso(),
            "create": create,
            "imported": True,
        }
        write_manifest(self.dir, manifest)
        self.journal = JournalWriter(self.dir)
        self.start = start_ms
        self.scalars: Dict[str, Tuple[List[int], List[int], List[float]]] = {}
        self.buffered = 0
        self.dists: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.points = 0
        self.files = 0
        self.last_step = -1
        self.first_time: Optional[int] = None
        self.last_time: Optional[int] = None
        self.manifest = manifest

    def _time(self, value: Optional[int]) -> int:
        if value is not None:
            self.last_time = value if self.last_time is None else max(self.last_time, value)
            self.first_time = value if self.first_time is None else min(self.first_time, value)
            return int(value)
        return int(self.start if self.start is not None else time.time() * 1000)

    def add(self, item: Item) -> None:
        if isinstance(item, Point):
            value = float(item.value)
            entry = self.scalars.setdefault(item.key, ([], [], []))
            entry[0].append(int(item.step))
            entry[1].append(self._time(item.time))
            entry[2].append(value)
            self.buffered += 1
            self.points += 1
            self.last_step = max(self.last_step, int(item.step))
            if self.buffered >= RECORD_POINTS:
                self._flush_scalars()
        elif isinstance(item, Distribution):
            self.dists.append({"key": item.key, "step": int(item.step), "time": self._time(item.time), "quantiles": item.quantiles, "hist": item.hist})
            self.points += 1
            if len(self.dists) >= 100:
                self.journal.append([dists_record(self.dists)])
                self.dists = []
        elif isinstance(item, Event):
            self.events.append({"kind": item.kind, "step": int(item.step), "time": self._time(item.time), "payload": json_safe(item.payload)})
            if len(self.events) >= 1000:
                self._flush_items()
        elif isinstance(item, File):
            self._file(item)

    def _flush_scalars(self) -> None:
        if self.scalars:
            batch = [(key, s, t, v) for key, (s, t, v) in self.scalars.items()]
            self.journal.append([scalars_record(batch)])
        self.scalars = {}
        self.buffered = 0

    def _flush_items(self, summary: Optional[Dict[str, Any]] = None) -> None:
        if self.events or summary:
            head: Dict[str, Any] = {}
            if self.events:
                head["events"] = self.events
            if summary:
                head["summary"] = summary
            self.journal.append([json_record(T_ITEMS, json_safe(head))])
        self.events = []

    def _file(self, item: File) -> None:
        try:
            content = item.content if item.content is not None else Path(item.path or "").read_bytes()
        except OSError as exc:
            log.warning("Kaimei: couldn't read %s for the import: %s", item.path, exc)
            return
        if len(content) > MAX_FILE_BYTES:
            log.warning("Kaimei: %s is over 16 MB; listed, not copied.", item.name)
            return
        folder = self.dir / FILES_DIR
        folder.mkdir(exist_ok=True)
        self.files += 1
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", item.name).strip("_")[-100:] or "file"
        path = folder / f"{self.files:06d}-{safe}"
        path.write_bytes(content)
        info = {
            "path": f"{FILES_DIR}/{path.name}",
            "kind": item.kind,
            "key": item.key,
            "name": item.name[-200:],
            "step": int(item.step if item.step is not None else max(self.last_step, 0)),
            "time": self._time(item.time),
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "content_type": item.content_type,
        }
        self.journal.append([json_record(T_FILE, info)])

    def finish(self, status: str, ended_ms: Optional[int], summary: Dict[str, Any]) -> None:
        self._flush_scalars()
        if self.dists:
            self.journal.append([dists_record(self.dists)])
            self.dists = []
        self._flush_items(json_safe(summary) if summary else None)
        ended = ended_ms if ended_ms is not None else self.last_time
        body = {
            "status": status if status in STATUSES else "finished",
            "ended_at": iso(ended) if ended is not None else iso(),
            "exit": {"code": 0 if status == "finished" else 1, "exception": None, "message": None, "traceback": None},
            "summary": json_safe(summary),
            "model": None,
        }
        self.journal.append([json_record(T_FINISH, body)])
        self.journal.close()
        if self.start is None and self.first_time is not None:
            # The source didn't say when the run began: its first point did.
            self.manifest["create"]["started_at"] = iso(self.first_time)
            write_manifest(self.dir, self.manifest)

    def abandon(self) -> None:
        try:
            self.journal.close()
        except Exception:  # noqa: BLE001
            pass


def _summary(values: Dict[str, Any]) -> Dict[str, Any]:
    """Plain numbers and short text of a summary; internal and media entries are left out."""
    out: Dict[str, Any] = {}
    for key, value in flatten(values).items():
        if str(key).startswith("_") or "/_" in str(key):
            continue
        if isinstance(value, bool) or isinstance(value, (int, float)):
            out[key] = wire_float(float(value)) if isinstance(value, float) else value
        elif isinstance(value, str) and len(value) <= 500:
            out[key] = value
    return out


def write_run(source: SourceRun, directory: Path, *, project: Optional[str], scope: str) -> JournalOut:
    """Write ``source`` into a journal at ``directory``; returns the writer (closed) with its counts."""
    run_id = run_id_for(source.tool, scope, source.id)
    imported = {"tool": source.tool, "id": source.id}
    if source.url:
        imported["url"] = source.url
    create = {
        "id": run_id,
        "name": source.name,
        "group": source.group,
        "job_type": source.job_type,
        "tags": [str(t) for t in source.tags],
        "notes": source.notes,
        "config": json_safe(source.config),
        "sync": "after",
        "source": "import",
        "framework": source.framework,
        "detail": None,
        "environment": json_safe(source.environment),
        "module_tree": None,
        "parent_run_id": run_id_for(source.tool, scope, source.parent) if source.parent else None,
        "started_at": iso(source.started_at) if source.started_at else iso(),
        "resume": False,
        "imported_from": imported,
    }
    chosen = project or source.project
    if chosen:
        create["project"] = chosen
    out = JournalOut(directory, create, source.started_at)
    try:
        for item in source.items():
            out.add(item)
    except BaseException:
        out.abandon()
        raise
    # What reading the history found about the run itself (TensorBoard's hyperparameters) joins its config.
    out.manifest["create"]["config"] = json_safe(source.config)
    write_manifest(out.dir, out.manifest)
    out.finish(source.status, source.ended_at, _summary(source.summary))
    return out


# --- the import -------------------------------------------------------------------------------------------------------


@dataclass
class Outcome:
    source_id: str
    run_id: str
    outcome: str
    points: int = 0
    name: Optional[str] = None

    def __str__(self) -> str:
        shown = f"{self.name} ({self.source_id})" if self.name and self.name != self.source_id else self.source_id
        return f"{shown} -> {self.run_id}: {self.outcome}" + (f", {self.points:,} points" if self.points else "")


class ImportState:
    """``imports/<tool>-<scope hash>.json``: each source run's Kaimei run id, how far its import got, and the Kaimei
    servers it was uploaded to (``servers``, their base URLs)."""

    def __init__(self, root: Path, tool: str, scope: str) -> None:
        digest = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
        self.path = Path(root) / STATE_DIR / f"{tool}-{digest}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        loaded = read_json(self.path)
        self.data: Dict[str, Any] = loaded if isinstance(loaded, dict) else {}
        self.data.setdefault("tool", tool)
        self.data.setdefault("scope", scope)
        self.data.setdefault("runs", {})

    def get(self, source_id: str) -> Dict[str, Any]:
        return dict(self.data["runs"].get(source_id) or {})

    def set(self, source_id: str, **values: Any) -> None:
        entry = self.data["runs"].setdefault(source_id, {})
        entry.update(values)
        entry["updated_at"] = iso()
        atomic_write_json(self.path, self.data)


def _server(client: Any) -> str:
    """The base URL ``client`` talks to."""
    transport = getattr(client, "_transport", None)
    url = getattr(transport, "base_url", None) or getattr(client, "base_url", None) or DEFAULT_BASE_URL
    return str(url).rstrip("/")


def _uploaded_here(entry: Dict[str, Any], server: str, client: "Kaimei", run_id: str) -> bool:
    """Whether this run is already in the Kaimei at ``server``. An upload to another server (a trial import into a test
    server, say) doesn't count; a state file from before servers were recorded is checked with Kaimei itself."""
    if entry.get("status") != "uploaded":
        return False
    servers = entry.get("servers")
    if isinstance(servers, list) and server in servers:
        return True
    return _in_kaimei(client, run_id)


def _in_kaimei(client: "Kaimei", run_id: str) -> bool:
    from ...errors import NotFoundError

    try:
        found = client.runs.retrieve(run_id)
    except NotFoundError:
        return False
    except Exception:  # noqa: BLE001 - can't tell: import it (the upload is exactly once anyway)
        return False
    return str(found.get("status") or "") in STATUSES


def import_runs(
    importer: Importer,
    *,
    project: Optional[str] = None,
    client: Optional["Kaimei"] = None,
    dir: Optional[Union[str, Path]] = None,
    offline: bool = False,
    limit: Optional[int] = None,
    progress: bool = True,
    stream: Any = None,
    say: Optional[Callable[[str], None]] = None,
) -> List[Outcome]:
    """Copy every run ``importer`` finds into Kaimei (or, ``offline``, into journals ``kaimei sync`` uploads)."""
    from ..sync import sync_journal

    root = journal_root(dir)
    root.mkdir(parents=True, exist_ok=True)
    if client is None and not offline:
        from ...client import Kaimei

        client = Kaimei(max_retries=2)
    state = ImportState(root, importer.tool, importer.scope)
    server = _server(client) if client is not None and not offline else None
    results: List[Outcome] = []
    for source in importer.runs():
        if limit is not None and len(results) >= limit:
            break
        run_id = run_id_for(source.tool, importer.scope, source.id)
        entry = state.get(source.id)
        directory = root / run_id
        if source.skip:
            results.append(Outcome(source.id, run_id, f"skipped: {source.skip}", name=source.name))
            if say:
                say(str(results[-1]))
            continue
        if offline or client is None:
            done = entry.get("status") in ("uploaded", "read")
        else:
            assert server is not None
            done = _uploaded_here(entry, server, client, run_id)
            if done and server not in (entry.get("servers") or []):
                state.set(source.id, servers=[*(entry.get("servers") or []), server])
        if done:
            results.append(Outcome(source.id, run_id, "already imported", int(entry.get("points") or 0), source.name))
            if say:
                say(str(results[-1]))
            continue
        if not entry and client is not None and not offline and _in_kaimei(client, run_id):
            state.set(source.id, run_id=run_id, status="uploaded", points=0, servers=[str(server)])
            results.append(Outcome(source.id, run_id, "already in Kaimei", name=source.name))
            if say:
                say(str(results[-1]))
            continue
        if entry.get("status") != "read" or not directory.is_dir():
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=True)  # a copy that was cut short starts again
            state.set(source.id, run_id=run_id, status="reading", dir=str(directory))
            try:
                written = write_run(source, directory, project=project, scope=importer.scope)
            except Exception as exc:  # noqa: BLE001 - one run that can't be read never stops the rest
                log.debug("Kaimei: reading %s failed", source.id, exc_info=True)
                results.append(Outcome(source.id, run_id, f"failed: {type(exc).__name__}: {exc} (import again to retry)", name=source.name))
                if say:
                    say(str(results[-1]))
                continue
            state.set(source.id, status="read", points=written.points, files=written.files)
            entry = state.get(source.id)
        points = int(entry.get("points") or 0)
        if offline or client is None:
            results.append(Outcome(source.id, run_id, f"written to {directory} (upload it with kaimei sync)", points, source.name))
        else:
            synced = sync_journal(directory, client, progress=progress, stream=stream or sys.stderr)
            if synced.outcome.startswith(("uploaded", "up to date")):
                state.set(source.id, status="uploaded", servers=sorted({*(entry.get("servers") or []), str(server)}))
                results.append(Outcome(source.id, run_id, "imported", points, source.name))
            else:
                results.append(Outcome(source.id, run_id, synced.outcome, points, source.name))
        if say:
            say(str(results[-1]))
    return results


def importer_for(source: str, target: str, **options: Any) -> Importer:
    """The importer ``kaimei import <source> <target>`` uses."""
    if source not in SOURCES:
        raise ValueError(f"source is one of {', '.join(SOURCES)}, not {source!r}.")
    if source == "wandb":
        from .wandb import WandbImporter

        return WandbImporter(target, **options)
    if source == "mlflow":
        from .mlflow import MlflowImporter

        return MlflowImporter(target, **options)
    if source == "tensorboard":
        from .tensorboard import TensorBoardImporter

        return TensorBoardImporter(target, **options)
    if source == "neptune":
        from .neptune import NeptuneImporter

        return NeptuneImporter(target, **options)
    if source == "comet":
        from .comet import CometImporter

        return CometImporter(target, **options)
    if source == "clearml":
        from .clearml import ClearMLImporter

        return ClearMLImporter(target, **options)
    if source == "aim":
        from .aim import AimImporter

        return AimImporter(target, **options)
    from .files import FilesImporter

    return FilesImporter(target, tool=source, **options)


def dumps(value: Any) -> bytes:
    return json.dumps(json_safe(value), indent=1, ensure_ascii=False).encode("utf-8")


def flat_numbers(row: Dict[str, Any], skip: Sequence[str] = ()) -> Iterator[Tuple[str, float]]:
    """The numeric entries of a (possibly nested) row, as ``(key, value)``."""
    for key, value in flatten(row).items():
        if key in skip or str(key).startswith("_"):
            continue
        found = number(value) if not isinstance(value, str) else None
        if found is not None:
            yield key, found


__all__ = [
    "Distribution",
    "Event",
    "File",
    "ImportState",
    "Importer",
    "Outcome",
    "Pace",
    "Point",
    "RateLimited",
    "SOURCES",
    "SourceRun",
    "epoch_ms",
    "import_runs",
    "importer_for",
    "run_id_for",
    "system_key",
    "write_run",
]
