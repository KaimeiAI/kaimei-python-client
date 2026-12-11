"""Sends a run's journal to Kaimei, exactly once, from a background thread.

Each writer numbers its batches (``seq`` from 1, up by exactly 1). Before a batch is sent, its sequence number and
the journal range it covers are saved in ``upload.json``, so a batch resent after a timeout or a crash carries the
same number and the same points, and Kaimei stores it once. One batch is in flight per writer.

Live runs send a batch when 1,000 points are waiting or 2 seconds after the first one, and a heartbeat every 30
seconds when nothing else went out. Every answer may carry the stop flag and new findings, which go back to the
run. Nothing here raises into training: an outage, a rate limit or a quota refusal is said once, the journal keeps
every point, and the uploader backs off and catches up (or ``kaimei sync`` sends the rest later).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Tuple

import httpx

from ._util import FileLock, Once, atomic_write_json, inside, json_safe, log, read_json, wire_float
from .journal import (
    ARTIFACT_RECORDS,
    BARRIERS,
    MANIFEST,
    START,
    T_DISTS,
    T_FILE,
    T_FINISH,
    T_ITEMS,
    T_LANDSCAPE,
    T_MATRIX,
    T_PATCH,
    T_SCALARS,
    UNDERSTANDING,
    JournalReader,
    Position,
    Record,
    decode_dists,
    decode_matrix,
    decode_scalars,
)
from .media import MAX_FILE_BYTES

if TYPE_CHECKING:
    from ..client import Kaimei

#: The most points in one live batch, and in one batch sent by ``kaimei sync`` or at the end of an ``after`` run.
LIVE_POINTS = 1000
SYNC_POINTS = 20_000
#: A live batch goes out this long after its first point, however few points it has.
FLUSH_SECONDS = 2.0
HEARTBEAT_SECONDS = 30.0
#: Events, console lines, findings and definitions in one batch.
MAX_ITEMS = 2000
GZIP_ABOVE = 16 * 1024
#: The routes Kaimei reads a gzip body on (any other answers 415 unsupported_encoding): a batch's records, a
#: landscape, a checkpoint, probe results and embeddings, a probe set and an artifact's manifest. Bodies over
#: GZIP_ABOVE go there compressed.
_GZIP_ROUTES = re.compile(
    r"^/v1/(?:runs/[^/]+/(records|landscapes|checkpoints|probe-results|probe-embeddings)|(probe-sets)|(artifacts))$"
)


def gzip_route(method: str, path: str) -> Optional[str]:
    """The name of the route when Kaimei reads a gzip body there (``records``, ``landscapes``, ``checkpoints``,
    ``probe-results``, ``probe-embeddings``, ``probe-sets``, ``artifacts``), else None."""
    match = _GZIP_ROUTES.match(path) if method == "POST" else None
    return (match.group(1) or match.group(2) or match.group(3)) if match else None
REQUEST_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
#: Waits after a quota refusal: 5 minutes, doubling to 30.
QUOTA_WAIT = 300.0
QUOTA_WAIT_MAX = 1800.0
STATE = "upload.json"
ACKS = "acks.log"

SENT, IDLE, WAIT, DONE = "sent", "idle", "wait", "done"
_SECTIONS = ("scalars", "matrices", "distributions", "events", "console", "findings", "defines")
_SERIES = ("scalars", "matrices", "distributions")
_PARAM_RE = re.compile(r"(scalars|matrices|distributions|events|console|findings|defines)\W+(\d+)(.*)")
#: Parts of one batch left out before the batch itself is halved, and series keys a run remembers Kaimei refusing.
MAX_DROPS = 200
MAX_REFUSED = 1000
#: A PUT of a file to object storage: gigabytes may take a while, so the wait is per read or write, not in all.
OBJECT_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
#: Refusals of one file by object storage (a PUT refused, or its bytes found missing) before it stays in the journal.
OBJECT_TRIES = 4
#: A PUT to object storage is read from disk this much at a time, and can be stopped between two of them.
PUT_CHUNK = 64 * 1024


class _Retry(Exception):
    def __init__(self, delay: float) -> None:
        super().__init__(delay)
        self.delay = delay


class _Disable(Exception):
    pass


class _More(Exception):
    """Part of a record went (one file of an artifact): the record is not done, and the next step carries on."""


class _Halted(Exception):
    """A transfer stopped between two chunks: whoever waited for it gave up (``drain``'s timeout passed). How far it
    got is in ``upload.json``, so a later step, or ``kaimei sync``, sends it again."""


def _backoff(failures: int) -> float:
    return min(30.0, 0.5 * (2 ** max(0, failures - 1))) * random.uniform(0.6, 1.0)


def _error(data: Any) -> Dict[str, Any]:
    err = data.get("error") if isinstance(data, dict) else None
    return err if isinstance(err, dict) else {}


def _expired(when: Any, margin: float = 60.0) -> bool:
    """An upload URL's ``expires_at`` is past, or under a minute away. One that can't be read never expires here."""
    if not isinstance(when, str) or not when:
        return False
    try:
        moment = datetime.fromisoformat(when.replace("Z", "+00:00"))
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) + timedelta(seconds=margin) >= moment


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_body(
    records: List[Record], *, writer: str, seq: int, manifest: Mapping[str, Any], heartbeat: bool
) -> Tuple[Dict[str, Any], int]:
    """The ``POST /v1/runs/{id}/records`` body for these journal records, and the points in it."""
    scalars: Dict[str, Tuple[List[int], List[int], List[float]]] = {}
    dists: Dict[str, Dict[str, list]] = {}
    matrices: List[Dict[str, Any]] = []
    events: List[Any] = []
    console: List[Any] = []
    findings: List[Any] = []
    defines: List[Any] = []
    summary: Dict[str, Any] = {}
    points = 0
    for record in records:
        if record.type == T_SCALARS:
            for key, steps, times, values in decode_scalars(record):
                entry = scalars.setdefault(key, ([], [], []))
                entry[0].extend(steps)
                entry[1].extend(times)
                entry[2].extend(values)
                points += len(values)
        elif record.type == T_DISTS:
            for row in decode_dists(record):
                dist = dists.setdefault(row["key"], {"step": [], "time": [], "quantiles": [], "hist": []})
                dist["step"].append(row["step"])
                dist["time"].append(row["time"])
                dist["quantiles"].append([wire_float(q) for q in row["quantiles"]])
                hist = row["hist"]
                dist["hist"].append(
                    {"edges": [wire_float(e) for e in hist[0]], "counts": list(hist[1])} if hist else None
                )
                points += 1
        elif record.type == T_MATRIX:
            matrix = decode_matrix(record)
            same = [m for m in matrices if m["key"] == matrix["key"] and m["layers"] == matrix["layers"]]
            rows = [[wire_float(v) for v in row] for row in matrix["values"]]
            if same:
                same[0]["step"].extend(matrix["step"])
                same[0]["time"].extend(matrix["time"])
                same[0]["values"].extend(rows)
            else:
                matrices.append({**matrix, "values": rows})
            points += len(matrix["layers"]) * len(matrix["step"])
        elif record.type == T_ITEMS:
            head = record.header if isinstance(record.header, dict) else {}
            events.extend(head.get("events") or [])
            console.extend(head.get("console") or [])
            findings.extend(head.get("findings") or [])
            defines.extend(head.get("defines") or [])
            summary.update(head.get("summary") or {})
    body: Dict[str, Any] = {
        "writer": writer,
        "seq": seq,
        "rank": int(manifest.get("rank") or 0),
        "world_size": int(manifest.get("world_size") or 1),
        "host": manifest.get("host"),
        "scalars": [
            {"key": key, "step": s, "time": t, "value": [wire_float(v) for v in vals]}
            for key, (s, t, vals) in scalars.items()
        ],
        "matrices": matrices,
        "distributions": [{"key": key, **dist} for key, dist in dists.items()],
        "events": json_safe(events),
        "console": json_safe(console),
        "findings": json_safe(findings),
        "defines": json_safe(defines),
    }
    if summary:
        body["summary"] = json_safe(summary)
    if heartbeat:
        body["heartbeat"] = True
    return body, points


def _items_in(record: Record) -> int:
    if record.type != T_ITEMS or not isinstance(record.header, dict):
        return 0
    return sum(len(record.header.get(name) or []) for name in ("events", "console", "findings", "defines"))


# --- parts Kaimei refused ------------------------------------------------------------------------------------------
#
# A refused part is ``[section, "key", series key]`` (every item of that key in the section) or ``[section, "item",
# digest]`` (one item, by its content), or ``["summary", "", ""]``. Never an index: a batch sent again is built
# afresh, so an index into one that already left something out names a different item.


def _is_drop(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(part, str) for part in value)
        and (value[0] == "summary" or (value[0] in _SECTIONS and value[1] in ("key", "item")))
    )


def _digest(item: Any) -> str:
    raw = json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _leave_out(body: Dict[str, Any], drops: List[Any]) -> None:
    """Remove the refused parts from a batch body (in place)."""
    keys: Dict[str, set] = {}
    items: Dict[str, set] = {}
    for drop in drops:
        if not _is_drop(drop):
            continue  # a part saved by an older client (an index): Kaimei names it again if it still refuses it
        if drop[0] == "summary":
            body.pop("summary", None)
        else:
            (keys if drop[1] == "key" else items).setdefault(drop[0], set()).add(drop[2])
    for section in _SECTIONS:
        named, digests = keys.get(section, set()), items.get(section, set())
        if not named and not digests:
            continue
        body[section] = [
            item
            for item in body.get(section) or []
            if not (isinstance(item, dict) and item.get("key") in named) and not (digests and _digest(item) in digests)
        ]


def _named_part(param: str, body: Dict[str, Any]) -> Optional[Tuple[List[str], bool]]:
    """What a refusal's ``param`` names in the body that was sent, and whether later batches leave it out too (a
    series key that is too long, or a series sent as another kind than the run's). None when it names nothing."""
    holding = [s for s in _SERIES if any(isinstance(i, dict) and i.get("key") == param for i in body.get(s) or [])]
    if param and holding:
        # A series sent as another kind than the one it holds (Kaimei names the key). In one section, all of its
        # points in the batch are of the wrong kind, now and later; in two, the section with fewer of them goes
        # first, for this batch only, and Kaimei names the key again if the other one was the wrong kind.
        section = min(holding, key=lambda s: _points_of(body, s, param))
        return [section, "key", param], len(holding) == 1
    match = _PARAM_RE.match(param)
    if match:
        section, index, rest = match.group(1), int(match.group(2)), match.group(3)
        listed = body.get(section) or []
        if index >= len(listed) or not isinstance(listed[index], dict):
            return None
        item = listed[index]
        if section in ("scalars", "distributions"):
            # One item per key in these sections: the item is the key's points in this batch.
            return [section, "key", str(item.get("key"))], ".key" in rest
        if section == "matrices" and ".key" in rest:
            return [section, "key", str(item.get("key"))], True
        return [section, "item", _digest(item)], False
    if "summary" in param:
        return ["summary", "", ""], False
    return None


def _points_of(body: Dict[str, Any], section: str, key: str) -> int:
    total = 0
    for item in body.get(section) or []:
        if isinstance(item, dict) and item.get("key") == key:
            rows = item.get("step") or []
            total += len(rows) * (len(item.get("layers") or []) if section == "matrices" else 1)
    return total


class Listener:
    """What a run hears from its uploader."""

    def _on_created(self, run: Mapping[str, Any]) -> None:  # pragma: no cover - interface
        pass

    def _on_answer(self, stop_requested: bool, findings: List[Dict[str, Any]]) -> None:  # pragma: no cover
        pass


class Uploader:
    """Uploads one journal directory (one writer of one run)."""

    def __init__(
        self,
        directory: Path,
        client: "Kaimei",
        *,
        live: bool,
        listener: Optional[Listener] = None,
        committed: Optional[Callable[[], Position]] = None,
        create_sync: Optional[str] = None,
    ) -> None:
        self.dir = Path(directory)
        manifest = read_json(self.dir / MANIFEST)
        if not isinstance(manifest, dict):
            raise ValueError(f"{self.dir} is not a Kaimei run journal (no manifest.json).")
        self.manifest: Dict[str, Any] = manifest
        self.run_id: str = manifest["run_id"]
        #: Kaimei answered that the run's sweep isn't there: the run is created without it.
        self._sweep_refused = False
        #: The model in the create body isn't in the workspace: the run is created without it.
        self._model_refused = False
        self.writer: str = manifest["writer"]
        self.client = client
        self.live = live
        self.listener = listener
        self.committed = committed
        self.create_sync = create_sync
        self.reader = JournalReader(self.dir)
        self.lock = FileLock(self.dir / "upload.lock")
        self.state = self._load_state()
        self._buffer: List[Record] = []
        self._read_pos: Position = tuple(self.state["acked"])  # type: ignore[assignment]
        self._buffer_since: Optional[float] = None
        self.next_try = 0.0
        self.failures = 0
        self.last_contact = time.monotonic()
        self.cap = LIVE_POINTS if live else SYNC_POINTS
        #: Why uploading stopped for good in this process (the journal keeps everything), or None.
        self.disabled: Optional[str] = None
        #: The run ended: send everything at once, no more heartbeats.
        self.finishing = False
        self.sent_points = 0
        #: Held for one step, by one thread at a time. Nothing waits on it longer than it was told to: the upload
        #: thread is let go of without waiting (UploadWorker.remove), and drain waits at most its own timeout.
        self._mutex = threading.RLock()
        #: A transfer in progress (a PUT to object storage, on any thread) stops at its next chunk once
        #: ``time.monotonic()`` passes this: set by ``drain(timeout=)``, so a run's finish never waits on one longer.
        self._halt_at: Optional[float] = None
        #: Routes whose gzip bodies Kaimei refused (an older API): sent plainly from then on, those routes only.
        self._plain: set = set()
        self._said = Once()
        #: The API has no object storage (501, or no such route): files go as before, up to 16 MB.
        self._no_object_store = False
        #: The API has no artifact routes (an older one): artifacts stay in the journal.
        self._no_artifacts = False
        #: The API has no route for probe embeddings (an older one): none are sent after its first answer, and the
        #: run's probe sets stop reading them. And the probe sets Kaimei takes no more embeddings of in this run (the
        #: 200 evaluations it keeps are in).
        self.no_embeddings = False
        self._embeddings_refused: set = set()
        self._unreachable = False
        self._quota_wait = QUOTA_WAIT
        self._owner_checked = time.monotonic()
        self._recreated = 0
        self.done = threading.Event()

    # --- state on disk --------------------------------------------------------------------------------------------

    def _load_state(self) -> Dict[str, Any]:
        raw = read_json(self.dir / STATE)
        if not isinstance(raw, dict) or raw.get("writer") != self.writer:
            raw = {}
        return {
            "writer": self.writer,
            "next_seq": int(raw.get("next_seq") or 1),
            "acked": list(raw.get("acked") or list(START)),
            "pending": raw.get("pending"),
            "created": bool(raw.get("created")),
            "finished": bool(raw.get("finished")),
            "name": raw.get("name"),
            "points": int(raw.get("points") or 0),
            # Kaimei's ids for this journal's probe sets and checkpoints (see kaimei.train.checkpoints).
            "understanding": raw.get("understanding") if isinstance(raw.get("understanding"), dict) else {},
            # Series Kaimei won't take in this run ([section, "key", key]: a key too long, or of another kind than
            # the series holds), left out of every later batch without asking again.
            "refused": [d for d in raw.get("refused") or [] if _is_drop(d)][:MAX_REFUSED],
        }

    def _save(self) -> None:
        atomic_write_json(self.dir / STATE, self.state)

    def _log_ack(self, seq: int, start: List[int]) -> None:
        try:
            with open(self.dir / ACKS, "a", encoding="utf-8") as handle:
                handle.write(f"{seq} {start[0]} {start[1]}\n")
        except OSError:
            pass

    def _ack_start(self, seq: int) -> Optional[Position]:
        """Where the batch numbered ``seq`` began in the journal, from ``acks.log``."""
        try:
            with open(self.dir / ACKS, encoding="utf-8") as handle:
                for line in handle:
                    parts = line.split()
                    if len(parts) == 3 and int(parts[0]) == seq:
                        return int(parts[1]), int(parts[2])
        except (OSError, ValueError):
            return None
        return None

    def _forget_acks_from(self, seq: int) -> None:
        try:
            with open(self.dir / ACKS, encoding="utf-8") as handle:
                kept = [line for line in handle if line.split() and int(line.split()[0]) < seq]
            with open(self.dir / ACKS, "w", encoding="utf-8") as handle:
                handle.writelines(kept)
        except (OSError, ValueError):
            pass

    # --- progress ---------------------------------------------------------------------------------------------------

    def remaining_points(self) -> int:
        """Points in the journal not yet acknowledged by Kaimei."""
        start: Position = tuple(self.state["acked"])  # type: ignore[assignment]
        limit = self.committed() if self.committed else None
        return sum(entry.points for entry in self.reader.entries(start, limit))

    def caught_up(self) -> bool:
        with self._mutex:
            if self.state["pending"] is not None or self._buffer:
                return False
            limit = self.committed() if self.committed else None
            return not any(True for _ in self.reader.entries(self._read_pos, limit))

    # --- one step ----------------------------------------------------------------------------------------------------

    def step(self, wait: Optional[float] = None) -> str:
        """Do the next thing due: create the run, send a batch or an action (one file of an artifact at a time), or
        a heartbeat. ``wait``: how long to wait for a step another thread is taking (None: until it ends); WAIT when
        it is still going then. Never raises."""
        if not (self._mutex.acquire() if wait is None else self._mutex.acquire(timeout=max(0.0, wait))):
            return WAIT
        try:
            if self.disabled is not None:
                return DONE
            now = time.monotonic()
            if now < self.next_try:
                return WAIT
            try:
                return self._step(now)
            except _More:
                self._contact()
                return SENT
            except _Halted:
                return WAIT
            except _Retry as retry:
                self.next_try = time.monotonic() + retry.delay
                return WAIT
            except _Disable as stop:
                self.disabled = str(stop)
                log.warning("Kaimei: %s", stop)
                return DONE
            except Exception:  # noqa: BLE001 - the uploader must outlive anything one request does
                self.failures += 1
                log.debug("Kaimei: upload step failed for run %s", self.run_id, exc_info=True)
                self.next_try = time.monotonic() + _backoff(self.failures)
                return WAIT
        finally:
            self._mutex.release()

    def _halted(self) -> bool:
        at = self._halt_at
        return at is not None and time.monotonic() >= at

    def _step(self, now: float) -> str:
        if self.lock.held and now - self._owner_checked > 20.0:
            self._owner_checked = now
            if not self.lock.owned():
                raise _Disable(f"another process took over uploading run {self.run_id}.")
        if not self.state["created"]:
            self._create()
        if self.state["pending"] is not None:
            self._send_pending()
            return SENT
        self._fill()
        if not self._buffer:
            if self.state["finished"]:
                return DONE
            if self.live and not self.finishing and now - self.last_contact >= HEARTBEAT_SECONDS:
                self._heartbeat()
                return SENT
            return IDLE
        head = self._buffer[0]
        if head.type in BARRIERS:
            self._set_pending({"kind": "action", "start": list(head.start), "end": list(head.end)})
            self._send_pending()
            return SENT
        data: List[Record] = []
        for record in self._buffer:
            if record.type in BARRIERS:
                break
            data.append(record)
        waiting = sum(record.points for record in data)
        since = self._buffer_since if self._buffer_since is not None else now
        ready = (
            self.finishing
            or not self.live
            or waiting >= self.cap
            or len(data) < len(self._buffer)
            or now - since >= FLUSH_SECONDS
        )
        if not ready:
            return IDLE
        chosen: List[Record] = []
        points = items = 0
        for record in data:
            if chosen and (points + record.points > self.cap or items + _items_in(record) > MAX_ITEMS):
                break
            chosen.append(record)
            points += record.points
            items += _items_in(record)
        self._set_pending(
            {
                "kind": "batch",
                "seq": int(self.state["next_seq"]),
                "start": list(chosen[0].start),
                "end": list(chosen[-1].end),
                "drop": [],
            }
        )
        self._send_pending()
        return SENT

    def _set_pending(self, pending: Dict[str, Any]) -> None:
        # Saved before sending: a resend after a crash carries the same number and the same points.
        self.state["pending"] = pending
        self._save()

    def _fill(self) -> None:
        limit = self.committed() if self.committed else None
        if limit is not None and tuple(limit) <= self._read_pos:
            return
        waiting = sum(record.points for record in self._buffer)
        added = 0
        for record in self.reader.records(self._read_pos, limit):
            self._buffer.append(record)
            self._read_pos = record.end
            waiting += record.points
            added += 1
            if len(self._buffer) >= 4000 or waiting >= 4 * max(self.cap, LIVE_POINTS):
                break
        if added and self._buffer_since is None:
            self._buffer_since = time.monotonic()

    def _records_for(self, pending: Mapping[str, Any]) -> List[Record]:
        start: Position = (int(pending["start"][0]), int(pending["start"][1]))
        end: Position = (int(pending["end"][0]), int(pending["end"][1]))
        if self._buffer and self._buffer[0].start == start:
            out = []
            for record in self._buffer:
                out.append(record)
                if record.end == end:
                    return out
                if record.end > end:
                    break
        return list(self.reader.records(start, end))

    def _consume(self, end: Position) -> None:
        while self._buffer and self._buffer[0].end <= end:
            self._buffer.pop(0)
        if self._read_pos < end:
            self._read_pos = end
        self._buffer_since = time.monotonic() if self._buffer else None

    # --- requests ----------------------------------------------------------------------------------------------------

    def _http(self) -> httpx.Client:
        return self.client._transport._client

    def _request(self, method: str, path: str, **kwargs: Any) -> Tuple[int, Any, Mapping[str, str]]:
        try:
            response = self._http().request(method, path, timeout=REQUEST_TIMEOUT, **kwargs)
        except httpx.HTTPError as exc:
            self.failures += 1
            if not self._unreachable:
                self._unreachable = True
                log.warning(
                    "Kaimei: can't reach %s (%s). Run %s keeps writing its journal at %s and catches up when "
                    "Kaimei is back.",
                    self.client.base_url,
                    type(exc).__name__,
                    self.run_id,
                    self.dir,
                )
            raise _Retry(_backoff(self.failures)) from exc
        try:
            data = response.json() if response.content else None
        except ValueError:
            data = None
        return response.status_code, data, response.headers

    def _send_json(
        self, method: str, path: str, body: Any, extra: Optional[Mapping[str, str]] = None
    ) -> Tuple[int, Any, Mapping[str, str]]:
        try:
            raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, TypeError):
            raw = json.dumps(json_safe(body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", **dict(extra or {})}
        route = gzip_route(method, path)
        if route is not None and route not in self._plain and len(raw) > GZIP_ABOVE:
            raw = gzip.compress(raw, 6)
            headers["Content-Encoding"] = "gzip"
        status, data, answer = self._request(method, path, content=raw, headers=headers)
        if status in (400, 415) and route is not None and "Content-Encoding" in headers and not _error(data).get("param"):
            # This route of this server can't read gzip: say it plainly there from now on (the others keep gzip).
            self._plain.add(route)
            return self._send_json(method, path, body, extra)
        return status, data, answer

    def _contact(self) -> None:
        self.last_contact = time.monotonic()
        self.failures = 0
        self._quota_wait = QUOTA_WAIT
        if self._unreachable:
            self._unreachable = False
            log.info("Kaimei: reachable again; run %s is catching up.", self.run_id)

    def _refused(self, status: int, data: Any, headers: Mapping[str, str]) -> None:
        """Turn a refusal into a wait or a stop. Always raises."""
        err = _error(data)
        code = err.get("code")
        message = err.get("message") or f"HTTP {status}"
        if status == 401:
            raise _Disable(
                f"Kaimei refused the API key ({message}). Run {self.run_id} keeps its journal at {self.dir}; "
                "set KAIMEI_API_KEY or run `kaimei login`, then `kaimei sync` sends it."
            )
        if status == 403 and code == "quota_exceeded":
            if self._said("quota"):
                details = err.get("details") or {}
                log.warning(
                    "Kaimei: %s (%s: %s of %s on the %s plan). Training goes on; run %s keeps every point in its "
                    "journal, and `kaimei sync %s` sends the rest when there is room.",
                    message,
                    err.get("param") or "quota",
                    details.get("used", err.get("used", "?")),
                    details.get("limit", err.get("limit", "?")),
                    details.get("plan", err.get("plan", "current")),
                    self.run_id,
                    self.dir,
                )
            wait = self._quota_wait
            self._quota_wait = min(self._quota_wait * 2, QUOTA_WAIT_MAX)
            raise _Retry(wait)
        if status == 403:
            raise _Disable(
                f"Kaimei refused run {self.run_id} ({message}). The key needs the runs:write scope. The journal "
                f"keeps everything at {self.dir}."
            )
        if status == 429:
            try:
                wait = float(headers.get("Retry-After") or 0)
            except ValueError:
                wait = 0.0
            self.failures += 1
            wait = wait + random.uniform(0.0, 0.5) if wait > 0 else _backoff(self.failures)
            if self._said("rate"):
                log.warning("Kaimei: rate limited; run %s waits %.0f s and catches up.", self.run_id, wait)
            raise _Retry(min(wait, 600.0))
        if status >= 500 or status in (408, 409, 425):
            self.failures += 1
            raise _Retry(_backoff(self.failures))
        raise _Disable(f"Kaimei refused run {self.run_id}: {message} (HTTP {status}). The journal keeps it at {self.dir}.")

    def _missing_run(self, data: Any) -> None:
        code = _error(data).get("code")
        if self.state["created"] and code == "run_not_found":
            raise _Disable(f"run {self.run_id} was deleted in Kaimei; its journal stays at {self.dir}.")
        self._recreated += 1
        if self._recreated > 3:
            raise _Disable(f"Kaimei keeps losing run {self.run_id}; its journal stays at {self.dir}.")
        self.state["created"] = False
        self._save()
        raise _Retry(0.5 * self._recreated)

    # --- the run itself -----------------------------------------------------------------------------------------------

    def _create(self) -> None:
        body = dict(self.manifest["create"])
        if self.create_sync:
            body["sync"] = self.create_sync
        if self._sweep_refused:
            body.pop("sweep", None)
        if self._model_refused:
            body.pop("model", None)
        status, data, headers = self._send_json("POST", "/v1/runs", body)
        if status in (200, 201):
            self.state["created"] = True
            if isinstance(data, dict):
                self.state["name"] = data.get("name")
            self._save()
            self._contact()
            if self.listener is not None and isinstance(data, dict):
                self.listener._on_created(data)
                if data.get("stop_requested"):
                    self.listener._on_answer(True, [])
            if status == 201 and body.get("model") and isinstance(data, dict) and not data.get("model"):
                # An API from before `model` on create ignored it, so the new run isn't linked: link it the way that
                # API can.
                self._link_after_create(str(body["model"]))
            return
        err = _error(data)
        if status == 409 and err.get("code") == "run_id_taken":
            raise _Disable(
                f"run id {self.run_id} is already used in another workspace, so it can't be uploaded here. Its "
                f"journal stays at {self.dir}."
            )
        if status == 404 and err.get("code") == "model_not_found" and body.get("model"):
            # The run goes on unlinked rather than not at all.
            log.warning(
                "Kaimei: there's no model %s in this workspace, so run %s is recorded without a link to it.",
                body.get("model"),
                self.run_id,
            )
            self._model_refused = True
            raise _Retry(0.0)
        if status == 404 and err.get("code") == "sweep_not_found" and body.get("sweep"):
            # The run goes on without its sweep rather than not at all.
            log.warning(
                "Kaimei: there's no sweep %s in this workspace, so run %s is recorded without it.",
                body.get("sweep"),
                self.run_id,
            )
            self._sweep_refused = True
            raise _Retry(0.0)
        if status in (404, 405):
            raise _Disable(
                f"this Kaimei API ({self.client.base_url}) has no training routes yet (HTTP {status}). Run "
                f"{self.run_id} keeps its journal at {self.dir} for `kaimei sync` later."
            )
        if status in (400, 422):
            raise _Disable(f"Kaimei refused to create run {self.run_id}: {err.get('message') or status}.")
        self._refused(status, data, headers)

    def _link_after_create(self, model: str) -> None:
        try:
            status, data, _headers = self._send_json("PATCH", f"/v1/runs/{self.run_id}", {"model": model})
        except _Retry:
            status, data = 0, None
        if status != 200:
            log.warning(
                "Kaimei: run %s couldn't be linked to model %s: %s",
                self.run_id,
                model,
                _error(data).get("message") or f"HTTP {status}",
            )

    def _heartbeat(self) -> None:
        status, data, headers = self._send_json(
            "POST", f"/v1/runs/{self.run_id}/heartbeat", {"writer": self.writer}
        )
        if status == 200:
            self._contact()
            self._answer(data)
            return
        if status == 404:
            self._missing_run(data)
        self._refused(status, data, headers)

    def _answer(self, data: Any) -> None:
        if not isinstance(data, dict) or self.listener is None:
            return
        stop = bool(data.get("stop_requested"))
        findings = [f for f in (data.get("findings") or []) if isinstance(f, dict)]
        if stop or findings:
            try:
                self.listener._on_answer(stop, findings)
            except Exception:  # noqa: BLE001
                log.debug("Kaimei: a run's answer handler failed.", exc_info=True)

    def _send_pending(self) -> None:
        pending = self.state["pending"]
        if pending["kind"] == "batch":
            self._send_batch(pending)
        else:
            self._send_action(pending)

    def _skip(self, pending: Dict[str, Any]) -> None:
        """Move past a range Kaimei won't take, without using up its sequence number (a refusal doesn't)."""
        self.state["acked"] = list(pending["end"])
        self.state["pending"] = None
        self._save()
        self._consume((int(pending["end"][0]), int(pending["end"][1])))

    def _send_batch(self, pending: Dict[str, Any]) -> None:
        records = self._records_for(pending)
        if not records:
            self._skip(pending)
            return
        live = self.live and not self.finishing
        body, points = build_body(
            records, writer=self.writer, seq=int(pending["seq"]), manifest=self.manifest, heartbeat=live
        )
        _leave_out(body, list(self.state.get("refused") or []) + list(pending.get("drop") or []))
        status, data, headers = self._send_json("POST", f"/v1/runs/{self.run_id}/records", body)
        if status == 200:
            self.state["acked"] = list(pending["end"])
            self.state["next_seq"] = int(pending["seq"]) + 1
            self.state["pending"] = None
            self.state["points"] = int(self.state.get("points") or 0) + points
            self._save()
            self._log_ack(int(pending["seq"]), list(pending["start"]))
            self._consume((int(pending["end"][0]), int(pending["end"][1])))
            self.sent_points += points
            self._contact()
            self._answer(data)
            return
        err = _error(data)
        code = err.get("code")
        if status == 409 and code == "seq_gap":
            self._rewind(err, pending)
            return
        if status == 404:
            self._missing_run(data)
        if status == 413:
            self._shrink(pending, records)
            return
        if status in (400, 422):
            self._refuse_part(pending, err, points, body, records)
            return
        self._refused(status, data, headers)

    def _rewind(self, err: Dict[str, Any], pending: Dict[str, Any]) -> None:
        raw: Any = err.get("expected", (err.get("details") or {}).get("expected"))
        try:
            expected = int(raw)
        except (TypeError, ValueError):
            self.failures += 1
            raise _Retry(_backoff(self.failures)) from None
        if expected >= int(pending["seq"]):
            self.failures += 1
            raise _Retry(_backoff(self.failures))
        start = self._ack_start(expected)
        if start is None:
            log.warning(
                "Kaimei: run %s is missing batches from %d on, and the journal no longer says where they began; "
                "sending the whole journal again.",
                self.run_id,
                expected,
            )
            start = START
        self.state.update(acked=list(start), next_seq=expected, pending=None)
        self._save()
        self._forget_acks_from(expected)
        self._buffer.clear()
        self._read_pos = start
        self._buffer_since = None

    def _shrink(self, pending: Dict[str, Any], records: List[Record]) -> None:
        if len(records) <= 1:
            log.warning("Kaimei: a journal record of run %s is too large for one batch; left it out.", self.run_id)
            self._skip(pending)
            return
        half = records[: len(records) // 2]
        pending["end"] = list(half[-1].end)
        self.cap = max(50, self.cap // 2)
        self._save()

    def _refuse_part(
        self, pending: Dict[str, Any], err: Dict[str, Any], points: int, body: Dict[str, Any], records: List[Record]
    ) -> None:
        """Kaimei refused something in the batch it was sent (``body``): leave out what it named, by its series key
        (or, for an event, a console line, a finding or a definition, by its content), and send the rest. What it
        names nothing of is found by halving the batch, so only the one record it won't take stays behind."""
        param = str(err.get("param") or "")
        found = _named_part(param, body)
        drops = pending.setdefault("drop", [])
        if found is not None and found[0] not in drops and len(drops) < MAX_DROPS:
            part, remember = found
            drops.append(part)
            refused = self.state.setdefault("refused", [])
            if remember and part not in refused and len(refused) < MAX_REFUSED:
                refused.append(part)
            self._save()
            if self._said(f"refused:{part[0]}:{part[2] if part[1] == 'key' else ''}"):
                log.warning(
                    "Kaimei: refused part of run %s's batch (%s: %s); sending the rest without it.",
                    self.run_id,
                    param,
                    err.get("message"),
                )
            return
        if len(records) > 1:
            half = records[: len(records) // 2]
            pending["end"] = list(half[-1].end)
            self._save()
            return
        log.warning(
            "Kaimei: refused a journal record of run %s (%s); its %d points stay in the journal at %s.",
            self.run_id,
            err.get("message") or param or "invalid",
            points,
            self.dir,
        )
        self._skip(pending)

    def _send_action(self, pending: Dict[str, Any]) -> None:
        records = self._records_for(pending)
        if not records:
            self._skip(pending)
            return
        record = records[0]
        if record.type == T_PATCH:
            status, data, headers = self._send_json("PATCH", f"/v1/runs/{self.run_id}", record.header)
            refused = status in (400, 422)
            # A model or project this workspace doesn't have: that change is left out, not the run (404 run_not_found
            # is the run itself, below).
            refused = refused or (status == 404 and _error(data).get("code") in ("model_not_found", "project_not_found"))
            if refused:
                log.warning("Kaimei: refused a change to run %s: %s", self.run_id, _error(data).get("message"))
                status = 200
        elif record.type == T_FILE:
            status, data, headers = self._send_file(record, pending)
        elif record.type in UNDERSTANDING:
            from .checkpoints import send

            status, data, headers = send(self, record, pending)
        elif record.type == T_LANDSCAPE:
            status, data, headers = self._send_landscape(record)
        elif record.type in ARTIFACT_RECORDS:
            from .artifacts import send as send_artifact

            status, data, headers = send_artifact(self, record, pending)
        elif record.type == T_FINISH:
            body = dict(record.header)
            if pending.get("no_model"):
                body.pop("model", None)
            status, data, headers = self._send_json("POST", f"/v1/runs/{self.run_id}/finish", body)
            err = _error(data)
            if status in (400, 404, 422) and body.get("model") and err.get("code") != "run_not_found":
                log.warning(
                    "Kaimei: run %s couldn't be linked to model %s (%s); finishing it without the link.",
                    self.run_id,
                    body.get("model"),
                    err.get("message"),
                )
                pending["no_model"] = True
                self._save()
                return
            if status == 200:
                self.state["finished"] = True
        else:
            status, data, headers = 200, None, {}
        if status in (200, 201):
            self.state["acked"] = list(pending["end"])
            self.state["pending"] = None
            self._save()
            self._consume((int(pending["end"][0]), int(pending["end"][1])))
            self._contact()
            if record.type == T_PATCH or record.type == T_FINISH:
                self._answer(data)
            return
        if status == 404:
            self._missing_run(data)
        self._refused(status, data, headers)

    def _send_file(self, record: Record, pending: Dict[str, Any]) -> Tuple[int, Any, Mapping[str, str]]:
        info = record.header
        named = str(info.get("path") or "")
        # Only a file inside this journal's folder: a journal handed over (kaimei sync) could name any file of yours,
        # or a UNC path whose look sends your credentials to its host. Never looked at outside the folder.
        path = inside(self.dir, named) if named else None
        try:
            if path is None or not path.is_file():
                raise FileNotFoundError(named)
            size = path.stat().st_size
        except OSError:
            log.warning("Kaimei: file %s of run %s is not in its journal folder; skipped.", named, self.run_id)
            return 200, None, {}
        if (info.get("upload") == "object" or size > MAX_FILE_BYTES) and not self._no_object_store:
            return self._send_object(record, path, size, pending)
        if size > MAX_FILE_BYTES:
            # No object storage on this API: a file it can't take must not hold up the points behind it.
            if self._said("file-over-16mb"):
                log.warning(
                    "Kaimei: file %s of run %s is over 16 MB, and this Kaimei API takes larger files only with object "
                    "storage; it stays in the journal at %s.",
                    info.get("name") or path.name,
                    self.run_id,
                    self.dir,
                )
            return 200, None, {}
        try:
            content = path.read_bytes()
        except OSError:
            log.warning("Kaimei: file %s of run %s is not in its journal folder; skipped.", named, self.run_id)
            return 200, None, {}
        form = {"kind": str(info.get("kind") or "other"), "name": str(info.get("name") or path.name)}
        if info.get("key"):
            form["key"] = str(info["key"])
        if info.get("step") is not None:
            form["step"] = str(int(info["step"]))
        files = {"file": (form["name"], content, str(info.get("content_type") or "application/octet-stream"))}
        headers = {"Idempotency-Key": f"{self.run_id}.{self.writer}.{record.start[0]}.{record.start[1]}"}
        status, data, answer = self._request(
            "POST", f"/v1/runs/{self.run_id}/files", data=form, files=files, headers=headers
        )
        refused = status in (400, 413, 415, 422) or (status == 403 and _error(data).get("code") == "quota_exceeded")
        if refused:
            # A file Kaimei won't take must not hold up the points behind it.
            if self._said(f"file-refused:{status}"):
                log.warning(
                    "Kaimei: refused file %s of run %s (%s); it stays in the journal.",
                    form["name"],
                    self.run_id,
                    _error(data).get("message") or f"HTTP {status}",
                )
            return 200, None, {}
        return status, data, answer

    def _send_object(
        self, record: Record, path: Path, size: int, pending: Dict[str, Any]
    ) -> Tuple[int, Any, Mapping[str, str]]:
        """A file sent straight to object storage (contract §3, large files): ask for an upload URL, PUT the bytes
        there, then complete it. How far it got is kept in ``upload.json`` (``pending["object"]``), so a resend, or
        ``kaimei sync`` after a crash, carries on from there instead of storing the file twice."""
        info = record.header
        name = str(info.get("name") or path.name)
        state = pending.get("object")
        if not isinstance(state, dict) or (not state.get("put") and _expired(state.get("expires_at"))):
            asked = int(pending.get("object_asked") or 0) + 1
            pending["object_asked"] = asked
            body: Dict[str, Any] = {
                "kind": str(info.get("kind") or "other"),
                "name": name,
                "size": size,
                "sha256": str(info.get("sha256") or "") or _file_sha256(path),
                "content_type": str(info.get("content_type") or "application/octet-stream"),
            }
            if info.get("key"):
                body["key"] = str(info["key"])
            if info.get("step") is not None:
                body["step"] = int(info["step"])
            # A new key for each URL asked for: the first one's answer (and its expired URL) is not given back again.
            key = {"Idempotency-Key": f"{self.run_id}.{self.writer}.{record.start[0]}.{record.start[1]}.obj{asked}"}
            status, data, headers = self._send_json("POST", f"/v1/runs/{self.run_id}/files/uploads", body, key)
            err = _error(data)
            code = err.get("code")
            if status == 501 or (status in (404, 405) and code != "run_not_found"):
                self._no_object_store = True
                if self._said("no-object-store"):
                    log.warning(
                        "Kaimei: this Kaimei API (%s) has no object storage (%s); run files go to it as before, up "
                        "to 16 MB each, and larger ones stay in the journal.",
                        self.client.base_url,
                        err.get("message") or f"HTTP {status}",
                    )
                pending.pop("object", None)
                self._save()
                return self._send_file(record, pending)
            if status in (400, 413, 422) or (status == 403 and code == "quota_exceeded"):
                if self._said(f"file-refused:{status}"):
                    log.warning(
                        "Kaimei: refused file %s of run %s (%s); it stays in the journal.",
                        name,
                        self.run_id,
                        err.get("message") or f"HTTP {status}",
                    )
                return 200, None, {}
            found = data.get("file") if isinstance(data, dict) else None
            if status != 201 or not isinstance(found, dict) or not data.get("upload_url"):
                return status, data, headers
            state = {
                "file": str(found.get("id")),
                "url": str(data["upload_url"]),
                "headers": dict(data.get("headers") or {}),
                "expires_at": data.get("expires_at"),
                "put": False,
            }
            pending["object"] = state
            self._save()
        if not state.get("put"):
            status = self._put_object(state, path)
            if status < 0:
                return self._object_failed(name, "it could not be read")
            if status in (400, 403):
                # The URL expired or was refused, or the file is not the one declared: ask for a new URL.
                pending.pop("object", None)
                return self._object_again(pending, name)
            if status >= 500 or status in (408, 429):
                self.failures += 1
                raise _Retry(_backoff(self.failures))
            if status >= 300:
                return self._object_failed(name, f"object storage answered HTTP {status}")
            state["put"] = True
            self._save()
        status, data, headers = self._send_json(
            "POST", f"/v1/runs/{self.run_id}/files/{state['file']}/complete", {}
        )
        code = _error(data).get("code")
        if status == 409 and code == "upload_incomplete":
            state["put"] = False  # PUT it again, to the same URL while it lasts
            return self._object_again(pending, name)
        if status == 404 and code == "file_not_found":
            pending.pop("object", None)  # removed meanwhile (an upload left too long): start over
            self._save()
            raise _Retry(_backoff(max(1, self.failures)))
        if status == 200:
            return 201, data, headers
        return status, data, headers

    def _put_object(self, state: Mapping[str, Any], path: Path) -> int:
        """PUT the file to its presigned URL, read from disk a chunk at a time as it goes. The URL is its own
        credential: the request carries only the headers it was signed with (and the length), never this client's API
        key. The status, or -1 when the file can't be read. Raises ``_Halted`` when ``drain``'s timeout passes
        between two chunks (the state saved before the PUT stays, so it is sent again later)."""
        headers = {str(k): str(v) for k, v in dict(state.get("headers") or {}).items()}
        try:
            handle = path.open("rb")
        except OSError:
            return -1

        def chunks() -> Any:
            while True:
                if self._halted():
                    raise _Halted()
                block = handle.read(PUT_CHUNK)
                if not block:
                    return
                yield block

        try:
            if not any(name.lower() == "content-length" for name in headers):
                # Object storage takes no chunked uploads: the length is said, as httpx does for a file.
                headers["Content-Length"] = str(os.fstat(handle.fileno()).st_size)
            request = httpx.Request(
                "PUT",
                str(state["url"]),
                headers=headers,
                content=chunks(),
                extensions={"timeout": OBJECT_TIMEOUT.as_dict()},
            )
            response = self._http().send(request, auth=None)
            response.close()
        except httpx.HTTPError as exc:
            self.failures += 1
            if self._said("object-unreachable"):
                log.warning(
                    "Kaimei: couldn't send file %s of run %s to object storage (%s); retrying.",
                    path.name,
                    self.run_id,
                    type(exc).__name__,
                )
            raise _Retry(_backoff(self.failures)) from exc
        finally:
            handle.close()
        return response.status_code

    def _object_again(self, pending: Dict[str, Any], name: str) -> Tuple[int, Any, Mapping[str, str]]:
        """Try the file again later, unless object storage refused it (or found it missing) too often already.
        Outages and server errors are waited out as for every other record, and not counted here."""
        tries = int(pending.get("object_tries") or 0) + 1
        pending["object_tries"] = tries
        self._save()
        if tries >= OBJECT_TRIES:
            return self._object_failed(name, f"refused {tries} times")
        self.failures += 1
        raise _Retry(_backoff(self.failures))

    def _object_failed(self, name: str, why: str) -> Tuple[int, Any, Mapping[str, str]]:
        if self._said(f"object-failed:{why}"):
            log.warning(
                "Kaimei: file %s of run %s couldn't be sent to object storage (%s); it stays in the journal at %s.",
                name,
                self.run_id,
                why,
                self.dir,
            )
        return 200, None, {}

    def _send_landscape(self, record: Record) -> Tuple[int, Any, Mapping[str, str]]:
        """``POST /v1/runs/{id}/landscapes`` (contract §7). One Kaimei won't take (over the plan's landscapes, too
        large, or an API without the route) is said once and stays in the journal; it never holds up the rest."""
        body = record.header if isinstance(record.header, dict) else {}
        # Its place in the journal names it, so a resend (an answer lost on the way back) is stored once.
        key = {"Idempotency-Key": f"{self.run_id}.{self.writer}.lsc.{record.start[0]}.{record.start[1]}"}
        status, data, headers = self._send_json("POST", f"/v1/runs/{self.run_id}/landscapes", body, key)
        err = _error(data)
        code = err.get("code")
        no_route = status in (404, 405) and code != "run_not_found"
        refused = status in (400, 413, 422) or (status == 403 and code == "quota_exceeded") or no_route
        if refused:
            if self._said(f"landscape-refused:{status}:{code}"):
                reason = "this Kaimei API has no landscape routes yet" if no_route else (err.get("message") or f"HTTP {status}")
                log.warning(
                    "Kaimei: refused a %s landscape of run %s (%s); it stays in the journal at %s.",
                    body.get("kind"),
                    self.run_id,
                    reason,
                    self.dir,
                )
            return 200, None, {}
        return status, data, headers

    # --- driving it ----------------------------------------------------------------------------------------------------

    def drain(
        self,
        *,
        timeout: Optional[float] = None,
        stall: float = 60.0,
        progress: Optional["Progress"] = None,
    ) -> bool:
        """Send everything in the journal now. ``True`` when all of it got there; ``False`` when uploading stopped,
        ``timeout`` passed, or nothing went through for ``stall`` seconds.

        Never waits past ``timeout``: a step the upload thread is taking is waited for that long at most, and a
        transfer in progress (here or on that thread) stops at its next chunk once it passes; ``upload.json`` keeps
        how far it got, for a later step or ``kaimei sync``."""
        self.finishing = True
        begun = last = time.monotonic()
        deadline = None if timeout is None else begun + timeout
        # Left in place when this gives up, so a transfer still running on another thread stops too.
        self._halt_at = deadline
        while True:
            result = self.step(None if deadline is None else deadline - time.monotonic())
            now = time.monotonic()
            if progress is not None:
                progress.update(self.sent_points)
            if result in (DONE, IDLE):
                self._halt_at = None
                return result == IDLE or self.disabled is None
            if result == SENT:
                last = now
            if deadline is not None and now >= deadline:
                return False
            if now - last > stall:
                return False
            if result == WAIT:
                pause = max(0.01, min(self.next_try - time.monotonic(), 0.5))
                time.sleep(pause if deadline is None else max(0.0, min(pause, deadline - time.monotonic())))
            self.lock.refresh()


class Progress:
    """``kaimei: uploading run_… [#########-----------] 45%  12,345 of 27,000 points`` on stderr."""

    def __init__(self, total: int, label: str, stream: Any = None, enabled: bool = True) -> None:
        self.total = max(0, int(total))
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled
        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._drawn = 0.0
        self.done = 0

    def update(self, done: int) -> None:
        self.done = done
        if not self.enabled or not self._tty:
            return
        now = time.monotonic()
        if now - self._drawn < 0.2:
            return
        self._drawn = now
        self._draw("\r")

    def _draw(self, prefix: str, end: str = "") -> None:
        total = max(self.total, self.done)
        share = 1.0 if total == 0 else min(1.0, self.done / total)
        bar = "#" * int(share * 24) + "-" * (24 - int(share * 24))
        try:
            self.stream.write(
                f"{prefix}kaimei: uploading {self.label} [{bar}] {share:4.0%}  {self.done:,} of {total:,} points{end}"
            )
            self.stream.flush()
        except Exception:  # noqa: BLE001
            pass

    def close(self, ok: bool, note: str = "") -> None:
        if not self.enabled:
            return
        if ok:
            self._draw("\r" if self._tty else "", "  done\n")
        else:
            self._draw("\r" if self._tty else "", f"  stopped{': ' + note if note else ''}\n")


class UploadWorker:
    """One daemon thread per process that drives every live uploader in turn."""

    def __init__(self) -> None:
        self._uploaders: List[Uploader] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_progress = time.monotonic()

    def add(self, uploader: Uploader) -> None:
        with self._lock:
            if uploader not in self._uploaders:
                self._uploaders.append(uploader)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="kaimei-upload", daemon=True)
                self._thread.start()
        self._wake.set()

    def remove(self, uploader: Uploader) -> None:
        """Take an uploader back from the thread. Never waits: a step the thread is taking (a PUT of gigabytes, say)
        goes on until it ends, or until its transfer is stopped by ``drain``'s timeout; ``step`` keeps two threads
        from taking steps at once, and the thread neither steps nor retires an uploader taken back."""
        with self._lock:
            if uploader in self._uploaders:
                self._uploaders.remove(uploader)

    def _listed(self, uploader: Uploader) -> bool:
        with self._lock:
            return uploader in self._uploaders

    def wake(self) -> None:
        self._wake.set()

    def pending(self) -> List[Uploader]:
        with self._lock:
            return list(self._uploaders)

    def wait_all(self, stall: float = 60.0) -> bool:
        """Wait until every uploader has finished, or nothing went through for ``stall`` seconds."""
        self._last_progress = time.monotonic()
        while True:
            left = self.pending()
            if not left:
                return True
            if time.monotonic() - self._last_progress > stall:
                return False
            self._wake.set()
            time.sleep(0.05)

    def _loop(self) -> None:
        touched = time.monotonic()
        while True:
            uploaders = self.pending()
            if not uploaders:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            if time.monotonic() - touched >= 5.0:
                # A run finished in the background has no journal thread touching its upload lock any more.
                touched = time.monotonic()
                for uploader in uploaders:
                    uploader.lock.refresh()
            sent = False
            for uploader in uploaders:
                if not self._listed(uploader):
                    continue  # taken back meanwhile (its run is finishing it)
                # Read before the step: one begun before its run ended may have missed the last records.
                finishing = uploader.finishing
                result = uploader.step()
                if result == SENT:
                    sent = True
                    self._last_progress = time.monotonic()
                elif result == DONE or (result == IDLE and finishing):
                    self._retire(uploader)
            if not sent:
                self._wake.wait(0.2)
                self._wake.clear()

    def _retire(self, uploader: Uploader) -> None:
        with self._lock:
            if uploader not in self._uploaders:
                return  # taken back during its step: whoever took it back ends it (and releases its lock)
            self._uploaders.remove(uploader)
        self._last_progress = time.monotonic()
        uploader.lock.release()
        uploader.done.set()


UPLOADS = UploadWorker()


__all__ = ["LIVE_POINTS", "Progress", "SYNC_POINTS", "UPLOADS", "UploadWorker", "Uploader", "build_body"]
