"""Versioned artifacts (contract §16): datasets and models logged with a run, and the versions a run uses.

``run.log_artifact("data/", name="digits", type="dataset", aliases=["best"])`` reads the files now, on the calling
thread, copying each into the run's journal (``artifacts/<sha256>``, one copy per content) while it hashes it, a
block at a time: the version is the files as they were at the call, and nothing is read whole into memory. The
journal then holds an ``artifact`` record (the manifest), and the uploader sends it like any other record: the
manifest first (``POST /v1/artifacts``), then only the files Kaimei says it lacks (up to 16 MB through the API, larger
ones straight to object storage through an upload URL), then the commit. How far it got is kept in ``upload.json``,
so a crash or ``kaimei sync`` carries on from there.

``run.use_artifact("digits:best")`` resolves the version now, records the use (through the journal, so an offline
run records it when synced) and downloads it into ``<journal root>/.artifacts/<artifact id>/v<N>/``, checking each
file's SHA-256 as it streams in; a copy already there is used as it is.

Nothing here raises into training: an API without these routes, without object storage for a large file, out of
storage, or unreachable is said once, the record stays in the journal, and ``use_artifact`` answers ``None`` when it
can't get the files.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from urllib.parse import quote

import httpx

from ._util import atomic_write_json, inside, iso, json_safe, log, read_json, warn_once
from .journal import T_ARTIFACT, T_ARTIFACT_USE, Record

if TYPE_CHECKING:
    from .run import Run
    from .uploader import Uploader

#: The journal folder holding artifact files, by SHA-256.
ARTIFACTS_DIR = "artifacts"
#: The folder under the journal root that downloaded versions go to.
CACHE_DIR = ".artifacts"
MARKER = ".kaimei-artifact.json"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
#: As the API: files in one version, and the largest file (one PUT to object storage).
MAX_FILES = 10_000
MAX_FILE_BYTES = 5_000_000_000
#: Files up to this size are sent to the API; larger ones need its object storage.
SENT_BYTES = 16 * 1024 * 1024
BLOCK = 1 << 20
#: A commit Kaimei answers ``blobs_missing`` to this often (files lost on the way) before the version is left.
COMMIT_TRIES = 4
DOWNLOAD_TIMEOUT = httpx.Timeout(300.0, connect=10.0)
DOWNLOAD_TRIES = 3

Entry = Dict[str, Any]

#: File types from Python's own table, the same on every computer. ``mimetypes.guess_type`` also reads Windows'
#: registry, which gives some files another program's type (a ``.csv`` became ``application/vnd.ms-excel``).
_CONTENT_TYPES = mimetypes.MimeTypes()


# --- logging a version ---------------------------------------------------------------------------------------------


def _copy_hashing(source: Path, folder: Path) -> Tuple[str, int]:
    """Copy ``source`` into ``folder`` as ``<sha256>`` while hashing it, a block at a time. ``(sha256, size)``."""
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f".part-{secrets.token_hex(6)}"
    digest = hashlib.sha256()
    size = 0
    try:
        with source.open("rb") as reader, temporary.open("wb") as writer:
            for block in iter(lambda: reader.read(BLOCK), b""):
                digest.update(block)
                writer.write(block)
                size += len(block)
        sha = digest.hexdigest()
        target = folder / sha
        if target.is_file() and target.stat().st_size == size:
            temporary.unlink()
        else:
            os.replace(temporary, target)
        return sha, size
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def walk(path: Union[str, "os.PathLike[str]"], prefix: str = "") -> List[Tuple[str, Path]]:
    """``(path in the artifact, file)`` for a file (its name) or every file under a folder (relative paths, ``/``),
    sorted. Links to folders are not followed."""
    root = Path(path)
    lead = prefix.strip("/")
    if root.is_file():
        name = lead or root.name
        return [(name, root)]
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    found: List[Tuple[str, Path]] = []
    for folder, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            file = Path(folder) / name
            if not file.is_file():
                continue
            relative = file.relative_to(root).as_posix()
            found.append((f"{lead}/{relative}" if lead else relative, file))
    return found


def check_aliases(aliases: Iterable[Any]) -> List[str]:
    chosen: List[str] = []
    for alias in aliases or ():
        text = str(alias).strip()
        if text == "latest" or not text or text in chosen:
            continue
        if not ALIAS_RE.match(text) or re.fullmatch(r"v\d+", text):
            warn_once(f"artifact-alias:{text}", "Kaimei: %r can't be an artifact alias; left out.", text)
            continue
        chosen.append(text)
    return chosen


def digest_of(manifest: Sequence[Entry]) -> str:
    """The version's digest as Kaimei computes it: the SHA-256 of each entry's path, SHA-256, size and reference."""
    rows = [[e["path"], e.get("sha256"), e.get("size"), e.get("ref")] for e in sorted(manifest, key=lambda e: e["path"])]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def stage(
    run: "Run",
    files: Sequence[Tuple[str, Path]],
    *,
    name: str,
    type: str,
    aliases: Iterable[Any] = (),
    metadata: Optional[Mapping[str, Any]] = None,
    description: Optional[str] = None,
    references: Sequence[Entry] = (),
) -> Optional[Dict[str, Any]]:
    """Copy the files into the run's journal and return the ``artifact`` record's header, or None (said why)."""
    if not NAME_RE.match(name or "") or name.lower() in ("blobs", "versions"):
        warn_once(
            f"artifact-name:{name}",
            "Kaimei: %r can't be an artifact name (1 to 128 letters, digits, dots, dashes or underscores); not logged.",
            name,
        )
        return None
    if not NAME_RE.match(type or "") or len(type) > 64:
        warn_once(f"artifact-type:{type}", "Kaimei: %r can't be an artifact type; %r not logged.", type, name)
        return None
    paths = [path for path, _file in files] + [entry["path"] for entry in references]
    if len(set(paths)) != len(paths):
        warn_once(f"artifact-dup:{name}", "Kaimei: artifact %r lists a path twice; not logged.", name)
        return None
    if not paths:
        warn_once(f"artifact-empty:{name}", "Kaimei: artifact %r has no files; not logged.", name)
        return None
    if len(paths) > MAX_FILES:
        warn_once(f"artifact-files:{name}", "Kaimei: artifact %r has over %d files; not logged.", name, MAX_FILES)
        return None
    folder = Path(run.dir) / ARTIFACTS_DIR
    manifest: List[Entry] = []
    for path, file in files:
        if file.stat().st_size > MAX_FILE_BYTES:
            warn_once(f"artifact-size:{name}", "Kaimei: %s in artifact %r is over 5 GB; not logged.", path, name)
            return None
        sha, size = _copy_hashing(file, folder)
        content_type = _CONTENT_TYPES.guess_type(path)[0] or "application/octet-stream"
        manifest.append({"path": path, "size": size, "sha256": sha, "content_type": content_type})
    manifest.extend(dict(entry) for entry in references)
    manifest.sort(key=lambda e: e["path"])
    header: Dict[str, Any] = {
        "ref": secrets.token_hex(8),
        "name": name,
        "type": type,
        "project": run.project,
        "aliases": check_aliases(aliases),
        "metadata": json_safe(dict(metadata or {})),
        "manifest": manifest,
        "digest": digest_of(manifest),
        "logged_at": iso(),
    }
    if description:
        header["description"] = str(description)
    return header


# --- sending it --------------------------------------------------------------------------------------------------------


def send(uploader: "Uploader", record: Record, pending: Dict[str, Any]) -> Tuple[int, Any, Mapping[str, str]]:
    """Send one artifact or artifact-use record. Answers 200 when the record is done with (sent, or left in the
    journal with a warning); raises the uploader's retry or stop for anything to try again."""
    if record.type == T_ARTIFACT_USE:
        return _send_use(uploader, record)
    if record.type == T_ARTIFACT:
        return _send_artifact(uploader, record, pending)
    return 200, None, {}


def _error(data: Any) -> Dict[str, Any]:
    from .uploader import _error as error

    return error(data)


def _no_routes(uploader: "Uploader", status: int) -> Tuple[int, Any, Mapping[str, str]]:
    uploader._no_artifacts = True
    if uploader._said("artifact-routes"):
        log.warning(
            "Kaimei: this Kaimei API (%s) has no artifact routes yet (HTTP %s); run %s keeps its artifacts in its "
            "journal at %s.",
            uploader.client.base_url,
            status,
            uploader.run_id,
            uploader.dir,
        )
    return 200, None, {}


def _left(uploader: "Uploader", name: str, why: str) -> Tuple[int, Any, Mapping[str, str]]:
    if uploader._said(f"artifact-left:{name}:{why}"):
        log.warning(
            "Kaimei: artifact %r of run %s wasn't sent (%s); it stays in the journal at %s.",
            name,
            uploader.run_id,
            why,
            uploader.dir,
        )
    return 200, None, {}


def _key(uploader: "Uploader", record: Record, what: str) -> Dict[str, str]:
    return {"Idempotency-Key": f"{uploader.run_id}.{uploader.writer}.{what}.{record.start[0]}.{record.start[1]}"}


def _send_artifact(uploader: "Uploader", record: Record, pending: Dict[str, Any]) -> Tuple[int, Any, Mapping[str, str]]:
    from .uploader import _backoff, _More, _Retry

    if getattr(uploader, "_no_artifacts", False):
        return 200, None, {}
    header = record.header if isinstance(record.header, dict) else {}
    name = str(header.get("name") or "artifact")
    state = pending.get("artifact")
    if not isinstance(state, dict) or not state.get("version"):
        asked = int(pending.get("artifact_asked") or 0) + 1
        pending["artifact_asked"] = asked
        body: Dict[str, Any] = {
            "name": name,
            "type": header.get("type") or "dataset",
            "run": uploader.run_id,
            "aliases": list(header.get("aliases") or []),
            "metadata": header.get("metadata") or {},
            "manifest": [
                {k: v for k, v in entry.items() if k in ("path", "size", "sha256", "content_type", "ref")}
                for entry in header.get("manifest") or []
            ],
        }
        if header.get("project"):
            body["project"] = header["project"]
        if header.get("description"):
            body["description"] = header["description"]
        status, data, headers = uploader._send_json("POST", "/v1/artifacts", body, _key(uploader, record, f"art{asked}"))
        code = _error(data).get("code")
        if status in (200, 201) and isinstance(data, dict):
            return 200, data, headers
        if status == 202 and isinstance(data, dict):
            state = {
                "version": str(data.get("id")),
                "artifact": str((data.get("artifact") or {}).get("id")),
                "missing": [str(sha) for sha in data.get("missing") or []],
                "commits": 0,
            }
            pending["artifact"] = state
            uploader._save()
        elif status == 404 and code == "run_not_found":
            uploader._missing_run(data)
        elif status in (404, 405) and code != "project_not_found":
            return _no_routes(uploader, status)
        elif status == 403 and code == "quota_exceeded":
            return _left(uploader, name, f"{_error(data).get('message') or 'a plan limit was reached'}")
        elif status in (400, 404, 409, 413, 415, 422):
            return _left(uploader, name, f"{_error(data).get('message') or f'HTTP {status}'}")
        else:
            uploader._refused(status, data, headers)
    assert isinstance(state, dict)
    if state["missing"]:
        # One file per step: a step is never more than one transfer, so whoever waits on the uploader waits for one.
        sha = str(state["missing"][0])
        # Only a file inside this journal's folder, as for run files: a journal handed over must not name others.
        path = inside(uploader.dir, f"{ARTIFACTS_DIR}/{sha}") if re.fullmatch(r"[0-9a-f]{64}", sha) else None
        if path is None or not path.is_file():
            return _left(uploader, name, f"its file {sha[:12]}… is not in the journal")
        why = _send_blob(uploader, record, state, sha, path)
        if why is not None:
            return _left(uploader, name, why)
        state["missing"].pop(0)
        uploader._save()
        if state["missing"]:
            raise _More()
    commit = f"/v1/artifacts/{state['artifact']}/versions/{state['version']}/commit"
    status, data, headers = uploader._send_json("POST", commit, {})
    err = _error(data)
    if status == 200:
        return 200, data, headers
    if status == 409 and err.get("code") == "blobs_missing":
        state["commits"] = int(state.get("commits") or 0) + 1
        missing = (err.get("details") or {}).get("missing") or []
        if state["commits"] >= COMMIT_TRIES or not missing:
            return _left(uploader, name, "Kaimei kept finding its files missing")
        state["missing"] = [str(sha) for sha in missing]
        uploader._save()
        uploader.failures += 1
        raise _Retry(_backoff(uploader.failures))
    if status == 404 and err.get("code") in ("artifact_version_not_found", "artifact_not_found"):
        # Left pending too long and removed: start again from the manifest.
        pending.pop("artifact", None)
        uploader._save()
        uploader.failures += 1
        raise _Retry(_backoff(uploader.failures))
    if status in (400, 409, 422):
        return _left(uploader, name, err.get("message") or f"HTTP {status}")
    uploader._refused(status, data, headers)
    return 200, None, {}  # pragma: no cover - _refused always raises


def _send_blob(uploader: "Uploader", record: Record, state: Dict[str, Any], sha: str, path: Path) -> Optional[str]:
    """Send one file Kaimei lacks. None when it is there; else why it can't be (the artifact stays in the journal).
    Outages and server errors raise the uploader's retry."""
    from .uploader import OBJECT_TRIES, _backoff, _expired, _Retry

    size = path.stat().st_size
    if size <= SENT_BYTES:
        with path.open("rb") as handle:
            status, data, headers = uploader._request(
                "POST",
                "/v1/artifacts/blobs",
                data={"sha256": sha},
                files={"file": (sha, handle, "application/octet-stream")},
            )
        if status in (200, 201):
            return None
        err = _error(data)
        if status == 403 and err.get("code") == "quota_exceeded":
            return str(err.get("message") or "a plan limit was reached")
        if status in (400, 413, 415, 422):
            return str(err.get("message") or f"HTTP {status}")
        uploader._refused(status, data, headers)
    if uploader._no_object_store:
        return "a file is over 16 MB, and this Kaimei API takes larger files only with object storage"
    upload = state.get("object")
    if not isinstance(upload, dict) or upload.get("sha") != sha or (not upload.get("put") and _expired(upload.get("expires_at"))):
        asked = int(state.get("object_asked") or 0) + 1
        state["object_asked"] = asked
        key = _key(uploader, record, f"artblob{asked}")
        status, data, headers = uploader._send_json(
            "POST", "/v1/artifacts/blobs/uploads", {"sha256": sha, "size": size}, key
        )
        err = _error(data)
        if status == 200 and isinstance(data, dict):
            return None  # Kaimei has it already
        if status == 501 or status in (404, 405):
            uploader._no_object_store = True
            return "a file is over 16 MB, and this Kaimei API takes larger files only with object storage"
        if status == 403 and err.get("code") == "quota_exceeded":
            return str(err.get("message") or "a plan limit was reached")
        if status in (400, 413, 422):
            return str(err.get("message") or f"HTTP {status}")
        if status != 201 or not isinstance(data, dict) or not data.get("upload_url"):
            uploader._refused(status, data, headers)
        upload = {
            "sha": sha,
            "url": str(data["upload_url"]),
            "headers": dict(data.get("headers") or {}),
            "expires_at": data.get("expires_at"),
            "put": False,
        }
        state["object"] = upload
        uploader._save()
    if not upload.get("put"):
        status = uploader._put_object(upload, path)
        if status < 0:
            return "a file of it can't be read from the journal"
        if status in (400, 403):
            state.pop("object", None)
            return _object_again(uploader, state, OBJECT_TRIES)
        if status >= 500 or status in (408, 429):
            uploader.failures += 1
            raise _Retry(_backoff(uploader.failures))
        if status >= 300:
            return f"object storage answered HTTP {status}"
        upload["put"] = True
        uploader._save()
    status, data, headers = uploader._send_json("POST", f"/v1/artifacts/blobs/{sha}/complete", {})
    code = _error(data).get("code")
    if status == 200:
        state.pop("object", None)
        return None
    if status == 409 and code == "upload_incomplete":
        upload["put"] = False
        return _object_again(uploader, state, OBJECT_TRIES)
    if status == 404 and code == "blob_not_found":
        state.pop("object", None)
        uploader._save()
        uploader.failures += 1
        raise _Retry(_backoff(uploader.failures))
    uploader._refused(status, data, headers)
    return None  # pragma: no cover - _refused always raises


def _object_again(uploader: "Uploader", state: Dict[str, Any], most: int) -> Optional[str]:
    from .uploader import _backoff, _Retry

    tries = int(state.get("object_tries") or 0) + 1
    state["object_tries"] = tries
    uploader._save()
    if tries >= most:
        return f"object storage refused a file {tries} times"
    uploader.failures += 1
    raise _Retry(_backoff(uploader.failures))


def _send_use(uploader: "Uploader", record: Record) -> Tuple[int, Any, Mapping[str, str]]:
    if getattr(uploader, "_no_artifacts", False):
        return 200, None, {}
    header = record.header if isinstance(record.header, dict) else {}
    body: Dict[str, Any] = {}
    if header.get("version_id"):
        body["version"] = header["version_id"]
    else:
        body["artifact"] = header.get("ref")
        if header.get("project"):
            body["project"] = header["project"]
    status, data, headers = uploader._send_json("POST", f"/v1/runs/{uploader.run_id}/artifact-uses", body)
    code = _error(data).get("code")
    if status in (200, 201):
        return 200, data, headers
    if status == 404 and code == "run_not_found":
        uploader._missing_run(data)
    if status in (404, 405) and code not in ("artifact_not_found", "artifact_version_not_found", "project_not_found"):
        return _no_routes(uploader, status)
    if status in (400, 404, 409, 422):
        if uploader._said(f"artifact-use:{header.get('ref')}"):
            log.warning(
                "Kaimei: couldn't record that run %s used %s: %s",
                uploader.run_id,
                header.get("ref"),
                _error(data).get("message") or status,
            )
        return 200, None, {}
    uploader._refused(status, data, headers)
    return 200, None, {}  # pragma: no cover - _refused always raises


# --- using a version -------------------------------------------------------------------------------------------------


def split_ref(text: str, project: Optional[str]) -> Tuple[str, Optional[str]]:
    """``"[entity/][project/]name[:vN|:alias]"`` as ``(name[:selector], project)``; ``project`` when none is named."""
    parts = [part for part in str(text).strip().split("/") if part]
    if not parts:
        raise ValueError("An artifact is named name, name:v3 or name:alias.")
    if len(parts) >= 2:
        project = parts[-2]
    return parts[-1], project


def resolve(http: httpx.Client, ref: str, project: Optional[str]) -> Tuple[int, Any]:
    params = {"project": project} if project else None
    response = http.get(f"/v1/artifacts/{quote(ref, safe=':')}", params=params, timeout=DOWNLOAD_TIMEOUT)
    try:
        data = response.json() if response.content else None
    except ValueError:
        data = None
    return response.status_code, data


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _target(dest: Path, path: str) -> Optional[Path]:
    """Where a manifest path goes under ``dest``, or None when it could land anywhere else: an absolute path, a part
    that is empty, ``.`` or ``..``, or that holds a colon (Windows reads ``D:evil.bat`` as a file on drive D, and
    ``a:b`` as a stream) or a backslash, or a path that resolves (links and all) outside ``dest``."""
    parts = path.split("/")
    if not path or any(part in ("", ".", "..") or ":" in part or "\\" in part or "\x00" in part for part in parts):
        return None
    target = dest.joinpath(*parts)
    try:
        # abspath first: Python 3.9's resolve() leaves a relative path that doesn't exist yet relative on Windows.
        base = Path(os.path.abspath(dest)).resolve()
        where = Path(os.path.abspath(target)).resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    if where == base or not where.is_relative_to(base):
        return None
    return target


class UnsafePath(ValueError):
    """A version's manifest names a path outside its folder: nothing of it is downloaded."""


def _fetch(http: httpx.Client, version_id: str, entry: Entry, target: Path) -> None:
    """Stream one file into ``target``, checking its SHA-256; raises ``ValueError`` when the bytes are wrong."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.part-{secrets.token_hex(4)}")
    try:
        params = {"path": entry["path"]}
        request = http.build_request("GET", f"/v1/artifacts/{version_id}/file", params=params, timeout=DOWNLOAD_TIMEOUT)
        response = http.send(request, stream=True, follow_redirects=False)
        try:
            if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
                response.close()
                # A presigned URL is its own credential: sent without this client's API key.
                plain = httpx.Request("GET", response.headers["location"], extensions={"timeout": DOWNLOAD_TIMEOUT.as_dict()})
                response = http.send(plain, stream=True, auth=None, follow_redirects=False)
            if response.status_code != 200:
                response.read()
                raise httpx.HTTPStatusError(f"HTTP {response.status_code}", request=response.request, response=response)
            digest = hashlib.sha256()
            with temporary.open("wb") as writer:
                for block in response.iter_bytes(BLOCK):
                    digest.update(block)
                    writer.write(block)
        finally:
            response.close()
        if digest.hexdigest() != entry.get("sha256"):
            raise ValueError(f"{entry['path']} arrived with another SHA-256")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def download(http: httpx.Client, version: Mapping[str, Any], dest: Path) -> Path:
    """Download a version's files into ``dest`` (each checked against its SHA-256; files already there and right are
    kept). Raises when a file can't be had, and ``UnsafePath`` (before anything is written) when the manifest names a
    path that isn't inside ``dest``."""
    manifest = [entry for entry in version.get("manifest") or [] if isinstance(entry, dict)]
    files: List[Tuple[Entry, Path]] = []
    for entry in manifest:
        if "ref" in entry:
            continue
        target = _target(dest, str(entry.get("path")))
        if target is None:
            raise UnsafePath(
                f"its manifest names {entry.get('path')!r}, which is not a path inside the artifact's folder; "
                "nothing of it was written"
            )
        files.append((entry, target))
    references = len(manifest) - len(files)
    marker = read_json(dest / MARKER)
    if isinstance(marker, dict) and marker.get("id") == version.get("id") and marker.get("digest") == version.get("digest"):
        if all(target.is_file() and target.stat().st_size == int(entry.get("size") or 0) for entry, target in files):
            return dest
    dest.mkdir(parents=True, exist_ok=True)
    for entry, target in files:
        if target.is_file() and target.stat().st_size == int(entry.get("size") or 0) and _file_sha256(target) == entry.get("sha256"):
            continue
        for attempt in range(DOWNLOAD_TRIES):
            try:
                _fetch(http, str(version["id"]), entry, target)
                break
            except (httpx.TransportError, ValueError):
                if attempt == DOWNLOAD_TRIES - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500 or attempt == DOWNLOAD_TRIES - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))
    if references:
        warn_once(
            f"artifact-references:{version.get('id')}",
            "Kaimei: %d file(s) of %s are references (URIs Kaimei recorded, never copied); fetch them from there.",
            references,
            (version.get("artifact") or {}).get("name"),
        )
    atomic_write_json(dest / MARKER, {"id": version.get("id"), "digest": version.get("digest"), "at": iso()})
    return dest


def _folder_name(text: str) -> str:
    """``text`` as one folder name: as it is when it is a plain name, else a hash of it (never a path elsewhere)."""
    return text if NAME_RE.fullmatch(text) else hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_dir(root: Path, version: Mapping[str, Any]) -> Path:
    artifact = (version.get("artifact") or {}).get("id") or "artifact"
    label = version.get("label") or version.get("id")
    return Path(root) / CACHE_DIR / _folder_name(str(artifact)) / _folder_name(str(label))


def _index_key(ref: str, project: Optional[str]) -> str:
    return f"{project or ''}/{ref}"


def remember(root: Path, ref: str, project: Optional[str], version: Mapping[str, Any], dest: Path) -> None:
    index_path = Path(root) / CACHE_DIR / "index.json"
    try:
        index = read_json(index_path)
        index = index if isinstance(index, dict) else {}
        index[_index_key(ref, project)] = {"version": version.get("id"), "path": str(dest), "at": iso()}
        index_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(index_path, index)
    except OSError:
        pass


def remembered(root: Path, ref: str, project: Optional[str]) -> Optional[Path]:
    """The copy this reference last downloaded to, when it is still there whole."""
    index = read_json(Path(root) / CACHE_DIR / "index.json")
    found = index.get(_index_key(ref, project)) if isinstance(index, dict) else None
    if not isinstance(found, dict) or not found.get("path"):
        return None
    dest = Path(str(found["path"]))
    marker = read_json(dest / MARKER)
    return dest if isinstance(marker, dict) and marker.get("id") == found.get("version") else None


def use(run: "Run", ref_text: str, *, download_files: bool = True, root: Optional[Path] = None) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """``run.use_artifact``: ``(the version, where its files are)``; either may be None (said why). Never raises."""
    try:
        ref, project = split_ref(ref_text, run.project)
    except ValueError as exc:
        warn_once(f"artifact-ref:{ref_text}", "Kaimei: %s (%r)", exc, ref_text)
        return None, None
    cache_root = Path(root) if root is not None else Path(run.dir).parent
    http = run._http_client()
    version: Optional[Dict[str, Any]] = None
    why = "this run is offline" if http is None else ""
    #: Kaimei answered that there is no such artifact (or version): no use to record.
    absent = False
    if http is not None:
        try:
            status, data = resolve(http, ref, project)
            code = _error(data).get("code")
            if status == 200 and isinstance(data, dict):
                version = data
            elif status in (404, 405) and code not in ("artifact_not_found", "artifact_version_not_found", "project_not_found"):
                why = f"this Kaimei API has no artifact routes yet (HTTP {status})"
            else:
                why = str(_error(data).get("message") or f"HTTP {status}").rstrip(".")
                absent = status in (400, 404)
        except httpx.HTTPError as exc:
            why = f"Kaimei can't be reached ({type(exc).__name__})"
    if version is None:
        if not absent:
            # Offline or unreachable: the use is recorded by name, and Kaimei finds the version when it is sent.
            run._append(("U", {"ref": ref, "project": project, "time": iso()}))
        cached = remembered(cache_root, ref, project)
        if cached is not None:
            warn_once(f"artifact-cached:{ref}", "Kaimei: can't look up artifact %s (%s); using the copy at %s.", ref, why, cached)
            return None, cached
        warn_once(f"artifact-use:{ref}", "Kaimei: can't use artifact %s: %s.", ref, why)
        return None, None
    run._append(("U", {"ref": ref, "project": project, "version_id": version.get("id"), "time": iso()}))
    if not download_files:
        return version, None
    dest = cache_dir(cache_root, version)
    assert http is not None
    try:
        download(http, version, dest)
    except Exception as exc:  # noqa: BLE001 - training goes on; the caller hears None
        warn_once(f"artifact-download:{ref}", "Kaimei: couldn't download artifact %s: %s", ref, exc)
        return version, None
    remember(cache_root, ref, project, version, dest)
    return version, dest


def copy_tree(source: Path, dest: Path) -> Path:
    """A downloaded version's files copied to ``dest`` (W&B's ``artifact.download(root=)``), marker left out."""
    dest.mkdir(parents=True, exist_ok=True)
    for file in sorted(source.rglob("*")):
        if file.is_file() and file.name != MARKER and ".part-" not in file.name:
            target = dest / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    return dest


__all__ = ["ARTIFACTS_DIR", "CACHE_DIR", "digest_of", "download", "send", "split_ref", "stage", "use", "walk"]
