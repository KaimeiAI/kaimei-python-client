"""Small helpers shared by the training client: ids, times, JSON on disk, file locks, goals."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import socket
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

log = logging.getLogger("kaimei")

#: Where the dashboard of Kaimei's own API lives; ``KAIMEI_DASHBOARD_URL`` points the printed run links elsewhere.
DASHBOARD_URL = "https://dashboard.kaimei.ai"
#: Kaimei's API hosts, and their dashboards. Any other host (a local or self-hosted API) has no known dashboard.
DASHBOARDS = {"api.kaimei.ai": DASHBOARD_URL}
#: The journal root when neither ``dir=`` nor ``KAIMEI_DIR`` says otherwise.
DEFAULT_DIR = "kaimei-runs"

RUN_ID_RE = re.compile(r"^run_[a-z0-9]{8,64}$")
RUN_STATUSES = ("running", "finished", "failed", "crashed", "stopped")
SYNC_MODES = ("live", "after", "offline")
DETAIL_LEVELS = ("metrics", "standard", "full", "max")
EVENT_KINDS = (
    "epoch",
    "eval",
    "checkpoint",
    "lr_change",
    "resume",
    "exception",
    "note",
    "auto_stop",
    "stop_requested",
    "governor",
    "sync",
    "custom",
)
SEVERITIES = ("critical", "high", "medium", "low", "info")
GOALS = ("min", "max", "none")

_MIN_WORDS = ("loss", "error", "perplexity", "mse", "mae", "rmse")
_MAX_WORDS = ("acc", "auc", "f1", "precision", "recall", "reward", "return", "r2", "map", "bleu", "rouge")


def now_ms() -> int:
    return int(time.time() * 1000)


def iso(ms: Optional[float] = None) -> str:
    """An ISO-8601 time with its zone (UTC), now or at ``ms`` epoch milliseconds."""
    moment = datetime.now(timezone.utc) if ms is None else datetime.fromtimestamp(ms / 1000.0, timezone.utc)
    return moment.isoformat()


def new_run_id() -> str:
    return "run_" + secrets.token_hex(10)


def new_writer_id() -> str:
    return "wr_" + secrets.token_hex(8)


#: Kaimei's own optimizer, hardware, throughput and axis keys are measurements, not metrics to improve (as the API
#: has it): ``opt/loss_scale`` holds "loss" but has no better direction.
_NO_GOAL_PREFIXES = ("opt/", "system/", "perf/", "axis/")


def default_goal(key: str) -> str:
    """The contract's default goal for a series key: losses and errors fall, scores rise, the rest is ``none``."""
    if key.startswith(_NO_GOAL_PREFIXES):
        return "none"
    low = key.lower()
    if any(word in low for word in _MIN_WORDS):
        return "min"
    if any(word in low for word in _MAX_WORDS):
        return "max"
    return "none"


def wire_float(value: float) -> Any:
    """A float as the wire carries it: non-finite numbers travel as the strings ``"NaN"``, ``"Infinity"``,
    ``"-Infinity"``."""
    if value != value:
        return "NaN"
    if value == math.inf:
        return "Infinity"
    if value == -math.inf:
        return "-Infinity"
    return value


def from_wire(value: Any) -> Any:
    if value == "NaN":
        return math.nan
    if value == "Infinity":
        return math.inf
    if value == "-Infinity":
        return -math.inf
    return value


def json_safe(value: Any, _depth: int = 0) -> Any:
    """``value`` as plain JSON: NumPy and tensor scalars become numbers, tuples lists, non-finite floats the wire's
    strings, anything else its ``str``. Never raises."""
    try:
        if _depth > 32:
            return str(value)
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return wire_float(value)
        if isinstance(value, dict) or (hasattr(value, "items") and hasattr(value, "keys")):
            return {str(k): json_safe(v, _depth + 1) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [json_safe(v, _depth + 1) for v in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, bytes):
            return f"<{len(value)} bytes>"
        kind = type(value).__module__.split(".", 1)[0]
        if kind in ("numpy", "torch", "jax", "jaxlib", "tensorflow") and hasattr(value, "tolist"):
            count = value.numel() if kind == "torch" else getattr(value, "size", 1)
            if isinstance(count, int) and count <= 64:
                return json_safe(value.tolist(), _depth + 1)
            return f"<{type(value).__name__} of {count} values>"
        if hasattr(value, "__dict__") and type(value).__name__ == "Namespace":
            return json_safe(vars(value), _depth + 1)
        return str(value)
    except Exception:  # noqa: BLE001 - metadata is best effort
        return "<unreadable>"


def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON so a reader sees the old file or the new one, never half of one."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    data = json.dumps(value, indent=1, ensure_ascii=False, default=str)
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows refuses to replace a file another process has open for a moment.
            time.sleep(0.005 * (attempt + 1))
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    for attempt in range(5):
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except FileNotFoundError:
            return None
        except PermissionError:
            time.sleep(0.01 * (attempt + 1))
        except (OSError, ValueError):
            return None
    return None


#: Links followed for one path at most (a loop of links ends here).
_MAX_LINKS = 40


def inside(root: Union[str, "os.PathLike[str]"], path: Union[str, "os.PathLike[str]"]) -> Optional[Path]:
    """``path`` (absolute, or relative to ``root``) with its links followed, when it and every link on the way stay
    inside ``root``; None otherwise, or when it doesn't exist.

    For what a source names that isn't the user's to vouch for (an MLflow run's ``artifact_uri``, a file record in a
    journal someone handed over, a link in a shared folder): nothing outside ``root`` is ever looked at. A path is
    followed one part at a time, each link's target read without opening it, so a UNC path (``\\\\host\\share``,
    which on Windows sends the user's credentials to that host when looked at) or a link out of the folder is refused
    untouched. ``root`` is the folder the user named, links and all."""
    from pathlib import PurePath

    try:
        base = Path(os.path.realpath(os.fspath(root)))
        target = _pure(os.fspath(path))
        if target.anchor:
            # An absolute path names a place under the folder as given (links and all) or as it resolves.
            for prefix in (PurePath(os.path.abspath(os.fspath(root))), base):
                rest = _under(prefix, target)
                if rest is not None:
                    target = PurePath(*rest)
                    break
            else:
                return None  # starts outside the folder: never looked at
        return _follow(base, base, target, [0])
    except (OSError, ValueError, RuntimeError):
        return None


def _under(prefix: Any, path: Any) -> Optional[Tuple[str, ...]]:
    """The parts of ``path`` after ``prefix``, when it starts with it (compared as the OS compares names)."""
    own = [os.path.normcase(part) for part in prefix.parts]
    if [os.path.normcase(part) for part in path.parts[: len(own)]] != own:
        return None
    return tuple(path.parts[len(own) :])


def _pure(text: str) -> Any:
    """A path as text, without the ``\\\\?\\`` prefix Windows gives a junction's target."""
    from pathlib import PurePath

    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return PurePath(text)


def _follow(base: Path, at: Path, path: Any, hops: list) -> Optional[Path]:
    """``path`` from ``at`` (a folder inside ``base`` with no link in it), one part at a time."""
    if path.anchor:
        rest = _under(base, path)  # a link's absolute target
        if rest is None:
            return None  # outside the folder: never looked at
        at = base
    else:
        rest = path.parts
    for part in rest:
        if part in ("", "."):
            continue
        if part == "..":
            if at == base:
                return None
            at = at.parent
            continue
        step = at / part
        info = os.lstat(step)
        if _is_link(info):
            hops[0] += 1
            if hops[0] > _MAX_LINKS:
                return None
            found = _follow(base, at, _pure(os.readlink(step)), hops)
            if found is None:
                return None
            at = found
        else:
            at = step
    return at


def _is_link(info: os.stat_result) -> bool:
    import stat

    if stat.S_ISLNK(info.st_mode):
        return True
    # Windows: a symbolic link, or a directory junction (which lstat reports as a directory).
    tag = getattr(info, "st_reparse_tag", 0)
    return bool(tag) and tag in (getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C), getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))


def files_inside(
    root: Union[str, "os.PathLike[str]"], folder: Union[str, "os.PathLike[str]"], recursive: bool = True
) -> List[Tuple[str, Path]]:
    """Every file under ``folder`` (inside ``root``; only its own with ``recursive=False``), as ``(relative name with
    "/", path)`` sorted by name: links are followed only when they stay inside ``root`` (see :func:`inside`), and a
    linked folder is not descended into."""
    start = inside(root, folder)
    if start is None or not start.is_dir():
        return []
    out: List[Tuple[str, Path]] = []
    pending = [(start, "")]
    while pending:
        current, prefix = pending.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            name = f"{prefix}{entry.name}"
            try:
                info = os.lstat(entry.path)
            except OSError:
                continue
            if _is_link(info):
                target = inside(root, entry.path)
                if target is not None and target.is_file():
                    out.append((name, target))
            elif entry.is_dir(follow_symlinks=False):
                if recursive:
                    pending.append((Path(entry.path), f"{name}/"))
            elif entry.is_file(follow_symlinks=False):
                out.append((name, Path(entry.path)))
    return sorted(out)


def journal_root(directory: Union[str, "os.PathLike[str]", None] = None) -> Path:
    """``dir=``, else ``KAIMEI_DIR``, else ``./kaimei-runs``."""
    chosen = directory if directory is not None else os.environ.get("KAIMEI_DIR") or DEFAULT_DIR
    return Path(chosen).expanduser()


def dashboard_url(base_url: Optional[str] = None) -> Optional[str]:
    """The dashboard of the API at ``base_url`` (Kaimei's when not given): ``KAIMEI_DASHBOARD_URL`` when set, else
    the one Kaimei's own API host has; None for any other host, whose dashboard can't be known (a link to Kaimei's
    would be wrong)."""
    explicit = os.environ.get("KAIMEI_DASHBOARD_URL")
    if explicit:
        return explicit.rstrip("/")
    if not base_url:
        return DASHBOARD_URL
    from urllib.parse import urlparse

    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return None
    return DASHBOARDS.get(host)


def run_url(run_id: str, base_url: Optional[str] = None) -> Optional[str]:
    """A run's page in the dashboard of the API at ``base_url``, or None when that dashboard isn't known."""
    dashboard = dashboard_url(base_url)
    return f"{dashboard}/training/{run_id}" if dashboard else None


def api_base_url(base_url: Optional[str] = None, client: Any = None) -> str:
    """The API a run reports to, found as :class:`kaimei.Kaimei` finds it: ``client``'s, ``base_url``,
    ``KAIMEI_BASE_URL``, what ``kaimei login`` stored, else Kaimei's."""
    if client is not None and getattr(client, "base_url", None):
        return str(client.base_url).rstrip("/")
    if base_url or os.environ.get("KAIMEI_BASE_URL"):
        return str(base_url or os.environ.get("KAIMEI_BASE_URL")).rstrip("/")
    from .._credentials import stored
    from .._http import DEFAULT_BASE_URL

    return str(stored().get("base_url") or DEFAULT_BASE_URL).rstrip("/")


class FileLock:
    """A lock held by keeping a file fresh. The holder touches it every few seconds; one nobody touched for
    ``stale`` seconds (its process was killed) is free to take. Works across processes on every OS without
    asking whether a process id is alive (on Windows, ``os.kill(pid, 0)`` would terminate it)."""

    def __init__(self, path: Path, stale: float = 60.0) -> None:
        self.path = path
        self.stale = stale
        self.token = uuid.uuid4().hex
        self.held = False

    def acquire(self) -> bool:
        body = dumps({"token": self.token, "pid": os.getpid(), "host": socket.gethostname(), "t": now_ms()})
        for _ in range(3):
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                if not self.is_stale():
                    return False
                aside = self.path.with_name(f"{self.path.name}.{self.token}.stale")
                try:
                    os.replace(self.path, aside)
                    os.remove(aside)
                except OSError:
                    return False
                continue
            except OSError:
                return False
            try:
                os.write(fd, body.encode("utf-8"))
            finally:
                os.close(fd)
            self.held = True
            return True
        return False

    def is_stale(self) -> bool:
        return not lock_is_fresh(self.path, self.stale)

    def owned(self) -> bool:
        info = read_json(self.path)
        return isinstance(info, dict) and info.get("token") == self.token

    def refresh(self) -> None:
        if self.held:
            try:
                os.utime(self.path, None)
            except OSError:
                pass

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        try:
            if self.owned():
                os.remove(self.path)
        except OSError:
            pass

    def holder(self) -> Optional[Dict[str, Any]]:
        info = read_json(self.path)
        return info if isinstance(info, dict) else None


def lock_is_fresh(path: Path, stale: float = 60.0) -> bool:
    """Whether some process holds the lock at ``path``: it exists, was touched within ``stale`` seconds, and the
    process it names (on this machine) is not known to be gone."""
    try:
        if time.time() - os.path.getmtime(path) > stale:
            return False
    except OSError:
        return False
    info = read_json(path)
    if isinstance(info, dict) and info.get("host") == socket.gethostname():
        pid = info.get("pid")
        if isinstance(pid, int) and pid != os.getpid() and _pid_alive(pid) is False:
            return False
    return True


def _pid_alive(pid: int) -> Optional[bool]:
    """Whether a process id is running, or None when this platform can't tell safely (on Windows ``os.kill(pid, 0)``
    would terminate the process, so it is asked with ``OpenProcess``)."""
    return process_info(pid)[0]


def process_info(pid: int) -> Tuple[Optional[bool], Optional[float]]:
    """Whether process ``pid`` is running on this machine, and when it started (epoch seconds); each None when this
    platform can't tell."""
    try:
        import psutil

        try:
            process = psutil.Process(pid)
            if process.status() == psutil.STATUS_ZOMBIE:
                return False, None
            return True, float(process.create_time())
        except psutil.NoSuchProcess:
            return False, None
        except Exception:  # noqa: BLE001 - access denied and the like: it exists
            return bool(psutil.pid_exists(pid)), None
    except ImportError:
        pass
    if os.name == "nt":
        return _windows_process(pid)
    if os.name == "posix":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False, None
        except PermissionError:
            pass  # another user's process: it runs
        except OSError:
            return None, None
        state, started = _proc_stat(pid)
        return (False, None) if state == "Z" else (True, started)
    return None, None


def _proc_stat(pid: int) -> Tuple[Optional[str], Optional[float]]:
    """Linux without psutil: process ``pid``'s state letter and start time (epoch seconds) from ``/proc``, as psutil
    reads them (the boot time plus the start's clock ticks since boot); (None, None) where there is no ``/proc``."""
    import sys

    if sys.platform == "win32":  # no /proc, and no os.sysconf for mypy to find
        return None, None
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            # The command name, in parentheses, may hold spaces and parentheses: the fields start after the last ")".
            fields = handle.read().rsplit(b")", 1)[1].split()
        with open("/proc/stat", "rb") as handle:
            boot = next(float(line.split()[1]) for line in handle if line.startswith(b"btime "))
        state = fields[0].decode("ascii", "replace")
        return state, boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")  # field 22 of the line: starttime
    except (OSError, ValueError, IndexError, StopIteration, AttributeError):
        return None, None


def _windows_process(pid: int) -> Tuple[Optional[bool], Optional[float]]:
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            error = ctypes.get_last_error()  # type: ignore[attr-defined]
            return (False if error == 87 else True if error == 5 else None), None  # no such process / access denied
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None, None
            times = [wintypes.FILETIME() for _ in range(4)]
            started = None
            if kernel32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime  # 100 ns since 1601
                started = ticks / 1e7 - 11644473600.0
            return code.value == 259, started  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return None, None


def holder_alive(path: Path) -> bool:
    """Whether a lock's holder may still be at work, judged by more than the lock's age: one touched within a minute,
    or one held by a process still running on this machine however old it looks (a suspended laptop, or a paused
    process, touches nothing), unless that process id now belongs to a process started after the lock was taken."""
    if lock_is_fresh(path):
        return True
    info = read_json(path)
    if not isinstance(info, dict) or info.get("host") != socket.gethostname() or not isinstance(info.get("pid"), int):
        return False
    pid = int(info["pid"])
    if pid == os.getpid():
        return True
    alive, started = process_info(pid)
    if not alive:
        return False
    taken = info.get("t")
    return not (isinstance(taken, (int, float)) and started is not None and started > taken / 1000.0 + 1.0)


class Once:
    """Say a thing once per key (a warning repeated every batch would drown the training's own output)."""

    def __init__(self) -> None:
        self._said: Set[str] = set()
        self._lock = threading.Lock()

    def __call__(self, key: str) -> bool:
        with self._lock:
            if key in self._said:
                return False
            self._said.add(key)
            return True

    def forget(self, key: str) -> None:
        with self._lock:
            self._said.discard(key)


WARNED = Once()


def warn_once(key: str, message: str, *args: Any, **kwargs: Any) -> None:
    if WARNED(key):
        log.warning(message, *args, **kwargs)


__all__ = [
    "DASHBOARDS",
    "DASHBOARD_URL",
    "DEFAULT_DIR",
    "DETAIL_LEVELS",
    "EVENT_KINDS",
    "FileLock",
    "GOALS",
    "Once",
    "RUN_ID_RE",
    "RUN_STATUSES",
    "SEVERITIES",
    "SYNC_MODES",
    "api_base_url",
    "atomic_write_json",
    "dashboard_url",
    "default_goal",
    "dumps",
    "files_inside",
    "from_wire",
    "holder_alive",
    "inside",
    "iso",
    "journal_root",
    "json_safe",
    "lock_is_fresh",
    "log",
    "new_run_id",
    "new_writer_id",
    "now_ms",
    "process_info",
    "read_json",
    "run_url",
    "warn_once",
    "wire_float",
]
