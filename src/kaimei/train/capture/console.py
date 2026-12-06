"""Console capture: ``sys.stdout`` and ``sys.stderr`` are wrapped so every line printed also goes to the current
run, with common token formats scrubbed. Output still reaches the terminal unchanged. ``console=False`` leaves the
streams alone."""

from __future__ import annotations

import os
import sys
import threading
from typing import Any, Callable, Optional

from .._mask import scrub_text

#: A line longer than this is sent in pieces.
MAX_LINE = 8192

Sink = Callable[[str, str], None]


class Tee:
    """Writes go to the wrapped stream first, then whole lines to the sink. A carriage return (a progress bar
    redrawing itself) keeps only the text after it, so a bar becomes one line, not hundreds."""

    def __init__(self, stream: Any, name: str, sink: Sink) -> None:
        self._stream = stream
        self._name = name
        self._sink = sink
        self._partial = ""
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self.active = True

    def write(self, text: Any) -> Any:
        written = self._stream.write(text)
        if self.active and isinstance(text, str) and os.getpid() == self._pid:
            try:
                self._capture(text)
            except Exception:  # noqa: BLE001 - printing must never fail because of Kaimei
                pass
        return written

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._stream.flush()

    def _capture(self, text: str) -> None:
        with self._lock:
            data = self._partial + text
            lines = data.split("\n")
            self._partial = lines.pop()
            if len(self._partial) > MAX_LINE:
                lines.append(self._partial)
                self._partial = ""
        for line in lines:
            line = line.rsplit("\r", 1)[-1]
            if not line:
                continue
            for start in range(0, len(line), MAX_LINE):
                self._sink(self._name, scrub_text(line[start : start + MAX_LINE]))

    def drain(self) -> None:
        with self._lock:
            rest, self._partial = self._partial.rsplit("\r", 1)[-1], ""
        if rest:
            self._sink(self._name, scrub_text(rest[:MAX_LINE]))

    def __getattr__(self, name: str) -> Any:
        if name == "_stream":  # not set (a copy made without __init__): no endless recursion through here
            raise AttributeError(name)
        return getattr(self._stream, name)

    # Explicit, because some libraries look these up on the class.
    def isatty(self) -> bool:
        return bool(self._stream.isatty())

    def fileno(self) -> int:
        return int(self._stream.fileno())

    @property
    def encoding(self) -> Optional[str]:
        return getattr(self._stream, "encoding", None)


_lock = threading.Lock()
_installed: Optional[tuple] = None
_users = 0
#: Every Tee ever put in place, kept for the life of the process. CPython's print() holds only a borrowed reference to
#: sys.stdout while it calls write and flush, so a thread printing while a run finishes (and the streams are put
#: back) would go on using a freed Tee: an AttributeError at best, an access violation at worst (found end to end:
#: an on_finding callback that printed, on Windows). A retired Tee just writes through to the stream it wraps.
_retired: list = []


def install(sink: Sink) -> None:
    """Start sending console lines to ``sink(stream, text)``; counted, so several runs can share it."""
    global _installed, _users
    with _lock:
        _users += 1
        if _installed is not None:
            return
        out = Tee(sys.stdout, "stdout", sink) if sys.stdout is not None else None
        err = Tee(sys.stderr, "stderr", sink) if sys.stderr is not None else None
        _retired.extend(tee for tee in (out, err) if tee is not None)
        if out is not None:
            sys.stdout = out  # type: ignore[assignment]
        if err is not None:
            sys.stderr = err  # type: ignore[assignment]
        _installed = (out, err)


def uninstall() -> None:
    global _installed, _users
    with _lock:
        _users = max(0, _users - 1)
        if _users or _installed is None:
            return
        out, err = _installed
        _installed = None
    for tee, name in ((out, "stdout"), (err, "stderr")):
        if tee is None:
            continue
        tee.drain()
        tee.active = False
        if getattr(sys, name) is tee:
            setattr(sys, name, tee._stream)


def original_stderr() -> Any:
    """The stderr Kaimei's own messages go to (not captured into the run's log)."""
    with _lock:
        if _installed is not None and _installed[1] is not None:
            return _installed[1]._stream
    return sys.stderr


def disable_in_child() -> None:
    """After a fork: the child's prints are its own, not the run's."""
    global _installed, _users
    if _installed is not None:
        for tee in _installed:
            if tee is not None:
                tee.active = False
    _installed = None
    _users = 0


__all__ = ["Tee", "disable_in_child", "install", "original_stderr", "uninstall"]
