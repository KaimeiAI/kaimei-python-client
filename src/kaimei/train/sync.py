"""``kaimei sync``: upload journals that are offline, left behind by a crash, or not fully sent yet.

Each journal is uploaded by one process at a time (``upload.lock``); one whose own process is still uploading it
(a live run) is skipped. A journal whose writer died without finishing its run is finished as ``crashed`` once
everything in it is in Kaimei. Uploading again is always safe: batches carry their writer's sequence numbers, so
Kaimei stores each one once.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

from ._util import iso, journal_root, lock_is_fresh
from .journal import (
    T_FINISH,
    JournalReader,
    JournalWriter,
    find_journals,
    is_journal,
    json_record,
    read_manifest,
    segment_name,
    segments,
)
from .uploader import Progress, Uploader

if TYPE_CHECKING:
    from ..client import Kaimei


@dataclass
class SyncResult:
    run_id: str
    dir: Path
    outcome: str
    points: int = 0

    def __str__(self) -> str:
        return f"{self.run_id}: {self.outcome}" + (f" ({self.points:,} points)" if self.points else "")


def resolve(targets: Sequence[str], root: Optional[str] = None) -> List[Path]:
    """Journal directories for ``kaimei sync`` arguments: journal directories, roots that hold journals, or run ids
    (looked up under the journal root, rank and writer journals included)."""
    base = journal_root(root)
    if not targets:
        return find_journals(base)
    found: List[Path] = []
    for target in targets:
        path = Path(target).expanduser()
        if is_journal(path) or path.is_dir():
            found.extend(find_journals(path))
            continue
        matches = [d for d in find_journals(base) if d.name == target or d.name.startswith(f"{target}.")]
        if not matches:
            raise FileNotFoundError(f"No journal for {target} (looked in {path} and under {base}).")
        found.extend(matches)
    unique: List[Path] = []
    for path in found:
        if path not in unique:
            unique.append(path)
    return unique


def journal_finished(directory: Path) -> bool:
    """Whether the journal's last record is the run's finish (a resumed run writes more after an earlier one)."""
    last = None
    for entry in JournalReader(directory).entries():
        last = entry.type
    return last == T_FINISH


def sync_journal(
    directory: Path, client: "Kaimei", *, progress: bool = True, stream: Any = None, stall: float = 60.0
) -> SyncResult:
    directory = Path(directory)
    manifest = read_manifest(directory) or {}
    run_id = str(manifest.get("run_id") or directory.name)
    if not manifest:
        return SyncResult(run_id, directory, "skipped: not a Kaimei run journal")
    writer_alive = lock_is_fresh(directory / "writer.lock")
    if lock_is_fresh(directory / "upload.lock"):
        return SyncResult(run_id, directory, "skipped: another process is uploading it (a live run still going)")
    uploader = Uploader(directory, client, live=False)
    if not uploader.state["created"] and manifest.get("sync") == "live":
        # The live process never reached Kaimei: the run arrives now, after the fact.
        uploader.create_sync = "offline"
    if not uploader.lock.acquire():
        return SyncResult(run_id, directory, "skipped: another process is uploading it")
    try:
        before = int(uploader.state.get("points") or 0)
        if not writer_alive and not journal_finished(directory):
            # Its process died without finishing the run: once the rest is in, Kaimei hears it crashed.
            _finish_crashed(directory)
        total = uploader.remaining_points()
        bar = Progress(total, run_id, stream=stream, enabled=progress)
        ok = uploader.drain(progress=bar, stall=stall)
        sent = int(uploader.state.get("points") or 0) - before
        if total or not ok:
            bar.close(ok, uploader.disabled or "")
        if not ok:
            return SyncResult(run_id, directory, f"stopped: {uploader.disabled or 'Kaimei did not answer'}", sent)
        if writer_alive and not journal_finished(directory):
            return SyncResult(run_id, directory, "uploaded so far (its process is still writing)", sent)
        return SyncResult(run_id, directory, "uploaded" if sent or total else "up to date", sent)
    finally:
        uploader.lock.release()


def last_written(directory: Path) -> Optional[float]:
    """When the journal was last written (epoch ms): its newest segment's modification time. The journal is flushed
    every second, so for a process that died this is within a second of its end."""
    times = []
    for index in segments(directory):
        try:
            times.append((directory / segment_name(index)).stat().st_mtime * 1000.0)
        except OSError:
            continue
    return max(times) if times else None


def _finish_crashed(directory: Path) -> None:
    body = {
        "status": "crashed",
        # When the process stopped writing, not when someone synced it: a run synced the next day trained for
        # minutes, not a day (found end to end: a run killed after 15 s showed 3 minutes, the wait for the sync).
        "ended_at": iso(last_written(directory)),
        "exit": {
            "code": None,
            "exception": None,
            "message": "The process ended without finishing the run; kaimei sync sent what its journal held.",
            "traceback": None,
        },
        "summary": {},
        "model": None,
    }
    writer = JournalWriter(directory)
    try:
        writer.append([json_record(T_FINISH, body)])
    finally:
        writer.close()


def sync(
    targets: Sequence[str] = (),
    *,
    root: Optional[str] = None,
    client: Optional["Kaimei"] = None,
    progress: bool = True,
    stream: Any = None,
) -> List[SyncResult]:
    """Upload every journal ``targets`` name (all under the journal root by default)."""
    if client is None:
        from ..client import Kaimei

        client = Kaimei(max_retries=0)
    results = []
    for directory in resolve(targets, root):
        results.append(sync_journal(directory, client, progress=progress, stream=stream or sys.stderr))
    return results


__all__ = ["SyncResult", "journal_finished", "resolve", "sync", "sync_journal"]
