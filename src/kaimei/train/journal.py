"""The local journal: every point is written here before anything is sent.

A run's journal is a directory, ``./kaimei-runs/<run id>/`` by default (``dir=`` or ``KAIMEI_DIR`` move the root),
holding one writer's records:

- ``manifest.json``: the run id, the writer id and the body that creates the run in Kaimei;
- ``seg-000001.kmj``, ``seg-000002.kmj``, …: append-only segment files of records;
- ``files/``: images, text, tables and code attached to the run;
- ``artifacts/``: the files of artifacts logged with the run, one copy per SHA-256 (see :mod:`kaimei.train.artifacts`);
- ``upload.json``, ``acks.log``: how far the uploader got (see :mod:`kaimei.train.uploader`);
- ``writer.lock``, ``upload.lock``: kept fresh by the processes writing and uploading.

A segment starts with a 16-byte header (``KMJ1``, format version, creation time). Each record is
``magic (4) | body length (u32) | CRC-32 of the body (u32) | body``, and a body is
``type (u8) | flags (u8) | points (u32) | payload``, the payload zlib-compressed when that is smaller. A payload
is ``header length (u32) | JSON header | binary columns``: scalars carry int64 steps, int64 epoch-millisecond
times and float64 values per key, packed with :mod:`array`, so the core client needs nothing beyond the
standard library.

The writer flushes every second and never appends to a segment an earlier process wrote (a new process starts a
new segment), so after ``kill -9`` the only damage is a torn last record, which readers skip. A record whose
checksum fails in the middle of a file is skipped by scanning for the next record's magic.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import threading
import zlib
from array import array
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from ._util import atomic_write_json, now_ms, read_json

FILE_MAGIC = b"KMJ1"
FILE_HEADER = struct.Struct("<4sHHQ")
RECORD_MAGIC = b"\xa7KR\x01"
RECORD_HEAD = struct.Struct("<4sII")
BODY_HEAD = struct.Struct("<BBI")
FORMAT_VERSION = 1

T_SCALARS = 1
T_DISTS = 2
T_MATRIX = 3
T_ITEMS = 4
T_PATCH = 5
T_FILE = 6
T_FINISH = 7
#: Checkpoints and probe sets (phase 6): each its own request, like the barriers below.
T_CHECKPOINT = 16
T_PROBE_SET = 17
T_PROBE_RESULTS = 18
#: A probe set's embeddings at one evaluation (contract §20): a JSON header, and the values as little-endian
#: float16 in the record's binary part.
T_PROBE_EMBEDDINGS = 19
UNDERSTANDING = frozenset({T_CHECKPOINT, T_PROBE_SET, T_PROBE_RESULTS, T_PROBE_EMBEDDINGS})
#: A landscape (contract §7), sent by itself to ``POST /v1/runs/{id}/landscapes``.
T_LANDSCAPE = 10
#: An artifact version logged (its manifest; the files wait in ``artifacts/``) and an artifact used (contract §16).
#: 8, 9 and 13 to 15 are free.
T_ARTIFACT = 11
T_ARTIFACT_USE = 12
ARTIFACT_RECORDS = frozenset({T_ARTIFACT, T_ARTIFACT_USE})
#: Records sent as their own request (PATCH, a file, a landscape, a checkpoint or probe, an artifact, finish), not in
#: a batch.
BARRIERS = frozenset({T_PATCH, T_FILE, T_FINISH, T_LANDSCAPE}) | UNDERSTANDING | ARTIFACT_RECORDS
TYPE_NAMES = {
    T_SCALARS: "scalars",
    T_DISTS: "distributions",
    T_MATRIX: "matrix",
    T_ITEMS: "items",
    T_PATCH: "patch",
    T_FILE: "file",
    T_FINISH: "finish",
    T_CHECKPOINT: "checkpoint",
    T_PROBE_SET: "probe_set",
    T_PROBE_RESULTS: "probe_results",
    T_PROBE_EMBEDDINGS: "probe_embeddings",
    T_LANDSCAPE: "landscape",
    T_ARTIFACT: "artifact",
    T_ARTIFACT_USE: "artifact_use",
}

F_ZLIB = 1
SEGMENT_BYTES = 64 * 1024 * 1024
MAX_BODY = 512 * 1024 * 1024
MANIFEST = "manifest.json"
FILES_DIR = "files"
_SEGMENT_RE = re.compile(r"^seg-(\d{6,})\.kmj$")
_BIG_ENDIAN = sys.byteorder == "big"

Position = Tuple[int, int]
START: Position = (0, 0)


class Record(NamedTuple):
    type: int
    points: int
    start: Position
    end: Position
    header: Any
    blob: bytes


class Entry(NamedTuple):
    """A record seen without reading its payload (for counting and listing)."""

    type: int
    points: int
    start: Position
    end: Position


def segment_name(index: int) -> str:
    return f"seg-{index:06d}.kmj"


def segments(directory: Path) -> List[int]:
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    found = []
    for name in names:
        match = _SEGMENT_RE.match(name)
        if match:
            found.append(int(match.group(1)))
    return sorted(found)


def is_journal(directory: Path) -> bool:
    return (Path(directory) / MANIFEST).is_file()


def read_manifest(directory: Path) -> Optional[Dict[str, Any]]:
    data = read_json(Path(directory) / MANIFEST)
    return data if isinstance(data, dict) else None


def write_manifest(directory: Path, manifest: Dict[str, Any]) -> None:
    atomic_write_json(Path(directory) / MANIFEST, manifest)


# --- encoding -----------------------------------------------------------------------------------------------------


def _column(code: str, values: Sequence[Any]) -> bytes:
    column = array(code, values)
    if _BIG_ENDIAN:
        column.byteswap()
    return column.tobytes()


def _read_column(code: str, blob: bytes, offset: int, count: int) -> Tuple[List[Any], int]:
    column = array(code)
    size = column.itemsize * count
    column.frombytes(blob[offset : offset + size])
    if _BIG_ENDIAN:
        column.byteswap()
    return column.tolist(), offset + size


def encode(rtype: int, header: Any, blob: bytes = b"", points: int = 0) -> bytes:
    """One record, ready to append."""
    head = json.dumps(header, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    payload = struct.pack("<I", len(head)) + head + blob
    flags = 0
    if len(payload) > 256:
        packed = zlib.compress(payload, 1)
        if len(packed) < len(payload):
            payload = packed
            flags |= F_ZLIB
    body = BODY_HEAD.pack(rtype, flags, min(points, 0xFFFFFFFF)) + payload
    return RECORD_HEAD.pack(RECORD_MAGIC, len(body), zlib.crc32(body) & 0xFFFFFFFF) + body


def scalars_record(series: Sequence[Tuple[str, Sequence[int], Sequence[int], Sequence[float]]]) -> bytes:
    """Columns per key: steps (int64), times in epoch ms (int64), values (float64)."""
    keys, counts, parts = [], [], []
    for key, steps, times, values in series:
        keys.append(key)
        counts.append(len(values))
        parts.append(_column("q", steps) + _column("q", times) + _column("d", values))
    return encode(T_SCALARS, {"k": keys, "n": counts}, b"".join(parts), sum(counts))


def decode_scalars(record: Record) -> List[Tuple[str, List[int], List[int], List[float]]]:
    out = []
    offset = 0
    for key, count in zip(record.header["k"], record.header["n"]):
        steps, offset = _read_column("q", record.blob, offset, count)
        times, offset = _read_column("q", record.blob, offset, count)
        values, offset = _read_column("d", record.blob, offset, count)
        out.append((key, steps, times, values))
    return out


def dists_record(rows: Sequence[Dict[str, Any]]) -> bytes:
    """Distribution rows: ``key``, ``step``, ``time``, ``quantiles`` (9) and ``hist`` (65 edges, 64 counts) or None."""
    header, parts = [], []
    for row in rows:
        hist = row.get("hist")
        header.append({"k": row["key"], "s": int(row["step"]), "t": int(row["time"]), "h": bool(hist)})
        parts.append(_column("d", row["quantiles"]))
        if hist:
            edges, counts = hist
            header[-1]["e"] = len(edges)
            parts.append(_column("d", edges) + _column("q", counts))
    return encode(T_DISTS, header, b"".join(parts), len(rows))


def decode_dists(record: Record) -> List[Dict[str, Any]]:
    out = []
    offset = 0
    for row in record.header:
        quantiles, offset = _read_column("d", record.blob, offset, 9)
        hist = None
        if row.get("h"):
            n_edges = int(row.get("e", 65))
            edges, offset = _read_column("d", record.blob, offset, n_edges)
            counts, offset = _read_column("q", record.blob, offset, n_edges - 1)
            hist = (edges, counts)
        out.append({"key": row["k"], "step": row["s"], "time": row["t"], "quantiles": quantiles, "hist": hist})
    return out


def matrix_record(
    key: str, layers: Sequence[str], steps: Sequence[int], times: Sequence[int], values: Sequence[Sequence[float]]
) -> bytes:
    flat = [float(v) for row in values for v in row]
    header = {"k": key, "l": list(layers), "s": list(steps), "t": list(times)}
    return encode(T_MATRIX, header, _column("d", flat), len(flat))


def decode_matrix(record: Record) -> Dict[str, Any]:
    head = record.header
    width = len(head["l"])
    flat, _ = _read_column("d", record.blob, 0, width * len(head["s"]))
    rows = [flat[i * width : (i + 1) * width] for i in range(len(head["s"]))]
    return {"key": head["k"], "layers": head["l"], "step": head["s"], "time": head["t"], "values": rows}


def json_record(rtype: int, value: Any, points: int = 0) -> bytes:
    return encode(rtype, value, b"", points)


# --- writing ------------------------------------------------------------------------------------------------------


class JournalWriter:
    """Appends records to a journal directory. One per writer process; a new process starts a new segment."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        existing = segments(self.dir)
        self.segment = (existing[-1] + 1) if existing else 1
        self._handle: Any = None
        self._size = 0
        self._lock = threading.Lock()
        #: Everything before this position is complete and flushed to the OS.
        self.committed: Position = (self.segment, 0)
        self.closed = False
        self.bytes_written = 0

    def _open(self) -> None:
        while True:
            path = self.dir / segment_name(self.segment)
            try:
                handle = open(path, "xb")
                break
            except FileExistsError:
                self.segment += 1
        handle.write(FILE_HEADER.pack(FILE_MAGIC, FORMAT_VERSION, 0, now_ms()))
        self._handle = handle
        self._size = FILE_HEADER.size

    def _roll(self) -> None:
        self._handle.flush()
        try:
            os.fsync(self._handle.fileno())
        except OSError:
            pass
        self._handle.close()
        self._handle = None
        self.segment += 1
        self._open()

    def append(self, records: Sequence[bytes]) -> None:
        with self._lock:
            if self.closed:
                raise ValueError("journal is closed")
            for record in records:
                if self._handle is None:
                    self._open()
                elif self._size + len(record) > SEGMENT_BYTES and self._size > FILE_HEADER.size:
                    self._roll()
                self._handle.write(record)
                self._size += len(record)
                self.bytes_written += len(record)

    def flush(self, fsync: bool = False) -> Position:
        with self._lock:
            if self._handle is not None:
                self._handle.flush()
                if fsync:
                    try:
                        os.fsync(self._handle.fileno())
                    except OSError:
                        pass
                self.committed = (self.segment, self._size)
            return self.committed

    def close(self) -> None:
        self.flush(fsync=True)
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self.closed = True


# --- reading ------------------------------------------------------------------------------------------------------


class JournalReader:
    """Reads a journal's complete records in order from a position. A torn tail ends a segment (the next segment, if
    any, follows); a record that fails its checksum is skipped."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        #: Records skipped because they failed their checksum.
        self.corrupt = 0

    def records(self, start: Position = START, limit: Optional[Position] = None) -> Iterator[Record]:
        for raw in self._walk(start, limit, payload=True):
            yield raw  # type: ignore[misc]

    def entries(self, start: Position = START, limit: Optional[Position] = None) -> Iterator[Entry]:
        for raw in self._walk(start, limit, payload=False):
            yield raw  # type: ignore[misc]

    def end(self) -> Position:
        """The position after the last complete record."""
        last = START
        for entry in self.entries():
            last = entry.end
        return last

    def _walk(self, start: Position, limit: Optional[Position], payload: bool) -> Iterator[Any]:
        for index in segments(self.dir):
            if index < start[0]:
                continue
            if limit is not None and index > limit[0]:
                return
            offset = start[1] if index == start[0] else 0
            stop = limit[1] if limit is not None and index == limit[0] else None
            yield from self._segment(index, offset, stop, payload)

    def _segment(self, index: int, offset: int, stop: Optional[int], payload: bool) -> Iterator[Any]:
        try:
            handle = open(self.dir / segment_name(index), "rb")
        except OSError:
            return
        with handle:
            if offset < FILE_HEADER.size:
                head = handle.read(FILE_HEADER.size)
                if len(head) < FILE_HEADER.size or head[:4] != FILE_MAGIC:
                    return
                offset = FILE_HEADER.size
            position = offset
            handle.seek(position)
            while stop is None or position < stop:
                head = handle.read(RECORD_HEAD.size)
                if len(head) < RECORD_HEAD.size:
                    return
                magic, length, crc = RECORD_HEAD.unpack(head)
                if magic != RECORD_MAGIC or length < BODY_HEAD.size or length > MAX_BODY:
                    found = self._resync(handle, position + 1, stop)
                    if found is None:
                        return
                    position = found
                    handle.seek(position)
                    continue
                if not payload:
                    body_head = handle.read(BODY_HEAD.size)
                    if len(body_head) < BODY_HEAD.size:
                        return
                    end = position + RECORD_HEAD.size + length
                    handle.seek(end)
                    if handle.tell() != end or _size(handle) < end:
                        return
                    rtype, _flags, points = BODY_HEAD.unpack(body_head)
                    yield Entry(rtype, points, (index, position), (index, end))
                    position = end
                    continue
                body = handle.read(length)
                if len(body) < length:
                    return
                if zlib.crc32(body) & 0xFFFFFFFF != crc:
                    self.corrupt += 1
                    found = self._resync(handle, position + 1, stop)
                    if found is None:
                        return
                    position = found
                    handle.seek(position)
                    continue
                end = position + RECORD_HEAD.size + length
                try:
                    record = _decode(body, (index, position), (index, end))
                except Exception:  # noqa: BLE001 - a body that checks out but won't decode is skipped too
                    self.corrupt += 1
                    position = end
                    handle.seek(position)
                    continue
                yield record
                position = end

    @staticmethod
    def _resync(handle: Any, position: int, stop: Optional[int]) -> Optional[int]:
        """The position of the next record magic at or after ``position``, or None."""
        handle.seek(position)
        carry = b""
        base = position
        while True:
            chunk = handle.read(1 << 16)
            if not chunk:
                return None
            data = carry + chunk
            found = data.find(RECORD_MAGIC)
            if found >= 0:
                at = base - len(carry) + found
                return None if stop is not None and at >= stop else at
            carry = data[-(len(RECORD_MAGIC) - 1) :]
            base += len(chunk)


def _size(handle: Any) -> int:
    try:
        return os.fstat(handle.fileno()).st_size
    except OSError:
        return 0


def _decode(body: bytes, start: Position, end: Position) -> Record:
    rtype, flags, points = BODY_HEAD.unpack_from(body)
    payload = body[BODY_HEAD.size :]
    if flags & F_ZLIB:
        payload = zlib.decompress(payload)
    (head_len,) = struct.unpack_from("<I", payload)
    header = json.loads(payload[4 : 4 + head_len].decode("utf-8"))
    return Record(rtype, points, start, end, header, payload[4 + head_len :])


def find_journals(root: Path) -> List[Path]:
    """Every journal directory under ``root`` (or ``root`` itself when it is one)."""
    root = Path(root)
    if is_journal(root):
        return [root]
    try:
        children = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []
    return [child for child in children if is_journal(child)]


__all__ = [
    "ARTIFACT_RECORDS",
    "BARRIERS",
    "Entry",
    "FILES_DIR",
    "JournalReader",
    "JournalWriter",
    "MANIFEST",
    "Position",
    "Record",
    "START",
    "T_ARTIFACT",
    "T_ARTIFACT_USE",
    "T_CHECKPOINT",
    "T_DISTS",
    "T_FILE",
    "T_FINISH",
    "T_ITEMS",
    "T_LANDSCAPE",
    "T_MATRIX",
    "T_PATCH",
    "T_PROBE_EMBEDDINGS",
    "T_PROBE_RESULTS",
    "T_PROBE_SET",
    "T_SCALARS",
    "TYPE_NAMES",
    "UNDERSTANDING",
    "decode_dists",
    "decode_matrix",
    "decode_scalars",
    "dists_record",
    "encode",
    "find_journals",
    "is_journal",
    "json_record",
    "matrix_record",
    "read_manifest",
    "scalars_record",
    "segments",
    "write_manifest",
]
