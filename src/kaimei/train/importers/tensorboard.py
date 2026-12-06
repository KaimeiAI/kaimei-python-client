"""TensorBoard event files into Kaimei runs: ``kaimei tensorboard [--follow] LOGDIR``.

Every directory under ``LOGDIR`` holding ``events.out.tfevents.*`` files becomes one run (its id comes from the
directory's path, so mirroring again continues the same run, and how far each file was read is kept in the run's
journal). Scalars, histograms (as distributions), text, images and hyperparameters carry over, each point at the
event's own step and wall time. Files still being written are tailed: a half-written record waits for the rest.

With the ``tensorboard`` package installed its protobuf classes parse the events; without it a small built-in reader
handles the TFRecord framing and the protobuf fields for scalars, histograms, text and images.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from .._util import atomic_write_json, inside, log, read_json
from .._values import BINS, QUANTILES
from . import Distribution, File, Importer, Point, SourceRun

EVENT_PREFIX = "events.out.tfevents."
OFFSETS = "tensorboard.json"

# --- TFRecord framing ---------------------------------------------------------------------------------------------

_CRC_TABLE: List[int] = []
for _i in range(256):
    _crc = _i
    for _ in range(8):
        _crc = (_crc >> 1) ^ (0x82F63B78 if _crc & 1 else 0)
    _CRC_TABLE.append(_crc)


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc(data: bytes) -> int:
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def read_records(path: Path, offset: int = 0) -> Iterator[Tuple[bytes, int]]:
    """``(record, offset after it)`` for each complete TFRecord from ``offset``. Stops at a half-written record
    (it is read on a later pass) or at a length whose checksum fails."""
    try:
        handle = open(path, "rb")
    except OSError:
        return
    with handle:
        handle.seek(offset)
        while True:
            header = handle.read(12)
            if len(header) < 12:
                return
            (length,) = struct.unpack("<Q", header[:8])
            (crc,) = struct.unpack("<I", header[8:])
            if masked_crc(header[:8]) != crc:
                log.warning("Kaimei: %s is damaged at byte %d; the rest of it is skipped.", path, offset)
                return
            data = handle.read(length)
            footer = handle.read(4)
            if len(data) < length or len(footer) < 4:
                return
            offset += 12 + length + 4
            yield data, offset


# --- a small protobuf reader --------------------------------------------------------------------------------------


def _varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf: bytes) -> Iterator[Tuple[int, int, Any]]:
    pos = 0
    end = len(buf)
    value: Any
    while pos < end:
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos : pos + 8], pos + 8
        elif wire == 2:
            size, pos = _varint(buf, pos)
            value, pos = buf[pos : pos + size], pos + size
        elif wire == 5:
            value, pos = buf[pos : pos + 4], pos + 4
        else:
            return
        yield number, wire, value


def _doubles(wire: int, value: Any) -> List[float]:
    if wire == 1:
        return [struct.unpack("<d", value)[0]]
    return list(struct.unpack(f"<{len(value) // 8}d", value))


def _floats(wire: int, value: Any) -> List[float]:
    if wire == 5:
        return [struct.unpack("<f", value)[0]]
    return list(struct.unpack(f"<{len(value) // 4}f", value))


def _tensor(buf: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {"dtype": 0, "shape": [], "floats": [], "strings": [], "content": b""}
    for number, wire, value in _fields(buf):
        if number == 1 and wire == 0:
            out["dtype"] = value
        elif number == 2 and wire == 2:
            for dim_number, _w, dim in _fields(value):
                if dim_number == 2:
                    size = 0
                    for f, _w2, v in _fields(dim):
                        if f == 1:
                            size = v
                    out["shape"].append(size)
        elif number == 4:
            out["content"] = value
        elif number == 5:
            out["floats"].extend(_floats(wire, value))
        elif number == 6:
            out["floats"].extend(_doubles(wire, value))
        elif number == 8 and wire == 2:
            out["strings"].append(value)
    if not out["floats"] and out["content"]:
        if out["dtype"] == 1:
            out["floats"] = list(struct.unpack(f"<{len(out['content']) // 4}f", out["content"]))
        elif out["dtype"] == 2:
            out["floats"] = list(struct.unpack(f"<{len(out['content']) // 8}d", out["content"]))
    return out


def _histo(buf: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {"min": math.nan, "max": math.nan, "limits": [], "counts": []}
    for number, wire, value in _fields(buf):
        if number == 1:
            out["min"] = _doubles(wire, value)[0]
        elif number == 2:
            out["max"] = _doubles(wire, value)[0]
        elif number == 6:
            out["limits"].extend(_doubles(wire, value))
        elif number == 7:
            out["counts"].extend(_doubles(wire, value))
    return out


def parse_event_minimal(data: bytes) -> Optional[Dict[str, Any]]:
    """Wall time, step and the summary values of one event, with the built-in reader."""
    event: Dict[str, Any] = {"wall_time": 0.0, "step": 0, "values": []}
    summary = None
    for number, wire, value in _fields(data):
        if number == 1 and wire == 1:
            event["wall_time"] = struct.unpack("<d", value)[0]
        elif number == 2 and wire == 0:
            event["step"] = value - (1 << 64) if value >= 1 << 63 else value
        elif number == 5 and wire == 2:
            summary = value
    if summary is None:
        return event
    for number, _wire, raw in _fields(summary):
        if number != 1:
            continue
        tag, plugin, item = "", "", None
        for field, wire, value in _fields(raw):
            if field == 1:
                tag = value.decode("utf-8", "replace")
            elif field == 2 and wire == 5:
                item = ("scalar", struct.unpack("<f", value)[0])
            elif field == 5:
                histo = _histo(value)
                item = ("histogram", histo)
            elif field == 4:
                for f, _w, v in _fields(value):
                    if f == 4:
                        item = ("image", v)
            elif field == 8:
                item = ("tensor", _tensor(value))
            elif field == 9:
                for f, _w, v in _fields(value):
                    if f == 1:
                        for g, _w2, name in _fields(v):
                            if g == 1:
                                plugin = name.decode("utf-8", "replace")
        if item is not None:
            event["values"].append(_normalise(tag, plugin, item))
    event["values"] = [v for v in event["values"] if v is not None]
    return event


def _normalise(tag: str, plugin: str, item: Tuple[str, Any]) -> Optional[Tuple[str, str, Any]]:
    kind, payload = item
    if kind != "tensor":
        return tag, kind, payload
    tensor = payload
    if plugin == "text" and tensor["strings"]:
        # PyTorch's writer files text under "<tag>/text_summary".
        name = tag[: -len("/text_summary")] if tag.endswith("/text_summary") else tag
        return name, "text", tensor["strings"][0].decode("utf-8", "replace")
    if plugin == "images" and len(tensor["strings"]) > 2:
        return tag, "image", tensor["strings"][2]
    if plugin == "histograms" and tensor["floats"] and len(tensor["floats"]) % 3 == 0:
        rows = [tensor["floats"][i : i + 3] for i in range(0, len(tensor["floats"]), 3)]
        return tag, "buckets", rows
    if tensor["floats"] and len(tensor["floats"]) == 1:
        return tag, "scalar", tensor["floats"][0]
    return None


def parse_event_tensorboard(data: bytes) -> Optional[Dict[str, Any]]:
    """The same, through the ``tensorboard`` package's protobuf classes (hyperparameters included)."""
    from tensorboard.compat.proto import event_pb2

    proto = event_pb2.Event.FromString(data)
    event: Dict[str, Any] = {"wall_time": proto.wall_time, "step": proto.step, "values": []}
    if not proto.HasField("summary"):
        return event
    for value in proto.summary.value:
        plugin = value.metadata.plugin_data.plugin_name if value.HasField("metadata") else ""
        which = value.WhichOneof("value")
        if plugin == "hparams":
            hparams = _hparams(value.metadata.plugin_data.content)
            if hparams:
                event["values"].append((value.tag, "hparams", hparams))
            continue
        if which == "simple_value":
            event["values"].append((value.tag, "scalar", float(value.simple_value)))
        elif which == "histo":
            histo = value.histo
            payload = {"min": histo.min, "max": histo.max, "limits": list(histo.bucket_limit), "counts": list(histo.bucket)}
            event["values"].append((value.tag, "histogram", payload))
        elif which == "image":
            event["values"].append((value.tag, "image", value.image.encoded_image_string))
        elif which == "tensor":
            tensor = {
                "dtype": value.tensor.dtype,
                "shape": [d.size for d in value.tensor.tensor_shape.dim],
                "floats": list(value.tensor.float_val) + list(value.tensor.double_val),
                "strings": list(value.tensor.string_val),
                "content": value.tensor.tensor_content,
            }
            if not tensor["floats"] and tensor["content"]:
                size = 4 if tensor["dtype"] == 1 else 8 if tensor["dtype"] == 2 else 0
                if size:
                    code = "f" if size == 4 else "d"
                    tensor["floats"] = list(struct.unpack(f"<{len(tensor['content']) // size}{code}", tensor["content"]))
            got = _normalise(value.tag, plugin, ("tensor", tensor))
            if got is not None:
                event["values"].append(got)
    return event


def _hparams(content: bytes) -> Dict[str, Any]:
    try:
        from tensorboard.plugins.hparams import plugin_data_pb2

        data = plugin_data_pb2.HParamsPluginData.FromString(content)
        if not data.HasField("session_start_info"):
            return {}
        out: Dict[str, Any] = {}
        for name, value in data.session_start_info.hparams.items():
            kind = value.WhichOneof("kind")
            out[name] = getattr(value, kind) if kind else None
        return out
    except Exception:  # noqa: BLE001
        return {}


def parser() -> Any:
    try:
        from tensorboard.compat.proto import event_pb2  # noqa: F401

        return parse_event_tensorboard
    except Exception:  # noqa: BLE001
        return parse_event_minimal


# --- histograms into distributions ----------------------------------------------------------------------------------


def buckets_distribution(lefts: List[float], rights: List[float], counts: List[float]) -> Tuple[List[float], Any]:
    """The 9 quantiles and a 64-bin histogram from bucket counts (values spread evenly inside each bucket)."""
    spans = [(lo, hi, c) for lo, hi, c in zip(lefts, rights, counts) if c > 0 and math.isfinite(lo) and math.isfinite(hi)]
    total = sum(c for _lo, _hi, c in spans)
    if not spans or total <= 0:
        return [math.nan] * len(QUANTILES), None
    lo_all, hi_all = spans[0][0], spans[-1][1]
    quantiles = []
    for q in QUANTILES:
        target = q * total
        seen = 0.0
        value = hi_all
        for lo, hi, c in spans:
            if seen + c >= target:
                value = lo + (hi - lo) * ((target - seen) / c if c else 0.0)
                break
            seen += c
        quantiles.append(value)
    quantiles[0], quantiles[-1] = lo_all, hi_all
    lo, hi = (lo_all - 0.5, hi_all + 0.5) if lo_all == hi_all else (lo_all, hi_all)
    width = (hi - lo) / BINS
    edges = [lo + width * i for i in range(BINS)] + [hi]
    binned = [0.0] * BINS
    for left, right, c in spans:
        if right <= left:
            binned[min(BINS - 1, max(0, int((left - lo) / width)))] += c
            continue
        first = max(0, int((left - lo) / width))
        last = min(BINS - 1, int((right - lo) / width))
        for index in range(first, last + 1):
            a, b = max(left, edges[index]), min(right, edges[index + 1])
            if b > a:
                binned[index] += c * (b - a) / (right - left)
    return quantiles, (edges, _whole(binned))


def _whole(counts: List[float]) -> List[int]:
    """Whole counts that add up to the rounded total (largest remainders first), so a few values spread over many
    bins are not all rounded away."""
    floors = [int(math.floor(c)) for c in counts]
    left = int(round(sum(counts))) - sum(floors)
    order = sorted(range(len(counts)), key=lambda i: counts[i] - floors[i], reverse=True)
    for index in order[: max(0, left)]:
        floors[index] += 1
    return floors


def histogram_distribution(histo: Dict[str, Any]) -> Tuple[List[float], Any]:
    limits, counts = histo["limits"], histo["counts"]
    lo, hi = float(histo["min"]), float(histo["max"])
    lefts, rights = [], []
    previous = lo
    for limit in limits:
        right = min(max(limit, lo), hi) if math.isfinite(limit) else hi
        lefts.append(previous)
        rights.append(right)
        previous = right
    return buckets_distribution(lefts, rights, counts)


# --- mirroring ------------------------------------------------------------------------------------------------------


def event_dirs(root: Path) -> List[Tuple[Path, List[Path]]]:
    found = []
    for folder, _dirs, names in os.walk(root):
        # A link out of the log directory (or a junction os.walk went down) is never read: see _util.inside.
        files = sorted(Path(folder) / n for n in names if n.startswith(EVENT_PREFIX) and inside(root, Path(folder) / n))
        if files:
            found.append((Path(folder), files))
    return sorted(found)


#: The folder PyTorch's ``SummaryWriter.add_hparams`` makes inside a run's own: named by ``str(time.time())``.
_TIME_NAMED = re.compile(r"\d{9,11}(\.\d+)?")


def _has_hparams(files: List[Path]) -> bool:
    parse = parser()
    for path in files:
        for data, _end in read_records(path):
            try:
                event = parse(data)
            except Exception:  # noqa: BLE001
                continue
            if event and any(kind == "hparams" for _tag, kind, _payload in event["values"]):
                return True
    return False


def hparams_parent(folder: Path, files: List[Path], folders: Set[Path]) -> Optional[Path]:
    """The run folder that ``folder`` holds the hyperparameters of, or None. ``SummaryWriter.add_hparams`` (without
    ``run_name``) writes the hyperparameters and their metrics into a new folder named by the time inside the run's
    own, and TensorBoard shows them as that run's: they become its config and summary, not a run of their own."""
    if folder.parent in folders and _TIME_NAMED.fullmatch(folder.name) and _has_hparams(files):
        return folder.parent
    return None


def run_id_for(path: Path) -> str:
    key = os.path.normcase(str(path.resolve()))
    return "run_" + hashlib.sha256(f"tensorboard:{key}".encode("utf-8")).hexdigest()[:20]


class Mirrored:
    """One event directory, mirrored into one run."""

    def __init__(self, root: Path, folder: Path, **run_options: Any) -> None:
        from ..run import Run

        relative = folder.relative_to(root).as_posix()
        name = root.name if relative in ("", ".") else f"{root.name}/{relative}"
        options = dict(run_options)
        project = options.pop("project", None)
        self.run = Run(
            project,
            name=name,
            id=run_id_for(folder),
            source="tensorboard",
            framework=options.pop("framework", "tensorboard"),
            console=False,
            hardware=False,
            environment=False,
            make_current=False,
            **options,
        )
        self.offsets: Dict[str, int] = dict(read_json(self.run.dir / OFFSETS) or {})
        self.parse = parser()
        self.events = 0

    def read(self, path: Path, hparams: bool = False) -> int:
        """Mirror ``path``'s new events. ``hparams``: a file of ``add_hparams``'s folder, whose hyperparameters join
        the config and whose metrics join the summary."""
        from ..media import Image, Text

        start = int(self.offsets.get(path.name, 0))
        end = start
        count = 0
        for data, end in read_records(path, start):
            try:
                event = self.parse(data)
            except Exception:  # noqa: BLE001
                event = None
            if not event:
                continue
            step = int(event["step"])
            when = int(float(event["wall_time"] or time.time()) * 1000)
            run = self.run
            for tag, kind, payload in event["values"]:
                if hparams:
                    if kind == "hparams":
                        run.config.update(payload)
                    elif kind == "scalar":
                        run.summary.update({tag: float(payload)})
                    count += 1
                    continue
                if kind == "scalar":
                    run._log_internal({tag: float(payload)}, step=step, when=when)
                elif kind == "histogram":
                    quantiles, hist = histogram_distribution(payload)
                    run._append(("q", tag, step, when, (quantiles, hist)))
                elif kind == "buckets":
                    lefts = [row[0] for row in payload]
                    rights = [row[1] for row in payload]
                    counts = [row[2] for row in payload]
                    run._append(("q", tag, step, when, buckets_distribution(lefts, rights, counts)))
                elif kind == "text":
                    run._append(("m", tag, step, when, Text(payload)))
                elif kind == "image":
                    run._append(("m", tag, step, when, Image(bytes(payload))))
                elif kind == "hparams":
                    run.config.update(payload)
                count += 1
        if end != start:
            # The points are in the journal before the offset moves past them.
            self.run._flush()
            self.offsets[path.name] = end
            atomic_write_json(self.run.dir / OFFSETS, self.offsets)
        self.events += count
        return count

    def close(self) -> None:
        self.run.finish()


def mirror(
    logdir: Any,
    *,
    follow: bool = False,
    poll: float = 2.0,
    max_seconds: Optional[float] = None,
    **run_options: Any,
) -> List[Any]:
    """Mirror every event directory under ``logdir`` into a run each. Without ``follow`` it reads what is there and
    finishes the runs; with it, it keeps reading new events until Ctrl+C (or ``max_seconds``), then finishes them."""
    root = Path(logdir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory.")
    mirrored: Dict[Path, Mirrored] = {}
    began = time.monotonic()
    try:
        while True:
            found = event_dirs(root)
            folders = {folder for folder, _files in found}
            for folder, files in found:
                parent = hparams_parent(folder, files, folders)
                target = parent if parent is not None else folder
                if target not in mirrored:
                    mirrored[target] = Mirrored(root, target, **run_options)
                for path in files:
                    mirrored[target].read(path, hparams=parent is not None)
            if not follow or (max_seconds is not None and time.monotonic() - began >= max_seconds):
                break
            time.sleep(max(0.1, poll))
    except KeyboardInterrupt:
        pass
    finally:
        for item in mirrored.values():
            item.close()
    return [item.run for item in mirrored.values()]


class TensorBoardImporter(Importer):
    """``kaimei import tensorboard LOGDIR``: every event directory under ``LOGDIR`` copied once, as a finished run
    with its events' own steps and wall times (``source: "import"``). ``kaimei tensorboard --follow`` is the live
    mirror instead."""

    tool = "tensorboard"

    def __init__(self, logdir: str, *, project: Optional[str] = None, **_ignored: Any) -> None:
        self.root = Path(logdir).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"{self.root} is not a directory.")
        super().__init__(os.path.normcase(str(self.root)))
        self.project = project

    def runs(self) -> Iterator[SourceRun]:
        found = event_dirs(self.root)
        folders = {folder for folder, _files in found}
        extra: Dict[Path, List[Path]] = {}
        folded: Set[Path] = set()
        for folder, files in found:
            parent = hparams_parent(folder, files, folders)
            if parent is not None:
                extra.setdefault(parent, []).extend(files)
                folded.add(folder)
        for folder, files in found:
            if folder in folded:
                continue
            relative = folder.relative_to(self.root).as_posix()
            name = self.root.name if relative in ("", ".") else f"{self.root.name}/{relative}"
            config: Dict[str, Any] = {}
            summary: Dict[str, Any] = {}
            times = _event_times(files)
            yield SourceRun(
                tool=self.tool,
                id=relative or ".",
                name=name,
                project=self.project or self.root.name,
                config=config,
                summary=summary,
                started_at=times[0],
                ended_at=times[1],
                framework="tensorboard",
                items=functools.partial(_event_items, files, config, summary, extra.get(folder, [])),
            )


def _event_times(files: List[Path]) -> Tuple[Optional[int], Optional[int]]:
    parse = parser()
    first: Optional[int] = None
    last: Optional[int] = None
    for path in files:
        for data, _end in read_records(path):
            try:
                event = parse(data)
            except Exception:  # noqa: BLE001
                continue
            if event and event.get("wall_time"):
                moment = int(float(event["wall_time"]) * 1000)
                first = moment if first is None else min(first, moment)
                last = moment if last is None else max(last, moment)
    return first, last


def _event_items(
    files: List[Path], config: Dict[str, Any], summary: Optional[Dict[str, Any]] = None, hparams: Optional[List[Path]] = None
) -> Iterator[Any]:
    parse = parser()
    for path in hparams or []:
        # add_hparams's own folder: its hyperparameters are the run's config, its metrics the run's summary.
        for data, _end in read_records(path):
            try:
                event = parse(data)
            except Exception:  # noqa: BLE001
                continue
            for tag, kind, payload in (event or {}).get("values", []):
                if kind == "hparams":
                    config.update(payload)
                elif kind == "scalar" and summary is not None:
                    summary[tag] = float(payload)
    images = texts = 0
    for path in files:
        for data, _end in read_records(path):
            try:
                event = parse(data)
            except Exception:  # noqa: BLE001
                continue
            if not event:
                continue
            step = int(event["step"])
            when = int(float(event["wall_time"] or time.time()) * 1000)
            for tag, kind, payload in event["values"]:
                if kind == "scalar":
                    yield Point(tag, step, float(payload), when)
                elif kind == "histogram":
                    quantiles, hist = histogram_distribution(payload)
                    yield Distribution(tag, step, quantiles, hist, when)
                elif kind == "buckets":
                    lefts = [row[0] for row in payload]
                    rights = [row[1] for row in payload]
                    counts = [row[2] for row in payload]
                    quantiles, hist = buckets_distribution(lefts, rights, counts)
                    yield Distribution(tag, step, quantiles, hist, when)
                elif kind == "text":
                    texts += 1
                    yield File(f"{tag}-{step}.txt", kind="text", key=tag, step=step, content=str(payload).encode("utf-8"),
                               content_type="text/plain; charset=utf-8", time=when)
                elif kind == "image":
                    images += 1
                    raw = bytes(payload)
                    extension = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if raw[:3] == b"\xff\xd8\xff" else ".bin"
                    content_type = {".png": "image/png", ".jpg": "image/jpeg"}.get(extension, "application/octet-stream")
                    yield File(f"{tag}-{step}{extension}", kind="media", key=tag, step=step, content=raw, content_type=content_type, time=when)
                elif kind == "hparams":
                    config.update(payload)


__all__ = [
    "Mirrored",
    "TensorBoardImporter",
    "buckets_distribution",
    "crc32c",
    "event_dirs",
    "histogram_distribution",
    "hparams_parent",
    "masked_crc",
    "mirror",
    "parse_event_minimal",
    "parse_event_tensorboard",
    "read_records",
    "run_id_for",
]
