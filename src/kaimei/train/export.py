"""``kaimei export``: a run as JSON Lines, CSV or Parquet, from Kaimei's export zip or straight from a local journal.

The layouts follow ``GET /v1/runs/{id}/export``: ``run.json``; series as ``series/<key>.csv`` (``step,time,value``)
for CSV, one ``series.jsonl`` or ``series.parquet`` (``key, step, time, value``) otherwise; ``distributions``,
``events``, ``logs`` and ``findings`` beside them; per-layer matrices as ``layers/<measure>.csv`` (or one ``layers``
table) and landscapes as ``landscapes/<n>-<kind>.json``. Parquet needs ``pyarrow``.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from ._util import from_wire, json_safe
from .journal import (
    T_DISTS,
    T_FILE,
    T_FINISH,
    T_ITEMS,
    T_LANDSCAPE,
    T_MATRIX,
    T_PATCH,
    T_SCALARS,
    JournalReader,
    decode_dists,
    decode_matrix,
    decode_scalars,
    read_manifest,
)

FORMATS = ("jsonl", "csv", "parquet")


def safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("_") or "series"


def read_journals(directories: Sequence[Path]) -> Dict[str, Any]:
    """Everything the journals of one run hold, merged."""
    run: Dict[str, Any] = {}
    series: List[Dict[str, Any]] = []
    distributions: List[Dict[str, Any]] = []
    layers: List[Dict[str, Any]] = []
    events: List[Any] = []
    logs: List[Any] = []
    findings: List[Any] = []
    files: List[Any] = []
    landscapes: List[Any] = []
    for directory in directories:
        manifest = read_manifest(directory) or {}
        create = dict(manifest.get("create") or {})
        if not run:
            run = {key: value for key, value in create.items() if key not in ("resume", "imported_from")}
            run["object"] = "run"
            run["status"] = "running"
            run["summary"] = {}
        rank = int(manifest.get("rank") or 0)
        for record in JournalReader(directory).records():
            if record.type == T_SCALARS:
                for key, steps, times, values in decode_scalars(record):
                    series.extend(
                        {"key": key, "step": s, "time": t, "value": v} for s, t, v in zip(steps, times, values)
                    )
            elif record.type == T_DISTS:
                distributions.extend(decode_dists(record))
            elif record.type == T_MATRIX:
                layers.append(decode_matrix(record))
            elif record.type == T_ITEMS and isinstance(record.header, dict):
                head = record.header
                events.extend(dict(e, rank=rank) for e in head.get("events") or [])
                logs.extend(dict(c, rank=rank) for c in head.get("console") or [])
                findings.extend(dict(f, source="client") for f in head.get("findings") or [])
                run["summary"].update(head.get("summary") or {})
            elif record.type == T_PATCH and isinstance(record.header, dict):
                for key, value in record.header.items():
                    if key in ("config", "environment") and isinstance(value, dict):
                        run.setdefault(key, {}).update(value)
                    else:
                        run[key] = value
            elif record.type == T_LANDSCAPE and isinstance(record.header, dict):
                landscapes.append(record.header)
            elif record.type == T_FILE and isinstance(record.header, dict):
                files.append(dict(record.header, local=str(Path(directory) / str(record.header.get("path")))))
            elif record.type == T_FINISH and isinstance(record.header, dict):
                run["status"] = record.header.get("status")
                run["ended_at"] = record.header.get("ended_at")
                run["exit"] = record.header.get("exit")
                run["summary"].update(record.header.get("summary") or {})
    return {
        "run": run,
        "series": series,
        "distributions": distributions,
        "layers": layers,
        "events": events,
        "logs": logs,
        "findings": findings,
        "files": files,
        "landscapes": landscapes,
    }


def _write_layers(out: Path, layers: List[Dict[str, Any]], fmt: str) -> None:
    """Per-layer matrices: ``layers/<measure>.csv`` (``step,time`` and a column per layer) for CSV, else one
    ``layers`` table of ``key, layers, step, time, values`` rows."""
    if not layers:
        return
    if fmt != "csv":
        rows = [
            {"key": m["key"], "layers": m["layers"], "step": step, "time": moment, "values": values}
            for m in layers
            for step, moment, values in zip(m["step"], m["time"], m["values"])
        ]
        if fmt == "jsonl":
            _write_jsonl(out / "layers.jsonl", rows)
        else:
            _write_parquet(out / "layers.parquet", rows, None)
        return
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for matrix in layers:
        by_key.setdefault(matrix["key"], []).append(matrix)
    folder = out / "layers"
    folder.mkdir(exist_ok=True)
    for key, matrices in by_key.items():
        columns: List[str] = []
        for matrix in matrices:
            columns.extend(name for name in matrix["layers"] if name not in columns)
        with open(folder / f"{safe_name(key.split('/', 1)[-1])}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", "time"] + columns)
            for matrix in matrices:
                position = {name: i for i, name in enumerate(matrix["layers"])}
                for step, moment, values in zip(matrix["step"], matrix["time"], matrix["values"]):
                    writer.writerow([step, moment] + [values[position[c]] if c in position else "" for c in columns])


def _write_landscapes(out: Path, landscapes: List[Dict[str, Any]]) -> None:
    if not landscapes:
        return
    folder = out / "landscapes"
    folder.mkdir(exist_ok=True)
    for index, body in enumerate(landscapes, start=1):
        name = f"{index:03d}-{safe_name(str(body.get('kind') or 'landscape'))}.json"
        (folder / name).write_text(json.dumps(json_safe(body), ensure_ascii=False), encoding="utf-8")


def export_local(directories: Sequence[Path], out: Path, fmt: str = "jsonl") -> Path:
    """Write a run from its journal(s) to the directory ``out``."""
    if fmt not in FORMATS:
        raise ValueError(f"format is one of {', '.join(FORMATS)}, not {fmt!r}.")
    data = read_journals(directories)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(json_safe(data["run"]), indent=1, ensure_ascii=False), encoding="utf-8")
    dists = [
        {
            "key": d["key"],
            "step": d["step"],
            "time": d["time"],
            "quantiles": d["quantiles"],
            "edges": d["hist"][0] if d["hist"] else None,
            "counts": d["hist"][1] if d["hist"] else None,
        }
        for d in data["distributions"]
    ]
    tables = {
        "events": data["events"],
        "logs": data["logs"],
        "findings": data["findings"],
        "files": data["files"],
    }
    if fmt == "csv":
        by_key: Dict[str, List[Dict[str, Any]]] = {}
        for row in data["series"]:
            by_key.setdefault(row["key"], []).append(row)
        folder = out / "series"
        folder.mkdir(exist_ok=True)
        for key, rows in by_key.items():
            with open(folder / f"{safe_name(key)}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["step", "time", "value"])
                writer.writerows((r["step"], r["time"], r["value"]) for r in rows)
        _write_jsonl(out / "distributions.jsonl", dists)
        for name, rows in tables.items():
            _write_jsonl(out / f"{name}.jsonl", rows)
    elif fmt == "jsonl":
        _write_jsonl(out / "series.jsonl", data["series"])
        _write_jsonl(out / "distributions.jsonl", dists)
        for name, rows in tables.items():
            _write_jsonl(out / f"{name}.jsonl", rows)
    else:
        _write_parquet(out / "series.parquet", data["series"], ["key", "step", "time", "value"])
        _write_parquet(out / "distributions.parquet", dists, None)
        for name, rows in tables.items():
            _write_parquet(out / f"{name}.parquet", rows, None)
    _write_layers(out, data["layers"], fmt)
    _write_landscapes(out, data["landscapes"])
    return out


def export_zip(content: bytes, out: Path, fmt: str = "jsonl") -> Path:
    """Write Kaimei's export zip (``GET /v1/runs/{id}/export``) as ``fmt`` into the directory ``out``."""
    if fmt not in FORMATS:
        raise ValueError(f"format is one of {', '.join(FORMATS)}, not {fmt!r}.")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if fmt == "csv":
            for member in archive.infolist():
                target = (out / member.filename).resolve()
                if not str(target).startswith(str(out.resolve())):
                    continue
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
            return out
        series: List[Dict[str, Any]] = []
        others: Dict[str, List[Any]] = {}
        for member in archive.infolist():
            name = member.filename
            if member.is_dir():
                continue
            if name == "run.json":
                (out / "run.json").write_bytes(archive.read(member))
            elif name.startswith("series/") and name.endswith(".csv"):
                key = name[len("series/") : -len(".csv")]
                reader = csv.DictReader(io.StringIO(archive.read(member).decode("utf-8")))
                for row in reader:
                    series.append(
                        {
                            "key": key,
                            "step": int(float(row.get("step") or 0)),
                            "time": int(float(row.get("time") or 0)),
                            "value": _number(row.get("value")),
                        }
                    )
            elif name.endswith(".jsonl"):
                rows = [json.loads(line) for line in archive.read(member).decode("utf-8").splitlines() if line.strip()]
                if name.startswith("distributions/"):
                    key = name[len("distributions/") : -len(".jsonl")]
                    rows = [dict(row, key=row.get("key", key)) if isinstance(row, dict) else row for row in rows]
                    stem = "distributions"
                else:
                    stem = name[: -len(".jsonl")].replace("/", "_")
                others.setdefault(stem, []).extend(rows)
            else:
                target = (out / name).resolve()
                if str(target).startswith(str(out.resolve())):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
    if fmt == "jsonl":
        _write_jsonl(out / "series.jsonl", series)
        for stem, rows in others.items():
            _write_jsonl(out / f"{stem}.jsonl", rows)
    else:
        _write_parquet(out / "series.parquet", series, ["key", "step", "time", "value"])
        for stem, rows in others.items():
            _write_parquet(out / f"{stem}.parquet", rows, None)
    return out


def _number(text: Any) -> float:
    value = from_wire(text)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(json_safe(row), ensure_ascii=False) + "\n")


def _write_parquet(path: Path, rows: List[Dict[str, Any]], columns: Any) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet export needs pyarrow: pip install pyarrow") from exc
    if columns is not None:
        table = pa.table({name: [row[name] for row in rows] for name in columns})
    else:
        flat = [{k: (json.dumps(json_safe(v)) if isinstance(v, (dict, list)) else v) for k, v in row.items()} for row in rows]
        table = pa.Table.from_pylist(flat) if flat else pa.table({})
    pq.write_table(table, path)


__all__ = ["FORMATS", "export_local", "export_zip", "read_journals", "safe_name"]
