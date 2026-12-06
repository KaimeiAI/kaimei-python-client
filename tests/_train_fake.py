"""A fake Kaimei that answers the training routes of the wire contract (§3, plus the reads the client uses), for
the training tests. It runs in-process through ``httpx.MockTransport`` or on a real socket (``serve``), and can
misbehave on purpose: drop a request before or after handling it, delay it, answer 500, 429 with Retry-After, or
refuse points over a quota.

Every rule of the records route is kept: ``seq`` starts at 1 per writer and goes up by exactly 1, a repeat answers
200 ``duplicate`` and stores nothing, a gap answers 409 ``seq_gap`` with ``expected``, and a refused batch never
advances ``last_seq``.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import random
import threading
import time
import zipfile
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import httpx

from kaimei import Kaimei

BASE = "https://api.kaimei.test"


class Dropped(Exception):
    """The connection dies without an answer."""


def _num(value: Any) -> float:
    if value == "NaN":
        return math.nan
    if value == "Infinity":
        return math.inf
    if value == "-Infinity":
        return -math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(value)
    return float(value)


def _error(status: int, code: str, message: str, **extra: Any) -> Tuple[int, Dict[str, str], Any]:
    return status, {}, {"error": {"type": "invalid_request_error", "code": code, "message": message, **extra}}


class FakeKaimei:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.taken: set = set()
        self.models = {"credit-risk"}
        self.log: List[Tuple[str, str]] = []
        #: Things to do to the next requests, in order: "drop-before", "drop-after", "500", "429:<seconds>",
        #: "delay:<seconds>", "quota". Each takes one request (whose path contains ``chaos_path``).
        self.chaos: List[str] = []
        self.chaos_path = ""
        #: Random misbehaviour per request: {"drop-before": 0.1, "drop-after": 0.1, "500": 0.1, "429": 0.05}.
        self.chaos_rates: Dict[str, float] = {}
        self.rng = random.Random(7)
        self.quota_points: Optional[int] = None
        self.points_used = 0
        self.refuse_detectors: set = set()
        self.max_batch_points = 100_000
        self.findings: Dict[str, List[Dict[str, Any]]] = {}
        self.gzipped = 0
        self.no_training_routes = False
        # Phase 6: probe sets, checkpoints and their hidden checkpoint models.
        self.probe_sets: Dict[str, Dict[str, Any]] = {}
        self.models_made: Dict[str, Dict[str, Any]] = {}
        #: Structure checkpoints allowed per run (``training_checkpoints``); None is no limit.
        self.checkpoint_quota: Optional[int] = None
        #: Examples allowed in one probe set (``probe_examples``); None is no limit.
        self.probe_quota: Optional[int] = None
        #: Answers already given to an ``Idempotency-Key``.
        self.idempotent: Dict[str, Tuple[int, Dict[str, str], Any]] = {}
        self.no_understanding_routes = False
        self.quota_landscapes: Optional[int] = None

    # --- clients -------------------------------------------------------------------------------------------------

    def client(self, **options: Any) -> Kaimei:
        client = Kaimei(api_key="km_test_fake", base_url=BASE, **options)
        headers = dict(client._transport._client.headers)
        client._transport._client = httpx.Client(base_url=BASE, headers=headers, transport=httpx.MockTransport(self.handle))
        return client

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = urlsplit(str(request.url))
        status, headers, body = self.respond(request.method, url.path, url.query, dict(request.headers), request.read())
        if isinstance(body, (bytes, bytearray)):
            return httpx.Response(status, headers=headers, content=bytes(body))
        if body is None:
            return httpx.Response(status, headers=headers)
        return httpx.Response(status, headers=headers, json=body)

    # --- the routes ---------------------------------------------------------------------------------------------------

    def respond(self, method: str, path: str, query: str, headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        with self.lock:
            self.log.append((method, path))
            action = self._chaos(path)
        if action == "drop-before":
            raise httpx.ConnectError("dropped before reaching the server")
        if action and action.startswith("delay:"):
            time.sleep(float(action.split(":", 1)[1]))
        if action == "500":
            return 500, {}, {"error": {"type": "api_error", "code": "internal_error", "message": "boom"}}
        if action and action.startswith("429"):
            wait = action.split(":", 1)[1] if ":" in action else "0.05"
            return 429, {"Retry-After": wait}, {"error": {"type": "rate_limit_error", "code": "rate_limited", "message": "slow down"}}
        if action == "quota":
            return 403, {}, {"error": {"type": "permission_error", "code": "quota_exceeded", "message": "Monthly training points used up.", "param": "training_points", "details": {"used": 1, "limit": 1, "plan": "free"}}}
        if headers.get("authorization") != "Bearer km_test_fake":
            return 401, {}, {"error": {"type": "authentication_error", "code": "invalid_api_key", "message": "bad key"}}
        if self.no_training_routes:
            return 404, {}, {"error": {"type": "not_found_error", "code": "not_found", "message": "Not found"}}
        if headers.get("content-encoding") == "gzip":
            content = gzip.decompress(content)
            with self.lock:
                self.gzipped += 1
        with self.lock:
            result = self._route(method, path, parse_qs(query), headers, content)
        if action == "drop-after":
            raise httpx.ReadError("the answer was lost")
        return result

    def _chaos(self, path: str) -> Optional[str]:
        if self.chaos and self.chaos_path in path:
            return self.chaos.pop(0)
        for name, rate in self.chaos_rates.items():
            if self.rng.random() < rate:
                return name if name != "429" else "429:0.01"
        return None

    def _route(self, method: str, path: str, query: Dict[str, List[str]], headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        parts = [p for p in path.split("/") if p]
        key = headers.get("idempotency-key")
        if key and method == "POST" and key in self.idempotent:
            return self.idempotent[key]
        result = self._route_once(method, parts, query, headers, content)
        if key and method == "POST" and result[0] < 300:
            self.idempotent[key] = result
        return result

    def _route_once(self, method: str, parts: List[str], query: Dict[str, List[str]], headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        if self.no_understanding_routes and (parts[:2] in (["v1", "probe-sets"], ["v1", "models"]) or parts[3:4] in (["checkpoints"], ["probe-results"])):
            return _error(404, "not_found", "Not found")
        if parts[:2] == ["v1", "probe-sets"]:
            return self._probe_sets(method, json.loads(content) if content else {})
        if parts[:2] == ["v1", "models"]:
            return self._models(method, parts[2:], query, content)
        if parts[:2] != ["v1", "runs"]:
            return _error(404, "not_found", "no such route")
        if len(parts) == 2:
            if method == "POST":
                return self._create(json.loads(content))
            if method == "GET":
                rows = [self._public(r) for r in self.runs.values()]
                return 200, {}, {"object": "list", "data": rows, "total": len(rows), "limit": 50, "offset": 0, "has_more": False, "next_cursor": None}
        run_id = parts[2]
        run = self.runs.get(run_id)
        if run is None:
            return _error(404, "run_not_found", f"No run {run_id}.")
        tail = parts[3] if len(parts) > 3 else None
        if tail is None:
            if method == "GET":
                return 200, {}, self._public(run)
            if method == "PATCH":
                return self._patch(run, json.loads(content))
            if method == "DELETE":
                del self.runs[run_id]
                return 200, {}, {"id": run_id, "object": "run", "deleted": True}
        if tail == "records" and method == "POST":
            return self._records(run, json.loads(content))
        if tail == "heartbeat" and method == "POST":
            run["heartbeats"] += 1
            return 200, {}, {"stop_requested": run["stop_requested"], "findings": self.findings.pop(run_id, []), "cursor": "v1"}
        if tail == "finish" and method == "POST":
            body = json.loads(content)
            if body.get("model") and body["model"] not in self.models:
                return _error(404, "model_not_found", f"No model {body['model']}.")
            run["status"] = body.get("status")
            run["finish"] = body
            run["finishes"] += 1
            return 200, {}, self._public(run)
        if tail == "stop" and method == "POST":
            run["stop_requested"] = True
            return 200, {}, self._public(run)
        if tail == "files" and method == "POST":
            return self._file(run, headers, content)
        if tail == "landscapes" and method == "POST":
            key = headers.get("idempotency-key")
            if key and key in run["landscape_keys"]:
                return run["landscape_keys"][key]
            answer = self._landscape(run, json.loads(content))
            if key and answer[0] < 300:
                run["landscape_keys"][key] = answer
            return answer
        if tail == "landscapes" and method == "GET":
            rows = [{k: v for k, v in item.items() if k in ("object", "id", "kind", "label", "center_step")} for item in run["landscapes"]]
            return 200, {}, {"object": "list", "data": rows}
        if tail == "export" and method == "GET":
            return 200, {"Content-Type": "application/zip"}, self._export(run)
        if tail == "checkpoints" and method == "POST":
            return self._checkpoint(run, json.loads(content))
        if tail == "checkpoints" and method == "GET":
            rows = list(run["checkpoints"])
            return 200, {}, {"object": "list", "data": rows, "total": len(rows), "limit": 50, "offset": 0, "has_more": False, "next_cursor": None}
        if tail == "probe-results" and method == "POST":
            return self._probe_results(run, json.loads(content))
        return _error(404, "not_found", "no such route")

    # --- phase 6 ------------------------------------------------------------------------------------------------------

    def _probe_sets(self, method: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if method == "GET":
            rows = list(self.probe_sets.values())
            return 200, {}, {"object": "list", "data": rows, "total": len(rows), "limit": 50, "offset": 0, "has_more": False, "next_cursor": None}
        if method != "POST":
            return _error(405, "method_not_allowed", "no")
        ids = body.get("example_ids")
        if not isinstance(ids, list) or not ids or body.get("task") not in ("classification", "regression"):
            return _error(400, "invalid_request", "example_ids and task", param="example_ids")
        labels = body.get("labels")
        if labels is not None and len(labels) != len(ids):
            return _error(400, "invalid_request", "a label per example", param="labels")
        if self.probe_quota is not None and len(ids) > self.probe_quota:
            return 403, {}, {"error": {"type": "permission_error", "code": "quota_exceeded", "message": "Probe set too large.", "param": "probe_examples", "details": {"used": len(ids), "limit": self.probe_quota, "plan": "free"}}}
        for existing in self.probe_sets.values():
            if (existing["project"], existing["name"], existing["fingerprint"]) == (body.get("project"), body.get("name"), body.get("fingerprint")):
                return 200, {}, existing
        prb = f"prb_{len(self.probe_sets) + 1}"
        self.probe_sets[prb] = {
            "object": "probe_set", "id": prb, "name": body.get("name"), "size": len(ids), "task": body.get("task"),
            "classes": body.get("classes"), "fingerprint": body.get("fingerprint"), "project": body.get("project"),
            "example_ids": ids, "labels": labels, "created_at": "2026-12-05T00:00:00+00:00",
        }
        return 201, {}, self.probe_sets[prb]

    def _checkpoint(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if body.get("upload") not in ("auto", "structure", "results", "none") or not isinstance(body.get("step"), int):
            return _error(400, "invalid_request", "upload and step", param="upload")
        model = None
        if body.get("create_model"):
            made = [c for c in run["checkpoints"] if c.get("model")]
            if self.checkpoint_quota is not None and len(made) >= self.checkpoint_quota:
                return 403, {}, {"error": {"type": "permission_error", "code": "quota_exceeded", "message": "Checkpoint structures used up for this run.", "param": "training_checkpoints", "details": {"used": len(made), "limit": self.checkpoint_quota, "plan": "free"}}}
            number = len(self.models_made) + 1
            model = {"id": f"mdl_ckpt{number}", "slug": f"{run['id']}-ckpt-{number}"}
            self.models_made[model["id"]] = {"id": model["id"], "slug": model["slug"], "status": "checkpoint", "run": run["id"], "structure": None, "tensors": {}}
        checkpoint = {
            "object": "checkpoint", "id": f"ckp_{sum(len(r.get('checkpoints', [])) for r in self.runs.values()) + 1}",
            "step": body["step"], "epoch": body.get("epoch"), "label": body.get("label"), "metrics": body.get("metrics") or {},
            "upload": body["upload"], "local_path": body.get("local_path"), "model": model, "created_at": "2026-12-05T00:00:00+00:00",
        }
        run["checkpoints"].append(checkpoint)
        return 201, {}, checkpoint

    def _probe_results(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        probe_set = self.probe_sets.get(str(body.get("probe_set")))
        if probe_set is None:
            return _error(404, "probe_set_not_found", "no such probe set")
        predictions = body.get("predictions")
        if not isinstance(predictions, list) or len(predictions) != probe_set["size"]:
            return _error(400, "invalid_request", "a prediction per example", param="predictions")
        losses = body.get("losses")
        if losses is not None and len(losses) != probe_set["size"]:
            return _error(400, "invalid_request", "a loss per example", param="losses")
        run["probe_results"].append(body)
        evaluations = sum(1 for r in run["probe_results"] if r.get("probe_set") == body.get("probe_set"))
        return 200, {}, {"ok": True, "evaluations": evaluations}

    def _models(self, method: str, parts: List[str], query: Dict[str, List[str]], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        if not parts:
            return _error(404, "not_found", "no such route")
        model = self.models_made.get(parts[0]) or next((m for m in self.models_made.values() if m["slug"] == parts[0]), None)
        if model is None:
            return _error(404, "model_not_found", f"No model {parts[0]}.")
        rest = parts[1:]
        if not rest and method == "GET":
            return 200, {}, {"object": "model", "id": model["id"], "slug": model["slug"], "status": model["status"], "outputs": None}
        if rest == ["structure"] and method == "PUT":
            model["structure"] = json.loads(content)
            return 200, {}, {"object": "structure", "model": model["id"], "family": model["structure"].get("family")}
        if rest[:2] == ["structure", "tensors"] and len(rest) == 3 and method == "PUT":
            model["tensors"][rest[2]] = {"bytes": len(content), "shape": query.get("shape", [""])[0], "dtype": query.get("dtype", [""])[0]}
            return 200, {}, {"key": rest[2], "bytes": len(content)}
        return _error(404, "not_found", "no such route")

    def _create(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        run_id = body.get("id")
        if not isinstance(run_id, str) or not run_id.startswith("run_"):
            return _error(400, "invalid_request", "bad id", param="id")
        if run_id in self.taken:
            return _error(409, "run_id_taken", "That run id is taken.")
        if run_id in self.runs:
            run = self.runs[run_id]
            if body.get("resume"):
                run["status"] = "running"
            run["creates"] += 1
            return 200, {}, self._public(run)
        self.runs[run_id] = {
            "id": run_id,
            "create": body,
            "name": body.get("name") or "bright-falcon-12",
            "status": "running",
            "sync": body.get("sync"),
            "config": dict(body.get("config") or {}),
            "environment": dict(body.get("environment") or {}),
            "module_tree": body.get("module_tree"),
            "tags": list(body.get("tags") or []),
            "notes": body.get("notes"),
            "group": body.get("group"),
            "writers": {},
            "scalars": {},
            "dists": {},
            "matrices": [],
            "events": [],
            "console": [],
            "findings": [],
            "defines": [],
            "summary": {},
            "files": [],
            "landscapes": [],
            "landscape_keys": {},
            "stop_requested": False,
            "finish": None,
            "finishes": 0,
            "creates": 1,
            "heartbeats": 0,
            "batches": 0,
            "duplicates": 0,
            "points": 0,
            "patches": [],
            "checkpoints": [],
            "probe_results": [],
        }
        return 201, {}, self._public(self.runs[run_id])

    def _patch(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        run["patches"].append(body)
        for key, value in body.items():
            if key in ("config", "environment"):
                run[key].update(value or {})
            elif key in ("name", "tags", "notes", "group", "job_type", "module_tree", "project", "model"):
                run[key] = value
        return 200, {}, self._public(run)

    def _records(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        writer, seq = body.get("writer"), body.get("seq")
        if not isinstance(writer, str) or not writer.startswith("wr_") or not isinstance(seq, int) or seq < 1:
            return _error(400, "invalid_records", "writer and seq", param="seq")
        points = 0
        try:
            for i, item in enumerate(body.get("scalars") or []):
                if not (len(item["step"]) == len(item["time"]) == len(item["value"])):
                    return _error(400, "invalid_records", "lengths differ", param=f"scalars.{i}.value")
                [_num(v) for v in item["value"]]
                points += len(item["value"])
            for i, item in enumerate(body.get("distributions") or []):
                for row in item["quantiles"]:
                    if len(row) != 9:
                        return _error(400, "invalid_records", "9 quantiles", param=f"distributions.{i}.quantiles")
                for hist in item["hist"]:
                    if hist is not None and (len(hist["edges"]) != 65 or len(hist["counts"]) != 64):
                        return _error(400, "invalid_records", "64 bins", param=f"distributions.{i}.hist")
                points += len(item["step"])
            for i, item in enumerate(body.get("matrices") or []):
                points += len(item["layers"]) * len(item["step"])
            for i, finding in enumerate(body.get("findings") or []):
                if finding.get("detector") in self.refuse_detectors:
                    return _error(400, "invalid_records", "unknown detector", param=f"findings.{i}.detector")
        except (KeyError, TypeError, ValueError) as exc:
            return _error(400, "invalid_records", f"malformed: {exc}", param="scalars")
        if points > self.max_batch_points:
            return _error(413, "batch_too_large", "too many points")
        if self.quota_points is not None and self.points_used + points > self.quota_points:
            return 403, {}, {"error": {"type": "permission_error", "code": "quota_exceeded", "message": "Monthly training points used up.", "param": "training_points", "details": {"used": self.points_used, "limit": self.quota_points, "plan": "free"}}}
        state = run["writers"].setdefault(writer, {"last_seq": 0, "rank": body.get("rank"), "host": body.get("host")})
        if seq <= state["last_seq"]:
            run["duplicates"] += 1
            return 200, {}, {"accepted_seq": seq, "duplicate": True, "stop_requested": run["stop_requested"], "findings": [], "points_left": None, "cursor": "v1"}
        if seq > state["last_seq"] + 1:
            return _error(409, "seq_gap", "a batch is missing", expected=state["last_seq"] + 1)
        state["last_seq"] = seq
        run.setdefault("bodies", {})[(writer, seq)] = body
        for item in body.get("scalars") or []:
            series = run["scalars"].setdefault(item["key"], [])
            series.extend(zip(item["step"], item["time"], [_num(v) for v in item["value"]]))
        for item in body.get("distributions") or []:
            run["dists"].setdefault(item["key"], []).extend(zip(item["step"], item["quantiles"], item["hist"]))
        run["matrices"].extend(body.get("matrices") or [])
        run["events"].extend(body.get("events") or [])
        run["console"].extend(body.get("console") or [])
        run["findings"].extend(body.get("findings") or [])
        run["defines"].extend(body.get("defines") or [])
        run["summary"].update(body.get("summary") or {})
        run["batches"] += 1
        run["points"] += points
        self.points_used += points
        findings = self.findings.pop(run["id"], [])
        left = None if self.quota_points is None else self.quota_points - self.points_used
        return 200, {}, {"accepted_seq": seq, "duplicate": False, "stop_requested": run["stop_requested"], "findings": findings, "points_left": left, "cursor": f"v{run['batches']}"}

    def _file(self, run: Dict[str, Any], headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        raw = f"Content-Type: {headers.get('content-type')}\r\n\r\n".encode() + content
        message = BytesParser(policy=HTTP).parsebytes(raw)
        fields: Dict[str, Any] = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            fields[name] = part.get_payload(decode=True)
        info = {k: (v.decode() if isinstance(v, bytes) and k != "file" else v) for k, v in fields.items()}
        info["idempotency_key"] = headers.get("idempotency-key")
        run["files"].append(info)
        return 201, {}, {"object": "run_file", "id": f"rfl_{len(run['files'])}", "kind": info.get("kind"), "name": info.get("name")}

    def _landscape(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        """Contract §7: kinds, the 8 MB cap and the per-run quota (``quota_landscapes``)."""
        if body.get("kind") not in ("pca-plane", "random-plane", "line", "hessian"):
            return _error(400, "invalid_landscape", "unknown kind", param="kind")
        if len(json.dumps(body)) > 8 * 1024 * 1024:
            return _error(413, "landscape_too_large", "over 8 MB")
        if not str(body.get("eval_fingerprint") or "").startswith("sha256:"):
            return _error(400, "invalid_landscape", "eval_fingerprint", param="eval_fingerprint")
        grid = body.get("grid")
        if grid is not None:
            nx, ny = body["resolution"]
            if len(grid["x"]) != nx or len(grid["y"]) != ny or len(grid["loss"]) != ny or any(len(row) != nx for row in grid["loss"]):
                return _error(400, "invalid_landscape", "grid shape", param="grid")
        elif body.get("line") is not None and body.get("resolution") not in (None, [len(body["line"]["alpha"])]):
            # As the API: a line's resolution is [points].
            return _error(400, "invalid_landscape", "resolution", param="resolution")
        if self.quota_landscapes is not None and len(run["landscapes"]) >= self.quota_landscapes:
            return 403, {}, {"error": {"type": "permission_error", "code": "quota_exceeded", "message": "Landscapes per run used up.", "param": "training_landscapes", "details": {"used": len(run["landscapes"]), "limit": self.quota_landscapes, "plan": "free"}}}
        stored = dict(body, object="landscape", id=f"lsc_{len(run['landscapes']) + 1}")
        run["landscapes"].append(stored)
        meta = {k: stored.get(k) for k in ("object", "id", "kind", "label", "center_step", "resolution", "eval_fingerprint", "compute_seconds")}
        return 201, {}, dict(meta, created_at="2026-12-05T00:00:00+00:00")

    def _export(self, run: Dict[str, Any]) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("run.json", json.dumps(self._public(run)))
            for key, rows in run["scalars"].items():
                text = "step,time,value\n" + "".join(f"{s},{t},{v}\n" for s, t, v in rows)
                archive.writestr(f"series/{key.replace('/', '_')}.csv", text)
            archive.writestr("events.jsonl", "".join(json.dumps(e) + "\n" for e in run["events"]))
            archive.writestr("logs.jsonl", "".join(json.dumps(c) + "\n" for c in run["console"]))
        return buffer.getvalue()

    def _public(self, run: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "object": "run",
            "id": run["id"],
            "name": run["name"],
            "status": run["status"],
            "sync": run["sync"],
            "stop_requested": run["stop_requested"],
            "steps": max((s for rows in run["scalars"].values() for s, _t, _v in rows), default=0),
            "points": run["points"],
            "primary_metric": "train/loss" if "train/loss" in run["scalars"] else None,
            "summary": (
                {"train/loss": {"last": run["scalars"]["train/loss"][-1][2], "goal": "min"}}
                if run["scalars"].get("train/loss")
                else {}
            ),
            "project": None,
            "updated_at": "2026-12-05T00:00:00+00:00",
        }

    def forget_from(self, run_id: str, writer: str, seq: int) -> None:
        """Lose this writer's batches from ``seq`` on, as a restored database would."""
        with self.lock:
            run = self.runs[run_id]
            kept = {k: v for k, v in run.get("bodies", {}).items() if not (k[0] == writer and k[1] >= seq)}
            run["bodies"] = kept
            run["writers"][writer]["last_seq"] = seq - 1
            run["scalars"] = {}
            for (_w, _s), body in sorted(kept.items(), key=lambda kv: (kv[0][0], kv[0][1])):
                for item in body.get("scalars") or []:
                    run["scalars"].setdefault(item["key"], []).extend(
                        zip(item["step"], item["time"], [_num(v) for v in item["value"]])
                    )

    # --- what tests look at -------------------------------------------------------------------------------------------

    def values(self, run_id: str, key: str) -> List[float]:
        return [v for _s, _t, v in self.runs[run_id]["scalars"].get(key, [])]

    def steps(self, run_id: str, key: str) -> List[int]:
        return [s for s, _t, _v in self.runs[run_id]["scalars"].get(key, [])]

    def total_points(self, run_id: str) -> int:
        run = self.runs[run_id]
        return sum(len(rows) for rows in run["scalars"].values()) + sum(len(rows) for rows in run["dists"].values())


# --- on a real socket ------------------------------------------------------------------------------------------------


def serve(fake: FakeKaimei, port: int = 8043) -> Tuple[ThreadingHTTPServer, str]:
    """Serve ``fake`` over HTTP on ``port`` (8043, or any free port when it is taken). Returns the server and its URL."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _any(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            content = self.rfile.read(length) if length else b""
            url = urlsplit(self.path)
            headers = {k.lower(): v for k, v in self.headers.items()}
            try:
                status, extra, body = fake.respond(self.command, url.path, url.query, headers, content)
            except (httpx.ConnectError, httpx.ReadError):
                self.close_connection = True
                self.connection.shutdown(2)
                return
            data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            ctype = extra.pop("Content-Type", "application/json")
            self.send_header("Content-Type", ctype)
            for key, value in extra.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PATCH = do_DELETE = _any

        def log_message(self, *args: Any) -> None:
            pass

    class Server(ThreadingHTTPServer):
        # On Windows SO_REUSEADDR lets a second server bind a port another socket still holds; refuse that, so a
        # taken port falls back to a free one instead of splitting connections between two listeners.
        allow_reuse_address = False

        def stop(self) -> None:
            self.shutdown()
            self.server_close()

    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:
        server = Server(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda request, address: None  # type: ignore[method-assign]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# --- helpers the training tests share ---------------------------------------------------------------------------------


def wait_for(condition, timeout: float = 10.0, every: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(every)
    return bool(condition())
