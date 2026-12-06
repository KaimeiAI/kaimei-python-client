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
