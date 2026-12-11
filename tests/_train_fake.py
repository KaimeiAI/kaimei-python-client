"""A fake Kaimei that answers the training routes of the wire contract (§3, plus the reads the client uses), for
the training tests. It runs in-process through ``httpx.MockTransport`` or on a real socket (``serve``), and can
misbehave on purpose: drop a request before or after handling it, delay it, answer 500, 429 with Retry-After, or
refuse points over a quota.

Every rule of the records route is kept: ``seq`` starts at 1 per writer and goes up by exactly 1, a repeat answers
200 ``duplicate`` and stores nothing, a gap answers 409 ``seq_gap`` with ``expected``, and a refused batch never
advances ``last_seq``.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import itertools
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
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from kaimei import Kaimei

BASE = "https://api.kaimei.test"
#: Where the fake's object storage (R2) answers presigned PUTs.
OBJECTS = "https://objects.kaimei.test"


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


class _Streaming(httpx.MockTransport):
    """``MockTransport`` that leaves the request body to the handler, read as a server reads it (a chunk at a time),
    instead of reading all of it before the handler is called."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self.handler(request)  # type: ignore[return-value]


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
        # Object storage (contract §3, large files): uploads begun, objects PUT, and how to misbehave.
        self.object_storage = True
        #: An API from before the upload routes: they answer 404.
        self.no_object_routes = False
        self.uploads: Dict[str, Dict[str, Any]] = {}
        self.objects: Dict[str, bytes] = {}
        #: The headers of every PUT to object storage (none may carry the API key).
        self.object_puts: List[Dict[str, str]] = []
        #: What the next PUTs answer instead of storing: "403", "500", "drop".
        self.object_chaos: List[str] = []
        #: The next completions answering 409 upload_incomplete whatever was PUT.
        self.incomplete: int = 0
        #: A slow link to object storage: while this is set and not open, a PUT's body is taken a chunk each 50 ms.
        self.object_gate: Optional[threading.Event] = None
        #: PUTs to object storage begun (their body being read).
        self.puts_begun = 0
        #: Sweeps (``/v1/sweeps``); with ``no_sweep_routes`` the API is one from before them: 404 there, and a run's
        #: ``sweep`` is ignored and not in its answer.
        self.sweeps: Dict[str, Dict[str, Any]] = {}
        self.no_sweep_routes = False
        #: Probe sets answer ``inputs`` and take ``PUT /v1/probe-sets/{id}/inputs`` (False: an older API).
        self.probe_inputs_route = True
        #: ``POST /v1/runs/{id}/probe-embeddings`` (contract §20) answers 404 (an API from before it), and the
        #: evaluations of one probe set a run keeps.
        self.no_embedding_route = False
        self.embedding_evaluations = 200
        # Versioned artifacts (contract §14): artifacts by (project, name), versions by id, blobs by SHA-256.
        self.no_artifact_routes = False
        self.artifacts: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
        self.artifact_versions: Dict[str, Dict[str, Any]] = {}
        self.blobs: Dict[str, bytes] = {}
        #: Blobs that went to object storage (a download of one is a redirect there).
        self.object_blobs: set = set()
        self.blob_uploads: Dict[str, Dict[str, Any]] = {}
        #: Every blob sent through the API (multipart), by SHA-256, and the GETs object storage served.
        self.blob_posts: List[str] = []
        self.object_gets: List[Dict[str, str]] = []
        self.artifact_uses: List[Tuple[str, str]] = []
        #: An API from before ``model`` on ``POST /v1/runs``: it ignores the field (``PATCH`` still links).
        self.create_ignores_model = False
        #: Every checkpoint registration asked for: (run id, checkpoint id, body).
        self.registrations: List[Tuple[str, str, Dict[str, Any]]] = []

    # --- clients -------------------------------------------------------------------------------------------------

    def client(self, **options: Any) -> Kaimei:
        client = Kaimei(api_key="km_test_fake", base_url=BASE, **options)
        headers = dict(client._transport._client.headers)
        client._transport._client = httpx.Client(base_url=BASE, headers=headers, transport=_Streaming(self.handle))
        return client

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == urlsplit(OBJECTS).hostname:
            return self._object_put(request)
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
        if self.no_understanding_routes and (parts[:2] in (["v1", "probe-sets"], ["v1", "models"]) or parts[3:4] in (["checkpoints"], ["probe-results"], ["probe-embeddings"])):
            return _error(404, "not_found", "Not found")
        if parts[:2] == ["v1", "probe-sets"] and parts[3:4] == ["inputs"]:
            return self._probe_inputs(method, parts[2], json.loads(content) if content else {})
        if parts[:2] == ["v1", "probe-sets"]:
            return self._probe_sets(method, json.loads(content) if content else {})
        if parts[:2] == ["v1", "sweeps"]:
            if self.no_sweep_routes:
                return _error(404, "not_found", "Not found")
            return self._sweeps(method, parts[2:], content)
        if parts[:2] == ["v1", "artifacts"]:
            if self.no_artifact_routes:
                return _error(404, "not_found", "no such route")
            return self._artifact_route(method, [unquote(p) for p in parts[2:]], query, headers, content)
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
        if tail == "files" and method == "POST" and len(parts) > 4:
            if self.no_object_routes:
                return _error(404, "not_found", "no such route")
            if parts[4:] == ["uploads"]:
                return self._start_upload(run, json.loads(content))
            if len(parts) == 6 and parts[5] == "complete":
                return self._complete_upload(run, parts[4])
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
        if tail == "checkpoints" and method == "POST" and parts[5:] == ["register"] and len(parts) == 6:
            return self._register(run, parts[4], json.loads(content) if content else {})
        if tail == "checkpoints" and method == "POST":
            return self._checkpoint(run, json.loads(content))
        if tail == "checkpoints" and method == "GET":
            rows = list(run["checkpoints"])
            return 200, {}, {"object": "list", "data": rows, "total": len(rows), "limit": 50, "offset": 0, "has_more": False, "next_cursor": None}
        if tail == "probe-results" and method == "POST":
            return self._probe_results(run, json.loads(content))
        if tail == "probe-embeddings" and method == "POST":
            if self.no_embedding_route:
                return 404, {}, {"detail": "Not Found"}
            return self._probe_embeddings(run, json.loads(content))
        if tail == "artifact-uses" and method == "POST" and not self.no_artifact_routes:
            body = json.loads(content)
            found = self._resolve(body.get("version") or body.get("artifact") or "", body.get("project"))
            if isinstance(found, tuple):
                return found
            made = (run["id"], found["id"]) not in self.artifact_uses
            if made:
                self.artifact_uses.append((run["id"], found["id"]))
            return (201 if made else 200), {}, {"object": "artifact_use", "run": run["id"], "version": self._version_public(found)}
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
        if self.probe_inputs_route:
            self.probe_sets[prb]["inputs"] = None
        return 201, {}, self.probe_sets[prb]

    def _probe_inputs(self, method: str, prb: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if not self.probe_inputs_route:
            return 404, {}, {"detail": "Not Found"}
        if method != "PUT":
            return 405, {}, {"detail": "Method Not Allowed"}
        found = self.probe_sets.get(prb)
        run = self.runs.get(str(body.get("run")))
        if found is None:
            return _error(404, "probe_set_not_found", "no such probe set")
        if run is None:
            return _error(404, "run_not_found", "no such run")
        files = {f"rfl_{index + 1}": item for index, item in enumerate(run["files"])}
        item = files.get(str(body.get("file")))
        if item is None:
            return _error(404, "file_not_found", "no such file")
        import hashlib

        found["inputs"] = {"file": body["file"], "run": run["id"], "size": len(item["file"]), "sha256": hashlib.sha256(item["file"]).hexdigest()}
        return 200, {}, found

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

    def _register(self, run: Dict[str, Any], checkpoint_id: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        """``POST /v1/runs/{id}/checkpoints/{checkpoint}/register`` (contract §17), with its refusals."""
        self.registrations.append((run["id"], checkpoint_id, body))
        checkpoint = next((c for c in run["checkpoints"] if c["id"] == checkpoint_id), None)
        if checkpoint is None:
            return _error(404, "checkpoint_not_found", f"No checkpoint '{checkpoint_id}' in run {run['id']}.")
        if not checkpoint.get("model"):
            return _error(409, "checkpoint_without_model", 'No model to register. Record it with upload="structure".')
        model = self.models_made[checkpoint["model"]["id"]]
        if model["status"] != "checkpoint":
            return _error(409, "checkpoint_already_registered", "Already registered.", details={"model": {"id": model["id"]}})
        if model["structure"] is None:
            return _error(409, "checkpoint_structure_missing", "Its structure hasn't been uploaded yet.")
        if model["structure"].get("weights") == "summary":
            return _error(409, "checkpoint_not_runnable", 'Weights summarised. Record it with upload="structure".')
        model["status"] = "active"
        model["name"] = body.get("name") or run["name"]
        model["slug"] = body.get("slug") or model["name"]
        if body.get("link", True):
            run["model"] = model["slug"]
        return 201, {}, {"object": "model", "id": model["id"], "slug": model["slug"], "name": model["name"], "status": "active"}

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

    def _probe_embeddings(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        """Contract §20: rows of 16-bit floats, the same layer and width at every evaluation of a set, the same step
        again replacing it, and at most 200 evaluations of a set in one run."""

        def bad(param: str, message: str) -> Tuple[int, Dict[str, str], Any]:
            return _error(400, "invalid_embedding", message, param=param)

        probe_set = self.probe_sets.get(str(body.get("probe_set")))
        if probe_set is None:
            return _error(404, "probe_set_not_found", "no such probe set")
        rows, dim, step = body.get("rows"), body.get("dim"), body.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            return bad("step", "a step")
        if not isinstance(rows, int) or not 1 <= rows <= min(5000, probe_set["size"]):
            return bad("rows", "rows of the set's first examples, 5,000 at most")
        if not isinstance(dim, int) or not 2 <= dim <= 64:
            return bad("dim", "2 to 64 numbers a row")
        if not isinstance(body.get("layer"), str) or not body["layer"]:
            return bad("layer", "the layer's name")
        if body.get("encoding") != "f16" or body.get("projection") not in ("none", "gaussian-64-seed0"):
            return bad("encoding", "f16, projected or not")
        if not isinstance(body.get("source_dim"), int) or body["source_dim"] < dim:
            return bad("source_dim", "the layer's own width")
        try:
            data = base64.b64decode(body.get("data") or "", validate=True)
        except ValueError:
            return bad("data", "base64")
        if len(data) != rows * dim * 2:
            return bad("data", f"{rows} rows of {dim} 16-bit floats")
        held = run.setdefault("probe_embeddings", [])
        same = [e for e in held if e["probe_set"] == body["probe_set"]]
        for name in ("layer", "dim"):
            if same and same[0][name] != body[name]:
                return bad(name, f"this set's earlier evaluations have another {name}")
        if not any(e["step"] == step for e in same) and len(same) >= self.embedding_evaluations:
            return bad("step", f"A run keeps at most {self.embedding_evaluations} evaluations of a probe set's embeddings.")
        held[:] = [e for e in held if not (e["probe_set"] == body["probe_set"] and e["step"] == step)] + [body]
        return 200, {}, {"ok": True, "evaluations": sum(1 for e in held if e["probe_set"] == body["probe_set"])}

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

    # --- sweeps -----------------------------------------------------------------------------------------------------

    def _sweeps(self, method: str, rest: List[str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        if not rest and method == "POST":
            body = json.loads(content)
            if body.get("method") not in ("grid", "random", "bayes") or not isinstance(body.get("parameters", {}), dict):
                return _error(400, "invalid_sweep", "A sweep's method is grid, random or bayes.", param="method")
            sweep_id = f"swp_{len(self.sweeps) + 1:08d}"
            self.sweeps[sweep_id] = {
                "object": "sweep", "id": sweep_id, "name": body.get("name") or "calm-otter-3",
                "project": {"slug": body["project"]} if body.get("project") else None, "method": body["method"],
                "parameters": body.get("parameters") or {}, "metric": body.get("metric"), "run_cap": body.get("run_cap"),
                "status": "running", "trials": 0, "body": body, "links": [],
            }
            return 201, {}, self._sweep_public(self.sweeps[sweep_id])
        if not rest and method == "GET":
            rows = [self._sweep_public(s) for s in self.sweeps.values()]
            return 200, {}, {"object": "list", "data": rows, "total": len(rows), "limit": 50, "offset": 0, "has_more": False, "next_cursor": None}
        sweep = self.sweeps.get(rest[0]) if rest else None
        if sweep is None:
            return _error(404, "sweep_not_found", "No such sweep in this workspace.", param="sweep")
        if len(rest) == 1 and method == "GET":
            return 200, {}, {**self._sweep_public(sweep), "runs": [dict(link) for link in sweep["links"]]}
        if rest[1:] == ["stop"] and method == "POST":
            sweep["status"] = "stopped" if sweep["status"] == "running" else sweep["status"]
            return 200, {}, self._sweep_public(sweep)
        if rest[1:] == ["next"] and method == "POST":
            if sweep["status"] != "running":
                return 204, {}, None
            number = sweep["trials"]
            names = sorted(sweep["parameters"])
            specs = [sweep["parameters"][name] for name in names]
            grid = list(itertools.product(*[s.get("values", [s.get("value")]) for s in specs])) if sweep["method"] == "grid" else []
            if (sweep["run_cap"] is not None and number >= sweep["run_cap"]) or (sweep["method"] == "grid" and number >= len(grid)):
                sweep["status"] = "finished"
                return 204, {}, None
            rng = random.Random(number)
            if sweep["method"] == "grid":
                params = dict(zip(names, grid[number]))
            else:
                params = {
                    name: rng.choice(s["values"]) if "values" in s else s["value"] if "value" in s else rng.uniform(s["min"], s["max"])
                    for name, s in zip(names, specs)
                }
            sweep["links"].append({"trial": number, "params": params, "run": None})
            sweep["trials"] += 1
            return 200, {}, {"object": "sweep_trial", "sweep": sweep["id"], "trial": number, "params": params}
        return _error(404, "not_found", "no such route")

    def _sweep_public(self, sweep: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in sweep.items() if k not in ("body", "links")}

    def _link(self, run: Dict[str, Any], sweep: Dict[str, Any]) -> None:
        config = run["config"]
        for link in sweep["links"]:
            if link["run"] is None and all(config.get(k) == v for k, v in link["params"].items()):
                link["run"] = run["id"]
                break
        else:
            link = {"trial": sweep["trials"], "params": {k: config.get(k) for k in sweep["parameters"]}, "run": run["id"]}
            sweep["links"].append(link)
            sweep["trials"] += 1
        run["sweep"] = {"id": sweep["id"], "name": sweep["name"], "trial": link["trial"]}

    def _create(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        run_id = body.get("id")
        if not isinstance(run_id, str) or not run_id.startswith("run_"):
            return _error(400, "invalid_request", "bad id", param="id")
        sweep = None
        if body.get("sweep") and not self.no_sweep_routes:
            sweep = self.sweeps.get(body["sweep"])
            if sweep is None:
                return _error(404, "sweep_not_found", "No such sweep in this workspace.", param="sweep")
        if run_id in self.taken:
            return _error(409, "run_id_taken", "That run id is taken.")
        if body.get("model") and not self.create_ignores_model and not self._known_model(body["model"]):
            return _error(404, "model_not_found", f"No model found for '{body['model']}'.", param="model")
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
            "probe_embeddings": [],
            "sweep": None,
            "model": None if self.create_ignores_model else body.get("model"),
        }
        if sweep is not None:
            self._link(self.runs[run_id], sweep)
        return 201, {}, self._public(self.runs[run_id])

    def _known_model(self, ref: str) -> bool:
        return ref in self.models or any(ref in (m["id"], m["slug"]) for m in self.models_made.values())

    def _patch(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if body.get("model") and not self._known_model(body["model"]):
            return _error(404, "model_not_found", f"No model found for '{body['model']}'.", param="model")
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

    def _start_upload(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if not self.object_storage:
            return _error(501, "object_storage_not_configured", "This Kaimei server has no object storage.")
        file_id = f"rfl_obj{len(self.uploads) + 1}"
        key = f"training/org_fake/{run['id']}/{file_id}"
        checksum = base64.b64encode(bytes.fromhex(body["sha256"])).decode()
        headers = {"Content-Type": body.get("content_type") or "application/octet-stream", "x-amz-checksum-sha256": checksum}
        upload = {**body, "id": file_id, "run": run["id"], "object_key": key, "headers": headers, "done": False}
        self.uploads[file_id] = upload
        public = {"object": "run_file", "id": file_id, "kind": body.get("kind"), "name": body.get("name"), "size": body["size"], "storage": "object", "status": "pending"}
        expires = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + 3600))
        return 201, {}, {"file": public, "upload_url": f"{OBJECTS}/bucket/{key}?X-Amz-Signature=fake", "headers": headers, "expires_at": expires}

    def _complete_upload(self, run: Dict[str, Any], file_id: str) -> Tuple[int, Dict[str, str], Any]:
        upload = self.uploads.get(file_id)
        if upload is None or upload["run"] != run["id"]:
            return _error(404, "file_not_found", f"No file {file_id}.")
        public = {"object": "run_file", "id": file_id, "kind": upload.get("kind"), "name": upload.get("name"), "size": upload["size"], "storage": "object", "status": "ready"}
        if upload["done"]:
            return 200, {}, public
        data = self.objects.get(upload["object_key"])
        if self.incomplete > 0 or data is None or len(data) != upload["size"]:
            self.incomplete = max(0, self.incomplete - 1)
            return _error(409, "upload_incomplete", "The file has not arrived.")
        upload["done"] = True
        run["files"].append({"kind": upload.get("kind"), "key": upload.get("key"), "name": upload.get("name"), "step": upload.get("step"), "file": data, "storage": "object", "id": file_id})
        return 200, {}, public

    def _object_body(self, request: httpx.Request) -> bytes:
        with self.lock:
            self.puts_begun += request.method == "PUT"
            gate = self.object_gate
        if request.method != "PUT" or gate is None:
            return request.read()
        chunks = []
        for chunk in request.stream:  # type: ignore[union-attr]
            chunks.append(chunk)
            if not gate.is_set():
                gate.wait(0.05)
        return b"".join(chunks)

    def _object_put(self, request: httpx.Request) -> httpx.Response:
        body = self._object_body(request)
        if request.method == "GET":
            with self.lock:
                self.object_gets.append(dict(request.headers))
            key = request.url.path.split("/", 2)[2]
            if request.url.params.get("X-Amz-Signature") != "fake" or key not in self.objects:
                return httpx.Response(403)
            return httpx.Response(200, content=self.objects[key])
        with self.lock:
            self.object_puts.append(dict(request.headers))
            action = self.object_chaos.pop(0) if self.object_chaos else None
        if action == "drop":
            raise httpx.ConnectError("object storage dropped the connection")
        if action:
            return httpx.Response(int(action), content=b"<Error><Code>AccessDenied</Code></Error>")
        if request.method != "PUT" or request.url.params.get("X-Amz-Signature") != "fake":
            return httpx.Response(403)
        key = request.url.path.split("/", 2)[2]
        upload = next((u for u in self.uploads.values() if u["object_key"] == key), None)
        upload = next((u for u in list(self.uploads.values()) + list(self.blob_uploads.values()) if u["object_key"] == key), None)
        if upload is None:
            return httpx.Response(403)
        for name, value in upload["headers"].items():
            if request.headers.get(name) != value:
                return httpx.Response(403, content=b"<Error><Code>SignatureDoesNotMatch</Code></Error>")
        if base64.b64decode(upload["headers"]["x-amz-checksum-sha256"]) != hashlib.sha256(body).digest():
            return httpx.Response(400, content=b"<Error><Code>BadDigest</Code></Error>")
        with self.lock:
            self.objects[key] = body
        return httpx.Response(200)

    # --- versioned artifacts (contract §14) ------------------------------------------------------------------------------

    @staticmethod
    def _digest(manifest: List[Dict[str, Any]]) -> str:
        rows = [[e["path"], e.get("sha256"), e.get("size"), e.get("ref")] for e in sorted(manifest, key=lambda e: e["path"])]
        return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()

    def _version_public(self, version: Dict[str, Any], manifest: bool = False) -> Dict[str, Any]:
        artifact = next(a for a in self.artifacts.values() if a["id"] == version["artifact_id"])
        out = {
            "object": "artifact_version", "id": version["id"], "status": version["status"],
            "artifact": {"id": artifact["id"], "name": artifact["name"], "type": artifact["type"], "project": artifact["project"]},
            "version": version["version"], "label": None if version["version"] is None else f"v{version['version']}",
            "digest": version["digest"], "aliases": list(version["aliases"]), "metadata": version["metadata"],
            "run": version["run"], "files": len(version["manifest"]),
        }
        if manifest:
            out["manifest"] = version["manifest"]
        return out

    def _ready_versions(self, artifact: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [self.artifact_versions[v] for v in artifact["versions"] if self.artifact_versions[v]["status"] == "ready"]

    def _resolve(self, ref: str, project: Optional[str]) -> Any:
        if ref.startswith("artv_"):
            found = self.artifact_versions.get(ref)
            return found if found and found["status"] == "ready" else _error(404, "artifact_version_not_found", ref)
        name, _, selector = ref.partition(":")
        matches = [a for (p, n), a in self.artifacts.items() if n == name and (project is None or p == project)]
        if not matches:
            return _error(404, "artifact_not_found", f"No artifact {name}.")
        ready = sorted(self._ready_versions(matches[0]), key=lambda v: v["version"])
        chosen = None
        if not selector or selector == "latest":
            chosen = ready[-1] if ready else None
        elif selector[:1] == "v" and selector[1:].isdigit():
            chosen = next((v for v in ready if v["version"] == int(selector[1:])), None)
        else:
            chosen = next((v for v in ready if selector in v["aliases"]), None)
        return chosen if chosen is not None else _error(404, "artifact_version_not_found", f"No version {selector}.")

    def _number(self, artifact: Dict[str, Any], version: Dict[str, Any]) -> None:
        asked = [a for a in version["aliases"] if a != "latest"]
        for other in self._ready_versions(artifact):
            other["aliases"] = [a for a in other["aliases"] if a != "latest" and a not in asked]
        version["version"] = artifact["next"]
        artifact["next"] += 1
        version["status"] = "ready"
        version["aliases"] = ["latest", *asked]

    def _artifact_route(self, method: str, rest: List[str], query: Dict[str, List[str]], headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        project = (query.get("project") or [None])[0]
        if not rest and method == "POST":
            return self._artifact_create(json.loads(content))
        if rest[:1] == ["blobs"] and method == "POST":
            if len(rest) == 1:
                return self._blob_post(headers, content)
            if rest[1:] == ["uploads"]:
                return self._blob_upload(json.loads(content))
            if len(rest) == 3 and rest[2] == "complete":
                return self._blob_complete(rest[1])
        if len(rest) == 4 and rest[1] == "versions" and rest[3] == "commit" and method == "POST":
            version = self.artifact_versions.get(rest[2])
            if version is None:
                return _error(404, "artifact_version_not_found", rest[2])
            artifact = next(a for a in self.artifacts.values() if a["id"] == version["artifact_id"])
            if version["status"] != "ready":
                missing = [e["sha256"] for e in version["manifest"] if "ref" not in e and e["sha256"] not in self.blobs]
                if missing:
                    return _error(409, "blobs_missing", "files missing", details={"missing": missing, "count": len(missing)})
                self._number(artifact, version)
            return 200, {}, self._version_public(version, manifest=True)
        found = self._resolve(rest[0], project) if rest else _error(404, "not_found", "no such route")
        if isinstance(found, tuple):
            return found
        if len(rest) == 1 and method == "GET":
            return 200, {}, self._version_public(found, manifest=True)
        if rest[1:] == ["file"] and method == "GET":
            path = (query.get("path") or [""])[0]
            entry = next((e for e in found["manifest"] if e["path"] == path), None)
            if entry is None or "ref" in entry:
                return _error(404, "file_not_found", path)
            sha = entry["sha256"]
            if sha in self.object_blobs:
                return 302, {"Location": f"{OBJECTS}/bucket/artifacts/org_fake/{sha}?X-Amz-Signature=fake"}, b""
            return 200, {"Content-Type": "application/octet-stream"}, self.blobs[sha]
        return _error(404, "not_found", "no such route")

    def _artifact_create(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        name, manifest = body.get("name"), body.get("manifest")
        if not isinstance(name, str) or not name or not isinstance(manifest, list) or not manifest:
            return _error(400, "invalid_artifact", "name and manifest", param="name")
        key = (body.get("project"), name)
        artifact = self.artifacts.setdefault(key, {"id": f"art_{len(self.artifacts) + 1}", "name": name, "type": body.get("type"), "project": body.get("project"), "versions": [], "next": 0})
        if artifact["type"] != body.get("type"):
            return _error(409, "artifact_type_mismatch", "another type", param="type")
        digest = self._digest(manifest)
        ready = sorted(self._ready_versions(artifact), key=lambda v: v["version"])
        aliases = [a for a in body.get("aliases") or [] if a != "latest"]
        if ready and ready[-1]["digest"] == digest:
            newest = ready[-1]
            for other in ready[:-1]:
                other["aliases"] = [a for a in other["aliases"] if a not in aliases]
            newest["aliases"] += [a for a in aliases if a not in newest["aliases"]]
            return 200, {}, self._version_public(newest, manifest=True)
        version = {
            "id": f"artv_{len(self.artifact_versions) + 1}", "artifact_id": artifact["id"], "status": "pending", "version": None,
            "digest": digest, "manifest": manifest, "aliases": aliases, "metadata": body.get("metadata") or {}, "run": body.get("run"),
        }
        self.artifact_versions[version["id"]] = version
        artifact["versions"].append(version["id"])
        missing = sorted({e["sha256"] for e in manifest if "ref" not in e and e["sha256"] not in self.blobs})
        if missing:
            return 202, {}, dict(self._version_public(version), missing=missing, missing_count=len(missing))
        self._number(artifact, version)
        return 201, {}, self._version_public(version, manifest=True)

    def _blob_post(self, headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        raw = f"Content-Type: {headers.get('content-type')}\r\n\r\n".encode() + content
        message = BytesParser(policy=HTTP).parsebytes(raw)
        fields = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True) for part in message.iter_parts()}
        data = fields.get("file") or b""
        sha = hashlib.sha256(data).hexdigest()
        if fields.get("sha256") and fields["sha256"].decode() != sha:
            return _error(400, "digest_mismatch", "another SHA-256", param="sha256")
        if len(data) > 16 * 1024 * 1024:
            return _error(413, "file_too_large", "over 16 MB", param="file")
        self.blob_posts.append(sha)
        made = sha not in self.blobs
        self.blobs[sha] = data
        return (201 if made else 200), {}, {"object": "artifact_blob", "sha256": sha, "size": len(data), "storage": "db", "status": "ready"}

    def _blob_upload(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        if not self.object_storage:
            return _error(501, "object_storage_not_configured", "This Kaimei server has no object storage.")
        sha, size = str(body.get("sha256")), int(body.get("size") or 0)
        public = {"object": "artifact_blob", "sha256": sha, "size": size, "storage": "object"}
        if sha in self.blobs:
            return 200, {}, {"blob": dict(public, status="ready"), "upload_url": None, "headers": {}, "expires_at": None}
        key = f"artifacts/org_fake/{sha}"
        checksum = base64.b64encode(bytes.fromhex(sha)).decode()
        headers = {"Content-Type": "application/octet-stream", "x-amz-checksum-sha256": checksum}
        self.blob_uploads[sha] = {"sha256": sha, "size": size, "object_key": key, "headers": headers}
        expires = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() + 3600))
        return 201, {}, {"blob": dict(public, status="pending"), "upload_url": f"{OBJECTS}/bucket/{key}?X-Amz-Signature=fake", "headers": headers, "expires_at": expires}

    def _blob_complete(self, sha: str) -> Tuple[int, Dict[str, str], Any]:
        upload = self.blob_uploads.get(sha)
        if upload is None:
            return _error(404, "blob_not_found", sha)
        data = self.objects.get(upload["object_key"])
        if self.incomplete > 0 or data is None or len(data) != upload["size"]:
            self.incomplete = max(0, self.incomplete - 1)
            return _error(409, "upload_incomplete", "The file has not arrived.")
        self.blobs[sha] = data
        self.object_blobs.add(sha)
        return 200, {}, {"object": "artifact_blob", "sha256": sha, "size": len(data), "storage": "object", "status": "ready"}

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
        insets = body.get("insets")
        if insets is not None:
            # Contract §18: planes only, at most 8, each grid checked like the main one, 1,048,576 cells in all.
            if grid is None or not isinstance(insets, list) or len(insets) > 8:
                return _error(400, "invalid_landscape", "at most 8 insets, on a plane", param="insets")
            cells = len(grid["x"]) * len(grid["y"])
            for index, inset in enumerate(insets):
                where = f"insets[{index}]"
                found = inset.get("grid") if isinstance(inset, dict) else None
                if not isinstance(found, dict) or not (2 <= len(found.get("x") or []) <= 2048 and 2 <= len(found.get("y") or []) <= 2048):
                    return _error(400, "invalid_landscape", "an inset's grid", param=f"{where}.grid")
                wide, high = len(found["x"]), len(found["y"])
                if len(found.get("loss") or []) != high or any(len(row) != wide for row in found["loss"]):
                    return _error(400, "invalid_landscape", "an inset's grid shape", param=f"{where}.grid.loss")
                ranges = inset.get("ranges")
                if not (isinstance(ranges, list) and len(ranges) == 2 and all(isinstance(r, list) and len(r) == 2 for r in ranges)):
                    return _error(400, "invalid_landscape", "an inset's ranges", param=f"{where}.ranges")
                if inset.get("label") is not None and not (isinstance(inset["label"], str) and len(inset["label"]) <= 120):
                    return _error(400, "invalid_landscape", "an inset's label", param=f"{where}.label")
                cells += wide * high
            if cells > 1_048_576:
                return _error(400, "invalid_landscape", "at most 1,048,576 cells in all", param="insets")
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
        found = {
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
            "model": {"slug": run["model"]} if run.get("model") else None,
            "updated_at": "2026-12-05T00:00:00+00:00",
        }
        if not self.no_sweep_routes:
            found["sweep"] = run.get("sweep")
        return found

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
