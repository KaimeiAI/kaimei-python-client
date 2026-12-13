"""Checkpoints: the model at a step (contract §8), and how checkpoints and probe sets reach Kaimei.

``run.checkpoint(model, label=None, upload="auto")`` always records the step's metrics (the last value of each
series at that step) and a ``checkpoint`` event. ``upload`` says what else goes:

- ``"auto"`` (the default): the model's Kaimei structure with every weight summarised as its shape and statistics
  (``weights="summary"``), so Anatomy draws that checkpoint and no weight value leaves the machine; plus the probe
  sets' predictions computed here.
- ``"structure"``: the structure with its weights, so Kaimei can run that checkpoint on new inputs. A network given
  no task (``structure={"task": ...}``) is read as a classifier when the run knows it is one (:mod:`.task_hint`):
  read as a regression, one with several outputs can't be run.
- ``"results"``: only the probe sets' predictions computed here.
- ``"none"``: the metrics and the local path of your own checkpoint file (``path=``).

The structure is read on the calling thread, so it is the model of that step; it is written into the run's journal
(``files/``), and the uploader then asks Kaimei for the checkpoint (``POST /v1/runs/{id}/checkpoints``, which makes
a hidden checkpoint model when a structure follows) and uploads the structure to that model through the same code
as ``client.models.upload_structure``. Offline runs send all of it with ``kaimei sync``. A quota refusal is said
once; the checkpoint is then recorded without its structure, and training never hears of it.
"""

from __future__ import annotations

import json
import math
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from ._util import atomic_write_json, inside, json_safe, log, now_ms, read_json, warn_once
from .journal import (
    FILES_DIR,
    T_CHECKPOINT,
    T_PROBE_EMBEDDINGS,
    T_PROBE_RESULTS,
    T_PROBE_SET,
    Record,
)

if TYPE_CHECKING:
    from .run import Run
    from .uploader import Uploader

UPLOADS = ("auto", "structure", "results", "none")
#: Metrics recorded with a checkpoint at most (the last value of each series, hardware and throughput left out).
MAX_METRICS = 200
_SKIPPED_PREFIXES = ("system/", "perf/")


@dataclass
class Checkpoint:
    """What ``run.checkpoint`` recorded. ``structure`` says whether a structure was read for it; Kaimei's id and
    its checkpoint model arrive when the uploader has sent it."""

    ref: str
    step: int
    label: Optional[str]
    upload: str
    structure: bool
    path: Optional[str] = None
    epoch: Any = None


def _structure_files(run: "Run", ref: str, extraction: Any) -> Dict[str, Optional[str]]:
    """Write the extraction into the journal: its spec as JSON and its binary tensors as one ``.npz``."""
    folder = Path(run.dir) / FILES_DIR
    folder.mkdir(exist_ok=True)
    spec_name = f"{ref}.structure.json"
    tensors_name: Optional[str] = None
    names: Dict[str, str] = {}
    if extraction.tensors:
        import numpy as np

        tensors_name = f"{ref}.tensors.npz"
        arrays: Dict[str, Any] = {}  # NumPy 2.5's stubs read savez's **kwargs as its bool options
        for index, (key, array) in enumerate(extraction.tensors.items()):
            names[f"t{index}"] = key
            arrays[f"t{index}"] = np.asarray(array)
        with open(folder / tensors_name, "wb") as handle:
            np.savez(handle, **arrays)
    atomic_write_json(folder / spec_name, {"spec": extraction.spec, "tensors": names})
    return {
        "structure": f"{FILES_DIR}/{spec_name}",
        "tensors": f"{FILES_DIR}/{tensors_name}" if tensors_name else None,
    }


def load_extraction(directory: Path, header: Mapping[str, Any]) -> Any:
    """The :class:`~kaimei.structure.Extraction` a checkpoint record points at, read back from the journal."""
    from ..structure import Extraction

    # Only files inside the journal's folder (a journal handed over could name any file: see _util.inside).
    spec_path = inside(directory, str(header["structure"]))
    saved = read_json(spec_path) if spec_path is not None else None
    if not isinstance(saved, dict) or not isinstance(saved.get("spec"), dict):
        raise FileNotFoundError(f"checkpoint structure {header['structure']} is gone from {directory}")
    tensors: Dict[str, Any] = {}
    if header.get("tensors"):
        import numpy as np

        tensors_path = inside(directory, str(header["tensors"]))
        if tensors_path is None:
            raise FileNotFoundError(f"checkpoint tensors {header['tensors']} are gone from {directory}")
        with np.load(tensors_path, allow_pickle=False) as packed:
            for short, key in (saved.get("tensors") or {}).items():
                tensors[str(key)] = packed[short]
    return Extraction(spec=saved["spec"], tensors=tensors)


def _read_as_classifier(run: "Run", model: Any, options: Mapping[str, Any], extraction: Any) -> Any:
    """A network read without its task comes out a regression: Kaimei can't run one with several outputs, and one with
    a single logit reports raw scores. When the run says the model is a classifier (:mod:`.task_hint`), read it again
    as one, and keep that reading if Kaimei can run it."""
    from ..structure import extract_structure, spec_is_executable
    from .task_hint import REGRESSION, candidates

    if extraction.spec.get("task") != REGRESSION:
        return extraction
    for task in candidates(run, model):
        if task == REGRESSION:
            break
        try:
            again = extract_structure(model, **{**options, "task": task})
        except Exception:  # noqa: BLE001 - the regression reading stands
            log.debug("Kaimei: reading the checkpoint as %s failed", task, exc_info=True)
            continue
        if again.spec.get("task") == task and spec_is_executable(again.spec):
            return again
    return extraction


def take(
    run: "Run",
    model: Any,
    *,
    label: Optional[str],
    upload: str,
    step: Optional[int],
    metrics: Optional[Mapping[str, Any]],
    path: Any,
    epoch: Any,
    structure: Optional[Mapping[str, Any]],
) -> Optional[Checkpoint]:
    """Record a checkpoint (see the module). Runs on the caller's thread; never raises."""
    at = run.step if step is None else int(step)
    # Unique within the journal, a resumed run's included: the uploader keeps Kaimei's ids by this reference.
    ref = f"ckpt-{secrets.token_hex(4)}-{run._next_checkpoint()}"
    files: Dict[str, Optional[str]] = {"structure": None, "tensors": None}
    if upload in ("auto", "structure") and model is not None:
        options = dict(structure or {})
        options.setdefault("weights", "full" if upload == "structure" else "summary")
        # A summary is drawn, never run: Kaimei's own readers suffice, with no ONNX conversion at every epoch.
        options.setdefault("via", "auto" if upload == "structure" else "native")
        options.setdefault("metadata", {"training_run": run.id, "checkpoint": label or ref, "step": at})
        try:
            from ..structure import extract_structure

            extraction = extract_structure(model, **options)
            if "task" not in options and options.get("weights") == "full":
                extraction = _read_as_classifier(run, model, options, extraction)
            files = _structure_files(run, ref, extraction)
        except Exception as exc:  # noqa: BLE001 - a checkpoint never stops training
            warn_once(
                f"checkpoint-structure:{type(model).__name__}:{type(exc).__name__}",
                "Kaimei: couldn't read %s's structure for checkpoint %s (%s); it is recorded with its metrics only. "
                "Pass structure={...} (input_shape=, sample=, ...) to run.checkpoint to help.",
                type(model).__name__,
                label or ref,
                exc,
            )
            log.debug("Kaimei: checkpoint structure failed", exc_info=True)
    header: Dict[str, Any] = {
        "ref": ref,
        "step": at,
        "epoch": json_safe(epoch),
        "label": label,
        "upload": upload,
        "local_path": str(path) if path is not None else None,
        "create_model": bool(files["structure"]),
        "metrics": json_safe(dict(metrics or {})),
        "time": now_ms(),
        **files,
    }
    run._append(("k", header))
    checkpoint = Checkpoint(ref, at, label, upload, bool(files["structure"]), header["local_path"], epoch)
    if upload in ("auto", "structure", "results") and model is not None:
        for probe in list(run._probes):
            probe.evaluate(model, step=at, checkpoint=ref)
    return checkpoint


def metrics_at(last: Mapping[str, Tuple[int, float]], step: int, given: Mapping[str, Any]) -> Dict[str, Any]:
    """The last value of each series at or before ``step`` (the given metrics win)."""
    out: Dict[str, Any] = {}
    for key in sorted(last):
        if len(out) >= MAX_METRICS:
            break
        if key.startswith(_SKIPPED_PREFIXES):
            continue
        at, value = last[key]
        if at <= step:
            out[key] = value if math.isfinite(value) else json_safe(value)
    out.update(given)
    return out


# --- on the uploader's thread -------------------------------------------------------------------------------------


def _state(uploader: "Uploader") -> Dict[str, Dict[str, Any]]:
    refs = uploader.state.setdefault("understanding", {})
    refs.setdefault("probe_sets", {})
    refs.setdefault("checkpoints", {})
    return refs


def _say_old_api(uploader: "Uploader", what: str, status: int) -> None:
    if uploader._said("understanding-routes"):
        log.warning(
            "Kaimei: this Kaimei API (%s) has no %s routes yet (HTTP %s); run %s keeps them in its journal at %s.",
            uploader.client.base_url,
            what,
            status,
            uploader.run_id,
            uploader.dir,
        )


def _quota(uploader: "Uploader", data: Any, what: str) -> None:
    from .uploader import _error

    if uploader._said(f"quota-{what}"):
        err = _error(data)
        details = err.get("details") or {}
        log.warning(
            "Kaimei: %s (%s: %s of %s on the %s plan). Training goes on; run %s records %s without it.",
            err.get("message") or "a plan limit was reached",
            err.get("param") or "quota",
            details.get("used", "?"),
            details.get("limit", "?"),
            details.get("plan", "current"),
            uploader.run_id,
            what,
        )


def send(uploader: "Uploader", record: Record, pending: Dict[str, Any]) -> Tuple[int, Any, Mapping[str, str]]:
    """Send one checkpoint or probe record. Answers 200 when the record is done with (sent, or left out with a
    warning); raises the uploader's retry or stop for anything to try again."""
    if record.type == T_PROBE_SET:
        return _send_probe_set(uploader, record)
    if record.type == T_CHECKPOINT:
        return _send_checkpoint(uploader, record, pending)
    if record.type == T_PROBE_RESULTS:
        return _send_probe_results(uploader, record)
    if record.type == T_PROBE_EMBEDDINGS:
        return _send_probe_embeddings(uploader, record)
    return 200, None, {}


def _key(uploader: "Uploader", record: Record, what: str) -> Dict[str, str]:
    return {"Idempotency-Key": f"{uploader.run_id}.{uploader.writer}.{what}.{record.start[0]}.{record.start[1]}"}


def _post(uploader: "Uploader", path: str, body: Any, record: Record, what: str) -> Tuple[int, Any, Mapping[str, str]]:
    raw = json.dumps(json_safe(body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", **_key(uploader, record, what)}
    return uploader._request("POST", path, content=raw, headers=headers)


def _send_probe_set(uploader: "Uploader", record: Record) -> Tuple[int, Any, Mapping[str, str]]:
    refs = _state(uploader)
    header = dict(record.header)
    ref = str(header.pop("ref"))
    inputs = header.pop("inputs", None)
    digest = header.pop("inputs_sha256", None)
    if ref in refs["probe_sets"]:
        if inputs and refs["probe_sets"][ref]:
            _send_probe_inputs(uploader, record, ref, str(inputs), digest)
        return 200, None, {}
    status, data, headers = _post(uploader, "/v1/probe-sets", header, record, "probe-set")
    if status in (200, 201) and isinstance(data, dict):
        refs["probe_sets"][ref] = data.get("id")
        if inputs:
            # An API that answers a set without ``inputs`` has no route to link them: nothing is uploaded for it.
            held = data.get("inputs", False)
            refs.setdefault("probe_inputs", {})[ref] = (
                "old-api" if held is False else "linked" if isinstance(held, dict) and held.get("sha256") == digest else None
            )
        uploader._save()
        if inputs:
            _send_probe_inputs(uploader, record, ref, str(inputs), digest)
        return 200, data, headers
    from .uploader import _error

    code = _error(data).get("code")
    if status in (404, 405) and code not in ("run_not_found", "project_not_found"):
        _say_old_api(uploader, "probe-set", status)
    elif status == 403 and code == "quota_exceeded":
        _quota(uploader, data, f"probe set {header.get('name')!r} (its results are left out)")
    elif status in (400, 404, 409, 413, 422):
        if uploader._said(f"probe-set-refused:{ref}"):
            log.warning("Kaimei: refused probe set %r of run %s: %s", header.get("name"), uploader.run_id, _error(data).get("message") or status)
    else:
        uploader._refused(status, data, headers)
    refs["probe_sets"][ref] = None
    uploader._save()
    return 200, None, {}


def _send_probe_inputs(uploader: "Uploader", record: Record, ref: str, named: str, digest: Optional[str]) -> None:
    """Upload a probe set's inputs (``run.probe(..., upload_inputs=True)``) as a run file and link them to the set.
    Each step is remembered, so a retry goes on where it stopped. A refusal, or an API without the route, is said once
    and the set goes on without them; a failure to reach Kaimei is retried as the record is."""
    from .uploader import _error

    refs = _state(uploader)
    done = refs.setdefault("probe_inputs", {})
    state = done.get(ref)
    if state in ("linked", "skipped"):
        return
    if state == "old-api":
        if uploader._said("probe-inputs-old-api"):
            log.warning(
                "Kaimei: this Kaimei API (%s) can't take probe inputs yet; run %s's checkpoint filmstrip needs a newer "
                "one. Training goes on.",
                uploader.client.base_url,
                uploader.run_id,
            )
        done[ref] = "skipped"
        uploader._save()
        return
    probe_set = refs["probe_sets"].get(ref)

    def give_up(why: str) -> None:
        if uploader._said(f"probe-inputs-refused:{ref}"):
            log.warning("Kaimei: the inputs of probe set %s of run %s weren't uploaded: %s", probe_set, uploader.run_id, why)
        done[ref] = "skipped"
        uploader._save()

    file_id = state.get("file") if isinstance(state, dict) else None
    if file_id is None:
        path = inside(uploader.dir, named)
        try:
            if path is None or not path.is_file():
                raise FileNotFoundError(named)
            content = path.read_bytes()
        except OSError:
            give_up("the file is gone from the journal")
            return
        form = {"kind": "other", "key": f"probes/{record.header.get('name') or probe_set}/inputs", "name": "inputs.npz"}
        headers = {"Idempotency-Key": f"{uploader.run_id}.{uploader.writer}.probe-inputs.{record.start[0]}.{record.start[1]}"}
        status, data, answer = uploader._request(
            "POST",
            f"/v1/runs/{uploader.run_id}/files",
            data=form,
            files={"file": ("inputs.npz", content, "application/octet-stream")},
            headers=headers,
        )
        if status in (200, 201) and isinstance(data, dict) and data.get("id"):
            file_id = str(data["id"])
            done[ref] = {"file": file_id}
            uploader._save()
        elif status == 404 and _error(data).get("code") == "run_not_found":
            uploader._missing_run(data)
        elif status in (400, 403, 404, 405, 409, 413, 415, 422):
            give_up(_error(data).get("message") or f"HTTP {status}")
            return
        else:
            uploader._refused(status, data, answer)
    raw = json.dumps({"run": uploader.run_id, "file": file_id}).encode("utf-8")
    status, data, answer = uploader._request(
        "PUT", f"/v1/probe-sets/{probe_set}/inputs", content=raw, headers={"Content-Type": "application/json"}
    )
    if status == 200:
        done[ref] = "linked"
        uploader._save()
    elif status in (400, 403, 404, 405, 409, 413, 422):
        code = _error(data).get("code")
        give_up(_error(data).get("message") or (f"HTTP {status}" if code else "this Kaimei API has no route for them"))
    else:
        uploader._refused(status, data, answer)


def _send_checkpoint(uploader: "Uploader", record: Record, pending: Dict[str, Any]) -> Tuple[int, Any, Mapping[str, str]]:
    refs = _state(uploader)
    header = dict(record.header)
    ref = str(header["ref"])
    done = refs["checkpoints"].get(ref)
    if done is None:
        create_model = bool(header.get("create_model")) and not pending.get("no_model")
        body = {
            "step": header.get("step"),
            "epoch": header.get("epoch"),
            "label": header.get("label"),
            "metrics": header.get("metrics") or {},
            "upload": header.get("upload"),
            "local_path": header.get("local_path"),
            "create_model": create_model,
        }
        # The key changes with the body: a checkpoint sent again without its model after a quota refusal is a new
        # request, not a repeat of the refused one.
        what = "checkpoint" if create_model else "checkpoint-metrics"
        status, data, headers = _post(uploader, f"/v1/runs/{uploader.run_id}/checkpoints", body, record, what)
        from .uploader import _error

        code = _error(data).get("code")
        if status in (200, 201) and isinstance(data, dict):
            done = refs["checkpoints"][ref] = {"id": data.get("id"), "model": data.get("model"), "structure": None}
            uploader._save()
        elif status == 404 and code == "run_not_found":
            uploader._missing_run(data)
        elif status in (404, 405):
            _say_old_api(uploader, "checkpoint", status)
            return 200, None, {}
        elif status == 403 and code == "quota_exceeded" and create_model:
            # Out of checkpoint structures on this plan: the checkpoint still records its metrics, without one.
            _quota(uploader, data, "its next checkpoints with their metrics only")
            pending["no_model"] = True
            uploader._save()
            return _send_checkpoint(uploader, record, pending)
        elif status == 403 and code == "quota_exceeded":
            _quota(uploader, data, "checkpoints in its journal only")
            return 200, None, {}
        elif status in (400, 409, 413, 422):
            if uploader._said("checkpoint-refused"):
                log.warning("Kaimei: refused a checkpoint of run %s: %s", uploader.run_id, _error(data).get("message") or status)
            return 200, None, {}
        else:
            uploader._refused(status, data, headers)
    if done is None:
        return 200, None, {}
    model = done.get("model")
    if header.get("structure") and isinstance(model, dict) and model.get("id") and not done.get("structure"):
        done["structure"] = _upload_structure(uploader, record, str(model["id"]))
        uploader._save()
    return 200, done, {}


def _upload_structure(uploader: "Uploader", record: Record, model_id: str) -> str:
    """Upload the checkpoint's structure to its checkpoint model: ``"sent"``, or why it was left out."""
    from ..errors import APIConnectionError, APIStatusError, RateLimitError
    from .uploader import _backoff, _Retry

    try:
        extraction = load_extraction(uploader.dir, record.header)
    except Exception as exc:  # noqa: BLE001
        log.warning("Kaimei: checkpoint %s of run %s lost its structure file (%s).", record.header.get("ref"), uploader.run_id, exc)
        return "missing"
    try:
        uploader.client.models.upload_structure(model_id, extraction)
    except (APIConnectionError, RateLimitError) as exc:
        uploader.failures += 1
        wait = getattr(exc, "retry_after", None) or _backoff(uploader.failures)
        raise _Retry(min(float(wait), 600.0)) from exc
    except APIStatusError as exc:
        if (exc.status_code or 0) >= 500:
            uploader.failures += 1
            raise _Retry(_backoff(uploader.failures)) from exc
        if uploader._said(f"checkpoint-structure-refused:{exc.code}"):
            log.warning("Kaimei: Kaimei refused a checkpoint structure of run %s: %s", uploader.run_id, exc)
        return f"refused: {exc.code or exc.status_code}"
    except Exception as exc:  # noqa: BLE001 - permission, quota or anything else this API says no to
        status = getattr(exc, "status_code", None)
        if status == 403 or getattr(exc, "code", None) == "quota_exceeded":
            _quota(uploader, {"error": {"message": str(exc), "code": getattr(exc, "code", None), "details": getattr(exc, "details", {})}}, "checkpoint structures")
        elif uploader._said(f"checkpoint-structure-failed:{type(exc).__name__}"):
            log.warning("Kaimei: a checkpoint structure of run %s wasn't uploaded: %s", uploader.run_id, exc)
        return f"refused: {getattr(exc, 'code', None) or type(exc).__name__}"
    return "sent"


def _send_probe_results(uploader: "Uploader", record: Record) -> Tuple[int, Any, Mapping[str, str]]:
    refs = _state(uploader)
    header = dict(record.header)
    probe_set = refs["probe_sets"].get(str(header.get("probe")))
    if not probe_set:
        return 200, None, {}  # its probe set was refused (and said so) or never registered
    checkpoint = None
    if header.get("checkpoint"):
        checkpoint = (refs["checkpoints"].get(str(header["checkpoint"])) or {}).get("id")
    body = {
        "probe_set": probe_set,
        "step": header.get("step"),
        "checkpoint": checkpoint,
        "predictions": header.get("predictions") or [],
        "losses": header.get("losses"),
    }
    status, data, headers = _post(uploader, f"/v1/runs/{uploader.run_id}/probe-results", body, record, "probe-results")
    if status in (200, 201):
        return 200, data, headers
    from .uploader import _error

    code = _error(data).get("code")
    if status == 404 and code == "run_not_found":
        uploader._missing_run(data)
    if status in (404, 405):
        _say_old_api(uploader, "probe-results", status)
        return 200, None, {}
    if status == 403 and code == "quota_exceeded":
        _quota(uploader, data, "probe results in its journal only")
        return 200, None, {}
    if status in (400, 409, 413, 422):
        if uploader._said("probe-results-refused"):
            log.warning("Kaimei: refused probe results of run %s: %s", uploader.run_id, _error(data).get("message") or status)
        return 200, None, {}
    uploader._refused(status, data, headers)
    return status, data, headers


def _send_probe_embeddings(uploader: "Uploader", record: Record) -> Tuple[int, Any, Mapping[str, str]]:
    """``POST /v1/runs/{id}/probe-embeddings`` (contract §20): a probe set's embeddings at one evaluation, the
    record's 16-bit floats as base64. Sent like probe results: under a key naming its place in the journal, so a
    resend is stored once, and compressed when the API reads that. An API without the route is said once and sent no
    more of them (the run's probe sets stop reading them too); ones Kaimei won't take (the 200 evaluations a run keeps
    are in, the plan's storage is full) are said once and never hold up the rest."""
    import base64

    from .uploader import _error

    refs = _state(uploader)
    header = dict(record.header) if isinstance(record.header, dict) else {}
    ref = str(header.get("probe"))
    probe_set = refs["probe_sets"].get(ref)
    if not probe_set or uploader.no_embeddings or ref in uploader._embeddings_refused:
        return 200, None, {}  # its probe set was refused or never registered, or Kaimei takes no (more) embeddings
    body = {
        "probe_set": probe_set,
        "step": header.get("step"),
        "layer": header.get("layer"),
        "source_dim": header.get("source_dim"),
        "dim": header.get("dim"),
        "rows": header.get("rows"),
        "projection": header.get("projection"),
        "encoding": header.get("encoding") or "f16",
        "data": base64.b64encode(record.blob).decode("ascii"),
    }
    path = f"/v1/runs/{uploader.run_id}/probe-embeddings"
    status, data, headers = uploader._send_json("POST", path, body, _key(uploader, record, "probe-embeddings"))
    if status in (200, 201):
        return 200, data, headers
    err = _error(data)
    code = err.get("code")
    if status == 404 and code == "run_not_found":
        uploader._missing_run(data)
    if status in (404, 405) and code != "probe_set_not_found":
        uploader.no_embeddings = True
        if uploader._said("probe-embeddings-route"):
            log.warning(
                "Kaimei: this Kaimei API (%s) has no probe-embedding route yet (HTTP %s); run %s sends its probe "
                "sets' predictions as before, and no embeddings.",
                uploader.client.base_url,
                status,
                uploader.run_id,
            )
        return 200, None, {}
    if status == 403 and code == "quota_exceeded":
        _quota(uploader, data, "probe embeddings in its journal only")
        return 200, None, {}
    if status in (400, 404, 409, 413, 422):
        if status == 400 and err.get("param") in ("step", "layer", "dim"):
            # The evaluations a run keeps of this set are in, or it holds another layer's (a run resumed with
            # another embed=): the set's later ones would be refused alike, so they are not sent, and the set
            # (which looks here by its reference) stops reading the layer for them.
            uploader._embeddings_refused.add(ref)
        if uploader._said(f"probe-embeddings-refused:{err.get('param')}"):
            log.warning("Kaimei: refused probe embeddings of run %s: %s", uploader.run_id, err.get("message") or status)
        return 200, None, {}
    uploader._refused(status, data, headers)
    return status, data, headers


__all__ = ["Checkpoint", "UPLOADS", "load_extraction", "metrics_at", "send", "take"]

# Records this module writes (the run packs them; see Run._pack).
RECORD_TYPES: List[int] = [T_CHECKPOINT, T_PROBE_SET, T_PROBE_RESULTS, T_PROBE_EMBEDDINGS]
