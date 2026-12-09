"""Probe sets: chosen examples whose predictions are recorded at every evaluation (contract §8).

``run.probe(examples, labels)`` registers the set with Kaimei: example ids, labels and a fingerprint of the
inputs. The inputs themselves stay on this machine unless ``send_inputs=True`` (a file kept with the run) or
``upload_inputs=True``: then they are uploaded once, as an ``.npz`` of at most 16 MB, and linked to the set, so Kaimei
can explain the examples with the checkpoints recorded with their weights (``upload="structure"``): the checkpoint
filmstrip and reliance of the dashboard's Checkpoints tab. At each evaluation (every epoch by
default, or each evaluation, checkpoint or ``N`` steps) the model's predictions on the examples are computed here
and sent as ``POST /v1/runs/{id}/probe-results``, which is what data maps and per-example learning curves are made
of.

The forward pass runs where the evaluation is called (the training thread, between steps, so the weights are
those of that step). Everything after it (copying a GPU tensor to the host, softmax, per-example losses, the
request) happens on the run's background threads. Nothing here raises into training.
"""

from __future__ import annotations

import hashlib
import math
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from ._util import json_safe, log, now_ms, warn_once
from .media import Media

if TYPE_CHECKING:
    from .run import Run

EVERY = ("epoch", "eval", "checkpoint")
TASKS = ("classification", "regression")
#: Examples per forward pass.
BATCH = 256
#: Significant digits kept of each prediction and loss.
DIGITS = 6


def _framework(value: Any) -> str:
    return type(value).__module__.split(".", 1)[0]


def _length(examples: Any) -> int:
    if isinstance(examples, dict):
        first = next(iter(examples.values()), None)
        return _length(first) if first is not None else 0
    shape = getattr(examples, "shape", None)
    if shape is not None and len(shape):
        return int(shape[0])
    return len(examples)


def _rows(examples: Any, start: int, end: int) -> Any:
    if isinstance(examples, dict):
        return {key: _rows(value, start, end) for key, value in examples.items()}
    if hasattr(examples, "iloc"):
        return examples.iloc[start:end]
    return examples[start:end]


def _bytes_of(value: Any) -> bytes:
    """Bytes standing for an input, for the fingerprint (never sent)."""
    kind = _framework(value)
    try:
        if kind == "torch":
            return value.detach().to("cpu").contiguous().numpy().tobytes() + repr(tuple(value.shape)).encode()
        if kind == "pandas":
            import pandas as pd

            return pd.util.hash_pandas_object(value, index=False).values.tobytes() + repr(list(getattr(value, "columns", []))).encode()
        if hasattr(value, "tobytes") and hasattr(value, "dtype"):
            return str(value.dtype).encode() + repr(tuple(value.shape)).encode() + value.tobytes()
        if isinstance(value, dict):
            return b"".join(str(k).encode() + _bytes_of(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])))
    except Exception:  # noqa: BLE001
        pass
    return repr(json_safe(value)).encode("utf-8", "replace")


def fingerprint(examples: Any, ids: Sequence[str], labels: Optional[Sequence[Any]]) -> str:
    digest = hashlib.sha256()
    digest.update(_bytes_of(examples))
    digest.update(repr(list(ids)).encode("utf-8"))
    digest.update(repr(json_safe(list(labels) if labels is not None else None)).encode("utf-8"))
    return "sha256:" + digest.hexdigest()


def _plain_labels(labels: Any) -> Optional[List[Any]]:
    if labels is None:
        return None
    if hasattr(labels, "detach"):
        labels = labels.detach().to("cpu").numpy()
    if hasattr(labels, "tolist"):
        labels = labels.tolist()
    out = []
    for label in labels:
        if isinstance(label, (list, tuple)) and len(label) == 1:
            label = label[0]
        out.append(json_safe(label))
    return out


def _guess_task(labels: Optional[List[Any]], classes: Optional[List[Any]], model: Any) -> Optional[str]:
    if classes:
        return "classification"
    if model is not None:
        hint = _model_task(model)
        if hint is not None:
            return hint
    if labels:
        if all(isinstance(v, (bool, str)) for v in labels):
            return "classification"
        if all(isinstance(v, int) and not isinstance(v, bool) for v in labels):
            return "classification"
        if all(isinstance(v, (int, float)) for v in labels):
            whole = all(float(v).is_integer() for v in labels)
            return "classification" if whole and len(set(labels)) <= max(2, len(labels) // 2) else "regression"
    return None


def _model_task(model: Any) -> Optional[str]:
    kind = _framework(model)
    if kind == "sklearn" or hasattr(model, "_estimator_type"):
        estimator_type = getattr(model, "_estimator_type", None)
        if estimator_type == "classifier" or hasattr(model, "classes_"):
            return "classification"
        if estimator_type == "regressor":
            return "regression"
    if kind == "xgboost" and hasattr(model, "save_config"):
        objective = _xgb_objective(model)
        if objective:
            return "classification" if objective.startswith(("binary:", "multi:")) else "regression"
    if kind == "lightgbm" and hasattr(model, "params"):
        objective = str((getattr(model, "params", None) or {}).get("objective") or "")
        if objective:
            return "classification" if objective.startswith(("binary", "multiclass", "softmax", "multiclassova")) else "regression"
    return None


def _xgb_objective(model: Any) -> str:
    try:
        import json

        return str(json.loads(model.save_config())["learner"]["objective"]["name"])
    except Exception:  # noqa: BLE001
        return ""


class Probe:
    """A probe set of one run. Made by :meth:`kaimei.train.Run.probe`."""

    def __init__(
        self,
        run: "Run",
        examples: Any,
        labels: Any = None,
        ids: Optional[Sequence[Any]] = None,
        *,
        every: Union[str, int] = "epoch",
        send_inputs: bool = False,
        upload_inputs: bool = False,
        name: Optional[str] = None,
        task: Optional[str] = None,
        classes: Optional[Sequence[Any]] = None,
        model: Any = None,
        batch_size: int = BATCH,
    ) -> None:
        if isinstance(every, str) and every not in EVERY:
            raise ValueError(f"every is one of {', '.join(EVERY)}, or a number of steps; not {every!r}.")
        if not isinstance(every, str) and (not isinstance(every, int) or every < 1):
            raise ValueError("every is 'epoch', 'eval', 'checkpoint' or a whole number of steps.")
        if task is not None and task not in TASKS:
            raise ValueError(f"task is one of {', '.join(TASKS)}, not {task!r}.")
        size = _length(examples)
        if size < 1:
            raise ValueError("A probe set needs at least one example.")
        self.run = run
        self.examples = examples
        self.labels = _plain_labels(labels)
        if self.labels is not None and len(self.labels) != size:
            raise ValueError(f"There are {size} examples but {len(self.labels)} labels.")
        self.ids = [str(i) for i in (ids if ids is not None else range(size))]
        if len(self.ids) != size:
            raise ValueError(f"There are {size} examples but {len(self.ids)} ids.")
        if len(set(self.ids)) != size:
            raise ValueError("Example ids must be unique.")
        self.size = size
        self.every = every
        self.send_inputs = bool(send_inputs)
        self.upload_inputs = bool(upload_inputs)
        #: The journal file of the inputs to upload (``upload_inputs=True``), and its digest.
        self.inputs_file: Optional[str] = None
        self.inputs_sha256: Optional[str] = None
        self.classes: Optional[List[Any]] = [json_safe(c) for c in classes] if classes is not None else None
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.fingerprint = fingerprint(examples, self.ids, self.labels)
        self.name = str(name or f"probe-{self.fingerprint[7:15]}")
        self.task = task or _guess_task(self.labels, self.classes, model)
        # The same set under the same name is the same reference, so a resumed run doesn't register it twice.
        self.ref = "probe-" + hashlib.sha256(f"{self.name}|{self.fingerprint}".encode("utf-8")).hexdigest()[:16]
        self.registered = False
        self.evaluations = 0
        self._last_step: Optional[int] = None
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"<kaimei Probe {self.name} ({self.size} examples, every {self.every})>"

    # --- registration ---------------------------------------------------------------------------------------------

    def body(self) -> Dict[str, Any]:
        """The ``POST /v1/probe-sets`` body (``fingerprint`` is the inputs' hash, kept so the same examples match)."""
        body: Dict[str, Any] = {
            "name": self.name,
            "example_ids": list(self.ids),
            "labels": self.labels,
            "task": self.task,
            "classes": self.classes,
            "fingerprint": self.fingerprint,
        }
        if self.run.project is not None:
            body["project"] = self.run.project
        return body

    def record(self) -> Dict[str, Any]:
        """The journal record of the set: its body, its reference, and the inputs file to upload with it."""
        found: Dict[str, Any] = {"ref": self.ref, **self.body()}
        if self.inputs_file:
            found["inputs"] = self.inputs_file
            found["inputs_sha256"] = self.inputs_sha256
        return found

    def register(self) -> None:
        """Journal the probe set (on the journal thread once its task is known)."""
        if self.registered:
            return
        self.registered = True
        self.run._append(("P", self))

    # --- evaluating ---------------------------------------------------------------------------------------------------

    def due(self, when: str, step: int) -> bool:
        """Whether an evaluation is due at this moment: ``when`` is ``step`` (an optimizer step), ``epoch``,
        ``eval``, ``epoch-eval`` (the end of an epoch of a framework whose evaluation is part of it: Keras,
        boosting rounds) or ``checkpoint``."""
        if isinstance(self.every, int):
            if when == "checkpoint":
                return False
            return self._last_step is None or step - self._last_step >= self.every
        if when == "epoch-eval":
            return self.every in ("epoch", "eval")
        return self.every == when

    def evaluate(self, model: Any = None, step: Optional[int] = None, checkpoint: Optional[str] = None) -> bool:
        """Predict the examples with ``model`` now and queue the results for ``step``. Never raises."""
        model = model if model is not None else self.model
        if model is None:
            warn_once(
                f"probe-no-model:{self.ref}",
                "Kaimei: probe set %s has no model to evaluate; pass model= to run.probe or call "
                "run.evaluate_probes(model).",
                self.name,
            )
            return False
        at = self.run.step if step is None else int(step)
        with self._lock:
            if self._last_step == at and checkpoint is None:
                return False
            self._last_step = at
        try:
            raw = self._outputs(model)
        except Exception as exc:  # noqa: BLE001 - an evaluation must never stop training
            warn_once(f"probe-failed:{self.ref}:{type(exc).__name__}", "Kaimei: probe set %s couldn't be evaluated: %s", self.name, exc)
            log.debug("Kaimei: probe evaluation failed", exc_info=True)
            return False
        if raw is None:
            return False
        if self.model is None:
            self.model = model
        self.evaluations += 1
        # The set is registered on the journal thread with its first results, once its task and classes are known.
        self.run._append(("R", self, {"step": at, "checkpoint": checkpoint, "time": now_ms()}, raw))
        return True

    def _outputs(self, model: Any) -> Any:
        """The model's raw outputs on the examples (a device tensor is left on its device). Runs on the caller's
        thread."""
        kind = _framework(model)
        if kind == "xgboost" or hasattr(model, "get_booster") and not hasattr(model, "predict_proba"):
            return self._xgboost(model)
        if kind == "lightgbm" and hasattr(model, "current_iteration"):
            return self._lightgbm(model)
        if kind in ("keras", "tf_keras", "tensorflow") or (hasattr(model, "predict") and hasattr(model, "layers") and hasattr(model, "compile")):
            return self._keras(model)
        if hasattr(model, "named_parameters") and callable(model):
            return self._torch(model)
        if hasattr(model, "predict_proba") or hasattr(model, "predict"):
            return self._sklearn(model)
        if callable(model):
            return ("plain", model(self.examples))
        raise TypeError(f"Kaimei can't evaluate a {type(model).__name__} on a probe set; pass predictions instead.")

    def _torch(self, model: Any) -> Any:
        import torch

        device = None
        for parameter in model.parameters():
            device = parameter.device
            break
        was_training = bool(getattr(model, "training", False))
        pieces = []
        try:
            model.eval()
            with torch.no_grad():
                for start in range(0, self.size, self.batch_size):
                    batch = _to_torch(_rows(self.examples, start, start + self.batch_size), device)
                    out = model(**batch) if isinstance(batch, dict) else model(batch)
                    pieces.append(_first_output(out).detach())
        finally:
            if was_training:
                model.train()
        return ("torch", torch.cat([p.reshape(p.shape[0], -1) if p.dim() != 1 else p.reshape(-1, 1) for p in pieces]))

    def _keras(self, model: Any) -> Any:
        out = model.predict(self.examples, batch_size=self.batch_size, verbose=0)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return ("array", out)

    def _sklearn(self, model: Any) -> Any:
        if self.task != "regression" and hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(self.examples)
                if self.classes is None and hasattr(model, "classes_"):
                    self.classes = [json_safe(c) for c in list(model.classes_)]
                return ("probs", probs)
            except Exception:  # noqa: BLE001 - e.g. an SVC made without probability=True
                pass
        return ("array", model.predict(self.examples))

    def _xgboost(self, model: Any) -> Any:
        import xgboost

        booster = model.get_booster() if hasattr(model, "get_booster") else model
        matrix = self._cache.get("dmatrix")
        if matrix is None:
            matrix = self._cache["dmatrix"] = xgboost.DMatrix(self.examples)
        rounds = int(booster.num_boosted_rounds())
        out = booster.predict(matrix, iteration_range=(0, rounds))
        if self.task is None:
            objective = _xgb_objective(booster)
            if objective:
                self.task = "classification" if objective.startswith(("binary:", "multi:")) else "regression"
        return ("probs" if self.task == "classification" else "array", out)

    def _lightgbm(self, model: Any) -> Any:
        rounds = int(model.current_iteration())
        out = model.predict(self.examples, num_iteration=rounds)
        if self.task is None:
            self.task = _model_task(model)
        return ("probs" if self.task == "classification" else "array", out)

    # --- on the journal thread ------------------------------------------------------------------------------------

    def results(self, raw: Any) -> Tuple[List[Any], Optional[List[Optional[float]]]]:
        """``(predictions, losses)`` from raw outputs: class probabilities (or values, for regression) per example,
        and each example's loss when labels are known."""
        how, value = raw
        matrix = _as_matrix(value)
        losses: Optional[List[Optional[float]]] = None
        if self.task is None:
            self.task = "classification" if (len(matrix[0]) > 1 if matrix else False) or how == "probs" else "regression"
        if self.task == "regression":
            predictions: List[Any] = [_round(row[0]) if len(row) == 1 else [_round(v) for v in row] for row in matrix]
            if self.labels is not None:
                losses = []
                for row, label in zip(matrix, self.labels):
                    try:
                        target = [float(v) for v in label] if isinstance(label, list) else [float(label)] * len(row)
                        losses.append(_round(sum((a - b) ** 2 for a, b in zip(row, target)) / max(1, len(row))))
                    except (TypeError, ValueError):
                        losses.append(None)
            return predictions, losses
        probs = [_probabilities(row, already=how == "probs") for row in matrix]
        width = len(probs[0]) if probs else 0
        if self.classes is None or len(self.classes) != width:
            self.classes = _classes_for(self.labels, width)
        predictions = [[_round(p) for p in row] for row in probs]
        if self.labels is not None:
            index = {json_key(c): i for i, c in enumerate(self.classes)}
            losses = []
            for row, label in zip(probs, self.labels):
                position = index.get(json_key(label))
                if position is None and isinstance(label, (int, float)) and float(label).is_integer() and 0 <= int(label) < width:
                    position = int(label)
                losses.append(None if position is None else _round(-math.log(max(row[position], 1e-12))))
        return predictions, losses


class ProbeInputs(Media):
    """A probe set's inputs as a run file (only with ``send_inputs=True``), encoded on the journal thread: ``.npy``
    for an array or tensor, ``.npz`` for a dict of them, CSV for a DataFrame, JSON otherwise."""

    kind = "other"

    def __init__(self, examples: Any) -> None:
        self.examples = examples

    def encode(self) -> Tuple[bytes, str, str]:
        import io
        import json

        value = self.examples
        kind = _framework(value)
        if kind == "pandas" and hasattr(value, "to_csv"):
            return value.to_csv(index=False).encode("utf-8"), ".csv", "text/csv"
        try:
            import numpy as np

            def plain(item: Any) -> Any:
                if _framework(item) == "torch":
                    return item.detach().to("cpu").numpy()
                return np.asarray(item)

            buffer = io.BytesIO()
            if isinstance(value, dict):
                np.savez_compressed(buffer, **{str(k): plain(v) for k, v in value.items()})
                return buffer.getvalue(), ".npz", "application/octet-stream"
            array = plain(value)
            if array.dtype.kind in "biuf":
                np.save(buffer, array, allow_pickle=False)
                return buffer.getvalue(), ".npy", "application/octet-stream"
        except ImportError:
            pass
        return json.dumps(json_safe(value)).encode("utf-8"), ".json", "application/json"


def inputs_npz(examples: Any) -> bytes:
    """The examples as an ``.npz`` Kaimei can read without pickles, one row per example: a dict of arrays or tensors
    by its keys, a DataFrame by its columns (text as text), anything else as one array ``x``."""
    import io

    import numpy as np

    def plain(item: Any) -> Any:
        if _framework(item) == "torch":
            item = item.detach().to("cpu")
            if item.is_floating_point():
                item = item.float()
            return item.numpy()
        if hasattr(item, "to_numpy"):
            item = item.to_numpy()
        array = np.asarray(item)
        if array.dtype.kind == "O":
            array = array.astype(str)
        if array.dtype.kind not in "biufUS":
            raise TypeError(f"Kaimei can't upload {array.dtype} inputs")
        return array

    value = examples
    if isinstance(value, dict):
        arrays = {str(key): plain(item) for key, item in value.items()}
    elif _framework(value) == "pandas" and hasattr(value, "columns"):
        arrays = {str(column): plain(value[column]) for column in value.columns}
    else:
        arrays = {"x": plain(value)}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def json_key(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return repr(value)


def _classes_for(labels: Optional[List[Any]], width: int) -> List[Any]:
    if labels:
        found = sorted({json_key(v): v for v in labels}.values(), key=lambda v: (str(type(v)), v))
        if len(found) == width:
            return [int(v) if isinstance(v, float) and v.is_integer() else v for v in found]
    return list(range(max(width, 2)))


def _round(value: float) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return float(f"{value:.{DIGITS}g}")


def _as_matrix(value: Any) -> List[List[float]]:
    kind = _framework(value)
    if kind == "torch":
        value = value.detach().to("cpu").double().numpy()
    elif kind == "tensorflow" and hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    rows = []
    for row in value:
        if isinstance(row, (list, tuple)):
            flat = []
            stack = list(row)
            while stack:
                item = stack.pop(0)
                if isinstance(item, (list, tuple)):
                    stack[:0] = list(item)
                else:
                    flat.append(float(item))
            rows.append(flat)
        else:
            rows.append([float(row)])
    return rows


def _probabilities(row: List[float], already: bool) -> List[float]:
    finite = all(math.isfinite(v) for v in row)
    if len(row) == 1:
        p = row[0]
        if not (already or (finite and 0.0 <= p <= 1.0)):
            p = 1.0 / (1.0 + math.exp(-p)) if p > -700 else 0.0
        return [1.0 - p, p]
    if already or (finite and all(0.0 <= v <= 1.0 for v in row) and abs(sum(row) - 1.0) < 1e-3):
        return list(row)
    top = max(row) if finite else 0.0
    exps = [math.exp(v - top) if math.isfinite(v) else 0.0 for v in row]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def _to_torch(batch: Any, device: Any) -> Any:
    import torch

    if isinstance(batch, dict):
        return {key: _to_torch(value, device) for key, value in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch.to(device) if device is not None else batch
    if hasattr(batch, "to_numpy"):
        batch = batch.to_numpy()
    tensor = torch.as_tensor(batch)
    if tensor.is_floating_point():
        tensor = tensor.float()
    return tensor.to(device) if device is not None else tensor


def _first_output(out: Any) -> Any:
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, dict):
        for key in ("logits", "predictions", "output", "out"):
            if key in out:
                return out[key]
        return next(iter(out.values()))
    if isinstance(out, (list, tuple)):
        return _first_output(out[0])
    return out


__all__ = ["EVERY", "Probe", "TASKS", "fingerprint", "inputs_npz"]
