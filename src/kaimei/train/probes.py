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

**Embeddings** (contract §20). ``run.probe(examples, labels, embed=True)`` also records, in the same forward pass,
what one layer makes of each example: the input of the model's last ``nn.Linear`` (what the head reads), or with
``embed="<module name>"`` that module's output. A tensor of more than two dimensions is averaged over all but its
examples and its features (``[N, T, D]`` to ``[N, D]``, a convolution's ``[N, C, H, W]`` to ``[N, C]``); one wider
than 64 is projected to 64 by a fixed Gaussian matrix (:func:`projection`), the same at every evaluation, so the
points of two evaluations can be compared. They are sent as 16-bit floats to
``POST /v1/runs/{id}/probe-embeddings``: the set's first 5,000 examples, at most 200 evaluations a run. On a PyTorch
model the layer is read by a forward hook that is on the model only while the probe's own forward pass runs; a
Keras model built from layers (Sequential or functional) answers its layer beside its predictions. A model whose
layer can't be read says so once and sends its predictions alone.
"""

from __future__ import annotations

import hashlib
import math
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

from ._modes import modes_of, own_pass, put_back
from ._util import json_safe, log, now_ms, warn_once
from .journal import T_PROBE_EMBEDDINGS, encode
from .media import Media

if TYPE_CHECKING:
    from .run import Run

EVERY = ("epoch", "eval", "checkpoint")
TASKS = ("classification", "regression")
#: Examples per forward pass.
BATCH = 256
#: Significant digits kept of each prediction and loss.
DIGITS = 6
#: Embeddings: the set's first examples only, this wide at most (a wider layer is projected), for this many
#: evaluations of a run (contract §20).
EMBED_ROWS = 5000
EMBED_DIM = 64
EMBED_EVALUATIONS = 200
EMBED_SEED = 0
PROJECTION = f"gaussian-{EMBED_DIM}-seed{EMBED_SEED}"
#: A layer wider than this is not projected (its matrix alone would take 64 MB): name a narrower one.
EMBED_WIDEST = 262_144
#: The largest finite 16-bit float: embeddings travel as float16.
_F16_MAX = 65504.0

_projections: Dict[int, Any] = {}
_projections_lock = threading.Lock()


def projection(source_dim: int) -> Any:
    """The fixed random projection from ``source_dim`` values to 64: ``source_dim × 64`` float32, standard normal
    numbers from NumPy's generator seeded with 0, scaled by 1/√64. Made once for each width, so every evaluation of
    every run projects alike."""
    width = int(source_dim)
    with _projections_lock:
        found = _projections.get(width)
        if found is None:
            import numpy as np

            rng = np.random.default_rng(EMBED_SEED)
            found = np.empty((width, EMBED_DIM), dtype=np.float32)
            # A block of rows at a time: the same numbers as one draw of the whole matrix, without its float64 copy.
            for start in range(0, width, 4096):
                rows = min(4096, width - start)
                found[start : start + rows] = rng.standard_normal((rows, EMBED_DIM)) / math.sqrt(EMBED_DIM)
            _projections[width] = found
        return found


class _Unreadable(Exception):
    """The layer asked for can't be read as one row of numbers for each example."""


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
        embed: Union[bool, str, None] = False,
    ) -> None:
        if isinstance(every, str) and every not in EVERY:
            raise ValueError(f"every is one of {', '.join(EVERY)}, or a number of steps; not {every!r}.")
        if not isinstance(every, str) and (not isinstance(every, int) or every < 1):
            raise ValueError("every is 'epoch', 'eval', 'checkpoint' or a whole number of steps.")
        if task is not None and task not in TASKS:
            raise ValueError(f"task is one of {', '.join(TASKS)}, not {task!r}.")
        if not (embed is None or isinstance(embed, bool) or (isinstance(embed, str) and embed.strip())):
            raise ValueError("embed is True (what the model's last Linear layer reads) or the name of a module.")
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
        #: The layer whose values are recorded with each evaluation: True (the input of the model's last Linear
        #: layer), a module's name, or None.
        self.embed: Union[bool, str, None] = (embed.strip() if isinstance(embed, str) else True) if embed else None
        #: Evaluations whose embeddings were recorded, and what the last forward pass read (until it is queued).
        self.embedded = 0
        self._embed_off = False
        self._captured: Optional[Dict[str, Any]] = None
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
            self._captured = None
            raw = self._outputs(model)
        except Exception as exc:  # noqa: BLE001 - an evaluation must never stop training
            warn_once(f"probe-failed:{self.ref}:{type(exc).__name__}", "Kaimei: probe set %s couldn't be evaluated: %s", self.name, exc)
            log.debug("Kaimei: probe evaluation failed", exc_info=True)
            return False
        captured, self._captured = self._captured, None
        if raw is None:
            return False
        if self.model is None:
            self.model = model
        self.evaluations += 1
        item: tuple = ("R", self, {"step": at, "checkpoint": checkpoint, "time": now_ms()}, raw)
        if captured is not None:
            self.embedded += 1
            item += (captured,)
        elif self._embedding():
            # Evaluated, with a layer asked for and none read: no PyTorch module and no Keras model.
            self._no_embedding(f"a {type(model).__name__} has no layer Kaimei can read (PyTorch modules and Keras models have)")
        # The set is registered on the journal thread with its first results, once its task and classes are known.
        self.run._append(item)
        return True

    # --- embeddings ---------------------------------------------------------------------------------------------------

    def _embedding(self) -> bool:
        """Whether the next evaluation reads the layer too: asked for, readable so far, under the evaluations a run
        keeps, and for an API that takes them (as far as its answers have said)."""
        if not self.embed or self._embed_off:
            return False
        uploader = getattr(self.run, "_uploader", None)
        if getattr(uploader, "no_embeddings", False) or self.ref in getattr(uploader, "_embeddings_refused", ()):
            # The API takes none, or no more of this set's (the evaluations a run keeps are in): the uploader said
            # so once, and the layer is not read for records that would only be dropped.
            self._embed_off = True
            return False
        if self.embedded >= EMBED_EVALUATIONS:
            self._embed_off = True
            warn_once(
                f"probe-embed-full:{self.ref}",
                "Kaimei: probe set %s has recorded its embeddings at %d evaluations, the most a run keeps; later "
                "evaluations record predictions only. Evaluate it less often (every=) to cover a longer run.",
                self.name,
                EMBED_EVALUATIONS,
            )
            return False
        return True

    def _no_embedding(self, why: Any) -> None:
        """Stop reading the layer for this set and say why, once; its predictions go on as before."""
        self._embed_off = True
        warn_once(
            f"probe-embed:{self.ref}",
            "Kaimei: probe set %s records no embeddings: %s. Its predictions are recorded as before.",
            self.name,
            str(why) or type(why).__name__,
        )

    def embedding_record(self, captured: Any, info: Dict[str, Any]) -> Optional[bytes]:
        """The journal record of one evaluation's embeddings (contract §20) from what its forward pass read: the
        header, and the values as little-endian 16-bit floats, row by row. Runs on the journal thread, where a
        device tensor is copied to the host. None, said once, when they can't be written; never raises."""
        if not captured:
            return None
        try:
            import numpy as np

            values = captured["values"]
            if hasattr(values, "detach"):
                values = values.detach().to("cpu").float().numpy()
            array = np.asarray(values, dtype=np.float32)
            array = array.reshape(array.shape[0], -1)
            source = int(captured["source_dim"])
            header = {
                "probe": self.ref,
                "step": info.get("step"),
                "time": info.get("time"),
                "layer": str(captured["layer"])[:250],
                "source_dim": source,
                "dim": int(array.shape[1]),
                "rows": int(array.shape[0]),
                "projection": PROJECTION if source > EMBED_DIM else "none",
                "encoding": "f16",
            }
            # A value past float16's range stays its largest number, not an infinity Kaimei would store as 0.
            return encode(T_PROBE_EMBEDDINGS, header, np.clip(array, -_F16_MAX, _F16_MAX).astype("<f2").tobytes())
        except Exception as exc:  # noqa: BLE001 - the evaluation's predictions are recorded without them
            warn_once(f"probe-embed-record:{self.ref}:{type(exc).__name__}", "Kaimei: probe set %s's embeddings couldn't be recorded: %s", self.name, exc)
            return None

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
        # Each module's own mode, put back after: a model training with some layers frozen (in eval mode) stays so,
        # and a layer whose train() does more than keep a flag (LoRA weights merged for eval()) is asked through it.
        modes = modes_of(model)
        tap: Optional[_TorchTap] = None
        # With a layer to read, the pass runs the module itself: a compiled module's graphs were traced without the
        # hook (after a validation pass it would never be called), and data-parallel replicas each get a part of the
        # batch. The modes are still set and put back on the whole of what was given.
        runner = model
        if self._embedding():
            try:
                runner = _plain(model)
                tap = _TorchTap(self, runner)
            except Exception as exc:  # noqa: BLE001 - no such layer: the predictions go without it
                runner = model
                self._no_embedding(exc)
        pieces = []
        try:
            with own_pass():
                model.eval()
                with torch.no_grad():
                    for start in range(0, self.size, self.batch_size):
                        batch = _to_torch(_rows(self.examples, start, start + self.batch_size), device)
                        out = runner(**batch) if isinstance(batch, dict) else runner(batch)
                        pieces.append(_first_output(out).detach())
                        if tap is not None:
                            try:
                                tap.take(min(self.batch_size, self.size - start))
                            except Exception as exc:  # noqa: BLE001 - a layer that can't be read: the same
                                tap.close()
                                tap = None
                                self._no_embedding(exc)
        finally:
            if tap is not None:
                tap.close()  # the hook is on the model for this pass only, whatever the pass did
            put_back(modes)
        if tap is not None:
            try:
                self._captured = tap.captured()
            except Exception as exc:  # noqa: BLE001 - the predictions are whole without it
                self._no_embedding(exc)
        return ("torch", torch.cat([p.reshape(p.shape[0], -1) if p.dim() != 1 else p.reshape(-1, 1) for p in pieces]))

    def _keras(self, model: Any) -> Any:
        if self._embedding():
            try:
                both, layer, width = self._keras_tap(model)
                rows = min(self.size, EMBED_ROWS)
                first = self.examples if rows == self.size else _rows(self.examples, 0, rows)
                found = both.predict(first, batch_size=self.batch_size, verbose=0)
                out, values = found[0], found[-1]
                if rows < self.size:
                    import numpy as np

                    rest = model.predict(_rows(self.examples, rows, self.size), batch_size=self.batch_size, verbose=0)
                    out = np.concatenate([np.asarray(out), np.asarray(rest[0] if isinstance(rest, (list, tuple)) else rest)])
                self._captured = {"layer": layer, "source_dim": width, "values": values}
                return ("array", out)
            except Exception as exc:  # noqa: BLE001 - a model with no graph of layers to read: predictions alone
                self._captured = None
                self._no_embedding(exc)
        out = model.predict(self.examples, batch_size=self.batch_size, verbose=0)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return ("array", out)

    def _keras_tap(self, model: Any) -> Tuple[Any, str, int]:
        """A model answering the layer's values beside ``model``'s own outputs, with the layer's name and width. It
        is made of ``model``'s layers (so its weights are always the current ones), once: the layer averaged to one
        row of features for each example, and projected to 64 when it is wider."""
        cached = self._cache.get("keras_tap")
        if cached is not None and cached[0] is model:
            return cached[1]
        import importlib

        keras = importlib.import_module("tf_keras" if _framework(model) == "tf_keras" else "keras")
        if self.embed is True:
            dense = [layer for layer in model.layers if type(layer).__name__ == "Dense"]
            if not dense:
                raise _Unreadable("the model has no Dense layer")
            layer = dense[-1]
            tensor = layer.input
        else:
            layer = model.get_layer(str(self.embed))
            tensor = layer.output
        rank = len(tensor.shape)
        if rank in (3, 4, 5):
            pooling = getattr(keras.layers, f"GlobalAveragePooling{rank - 2}D")
            tensor = pooling(data_format="channels_last")(tensor)
        elif rank != 2:
            raise _Unreadable(f"{layer.name} holds {tuple(tensor.shape)}, not a row of features for each example")
        width = _width(int(tensor.shape[-1]), layer.name)
        if width > EMBED_DIM:
            project = keras.layers.Dense(EMBED_DIM, use_bias=False, trainable=False)
            tensor = project(tensor)
            project.set_weights([projection(width)])
        tap = (keras.Model(model.inputs, list(model.outputs) + [tensor]), str(layer.name), width)
        self._cache["keras_tap"] = (model, tap)
        return tap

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


# --- embeddings (PyTorch) ---------------------------------------------------------------------------------------------


class _TorchTap:
    """A forward hook on one module of a PyTorch model, for the length of one probe evaluation: what the module
    read (the last ``nn.Linear``, ``embed=True``) or answered (a named module) for each batch, averaged to one row
    of features for each example and, wider than 64, projected, all on the model's device with nothing waited for.
    Only the set's first 5,000 examples are kept; the hook comes off once they are in, or when the pass ends.

    The averaging is done in the hook, into a tensor of the tap's own: a layer after this one may work in place on
    what it is handed (``ReLU(inplace=True)``), and reading it once the pass is over would read that."""

    def __init__(self, probe: Probe, model: Any) -> None:
        import torch

        self.left = min(probe.size, EMBED_ROWS)
        self.pieces: List[Any] = []
        #: What the hook made of the last batch: its rows of features, the shape they were averaged from, and what
        #: went wrong when nothing could be made of it.
        self.seen: Any = None
        self.shape: Optional[Tuple[int, ...]] = None
        self.trouble: Optional[str] = "was not called"
        self.width: Optional[int] = None
        self.matrix: Any = None
        self.handle: Any = None
        #: Where the features are in what the module holds (see _layout), and how many it says there are.
        self.layout: Tuple[Optional[bool], Optional[int]]
        module: Any
        if probe.embed is True:
            linear = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
            if not linear:
                raise _Unreadable('the model has no nn.Linear layer (embed="<module name>" names another layer)')
            name, module = linear[-1]
            # What a Linear layer reads has its features last, whatever comes between the examples and them.
            self.layout = (True, None)
            self.handle = module.register_forward_pre_hook(self._input)
        else:
            name = str(probe.embed)
            module = dict(model.named_modules()).get(name)
            if module is None:
                raise _Unreadable(f"the model has no module named {name!r}")
            self.layout = _layout(module)
            self.handle = module.register_forward_hook(self._output)
        self.layer = name or type(module).__name__

    def _input(self, module: Any, args: Any) -> None:
        self._read(args[0] if args else None)

    def _output(self, module: Any, args: Any, output: Any) -> None:
        self._read(output)

    def _read(self, value: Any) -> None:
        """Inside the model's pass, which this never raises into: take() says what went wrong, after it."""
        try:
            tensor = _first_tensor(value)
            if tensor is None:
                self.seen, self.shape, self.trouble = None, None, "answered no tensor" if value is not None else "was not called"
                return
            self.shape = tuple(int(n) for n in tensor.shape)
            self.seen = _pooled(tensor.detach(), *self.layout) if tensor.dim() else None
            self.trouble = None
        except Exception as exc:  # noqa: BLE001
            self.seen, self.shape, self.trouble = None, None, f"couldn't be read: {exc}"

    def take(self, rows: int) -> None:
        """Keep what the layer made of the batch that just went through the model (``rows`` examples)."""
        import torch

        pooled, self.seen = self.seen, None
        shape, self.shape = self.shape, None
        trouble, self.trouble = self.trouble, "was not called"
        if self.left <= 0:
            return
        if trouble is not None:
            raise _Unreadable(f"{self.layer} {trouble}")
        if pooled is None or not shape or shape[0] != rows:
            raise _Unreadable(f"{self.layer} holds {shape}, not a row for each of the batch's {rows} examples")
        if self.width is None:
            self.width = _width(int(pooled.shape[1]), self.layer)
            if self.width > EMBED_DIM:
                self.matrix = torch.as_tensor(projection(self.width)).to(pooled.device)
        elif int(pooled.shape[1]) != self.width:
            raise _Unreadable(f"{self.layer} is {int(pooled.shape[1])} wide for one batch and {self.width} for another")
        pooled = pooled[: self.left].float()
        self.pieces.append(pooled @ self.matrix if self.matrix is not None else pooled)
        self.left -= int(pooled.shape[0])
        if self.left <= 0:
            self.close()

    def close(self) -> None:
        handle, self.handle = self.handle, None
        if handle is not None:
            handle.remove()

    def captured(self) -> Optional[Dict[str, Any]]:
        """What the pass read, for the journal thread (the tensor is still on its device), or None when it read
        less than it should have."""
        if self.left > 0 or not self.pieces or self.width is None:
            return None
        import torch

        return {"layer": self.layer, "source_dim": self.width, "values": torch.cat(self.pieces)}


def _plain(model: Any) -> Any:
    """The module itself, inside a wrapper that runs something other than its own forward: a compiled module
    (``torch.compile``, whose graphs know nothing of a hook put on later) and a data-parallel one (whose replicas each
    see a part of the batch)."""
    for _ in range(4):
        inner = getattr(model, "_orig_mod", None)
        if inner is None and type(model).__name__ in ("DataParallel", "DistributedDataParallel"):
            inner = getattr(model, "module", None)
        if inner is None or not callable(inner) or not hasattr(inner, "named_modules"):
            break
        model = inner
    return model


def _width(width: int, layer: str) -> int:
    if width < 2:
        raise _Unreadable(f"{layer} holds one number for each example")
    if width > EMBED_WIDEST:
        raise _Unreadable(f"{layer} is {width:,} wide, past the {EMBED_WIDEST:,} Kaimei projects; name a narrower layer")
    return width


def _first_tensor(value: Any) -> Any:
    """The tensor in what a module answered: itself, a model output's ``last_hidden_state``, or the first tensor of
    a tuple, list or dict."""
    if value is None or (hasattr(value, "shape") and hasattr(value, "detach")):
        return value
    if hasattr(value, "last_hidden_state"):
        return _first_tensor(value.last_hidden_state)
    items = list(value.values()) if isinstance(value, dict) else list(value) if isinstance(value, (list, tuple)) else []
    for item in items:
        found = _first_tensor(item)
        if found is not None:
            return found
    return None


def _layout(module: Any) -> Tuple[Optional[bool], Optional[int]]:
    """Where a module's answer keeps its features, and how many it says there are: True for last (``[N, ..., D]``:
    linear layers, layer norms, embeddings, recurrent layers), False for second (``[N, C, ...]``: convolutions,
    batch, instance and group norms, pooling), None when nothing in it says. A block of layers is read as the last
    layer in it that says."""
    import torch

    nn = torch.nn
    # The base classes of the layers that keep their channels second. They are PyTorch's own, underscore and all:
    # one a version lacks is left out, so the others are still known.
    bases = [
        (nn.modules.conv, "_ConvNd"),
        (nn.modules.batchnorm, "_NormBase"),
        (nn, "GroupNorm"),
        (nn, "LocalResponseNorm"),
        (nn.modules.pooling, "_MaxPoolNd"),
        (nn.modules.pooling, "_AvgPoolNd"),
        (nn.modules.pooling, "_AdaptiveMaxPoolNd"),
        (nn.modules.pooling, "_AdaptiveAvgPoolNd"),
        (nn.modules.pooling, "_LPPoolNd"),
    ]
    second = tuple(kind for kind in (getattr(owner, name, None) for owner, name in bases) if isinstance(kind, type))
    for inner in reversed(list(module.modules())):
        if isinstance(inner, nn.Linear):
            return True, int(inner.out_features)
        if isinstance(inner, nn.LayerNorm):
            return True, int(tuple(inner.normalized_shape)[-1])
        if isinstance(inner, nn.Embedding):
            return True, int(inner.embedding_dim)
        if isinstance(inner, nn.RNNBase):
            return True, None
        if isinstance(inner, second):
            width = None
            for attribute in ("out_channels", "num_features", "num_channels"):
                if isinstance(getattr(inner, attribute, None), int):
                    width = int(getattr(inner, attribute))
                    break
            return False, width
    return None, None


def _pooled(tensor: Any, features_last: Optional[bool] = None, width: Optional[int] = None) -> Any:
    """One row of features for each example, in a tensor of its own: more than two dimensions are averaged over all
    but the examples and the features. The features are where the layer says (see _layout) when the tensor agrees
    (that many of them, there): a block that ends in a convolution and then reshapes its map is not read as one.
    With nothing said, they are last in ``[N, T, D]``, and a tensor of four or more dimensions is a convolution's
    map, ``[N, C, ...]``."""
    if tensor.dim() == 1:
        tensor = tensor.reshape(-1, 1)
    if not tensor.is_floating_point():
        tensor = tensor.float()
    if tensor.dim() == 2:
        return tensor.clone()
    if features_last is not None and width is not None and int(tensor.shape[-1 if features_last else 1]) != width:
        features_last = None
    if features_last is None:
        features_last = tensor.dim() == 3
    if features_last:
        return tensor.mean(dim=tuple(range(1, tensor.dim() - 1)))
    return tensor.mean(dim=tuple(range(2, tensor.dim())))


__all__ = ["EVERY", "PROJECTION", "Probe", "TASKS", "fingerprint", "inputs_npz", "projection"]
