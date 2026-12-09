"""Read a fitted estimator in the user's process, then upload the JSON spec.

The HTTP API never unpickles a checkpoint. A notebook that already holds the
trained object calls :func:`extract_structure` (or ``client.models.upload``)
and sends layers, weights, and biases: small tensors inline as JSON, large ones
as compressed binary uploads referenced from the spec as ``{"$tensor": key}``.
``weights="summary"`` sends shapes and statistics only, so the weights never
leave the user's environment and the dashboard still draws the architecture.

This module is the user-facing copy of ``kaimei_api.engine.structure.extract``.
Keep the conversion rules aligned with that file when you change either side.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import datetime as _dt
import inspect
import json
import math
import numbers
import platform
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ensembles import (
    FLAT_TREE_NODES,
    INLINE_NODES,
    INLINE_TREES,
    NO_LIMIT,
    READER,
    Unreadable,
    _classes_of,
    _frame_for,
    changes_how_it_predicts,
    ensemble_spec,
    far_rows,
    flat_forest_spec,
    flat_tree_spec,
    handles_missing,
    image_check,
    moved_thresholds,
    network_differs,
    predicts_by_its_margin,
    rows_to_check,
    several_outputs,
    through_scalers,
    upload_check,
    verify,
)
from .errors import KaimeiError

MAX_REFERENCE_ROWS = 5000
#: Image models: the API keeps reference rows × pixel values under this many values.
MAX_REFERENCE_VALUES = 8_000_000
WARN_STRUCTURE_BYTES = 2_000_000
LARGE_STRUCTURE_BYTES = 16_000_000
#: Tensors with more values than this leave the JSON spec and upload as binary blobs.
EXTERNALIZE_ABOVE = 65_536
#: With the default threshold, a spec still over ``WARN_STRUCTURE_BYTES`` lifts tensors above this too.
COMPACT_EXTERNALIZE_ABOVE = 4_096
#: Spec keys that hold learned or fitted tensors.
TENSOR_KEYS = ("weight", "bias", "gamma", "beta", "center", "scale", "mean", "var", "std", "offset")
#: weights="summary" sends a tensor's statistics only from this size up.
MIN_VALUES_FOR_STATS = 256
EXECUTABLE_FAMILIES = {"network", "tree", "ensemble", "composite", "graph"}
#: The number types a binary tensor can be stored in, as the API names them, and their bytes on the wire.
TENSOR_DTYPES = {
    "f16": "<f2",
    "f32": "<f4",
    "f64": "<f8",
    "i8": "<i1",
    "i16": "<i2",
    "i32": "<i4",
    "i64": "<i8",
    "u8": "<u1",
    "bool": "?",
}
#: How a model is read: by Kaimei's own readers, through ONNX, or whichever of the two reproduces it.
ROUTES = ("auto", "native", "onnx")
#: Values of a tensor looked at together while it is summarised. A larger tensor is read a piece at a time.
SUMMARY_PIECE_VALUES = 1 << 22
#: What ``weights=`` may be: every value (``full``), shapes and statistics (``summary``), or a summary with a
#: small picture of each learned tensor (``pictures``).
WEIGHTS_MODES = ("full", "summary", "pictures")
#: Cells a side of the picture ``weights="pictures"`` sends of a tensor, at most.
VIEW_SIDE = 64

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional until upload
    np = None  # type: ignore[assignment]


class StructureError(KaimeiError):
    """The estimator could not be turned into a Kaimei structure spec."""

    def __init__(self, message: str, *, code: str = "invalid_structure", param: Optional[str] = None) -> None:
        super().__init__(message, type="invalid_request_error", code=code, param=param)
        self.param = param


def _require_numpy() -> Any:
    if np is None:
        raise StructureError(
            "Uploading a trained model requires numpy. Install it in this environment: pip install numpy",
            code="numpy_required",
        )
    return np

_MLP_ACTIVATIONS = {"relu": "relu", "tanh": "tanh", "logistic": "sigmoid", "identity": None}
_OUT_ACTIVATIONS = {"logistic": "sigmoid", "softmax": "softmax", "identity": None}


def spec_is_executable(spec: Mapping[str, Any]) -> bool:
    """True when the API can score the uploaded spec (explain / predict / analyse)."""
    if spec.get("approximate") or spec.get("weights") == "summary":
        return False
    return str(spec.get("family") or "") in EXECUTABLE_FAMILIES


def drawn_steps(spec: Mapping[str, Any]) -> List[str]:
    """The steps of a spec Kaimei draws but cannot replay, as ``"<op> at <path>"``, members included."""
    found: List[str] = []
    for layer in spec.get("layers") or []:
        if isinstance(layer, Mapping) and str(layer.get("type") or "") == "opaque":
            where = str(layer.get("path") or layer.get("id") or "?")
            found.append(f"{layer.get('reason') or layer.get('op') or 'step'} at {where}")
    for member in spec.get("members") or []:
        if isinstance(member, Mapping):
            found.extend(drawn_steps(member))
    return found


def spec_payload_bytes(spec: Mapping[str, Any]) -> int:
    return len(json.dumps(spec, default=str).encode("utf-8"))


def warn_if_large_spec(spec: Mapping[str, Any]) -> int:
    size = spec_payload_bytes(spec)
    if size >= LARGE_STRUCTURE_BYTES:
        warnings.warn(
            f"This structure spec is {size / 1_000_000:.1f} MB of JSON. Reverse proxies may reject it. "
            "Lower externalize_above so more tensors upload as binary, or use weights='summary'.",
            UserWarning,
            stacklevel=3,
        )
    elif size >= WARN_STRUCTURE_BYTES:
        warnings.warn(
            f"This structure spec is {size / 1_000_000:.1f} MB of JSON. Tensors above externalize_above "
            "values upload as compressed binary instead; lower it to shrink the spec.",
            UserWarning,
            stacklevel=3,
        )
    return size


def _pieces(array: Any, size: int = SUMMARY_PIECE_VALUES) -> Any:
    """A tensor's values in order, ``size`` at a time, as views: the tensor is never copied whole."""
    if array.ndim <= 1 or array.flags.c_contiguous:
        flat = array.reshape(-1)
        for start in range(0, int(flat.size), size):
            yield flat[start : start + size]
    else:
        for slab in array:
            yield from _pieces(slab, size)


def _stats_in_pieces(array: Any) -> Dict[str, Any]:
    """The statistics of :func:`tensor_stats` for a tensor too large to copy: two passes over its pieces."""
    count = int(array.size)
    low, high = math.inf, -math.inf
    total = squares = magnitude = 0.0
    quiet = 0
    for piece in _pieces(array):
        low, high = min(low, float(piece.min())), max(high, float(piece.max()))
        total += float(piece.sum(dtype=np.float64))
        squares += float(np.square(piece, dtype=np.float64).sum())
        size = np.abs(piece)
        magnitude += float(size.sum(dtype=np.float64))
        quiet += int(np.count_nonzero(size < 1e-8))
    counts = np.zeros(12, dtype=np.int64)
    edges = np.linspace(low, high, 13)
    for piece in _pieces(array):
        found, edges = np.histogram(piece, bins=12, range=(low, high))
        counts += found
    mean = total / count
    return {
        "min": low,
        "max": high,
        "mean": mean,
        "std": math.sqrt(max(squares / count - mean * mean, 0.0)),
        "l2": math.sqrt(squares),
        "abs_mean": magnitude / count,
        "sparsity": quiet / count,
        "numel": count,
        "histogram": {"counts": [int(item) for item in counts], "edges": [float(edge) for edge in edges]},
    }


def tensor_view(array: Any) -> Optional[Dict[str, Any]]:
    """A small picture of a tensor, made here, for the API to show of a tensor it is not sent the values of.

    The tensor is read as a matrix: its first axis down, the rest across (a vector is one row). Leading axes
    of one are not counted, as the API does not count them: a recurrent layer's ``(1, 4 × units, inputs)``
    weights are ``4 × units`` rows. It is cut into
    whole blocks so that at most :data:`VIEW_SIDE` cells go each way, and each cell is the value of largest
    magnitude in its block, with its sign. Cells travel as a byte each between the smallest and largest of
    them: ``value = range[0] + byte / 255 * (range[1] - range[0])``. The tensor is read a block at a time and
    never copied whole. ``None`` for a tensor with no values.

    A tensor of up to ``VIEW_SIDE`` by ``VIEW_SIDE`` values has a cell for every value, so its picture is the
    tensor itself to one part in 255 of its range. :func:`finalize_spec` therefore sends a picture only where
    it sends statistics: for tensors of :data:`MIN_VALUES_FOR_STATS` values or more.
    """
    array = np.asarray(array)
    while array.ndim > 1 and array.shape[0] == 1:
        array = array[0]
    dims = [int(dim) for dim in array.shape]
    height = 1 if len(dims) < 2 else dims[0]
    width = int(array.size) if len(dims) < 2 else int(array.size // max(dims[0], 1))
    if height < 1 or width < 1 or array.dtype.kind not in "fiub":
        return None
    step_r, step_c = -(-height // VIEW_SIDE), -(-width // VIEW_SIDE)
    rows, cols = -(-height // step_r), -(-width // step_c)
    matrix = array.reshape(height, width) if array.flags.c_contiguous else None
    cells = np.zeros((rows, cols), dtype=np.float64)
    for row in range(rows):
        first, last = row * step_r, min((row + 1) * step_r, height)
        if matrix is not None:
            slab = matrix[first:last]
        else:
            slab = np.ascontiguousarray(array[first:last] if len(dims) >= 2 else array).reshape(last - first, width)
        deep = last - first
        blocks_at_once = max(1, SUMMARY_PIECE_VALUES // max(deep * step_c, 1))
        for block in range(0, cols, blocks_at_once):
            left, right = block * step_c, min((block + blocks_at_once) * step_c, width)
            piece = slab[:, left:right]
            whole = (right - left) // step_c
            if whole:
                # Each block's values in reading order, so a tie goes to the first of them, as it does on the API.
                lined = piece[:, : whole * step_c].reshape(deep, whole, step_c).transpose(1, 0, 2).reshape(whole, -1)
                strongest = np.abs(lined).argmax(axis=1)
                cells[row, block : block + whole] = lined[np.arange(whole), strongest]
            if (right - left) % step_c:
                rest = piece[:, whole * step_c :].reshape(-1)
                cells[row, block + whole] = rest[int(np.abs(rest).argmax())]
    finite = np.where(np.isfinite(cells), cells, 0.0)
    low, high = float(finite.min()), float(finite.max())
    if high - low > 1e-12:
        packed = np.round((finite - low) / (high - low) * 255.0).astype(np.uint8)
    else:
        packed = np.zeros(finite.shape, dtype=np.uint8)
    return {
        "shape": [int(rows), int(cols)],
        "range": [low, high],
        "encoding": "u8",
        "data": base64.b64encode(packed.tobytes(order="C")).decode("ascii"),
        "pool": "strongest",
    }


def tensor_stats(array: Any) -> Dict[str, Any]:
    """Summary statistics in the API's schema, for structure-only (``$shape``) uploads.

    A tensor of more than :data:`SUMMARY_PIECE_VALUES` values is read a piece at a time, so summarising a
    model of many gigabytes never holds a second copy of one of its tensors.
    """
    if int(getattr(array, "size", 0)) > SUMMARY_PIECE_VALUES and getattr(getattr(array, "dtype", None), "kind", "") in "fiub":
        return _stats_in_pieces(array)
    flat = np.asarray(array, dtype=float).ravel()
    if flat.size == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "l2": 0.0,
            "abs_mean": 0.0,
            "sparsity": 0.0,
            "numel": 0,
            "histogram": {"counts": [], "edges": []},
        }
    counts, edges = np.histogram(flat, bins=min(12, max(int(flat.size), 1)))
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "l2": float(np.linalg.norm(flat)),
        "abs_mean": float(np.mean(np.abs(flat))),
        "sparsity": float(np.mean(np.abs(flat) < 1e-8)),
        "numel": int(flat.size),
        "histogram": {"counts": [int(count) for count in counts], "edges": [float(edge) for edge in edges]},
    }


def encode_tensor(array: Any, dtype: str = "f32") -> bytes:
    """Little-endian, zlib-compressed bytes the tensor endpoint accepts."""
    if dtype not in TENSOR_DTYPES:
        raise StructureError(
            f"Unsupported tensor dtype '{dtype}'. Use f16, f32 or f64, or i8, i16, i32, i64, u8 or bool.",
            code="invalid_tensor",
        )
    return zlib.compress(np.ascontiguousarray(np.asarray(array), dtype=TENSOR_DTYPES[dtype]).tobytes(), 6)


def tensor_dtype(array: Any) -> str:
    """The stored type a tensor uploads as: its own number type, or the nearest one the API stores.

    Whole numbers and flags keep their type (an index table is not rounded through floats); an unsigned type
    the API has no name for goes up to the signed one that holds it. Anything that is not an array of whole
    numbers is ``f64`` when it is double precision, ``f16`` when half, and ``f32`` otherwise.
    """
    dtype = getattr(array, "dtype", None)
    kind = str(getattr(dtype, "kind", ""))
    name = str(dtype)
    if kind == "b":
        return "bool"
    if kind == "i":
        return {"int8": "i8", "int16": "i16", "int32": "i32"}.get(name, "i64")
    if kind == "u":
        return {"uint8": "u8", "uint16": "i32"}.get(name, "i64")
    if name == "float64":
        return "f64"
    return "f16" if name == "float16" else "f32"


@dataclass
class Extraction:
    """A JSON-ready spec plus the tensors that were lifted out of it for binary upload.

    ``onnx`` holds the ONNX model the spec was read from, as bytes, when this client converted a live model
    to get it (``None`` otherwise). It is never uploaded: it is what the model's agent can run to say what
    every step computed (``kaimei.agent.serve(client, model, onnx=extraction.onnx)``).
    """

    spec: Dict[str, Any]
    tensors: Dict[str, Any] = field(default_factory=dict)
    onnx: Optional[bytes] = None

    @property
    def externalized(self) -> bool:
        return bool(self.tensors)

    @property
    def tensor_bytes(self) -> int:
        return int(sum(int(getattr(array, "nbytes", 0)) for array in self.tensors.values()))

    def summary_spec(self) -> Dict[str, Any]:
        """The same architecture with every tensor as a ghost (shape and statistics, no values).

        This is what a large model is registered with before its tensors exist on the API.
        """
        return finalize_spec(self.spec, weights="summary", externalize_above=None, tensors=self.tensors).spec


def finalize_spec(
    spec: Mapping[str, Any],
    *,
    weights: str = "full",
    externalize_above: Optional[int] = EXTERNALIZE_ABOVE,
    tensors: Optional[Mapping[str, Any]] = None,
    prefix: str = "",
) -> Extraction:
    """Turn the arrays inside a raw spec into JSON lists, binary references, or ghosts.

    ``weights="summary"`` replaces every learned tensor with ``{"$shape", "stats"}`` so no
    values are sent; existing ``$tensor`` references are summarised from ``tensors`` when
    given. ``weights="pictures"`` is a summary that also sends a small picture of each such
    tensor (see :func:`tensor_view`): asked for, never assumed, because a picture of a small
    tensor is the tensor. Otherwise tensors with more than ``externalize_above`` values become
    ``{"$tensor": key}`` references and are returned in :attr:`Extraction.tensors`;
    ``None`` keeps everything inline. A check on the upload goes only with the real weights.
    """
    if weights not in WEIGHTS_MODES:
        raise StructureError(
            "weights must be 'full', 'summary' or 'pictures'.", code="invalid_structure", param="weights"
        )
    asked = weights
    pictures = weights == "pictures"
    if pictures:
        weights = "summary"  # everything a summary does, and the pictures on top
    numpy = _require_numpy()
    if str(spec.get("family") or "") == "graph":
        # A general model graph keeps its tensors in its own number types, under its own names.
        from .graphs import finalize_graph

        return finalize_graph(spec, weights=asked, externalize_above=externalize_above, tensors=tensors)
    if weights == "summary" and (spec.get("nodes") or spec.get("trees") or spec.get("family") == "composite"):
        return Extraction(spec=_trees_in_summary(spec, tensors), tensors={})
    out = dict(spec)
    if weights == "summary":
        out.pop("check", None)  # Rows and answers are exactly what a summary keeps at home.
    lifted: Dict[str, Any] = {}
    layers = spec.get("layers")
    if isinstance(layers, list):
        finalized = []
        for raw in layers:
            if not isinstance(raw, Mapping):
                finalized.append(raw)
                continue
            layer = dict(raw)
            layer_id = str(layer.get("id") or layer.get("type") or "layer")
            for key in TENSOR_KEYS:
                value = layer.get(key)
                if value is None:
                    continue
                layer[key] = _finalize_tensor(
                    value, key, f"{prefix}{layer_id}.{key}", weights, externalize_above, tensors, lifted, numpy, pictures
                )
            params = layer.get("params")
            if isinstance(params, Mapping):
                # An opaque step's tensors, named as its framework names them.
                layer["params"] = {
                    str(name): _finalize_tensor(
                        value,
                        str(name),
                        f"{prefix}{layer_id}.{name}",
                        weights,
                        externalize_above,
                        tensors,
                        lifted,
                        numpy,
                        pictures,
                    )
                    for name, value in params.items()
                }
            finalized.append(layer)
        out["layers"] = finalized
    if hasattr(out.get("importances"), "tolist"):
        out["importances"] = out["importances"].tolist()
    if isinstance(spec.get("forest"), Mapping):
        out["forest"] = _finalize_forest(spec["forest"], weights, externalize_above, tensors, lifted, prefix)
    if isinstance(spec.get("combine"), Mapping):
        out["combine"] = {key: value.tolist() if hasattr(value, "tolist") else value for key, value in spec["combine"].items()}
        if weights == "summary":
            # A starting score and per-tree weights are learned too. How trees add up isn't.
            out["combine"] = {key: value for key, value in out["combine"].items() if key in {"method", "link", "tree_class"}}
    if isinstance(spec.get("members"), list):
        members = []
        for index, member in enumerate(spec["members"]):
            part = finalize_spec(member, weights=asked, externalize_above=externalize_above, tensors=tensors, prefix=f"{prefix}m{index}.")
            members.append(part.spec)
            lifted.update(part.tensors)
        out["members"] = members
    if weights == "summary":
        out["weights"] = "summary"
    else:
        out.pop("weights", None)
    return Extraction(spec=out, tensors=lifted)


def _finalize_tensor(
    value: Any,
    key: str,
    tensor_key: str,
    weights: str,
    externalize_above: Optional[int],
    tensors: Optional[Mapping[str, Any]],
    lifted: Dict[str, Any],
    numpy: Any,
    pictures: bool = False,
) -> Any:
    """One tensor of a layer as the spec sends it: a JSON list, a binary reference, or a ghost."""
    if isinstance(value, Mapping):
        if weights == "summary" and "$tensor" in value:
            known = (tensors or {}).get(str(value["$tensor"]))
            shape = list(value.get("shape") or getattr(known, "shape", None) or ())
            ghost: Dict[str, Any] = {"$shape": [int(dim) for dim in shape] or [1], "dtype": "f32"}
            if known is not None and _stats_say_little(key, known):
                _describe_ghost(ghost, known, pictures)
            return ghost
        return value
    if weights == "summary":
        # Read as it is: a copy in double precision of a tensor of many gigabytes is what a summary must not need.
        kept = numpy.asarray(value)
        if kept.dtype.kind not in "fiub":
            kept = numpy.asarray(value, dtype=float)
        ghost = {"$shape": [int(dim) for dim in kept.shape] or [1], "dtype": "f32"}
        if _stats_say_little(key, kept):
            _describe_ghost(ghost, kept, pictures)
        return ghost
    array = numpy.asarray(value, dtype=float)
    if externalize_above is not None and array.size > externalize_above:
        lifted[tensor_key] = numpy.ascontiguousarray(array, dtype=numpy.float32)
        return {"$tensor": tensor_key, "shape": [int(dim) for dim in array.shape], "dtype": "f32"}
    return array.tolist() if array.ndim else float(array)


def _describe_ghost(ghost: Dict[str, Any], array: Any, pictures: bool = False) -> None:
    """What a tensor sent without its values still says of itself: its statistics and, when asked for, a small
    picture of it."""
    ghost["stats"] = tensor_stats(array)
    if not pictures:
        return
    view = tensor_view(array)
    if view is not None:
        ghost["view"] = view


def _stats_say_little(key: str, array: Any) -> bool:
    """Whether a tensor's statistics can go with it. On a few values they are the values, and a scaler's are its data."""
    learned = key in {"weight", "bias", "gamma", "beta"} or key.endswith(("weight", "bias", "_proj", "embedding"))
    return learned and int(getattr(array, "size", 0)) >= MIN_VALUES_FOR_STATS


def _split_counts(spec: Mapping[str, Any], counts: Dict[str, int], tensors: Optional[Mapping[str, Any]]) -> int:
    """Adds how often each feature is split on to ``counts``, and returns how many trees that covers."""
    numpy = _require_numpy()
    own = [str(name) for name in spec.get("feature_names") or []]
    total = sum(_split_counts(member, counts, tensors) for member in spec.get("members") or [])
    for tree in list(spec.get("trees") or []) + ([spec] if spec.get("nodes") else []):
        total += 1
        names = [str(name) for name in tree.get("feature_names") or own]
        for node in tree.get("nodes") or []:
            feature = node.get("feature")
            if not node.get("leaf") and feature is not None and int(feature) < len(names):
                counts[names[int(feature)]] = counts.get(names[int(feature)], 0) + 1
    forest = spec.get("forest")
    if isinstance(forest, Mapping):
        total += len(forest.get("roots") or [])
        feature = forest.get("feature")
        if isinstance(feature, Mapping):
            feature = (tensors or {}).get(str(feature.get("$tensor")))
        if feature is not None:
            columns = numpy.asarray(feature, dtype=numpy.int64)
            for column, count in zip(*numpy.unique(columns[columns >= 0], return_counts=True)):
                if int(column) < len(own):
                    counts[own[int(column)]] = counts.get(own[int(column)], 0) + int(count)
    return total


def _trees_in_summary(spec: Mapping[str, Any], tensors: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A tree's numbers are all through its nodes, and a composite's are in its rule too, such as calibration curves.

    With those kept private, what's left to send is how many trees there are and how often each feature is split on.
    """
    names = [str(name) for name in spec.get("feature_names") or []]
    counts: Dict[str, int] = {}
    trees = _split_counts(spec, counts, tensors)
    splits = sum(counts.values()) or 1
    out = {key: spec[key] for key in ("format", "framework", "task", "feature_names", "classes", "outputs", "reader") if spec.get(key)}
    out.update(
        {
            "family": "ensemble_summary",
            "n_estimators": trees,
            "importances": [counts.get(name, 0) / splits for name in names],
            "weights": "summary",
            "summary": "How often each feature is split on. Everything the model learned stayed in your environment.",
        }
    )
    return out


def _finalize_forest(
    forest: Mapping[str, Any],
    weights: str,
    externalize_above: Optional[int],
    tensors: Optional[Mapping[str, Any]],
    lifted: Dict[str, Any],
    prefix: str,
) -> Dict[str, Any]:
    """Forest arrays stay double precision: a rounded threshold sends a row down the wrong branch."""
    numpy = _require_numpy()
    out: Dict[str, Any] = {}
    for key, value in forest.items():
        if key not in {"feature", "threshold", "left", "right", "value", "missing_left"}:
            out[key] = value
            continue
        if isinstance(value, Mapping):
            if weights == "summary" and "$tensor" in value:
                out[key] = {"$shape": [int(dim) for dim in value.get("shape") or ()] or [1], "dtype": "f64"}
            else:
                out[key] = value
            continue
        array = numpy.asarray(value, dtype=float)
        if weights == "summary":
            # A threshold's minimum and maximum are thresholds, and a small tree's are all of them.
            out[key] = {"$shape": [int(dim) for dim in array.shape] or [1], "dtype": "f64"}
        elif externalize_above is not None and array.size > externalize_above:
            tensor_key = f"{prefix}forest.{key}"
            # Indexes are exact in single precision up to 2 ** 24, which halves what they cost to send.
            small = key not in {"threshold", "value"} and array.size and float(numpy.abs(array).max()) < 2**24
            kind = numpy.float32 if small else numpy.float64
            lifted[tensor_key] = numpy.ascontiguousarray(array, dtype=kind)
            out[key] = {"$tensor": tensor_key, "shape": [int(dim) for dim in array.shape], "dtype": "f32" if small else "f64"}
        else:
            out[key] = array.astype(numpy.int64).tolist() if key != "threshold" and key != "value" else array.tolist()
    return out


def cap_reference_rows(
    rows: Sequence[Mapping[str, Any]],
    labels: Optional[Sequence[Any]] = None,
    *,
    limit: int = MAX_REFERENCE_ROWS,
    values_per_row: int = 1,
) -> Tuple[List[Dict[str, Any]], Optional[List[Any]]]:
    """Keep at most ``limit`` rows; wide rows (images) also stay under the API's value budget."""
    if values_per_row > 1:
        limit = max(1, min(limit, MAX_REFERENCE_VALUES // values_per_row))
    capped = [dict(row) for row in rows]
    resolved_labels = list(labels) if labels is not None else None
    if len(capped) <= limit:
        return capped, resolved_labels
    warnings.warn(
        f"Reference data has {len(capped)} rows; Kaimei keeps the first {limit}. "
        "Pass a representative sample or raise KAIMEI_MAX_REFERENCE_ROWS "
        "(KAIMEI_MAX_REFERENCE_VALUES for images) on the API.",
        UserWarning,
        stacklevel=3,
    )
    if resolved_labels is not None:
        resolved_labels = resolved_labels[:limit]
    return capped[:limit], resolved_labels


_EXACT_FAMILIES = {"network", "tree", "ensemble", "composite"}
# These hold parts of a model, and any one part predicts differently from the whole.
_PART_ATTRS = {"estimators_", "final_estimator_", "calibrated_classifiers_", "named_estimators_"}
_WRAPPER_ATTRS = (
    "best_estimator_",
    "estimator_",
    "base_estimator_",
    "final_estimator_",
    "regressor_",
    "classifier_",
    "calibrated_classifiers_",
    "named_estimators_",
    "model_",
    "module_",
    "network_",
    "net_",
    "learner_",
    "booster_",
    "_model",
    "_estimator",
    "model",
    "module",
    "network",
    "net",
    "estimator",
    "base_estimator",
    "regressor",
    "classifier",
)
_SKIP_UNWRAP_ATTRS = {
    "tree_",
    "coef_",
    "coefs_",
    "intercept_",
    "intercepts_",
    "feature_importances_",
    "feature_names_in_",
    "classes_",
    "n_features_in_",
    "steps",
    "layers",
}
_MAX_UNWRAP = 24
_MAX_UNWRAP_DEPTH = 3


def estimator_to_spec(
    estimator: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    task: Optional[str] = None,
    framework: Optional[str] = None,
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
    on_unsupported: str = "draw",
) -> Dict[str, Any]:
    """Return a ``kaimei.structure.v1`` document with every tensor inline as JSON lists.

    Reads a known fitted shape (linear / MLP / tree / forest / Keras / Torch). If this
    object is a wrapper around one of those and predicts as it does, the inner estimator
    is used — no vendor-specific package names required. For large models prefer
    :func:`extract_structure`, which lifts big tensors out for binary upload.
    """
    return extract_structure(
        estimator,
        feature_names=feature_names,
        task=task,
        framework=framework,
        externalize_above=None,
        input_shape=input_shape,
        preprocess=preprocess,
        on_unsupported=on_unsupported,
    ).spec


def extract_structure(
    estimator: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    task: Optional[str] = None,
    framework: Optional[str] = None,
    weights: str = "full",
    externalize_above: Optional[int] = EXTERNALIZE_ABOVE,
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
    check_rows: Any = None,
    on_unsupported: str = "draw",
    metadata: Optional[Mapping[str, Any]] = None,
    via: str = "auto",
    sample: Any = None,
    inputs: Optional[Mapping[str, Any]] = None,
    output: Any = None,
    mask_layout: Optional[str] = None,
    threshold: Optional[float] = None,
    tokenizer: Any = None,
    labels: Optional[Sequence[Any]] = None,
    max_length: Optional[int] = None,
    sampler: Any = None,
) -> Extraction:
    """Read a fitted estimator into a spec plus the tensors to upload as binary.

    ``via`` picks the route. ``"native"`` uses Kaimei's own readers (linear models, MLPs, trees and models made
    of them, dense and convolutional networks, and a Flax NNX module's layers, which are drawn, never run: see
    :mod:`kaimei.nnx_reader`). ``"onnx"`` converts the model to ONNX in memory, here, and reads
    that as a graph of operators: this is the route for recurrent networks, transformers, models with several
    inputs, and the scikit-learn estimators with no reader of their own. It needs ``onnx``, and the converter
    for the framework (``torch``'s own exporter, ``skl2onnx``, ``tf2onnx``). ``"auto"`` (the default) uses the
    native readers and tries ONNX only when they cannot read the model, or can only draw it; a conversion that
    does not reproduce the model is not used. An ONNX model itself (a ``.onnx`` path, its bytes, or an
    ``onnx.ModelProto``) is always read as a graph, whatever ``via`` says.

    ``inputs``, ``tokenizer``, and an ``output`` other than a module's first, are read only from a model converted
    to ONNX (Kaimei's own readers read one table or picture and a module's first output): with any of them
    ``"auto"`` converts the model first and never falls back to a reading that would leave them out, and
    ``"native"`` refuses them. Every argument is checked before the model is read, on every route: a ``sample``
    the model cannot be called with, an ``inputs`` entry for an input it does not have, an ``output`` it does not
    give, a tokenizer for a model that takes no token ids or a ``max_length`` that is not a whole number is an
    error that names the argument.

    For the ONNX route: ``sample`` is an example input, as you would call the model with it (a tensor or array
    with its batch axis, or a tuple or dict of them for a model with several inputs). It is required for models
    that take whole numbers (token ids) or several inputs; without it a table of ``feature_names`` or an image
    of ``input_shape`` is assumed. ``inputs`` says what an input is when its shape does not: ``{"ids":
    {"feature": "review", "part": "ids"}}``, ``{"pixels": {"feature": "photo", "layout": "nchw"}}``. ``output``
    names the output the prediction is read from when the model has several (its position, for a PyTorch
    module). ``tokenizer`` turns a token input into a text feature: a Kaimei tokenizer description, or a
    HuggingFace tokenizer (see :func:`kaimei.text.tokenizer_spec`). ``labels`` names the classes. For a segmentation
    with ambiguous axes, set ``mask_layout`` to ``chw``, ``hwc`` or ``indices``. For a segmentation whose mask is
    one score for each pixel, ``threshold`` says where that score is cut, in the model's own numbers: a pixel is
    the foreground at that score or more. It is found from the model when not given (one half for a model that
    ends in a sigmoid, zero for raw scores), and refused for any other model. (A yes-or-no classifier's own
    threshold is another thing: ``outputs.threshold`` of its structure.)

    A graph's shapes are fixed when the model is converted, so a model that reads tokens is converted for one
    number of them: as many as ``sample`` holds. That is the most tokens it is ever given on Kaimei (a longer
    text is cut), and for a language model the prompt and what it writes after it share them. ``max_length``
    says how many instead: the sample's token inputs are filled up to it with the padding token, or cut down.

    ``check_rows`` are rows to compare the reading with the estimator on, besides the ones this picks itself. A model
    can agree around zero and disagree on the data it actually sees.

    ``sampler`` makes a diffusion model's denoiser generate pictures: a ``diffusers`` scheduler (its noise schedule
    and what the model predicts are read from it) or a dict of Kaimei's sampler settings. A ``diffusers`` pipeline
    can be given in place of the estimator: its denoiser is read, with its own scheduler.

    ``weights="summary"`` keeps the weights private: the spec carries shapes and statistics
    only, and the model is drawable but not executable on Kaimei. ``weights="pictures"`` adds a
    small picture of each large tensor (:func:`tensor_view`), which is the tensor itself when the
    tensor is 64 by 64 values or fewer.

    ``input_shape`` is the image size in the framework's own order: ``(channels, height,
    width)`` for PyTorch (required for convolutional modules), ``(height, width, channels)``
    for Keras (read from the model when built). For a JAX model it is one example's shape, without the
    batch axis (``(height, width, channels)`` for a picture): without ``sample``, it is converted for an
    all-zero example of that shape, or of one row of ``feature_names``. ``preprocess`` prepends a per-channel
    ``normalize`` layer, e.g. ``{"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}``
    for a torchvision model that expects ``Normalize`` on ``[0, 1]`` pixels.

    A layer or operation Kaimei cannot replay (attention, a matmul, a reshape) becomes an ``opaque``
    step: drawn from its name, attributes, output shape and tensors, never run, and the whole model
    is then drawn rather than run. ``on_unsupported="error"`` raises ``unsupported_layers`` instead, and it does
    so for any reading Kaimei would only draw, whichever route made it: one that does not give the model's own
    outputs, or a summary of its feature importances. (``weights="summary"`` is a choice of what to send, and
    is not refused for it.)

    The spec records where it came from (the model's class, the framework and its version, this client's
    version and when); ``metadata`` adds your own entries to that, e.g. ``{"training_run": "exp-42"}``.
    """
    if on_unsupported not in {"draw", "error"}:
        raise StructureError("on_unsupported must be 'draw' or 'error'.", code="invalid_structure", param="on_unsupported")
    if via not in ROUTES:
        raise StructureError("via must be 'auto', 'native' or 'onnx'.", code="invalid_structure", param="via")
    _check_framework(estimator, framework)
    from . import graphs as _graphs

    estimator, scheduler = _graphs.unwrap_pipeline(estimator)
    if sampler is None and scheduler is not None:
        sampler = scheduler
    if task is None and (sampler is not None or _is_diffusion_denoiser(estimator)):
        task = "generation"
    # A list from here on, made before anything reads the names: an array or an Index has no truth value of its
    # own, and a generator can be read once, so whatever read it first would leave the rest with no names.
    labels = label_names(labels)
    with _generators_as_they_were(estimator):
        _check_arguments(
            estimator,
            feature_names=feature_names,
            task=task,
            input_shape=input_shape,
            preprocess=preprocess,
            sample=sample,
            inputs=inputs,
            output=output,
            tokenizer=tokenizer,
            labels=labels,
            max_length=max_length,
        )
    # What the caller asked for that only a conversion reads (a denoiser's input, filled in below, is not theirs).
    asked = _onnx_only_arguments(estimator, inputs, output, tokenizer, task)
    if mask_layout is not None:
        if mask_layout not in ("chw", "hwc", "indices") or task not in (None, "segmentation"):
            raise StructureError("Use mask_layout='chw', 'hwc' or 'indices' for segmentation.", param="mask_layout")
        task = "segmentation"
        asked.append("mask_layout")
    if threshold is not None:
        # Where a mask's one score for each pixel is cut: read by the importer alone, which also says when it
        # does not apply (several classes, class numbers, another task) or is no number.
        asked.append("threshold")
    if (sampler is not None or _is_diffusion_denoiser(estimator)) and inputs is None and _is_torch_module(estimator):
        # The noisy picture a denoiser is handed is any numbers at all, not pixels in a range: a tensor.
        first = next(iter(inspect.signature(estimator.forward).parameters), None)
        if first is not None:
            inputs = {first: {"feature": first}}
    kept: Dict[str, Any] = {}
    with _generators_as_they_were(estimator):
        raw = _extract_by_route(
            estimator,
            via,
            feature_names=feature_names,
            task=task,
            framework=framework,
            input_shape=input_shape,
            preprocess=preprocess,
            check_rows=check_rows,
            sample=sample,
            inputs=inputs,
            output=output,
            tokenizer=tokenizer,
            labels=labels,
            max_length=max_length,
            kept=kept,
            mask_layout=mask_layout,
            threshold=threshold,
            asked=asked,
        )
    _say_where_its_class_comes_from(raw, estimator)
    if metadata:
        raw["metadata"] = {**raw.get("metadata", {}), **{str(key): value for key, value in metadata.items()}}
    if sampler is not None:
        raw["sampler"] = _graphs.sampler_spec(sampler, raw)
    elif _is_diffusion_denoiser(estimator):
        warnings.warn(
            "This is a diffusion model's denoiser, uploaded without its scheduler, so Kaimei runs it once instead "
            "of sampling with it. Pass sampler=<its diffusers scheduler>, or upload the pipeline.",
            UserWarning,
            stacklevel=2,
        )
    if on_unsupported == "error" and not _runs(raw):
        # Whichever route read it: a step Kaimei cannot replay, a reading that does not give the model's own answers
        # (a graph whose conversion does not reproduce it, a network that branches on its input), or a summary.
        drawn = drawn_steps(raw)
        if drawn:
            listed = "; ".join(drawn[:6]) + ("; …" if len(drawn) > 6 else "")
            raise StructureError(
                f"This model uses operations Kaimei cannot replay yet: {listed}. Register it with a remote "
                "inference endpoint instead, or let on_unsupported='draw' draw them.",
                code="unsupported_layers",
            )
        said = str(raw.get("summary") or "").strip()
        if "drawn, not run" not in said:
            said = f"{said} Kaimei would draw this model, not run it.".strip()
        raise StructureError(
            f"{said} on_unsupported='error' refuses it: register it with a remote inference endpoint or an agent, or "
            "let on_unsupported='draw' draw it.",
            code="unsupported_layers",
        )
    extraction = finalize_spec(raw, weights=weights, externalize_above=externalize_above)
    if externalize_above == EXTERNALIZE_ABOVE and spec_payload_bytes(extraction.spec) >= WARN_STRUCTURE_BYTES:
        # A CNN holds dozens of kernels under the default threshold (MobileNetV2: 16 MB of JSON).
        # Lift those as well, unless the caller chose a threshold.
        extraction = finalize_spec(raw, weights=weights, externalize_above=COMPACT_EXTERNALIZE_ABOVE)
    if str(raw.get("family") or "") == "graph" and kept.get("onnx") is not None:
        extraction.onnx = bytes(kept["onnx"])
    return extraction


@contextlib.contextmanager
def _generators_as_they_were(estimator: Any) -> Any:
    """Put PyTorch's random generators back as they were once a module has been read.

    Reading a module calls it: to try the caller's ``sample`` on it, to compare a reading with it, to convert it.
    One that draws at random when it is called (a sampling layer, noise it adds) draws from the caller's own
    generators, on the CPU and on its GPU, and would leave them moved on. Whichever route reads the module, and
    whether it reads it or refuses it, what the caller's program draws next is what it would have drawn.
    """
    kept: Optional[Dict[str, Any]] = None
    torch: Any = None
    if _is_torch_module(estimator):
        try:
            import torch as torch_module

            from . import graphs

            torch = torch_module
            kept = graphs._random_state(estimator, torch)
        except Exception:  # noqa: BLE001 - no torch here, or a module that cannot say where it is: nothing to keep
            kept = None
    try:
        yield
    finally:
        if kept is not None:
            from . import graphs

            graphs._put_back_random_state(kept, torch)


#: Errors of the native readers that say "this model is not one of mine", which ONNX may still read.
_ONNX_MAY_READ = {"unsupported_estimator", "unsupported_layers", "invalid_structure"}
#: Arguments a caller got wrong. Another route would not make them right, and could hide the mistake.
_CALLER_ARGUMENTS = {"feature_names", "preprocess", "on_unsupported", "weights", "via", "labels", "max_length"}
#: The ONNX route's own arguments: a conversion that says one of them is wrong is not overruled by a native reading.
_ONNX_ARGUMENTS = {
    "labels", "inputs", "sample", "output", "tokenizer", "max_length", "sampler", "task", "mask_layout", "threshold",
}


def _extract_by_route(
    estimator: Any,
    via: str,
    *,
    feature_names: Optional[Sequence[str]],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Any,
    preprocess: Optional[Mapping[str, Any]],
    check_rows: Any,
    sample: Any,
    inputs: Optional[Mapping[str, Any]],
    output: Any,
    mask_layout: Optional[str] = None,
    threshold: Optional[float] = None,
    tokenizer: Any,
    labels: Optional[Sequence[Any]],
    max_length: Optional[int] = None,
    kept: Optional[Dict[str, Any]] = None,
    asked: Sequence[str] = (),
) -> Dict[str, Any]:
    """The raw spec by the route asked for. See :func:`extract_structure` for what each route is.

    ``kept`` receives the converted ONNX model's bytes under ``"onnx"`` when the spec returned was read from one.
    ``asked`` names the caller's arguments that only a conversion reads (:func:`_onnx_only_arguments`): with them
    the conversion is tried first, and Kaimei's own readers, whose reading would leave them out, are not asked.
    """
    from . import graphs

    if graphs.is_onnx(estimator):
        # A graph already, whatever the route: Kaimei's own readers have nothing else to read in an ONNX model.
        return graphs.from_onnx(
            estimator,
            feature_names=feature_names,
            task=task,
            labels=labels,
            inputs=inputs,
            input_shapes=input_shape,
            samples=sample,
            output=output,
            mask_layout=mask_layout,
            threshold=threshold,
            tokenizer=tokenizer,
            check_rows=check_rows,
            framework=framework or "onnx",
            max_length=max_length,
        )
    if via == "native":
        if asked:
            # The argument that says most: one the caller wrote for this model before the task it implies.
            raise _left_out_by_the_native_readers(next((name for name in asked if name != "task"), asked[0]))
        read = _extract_raw(estimator, feature_names, task, framework, input_shape, preprocess, check_rows)
        return _with_labels(read, labels)
    options: Dict[str, Any] = {
        "feature_names": feature_names,
        "task": task,
        "framework": framework,
        "input_shape": input_shape,
        "preprocess": preprocess,
        "check_rows": check_rows,
        "sample": sample,
        "inputs": inputs,
        "output": output,
        "tokenizer": tokenizer,
        "labels": labels,
        "max_length": max_length,
        "keep": kept,
    }
    if mask_layout is not None:
        options["mask_layout"] = mask_layout
    if threshold is not None:
        options["threshold"] = threshold
    reasons: List[str] = []
    converted: Optional[Dict[str, Any]] = None
    from . import converters, tabular_pipelines, text_pipelines

    only_converted = converters.model_file_kind(estimator) is not None or converters.is_jax(estimator, framework)
    pipelines = text_pipelines.text_parts(estimator) is not None or tabular_pipelines.column_parts(estimator) is not None
    if only_converted or pipelines:
        # A TensorFlow file, a GGUF file, a JAX model or a bag-of-words text pipeline: only a conversion reads them.
        converted = graphs.via_onnx(estimator, reasons=reasons, **options)
        if converted is None:
            why = said_together(reasons) or "no converter takes this kind of model"
            raise StructureError(f"This model could not be converted to ONNX: {why}.", code="unsupported_estimator")
        return converted
    if via == "onnx":
        _names_fit(estimator, feature_names)
        converted = graphs.via_onnx(estimator, reasons=reasons, **options)
        if converted is None:
            why = said_together(reasons) or "no converter takes this kind of model"
            raise StructureError(f"This model could not be converted to ONNX: {why}.", code="unsupported_estimator")
        return converted
    tried = False
    if asked or _only_onnx_can_feed(estimator, sample):
        # The native readers call a module with a table of floats or a picture, and read its first output. One that
        # takes token ids, a series or several inputs they could only list the layers of, and what the caller says
        # of a model's inputs, of its outputs or of its tokenizer they would leave out: the conversion goes first.
        tried = True
        converted = graphs.via_onnx(estimator, reasons=reasons, **options)
        if converted is not None and not converted.get("approximate"):
            return converted
        if asked and converted is not None and graphs.NOT_ITS_CLASS in str(converted.get("summary") or ""):
            # Converted as the caller described it, with the model's own scores: only the class Kaimei would take
            # from them is not the model's on some row of its check. It is uploaded drawn, and its summary says so.
            return converted
        if asked:
            # A reading by Kaimei's own readers would not be the model the caller described.
            raise _not_converted_as_asked(asked, reasons, converted)
    refused: Optional[StructureError] = None
    native: Optional[Dict[str, Any]] = None
    # A module given a sample is read from it, through the conversion, as before 0.25.0: the width the readers would
    # guess for a module on flat vectors would give an exact reading that leaves out what the sample and the labels
    # say (one logit and two labels is a yes-or-no answer, not a number).
    guessing = _GUESS_FLAT_WIDTH.set(sample is None)
    try:
        native = _extract_raw(estimator, feature_names, task, framework, input_shape, preprocess, check_rows)
    except StructureError as exc:
        network = _is_torch_module(estimator) or _is_keras_model(estimator)
        unnamed = exc.param == "feature_names" and feature_names is None and network
        if exc.code not in _ONNX_MAY_READ or (exc.param in _CALLER_ARGUMENTS and not unnamed):
            raise
        refused = exc
    finally:
        _GUESS_FLAT_WIDTH.reset(guessing)
    if native is not None and not _better_through_onnx(native, estimator):
        if kept is not None:
            kept.pop("onnx", None)  # a conversion that was tried and not used is not what was read
        return _with_labels(native, labels)
    if not tried:
        try:
            converted = graphs.via_onnx(estimator, reasons=reasons, **options)
        except StructureError as exc:
            if exc.param in _ONNX_ARGUMENTS:
                raise  # the caller's own argument is wrong: the native reading would only hide it
            # The native readers already ran, and a route that was only being tried must not take their answer away.
            reasons.append(exc.message)
            converted = None
    if converted is not None and not converted.get("approximate"):
        return converted
    if converted is not None and native is None and graphs.NOT_ITS_CLASS in str(converted.get("summary") or ""):
        # Its scores are the model's, and the class Kaimei would take from them is not the model's own on some row of
        # its check. Nothing else reads this model, so the conversion is what is uploaded: drawn, not run, with a
        # summary that says on how many rows the class differs.
        return converted
    if converted is not None:
        # Why it is drawn, as the conversion says (it differs, or could not be compared and why), when it says.
        reasons.append(graphs._drawn_because(converted) or "the conversion does not reproduce the model's outputs")
    if native is not None and tried and not _runs(native):
        if _is_keras_model(estimator) and not _is_torch_module(estimator):
            # A Keras model declares its inputs, so its conversion was tried first although nothing new was asked
            # for. Its readers' drawing is the one clients before 0.12.0 uploaded, and it is drawn from the
            # model's own layers: it stands when the conversion cannot be used.
            return _keras_drawn(native, reasons, labels, kept)
        # The readers can only list the layers of a module they cannot call (token ids, several inputs, a
        # series): a list like that is not this model, so the failed conversion is the answer.
        why = said_together(reasons) or "the conversion failed"
        raise StructureError(
            f"This model could not be converted to ONNX: {why}. Kaimei's own readers cannot call it with this "
            "input, so it was not read that way either. Fix what stops the conversion, pass via='native' to upload "
            "a list of its layers anyway, or register it with an agent (kaimei.agent) to run it where it is.",
            code="unsupported_estimator",
        )
    if native is not None:
        if kept is not None:
            kept.pop("onnx", None)
        if reasons:
            # Why this model is only drawn, where a reader of the structure will find it.
            noted = said_together(reasons)
            native["metadata"] = {**dict(native.get("metadata") or {}), "onnx_route": f"not used: {noted}"[:400]}
        return _with_labels(native, labels)
    assert refused is not None
    why = said_together(reasons)
    if not why:
        raise refused
    raise StructureError(
        f"{refused.message} Converting it to ONNX was tried as well: {why}.",
        code=refused.code or "invalid_structure",
        param=refused.param,
    ) from refused


#: What each argument only a conversion reads says, for the error that refuses it on the native route.
_ONNX_ONLY_ARGUMENTS = {
    "mask_layout": "mask_layout identifies the class axis of a segmentation output",
    "threshold": "threshold says where a segmentation's one score for each pixel is cut",
    "inputs": "inputs says what each input of a model converted to ONNX is",
    "output": "output picks which output of a model converted to ONNX is its prediction",
    "tokenizer": "tokenizer makes a token input of a model converted to ONNX a text feature",
    "task": "task says the model answers with a mask or with boxes, which only a model converted to ONNX is read for",
}

#: Tasks whose answer is read by a head only a conversion writes: where a mask's classes lie and where it is cut,
#: which columns are a box. Kaimei's own readers read class scores and numbers.
_TASKS_ONLY_CONVERTED = ("segmentation", "object_detection")


def _onnx_only_arguments(
    estimator: Any, inputs: Any, output: Any, tokenizer: Any, task: Optional[str] = None
) -> List[str]:
    """The caller's arguments that only a model converted to ONNX is read with: what its inputs are, an output
    other than a module's first, a tokenizer for its token ids, and a task whose answer is a mask or boxes.

    Kaimei's own readers read one table or picture and a module's first output, so a reading of theirs would leave
    these out, and the model uploaded would not be the one the caller described: read by them as a segmenter, a
    module was called exact and could not answer one prediction (its head says nothing of how a mask is read).
    """
    found: List[str] = []
    if task in _TASKS_ONLY_CONVERTED:
        found.append("task")
    if inputs:
        found.append("inputs")
    module = _is_torch_module(estimator) and not _is_keras_model(estimator)
    first = (_is_whole(output) and int(output) == 0) or (isinstance(output, str) and output in ("output", "output_0"))
    if output is not None and not (module and first):
        found.append("output")
    if tokenizer is not None:
        found.append("tokenizer")
    return found


def said_together(reasons: Sequence[Any]) -> str:
    """Reasons as one clause, each said once and without a full stop of its own: the sentence they are put in
    ends in one."""
    return "; ".join(dict.fromkeys(str(reason).strip().rstrip(".").rstrip() for reason in reasons if str(reason).strip()))


def _left_out_by_the_native_readers(name: str) -> StructureError:
    return StructureError(
        f"{_ONNX_ONLY_ARGUMENTS[name]}, and via='native' reads this model with Kaimei's own readers, which read one "
        f"table or picture and a module's first output. Leave {name} out, or pass via='auto' or via='onnx'.",
        code="invalid_structure",
        param=name,
    )


def _not_converted_as_asked(
    asked: Sequence[str], reasons: Sequence[str], converted: Optional[Mapping[str, Any]]
) -> StructureError:
    """Why a model described with arguments only a conversion reads was not read: the conversion was not used."""
    from . import graphs

    why = list(dict.fromkeys(reasons))
    if converted is not None:
        why.append(graphs._drawn_because(converted) or "the conversion does not reproduce the model's outputs")
    listed = " and ".join(asked)
    drawn = " Pass via='onnx' to upload the conversion drawn, not run." if converted is not None else ""
    return StructureError(
        f"This model could not be converted to ONNX: {said_together(why) or 'the conversion failed'}. {listed} "
        f"{'is' if len(asked) == 1 else 'are'} read only from a model converted to ONNX (Kaimei's own readers read one "
        "table or picture and a module's first output), so it was not read another way. Fix what stops the "
        f"conversion, or leave {listed} out to read the model with Kaimei's own readers.{drawn}",
        code="unsupported_estimator",
    )


def _keras_drawn(
    native: Dict[str, Any], reasons: Sequence[str], labels: Optional[Sequence[Any]], kept: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """A Keras model whose conversion cannot be used, as Kaimei's own readers draw it, with a warning that says why."""
    why = said_together(reasons) or "the conversion failed"
    warnings.warn(
        "Kaimei runs a Keras model whose input is not a table or a picture (a series, token ids, several inputs) "
        f"through ONNX, converted by tf2onnx, and this model's conversion was not used: {why}. It was read by "
        "Kaimei's own readers instead, as clients before 0.12.0 read it: drawn, not run.",
        UserWarning,
        stacklevel=4,
    )
    if kept is not None:
        kept.pop("onnx", None)  # a conversion that was tried and not used is not what was read
    native["metadata"] = {**dict(native.get("metadata") or {}), "onnx_route": f"not used: {why}"[:400]}
    return _with_labels(native, labels)


#: Said in a structure's metadata when the class Kaimei gives a row can differ from the model's own ``predict``.
PREDICTED_CLASS_NOTE = (
    "The most probable class of predict_proba. For SVC and NuSVC with probability=True, scikit-learn documents that "
    "this can differ from predict() on some rows: predict() goes by the margin, and the probabilities come from a "
    "separate fit."
)


def _say_where_its_class_comes_from(raw: Dict[str, Any], estimator: Any) -> None:
    """Note, and warn, when the class Kaimei gives a running graph can differ from the model's own ``predict``.

    An SVC or NuSVC with ``probability=True`` is converted with its ``predict_proba``, which Kaimei reproduces, and
    Kaimei's class for a row is the most probable of those. Its ``predict`` goes by the margin instead (as does a
    one-vs-rest or a hard vote of such models), so on some rows the two disagree. Kaimei's own readers draw such a
    model for that reason; converted, it runs, and the structure says what its class is.
    """
    meta = dict(raw.get("metadata") or {})
    if str(raw.get("family") or "") != "graph" or raw.get("approximate") or meta.get("library_method") != "predict_proba":
        return
    if not predicts_by_its_margin(estimator):
        return
    raw["metadata"] = {**meta, "predicted_class": PREDICTED_CLASS_NOTE}
    warnings.warn(
        "Kaimei runs this model's predict_proba, converted to ONNX, and its class for a row is the most probable class "
        "of those probabilities. For SVC and NuSVC with probability=True, scikit-learn documents that this can differ "
        "from predict() on some rows: predict() goes by the margin, and the probabilities come from a separate fit. "
        "Pass via='native' to upload it drawn, not run, instead.",
        UserWarning,
        stacklevel=3,
    )


def _is_whole(value: Any) -> bool:
    """A whole number of any kind (Python's, NumPy's), and not a flag."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def label_names(labels: Any) -> Optional[List[str]]:
    """``labels`` as a list of names, or ``None`` when none were given.

    A list, a tuple, a NumPy array and a pandas Index name a model's classes the same way (``labels=encoder.classes_``
    is how many callers have them), and only a list can be asked whether it is empty. Each public entry point makes
    the names a list once, so nothing after it meets an array. One name alone, a dict or a number is refused: the
    names go with the positions of the model's outputs.
    """
    if labels is None:
        return None
    if isinstance(labels, (str, bytes, Mapping)) or not hasattr(labels, "__iter__"):
        raise StructureError(
            "labels names the model's classes, in the order of its outputs: a list of names.",
            code="invalid_structure",
            param="labels",
        )
    return [str(label) for label in labels]


def _check_arguments(
    estimator: Any,
    *,
    feature_names: Optional[Sequence[str]],
    task: Optional[str],
    input_shape: Any,
    preprocess: Optional[Mapping[str, Any]],
    sample: Any,
    inputs: Any,
    output: Any,
    tokenizer: Any,
    labels: Any,
    max_length: Any,
) -> None:
    """Refuse a mistake in the caller's own arguments before any route reads the model, naming the argument.

    Whichever route reads the model, and whether or not it uses the argument, the same mistake is the same error:
    a route that leaves an argument out must not hide that it was wrong.
    """
    from . import graphs

    if max_length is not None:
        graphs._whole_length(max_length)
    label_names(labels)  # refused here when they are no list of names
    if output is not None and not (isinstance(output, (str, Mapping)) or (_is_whole(output) and int(output) >= 0)):
        raise StructureError(
            "output picks the output the prediction is read from: its position (0 is the first) or its name, or for "
            f"a detector a dict of its boxes and scores; got {output!r}.",
            code="invalid_structure",
            param="output",
        )
    if inputs is not None and (
        not isinstance(inputs, Mapping) or not all(isinstance(hint, Mapping) for hint in inputs.values())
    ):
        raise StructureError(
            "inputs says what each of the model's inputs is, by its name: a dict of dicts, such as "
            "{'input_ids': {'feature': 'review', 'part': 'ids'}}.",
            code="invalid_structure",
            param="inputs",
        )
    if graphs.is_onnx(estimator):
        return  # a file is not called here: its reader takes these as they are
    if _is_keras_model(estimator) and not graphs._torch_only(estimator):
        if sample is not None:
            _check_keras_sample(estimator, sample)
    elif _is_torch_module(estimator):
        _check_module_arguments(
            estimator,
            feature_names=feature_names,
            task=task,
            input_shape=input_shape,
            preprocess=preprocess,
            sample=sample,
            inputs=inputs,
            output=output,
            tokenizer=tokenizer,
            max_length=max_length,
        )
    elif sample is not None:
        _check_table_sample(estimator, sample)


def _not_an_input(name: str, names: Sequence[str]) -> StructureError:
    return StructureError(
        f"inputs names '{name}', which is not an input of this model's forward ({', '.join(names)}).",
        code="invalid_structure",
        param="inputs",
    )


def _check_module_arguments(
    module: Any,
    *,
    feature_names: Optional[Sequence[str]],
    task: Optional[str],
    input_shape: Any,
    preprocess: Optional[Mapping[str, Any]],
    sample: Any,
    inputs: Any,
    output: Any,
    tokenizer: Any,
    max_length: Any,
) -> None:
    """A PyTorch module's ``sample``, ``inputs``, ``output`` and ``tokenizer``, tried on the module as its
    conversion calls it.

    The module is called once, in eval mode and without gradients, with the first row of the example (each part's
    training flag is put back after). An encoder-decoder or a detector is called by its conversion through a
    wrapper of its own, so for those only what can be told without calling it is checked.
    """
    if sample is None and not inputs and output is None and tokenizer is None:
        return
    if not (callable(getattr(module, "modules", None)) and callable(getattr(module, "forward", None))):
        return
    try:
        import torch
    except ImportError:
        return
    from . import graphs

    numpy = _require_numpy()
    names = graphs._forward_parameters(module)
    wrapper = {"image"} if preprocess else set()
    example: Optional[Dict[str, Any]] = None
    try:
        example = graphs._torch_example(module, names, feature_names, input_shape, sample, torch)
    except StructureError as exc:
        if exc.param is not None:
            raise
        # Nothing to call it with: the route that reads it says so in its own words.
    except Exception as exc:  # noqa: BLE001 - a value that cannot be a tensor, in whichever way torch says so
        if sample is not None:
            raise StructureError(
                f"sample could not be made into this model's inputs ({type(exc).__name__}: {graphs._brief(exc, 200)}).",
                code="invalid_structure",
                param="sample",
            ) from exc
    # The names its conversion gives its inputs are forward's own, unless the example holds more values than
    # forward names (``forward(self, x, *rest)``): those are exported as input_0, input_1, ... and hinted by them.
    listed = list(example) if example is not None and not set(example) <= set(names) else names
    if inputs and listed:
        unknown = [str(key) for key in inputs if str(key) not in set(listed) | wrapper]
        if unknown:
            raise _not_an_input(unknown[0], listed)
    if example is None:
        return
    for key, hint in (inputs or {}).items():
        given = example.get(str(key))
        if isinstance(hint, Mapping) and hint.get("layout") and given is not None and given.dim() != 4:
            raise StructureError(
                f"inputs says '{key}' is a picture (layout '{hint['layout']}'), and the model is given it with shape "
                f"{list(given.shape)}: a picture has a batch axis and three more (channels, height and width, in "
                "either order).",
                code="invalid_structure",
                param="inputs",
            )
    told = graphs.hugging_face_hints(module) or graphs.torchvision_hints(module)
    meant = task or told.get("task")
    if task == "text_generation" and told.get("task") == "sequence_to_sequence":
        meant = "sequence_to_sequence"
    if meant in ("sequence_to_sequence", "object_detection"):
        return  # called by its conversion through a wrapper of its own (a decoder's first tokens, the boxes joined)
    if max_length is not None:
        # As the conversion does: the token inputs filled up to max_length with the padding token, or cut down.
        counted = {key: value.detach().cpu().numpy() for key, value in example.items() if not value.dtype.is_floating_point}
        fitted = graphs._fit_tokens(
            counted, inputs or {}, graphs._pad_token(tokenizer, inputs), graphs._whole_length(max_length), numpy
        )
        for key, value in fitted.items():
            example[key] = torch.as_tensor(value, dtype=example[key].dtype, device=example[key].device)
    if tokenizer is not None and sample is not None and example and all(
        value.dtype.is_floating_point for value in example.values()
    ):
        raise StructureError(
            "A tokenizer was given, but none of this model's inputs takes token ids.",
            code="invalid_structure",
            param="tokenizer",
        )
    rows = max((int(value.shape[0]) if value.dim() else 1 for value in example.values()), default=1)
    first = [value[:1] if value.dim() and value.shape[0] == rows and rows > 1 else value for value in example.values()]
    modes = graphs.training_modes(module)
    module.eval()
    try:
        with torch.no_grad():
            answered = module(*first)
    except Exception as exc:  # noqa: BLE001 - a module refuses an input in any of the ways its layers can
        if sample is None:
            return  # an example made here from feature_names or input_shape: the route that reads it says what is wrong
        raise StructureError(
            f"This model could not be called with sample ({type(exc).__name__}: {graphs._brief(exc, 200)}). sample is "
            "an example input, as you would call the model with it: a tensor or array with its batch axis, or a tuple "
            "or dict of them for a model with several inputs.",
            code="invalid_structure",
            param="sample",
        ) from exc
    finally:
        graphs.restore_modes(modes)
    produced = graphs._flat_tensors(answered)
    if output is not None and produced:
        graphs._torch_output(produced, output)


def _check_keras_sample(model: Any, sample: Any) -> None:
    """Call a Keras model with the first row of ``sample``, as its conversion's check will: a sample it refuses is the
    caller's to fix, whichever route reads the model."""
    from . import graphs

    numpy = _require_numpy()
    try:
        if isinstance(sample, Mapping):
            given = [numpy.asarray(value)[:1] for value in sample.values()]
        elif isinstance(sample, (list, tuple)) and sample and hasattr(sample[0], "shape"):
            given = [numpy.asarray(value)[:1] for value in sample]
        else:
            given = [numpy.asarray(sample)[:1]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model(given[0] if len(given) == 1 else given, training=False)
    except Exception as exc:  # noqa: BLE001 - Keras refuses an input in many ways
        raise StructureError(
            f"This model could not be called with sample ({type(exc).__name__}: {graphs._brief(exc, 200)}). sample is "
            "an example input, as you would call the model with it: an array with its batch axis, or a list or dict of "
            "them for a model with several inputs.",
            code="invalid_structure",
            param="sample",
        ) from exc


def _columns_chosen_by_name(estimator: Any, depth: int = 0) -> Optional[List[str]]:
    """The columns a model picks out of its table by their names, or ``None`` when it picks none that way.

    A pipeline whose ``ColumnTransformer`` names its columns reads those columns wherever they stand in the table,
    and a table with other columns beside them is still its input: how many columns it was fitted on says nothing
    about a table it can be called with.
    """
    if estimator is None or depth > 4:
        return None
    found: List[str] = []
    # As it was fitted, and as it was made: scikit-learn keeps a part's columns as they were given in both.
    for chosen in (_safe_attr(estimator, "transformers_"), _safe_attr(estimator, "transformers")):
        for entry in chosen if isinstance(chosen, (list, tuple)) else []:
            dropped = isinstance(entry, (list, tuple)) and len(entry) >= 3 and isinstance(entry[1], str) and entry[1] == "drop"
            if not isinstance(entry, (list, tuple)) or len(entry) < 3 or dropped:
                continue
            columns = entry[2]
            if isinstance(columns, str):
                found.append(columns)
            elif isinstance(columns, (list, tuple)) or (hasattr(columns, "tolist") and not callable(columns)):
                listed = list(columns.tolist() if hasattr(columns, "tolist") else columns)
                if listed and all(isinstance(column, str) for column in listed):
                    found.extend(listed)
    steps = _safe_attr(estimator, "steps")
    parts = [step[-1] for step in steps if isinstance(step, (list, tuple)) and step] if isinstance(steps, (list, tuple)) else []
    parts.append(_safe_attr(estimator, "best_estimator_"))  # what a search found is what it predicts with
    for part in parts:
        found.extend(_columns_chosen_by_name(part, depth + 1) or [])
    return list(dict.fromkeys(found)) or None


def _check_table_sample(estimator: Any, sample: Any) -> None:
    """A sample for a model that reads a table has as many columns as the model reads, where the model says how many.

    A model that picks its columns by name is asked for those names instead: the sample is a table with them.
    """
    numpy = _require_numpy()
    named = _columns_chosen_by_name(estimator)
    if named is not None:
        columns = getattr(sample, "columns", None)
        if columns is None:
            return  # an array, which the model itself refuses or takes: its conversion says which
        held = {str(column) for column in columns}
        missing = [name for name in named if name not in held]
        if missing:
            raise StructureError(
                f"sample has no column '{missing[0]}', which this model reads by name. sample is an example input, as "
                "you would call the model with it: a table that holds the columns the model picks out.",
                code="invalid_structure",
                param="sample",
            )
        return
    width = _input_width(estimator)
    if width is None:
        return
    try:
        shape = numpy.shape(sample)
    except Exception:  # noqa: BLE001 - not an array of any shape: nothing to compare
        return
    if len(shape) == 2 and int(shape[1]) != width:
        raise StructureError(
            f"sample has {int(shape[1])} columns, and this model reads {width} features. sample is an example input, as "
            "you would call the model with it.",
            code="invalid_structure",
            param="sample",
        )


def _only_onnx_can_feed(estimator: Any, sample: Any) -> bool:
    """Whether ``sample`` shows a PyTorch module the native readers have no way to call: more than one input,
    whole numbers, or anything that is not a table (two axes) or a batch of pictures (four). A Keras model says
    this of itself: its inputs are declared."""
    if _is_keras_model(estimator) and not _is_torch_module(estimator):
        declared = list(getattr(estimator, "inputs", None) or [])
        if len(declared) > 1:
            return True
        if declared:
            rank = len(getattr(declared[0], "shape", ()) or ())
            kind = str(getattr(declared[0], "dtype", "float32"))
            return rank not in (2, 4) or not ("float" in kind or "double" in kind)
        return False
    if sample is None or not _is_torch_module(estimator):
        return False
    if isinstance(sample, Mapping):
        values = list(sample.values())
    elif isinstance(sample, (tuple, list)) and sample and hasattr(sample[0], "shape"):
        values = list(sample)
    else:
        values = [sample]
    if len(values) != 1:
        return True
    only = values[0]
    kind = str(getattr(only, "dtype", ""))
    rank = len(getattr(only, "shape", ()) or ())
    return rank not in (2, 4) or not ("float" in kind or "double" in kind)


def _runs(spec: Mapping[str, Any]) -> bool:
    """Whether a native reading is one Kaimei can run: every step replayed, numbers that match, not a summary."""
    return not (drawn_steps(spec) or spec.get("approximate") or spec.get("family") == "ensemble_summary" or spec.get("fidelity") == "schematic")


def _is_diffusion_denoiser(estimator: Any) -> bool:
    """A ``diffusers`` U-Net or transformer: the network a diffusion model samples with."""
    kind = type(estimator).__name__
    return str(type(estimator).__module__).startswith("diffusers") and (kind.startswith("UNet") or kind.endswith("Transformer2DModel"))


def _better_through_onnx(spec: Mapping[str, Any], estimator: Any = None) -> bool:
    """A native reading that cannot be relied on to run: steps it cannot replay, numbers that do not match, a
    summary, or a network that was never compared with its module.

    The last is a PyTorch or Keras model the readers could not call on a table or a picture (it takes token
    ids, a series, several inputs), so its layers were listed in the order they were defined and nothing
    checked that this is what ``forward`` does.
    """
    if drawn_steps(spec) or spec.get("approximate") or spec.get("family") == "ensemble_summary":
        return True
    network = estimator is not None and (_is_torch_module(estimator) or _is_keras_model(estimator))
    return bool(network and spec.get("family") == "network" and spec.get("check") is None)


def _names_fit(estimator: Any, feature_names: Optional[Sequence[str]]) -> None:
    """The two mistakes with names a conversion would hide: the wrong number of them, and another order."""
    if feature_names is None or _is_torch_module(estimator) or _is_keras_model(estimator):
        return
    names = [str(name) for name in feature_names]
    width = _input_width(estimator)
    if width is not None and width != len(names):
        raise StructureError(
            f"This estimator reads {width} features, got {len(names)} names.",
            code="invalid_structure",
            param="feature_names",
        )
    fitted = _names_it_was_fitted_on(estimator)
    if fitted is not None:
        order = [str(name) for name in list(fitted)]
        if any(name in order and order.index(name) != at for at, name in enumerate(names)):
            raise StructureError(
                f"feature_names is in a different order from the one this estimator was fitted on: {order}.",
                code="invalid_structure",
                param="feature_names",
            )


def _with_labels(spec: Dict[str, Any], labels: Optional[Sequence[Any]]) -> Dict[str, Any]:
    """Name a classifier's classes as the caller does. The names go with the positions of its output."""
    if not labels:
        return spec
    named = [str(label) for label in labels]
    known = spec.get("classes") or spec.get("labels") or (spec.get("outputs") or {}).get("labels")
    if known is not None and len(known) != len(named):
        raise StructureError(
            f"labels has {len(named)} names, and this model has {len(known)} classes.",
            code="invalid_structure",
            param="labels",
        )
    spec["outputs"] = {**dict(spec.get("outputs") or {}), "labels": named}
    if isinstance(spec.get("labels"), list):
        spec["labels"] = named
    return spec


def _extract_raw(
    estimator: Any,
    feature_names: Optional[Sequence[str]],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
    check_rows: Any = None,
) -> Dict[str, Any]:
    """The spec with tensors still as numpy arrays (see :func:`finalize_spec`), checked against the estimator."""
    spec = _read_estimator(estimator, feature_names, task, framework, input_shape, preprocess)
    _keep_layers_apart_from_features(spec)
    spec["metadata"] = {**extraction_metadata(estimator, spec), **dict(spec.get("metadata") or {})}
    return _checked(spec, estimator, check_rows)


#: Where a framework keeps its version, by the name :func:`detect_framework` gives it.
_FRAMEWORK_MODULES = {
    "sklearn": "sklearn",
    "pytorch": "torch",
    "keras": "keras",
    "tensorflow": "tensorflow",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "flax": "flax",
    "jax": "jax",
}


def extraction_metadata(estimator: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    """What a reader wants to know about where a spec came from: the class, the framework and its version,
    the Python, this client's version and when. Plain JSON; the API keeps it on the structure document."""
    from .client import __version__

    found: Dict[str, Any] = {
        "extracted_with": f"kaimei-python-client {__version__}",
        "extracted_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "python": platform.python_version(),
    }
    cls = type(estimator)
    found["model_class"] = f"{cls.__module__}.{cls.__qualname__}" if cls.__module__ != "builtins" else cls.__qualname__
    framework = str(spec.get("framework") or detect_framework(estimator) or "")
    module_name = _FRAMEWORK_MODULES.get(framework)
    if module_name:
        try:
            version = getattr(__import__(module_name), "__version__", None)
        except Exception:  # noqa: BLE001 - an importable-but-broken framework is not this function's problem
            version = None
        if version:
            found["framework_version"] = str(version)
    doc = (getattr(cls, "__doc__", None) or "").strip().splitlines()
    if doc and doc[0].strip() and cls.__module__ != "builtins":
        found["description"] = doc[0].strip()[:200]
    return found


def _keep_layers_apart_from_features(spec: Dict[str, Any]) -> None:
    """A layer and a feature are nodes of one graph, so they can't share a name, and a layer's matters less."""
    for member in spec.get("members") or []:
        _keep_layers_apart_from_features(member)
    names = {str(name) for name in spec.get("feature_names") or []}
    layers = spec.get("layers") or []
    taken = names | {str(layer.get("id")) for layer in layers}
    renamed: Dict[str, str] = {}
    for layer in layers:
        old = str(layer.get("id"))
        if old in names:
            at = 1
            while f"{old}_layer_{at}" in taken:
                at += 1
            renamed[old] = f"{old}_layer_{at}"
            taken.add(renamed[old])
            layer["id"] = renamed[old]
            layer.setdefault("label", old)
    if renamed:
        for layer in layers:
            if layer.get("inputs"):
                layer["inputs"] = [_renamed_source(str(source), renamed) for source in layer["inputs"]]


def _renamed_source(source: str, renamed: Mapping[str, str]) -> str:
    # A fused activation's output is written ``layer__activation``.
    layer, joint, rest = source.partition("__")
    return f"{renamed.get(layer, layer)}{joint}{rest}"


def _names_it_was_fitted_on(estimator: Any) -> Optional[Sequence[str]]:
    """Every library keeps these somewhere different, and what one makes up for a bare array isn't a name."""
    found: Optional[List[Any]] = None
    for attribute in ("feature_names_in_", "feature_names_", "feature_names"):
        fitted = getattr(estimator, attribute, None)
        if fitted is not None and not callable(fitted) and len(fitted):
            found = list(fitted)
            break
    if found is None:
        reader = getattr(estimator, "feature_name", None)  # A LightGBM Booster
        if callable(reader):
            try:
                found = list(reader())
            except Exception:
                return None
    if not found:
        return None
    named = [str(name) for name in found]
    made_up = ([str(at) for at in range(len(named))], [f"Column_{at}" for at in range(len(named))])
    return None if named in made_up else found


def _checked(spec: Dict[str, Any], estimator: Any, check_rows: Any = None) -> Dict[str, Any]:
    """Only a spec that gives the estimator's own numbers may run. Otherwise it is drawn, not run."""
    spec["reader"] = READER
    if _is_nnx_module(estimator):
        # Drawn whatever it holds: what an NNX module does between its layers is code, not attributes (nnx_reader).
        spec["approximate"] = True
        return spec
    names = [str(name) for name in spec.get("feature_names") or []]
    own = rows_to_check(check_rows, names)
    if _is_keras_model(estimator) or _is_torch_module(estimator):
        shape = image_shape_of(spec)
        if shape is not None:
            if not spec.get("approximate"):
                _attach(spec, image_check(estimator, shape, _preprocess_of(spec)))
            return spec
        groups = [None, *far_rows(names), *([own] if own is not None else [])] if names else [None]
        if not spec.get("approximate") and any(network_differs(spec, estimator, names, rows) for rows in groups):
            spec["approximate"] = True
            spec["summary"] = str(spec.get("summary") or "") + " This reading doesn't give the model's own outputs, so it is drawn, not run."
        if not spec.get("approximate"):
            _attach(spec, upload_check(spec, estimator, names, own))
        return spec
    if several_outputs(spec, names):
        spec["approximate"] = True
        spec["summary"] = str(spec.get("summary") or "") + " It has several outputs and a prediction reports one, so it is drawn, not run."
    elif changes_how_it_predicts(estimator):
        spec["approximate"] = True
        spec["summary"] = str(spec.get("summary") or "") + " Its class changes how it predicts, which its learned numbers can't show, so it is drawn, not run."
    elif any(
        verify(spec, estimator, names, rows) is False
        for rows in ([None, *far_rows(names), *([own] if own is not None else [])] if names else [None])
    ):
        spec["approximate"] = True
        spec["summary"] = str(spec.get("summary") or "") + " This reading wasn't shown to match its output, so it is drawn, not run."
    elif handles_missing(spec, estimator, names):
        spec["missing_values"] = True
    if not spec.get("approximate"):
        _attach(spec, upload_check(spec, estimator, names, own))
        _its_class_is_the_models(spec, estimator, names)
    return spec


def _its_class_is_the_models(spec: Dict[str, Any], estimator: Any, names: Sequence[str]) -> None:
    """A classifier's reading is the model only if the class Kaimei reports for a row is the one ``predict`` gives it.

    ``verify`` compares the two where it compares the scores. This asks once more of every row the check holds, by
    the rule the API reports a class with (``graphs.reported_class``: an even split is the first class), and a
    reading whose class differs on any of them is drawn, not run, with a summary that says on how many. A bare
    booster's ``predict`` gives probabilities, not a class, so there is nothing of its own to compare.
    """
    if "check" not in spec or "Booster" in _classes_of(estimator) or not callable(_safe_attr(estimator, "predict")):
        return
    from . import graphs

    try:
        rows = np.array(
            [[np.nan if value is None else float(value) for value in row] for row in spec["check"].get("rows") or []],
            dtype=float,
        )
        if rows.ndim != 2 or not rows.shape[0]:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            answers = np.asarray(estimator.predict(_frame_for(estimator, rows, names)))
    except Exception:  # noqa: BLE001 - a model whose predict cannot be asked here says nothing either way
        return
    if answers.shape[0] != rows.shape[0]:
        return
    differ, count = graphs.classes_differ(spec, list(answers))
    if differ:
        graphs.not_its_class(spec, differ, count)


def _attach(spec: Dict[str, Any], check: Optional[Dict[str, Any]]) -> None:
    if check is not None:
        spec["check"] = check


def _preprocess_of(spec: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The normalization baked into an image model's graph, which its own module doesn't apply."""
    for layer in spec.get("layers") or []:
        if str(layer.get("id")) == "preprocess":
            return layer
    return None


def _read_member(member: Any, names: List[str], task: Optional[str], framework: Optional[str]) -> Dict[str, Any]:
    return _read_estimator(member, names, task, framework)


def _read_estimator(
    estimator: Any,
    feature_names: Optional[Sequence[str]],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    _require_numpy()
    candidates = list(_iter_estimators(estimator))
    names: List[str]
    if feature_names is not None:
        names = [str(name) for name in feature_names]
        width = _input_width(estimator)
        if width is not None and width != len(names):
            raise StructureError(
                f"This estimator reads {width} features, got {len(names)} names.",
                code="invalid_structure",
                param="feature_names",
            )
        fitted = _names_it_was_fitted_on(estimator)
        if fitted is not None:
            order = [str(name) for name in list(fitted)]
            if any(name in order and order.index(name) != at for at, name in enumerate(names)):
                # Each number would be read as a different feature, and nothing about the model looks wrong.
                raise StructureError(
                    f"feature_names is in a different order from the one this estimator was fitted on: {order}.",
                    code="invalid_structure",
                    param="feature_names",
                )
    else:
        inferred: Optional[List[str]] = None
        for candidate in _iter_estimators(estimator, parts=True):
            try:
                inferred = _infer_names(candidate)
                break
            except StructureError:
                continue
        if inferred is None:
            if any(_is_keras_model(item) or _is_torch_module(item) or _is_nnx_module(item) for item in candidates):
                inferred = []
            else:
                raise StructureError(
                    "Pass feature_names; this estimator does not say how many inputs it has.",
                    code="invalid_structure",
                    param="feature_names",
                )
        names = inferred
    best: Optional[Dict[str, Any]] = None
    best_rank = -1
    best_source: Any = estimator
    for candidate in candidates:
        spec = _direct_spec(candidate, names, task, framework, input_shape, preprocess)
        if spec is None:
            continue
        rank = 2 if spec.get("family") in _EXACT_FAMILIES else 1
        if rank > best_rank:
            best = spec
            best_rank = rank
            best_source = candidate
        if best_rank >= 2:
            break
    if best is None:
        raise StructureError(
            "Cannot read this estimator. Supported shapes: linear coefficients, MLP coefs_, "
            "any tree model (scikit-learn, XGBoost, LightGBM, CatBoost), a vote, stack, bag or "
            "calibration of models, a scaler pipeline around those, a Keras / TensorFlow model, "
            "a torch.nn module, or an estimator with feature_importances_. "
            "Wrappers around any of those are also accepted, unless they change the prediction: "
            "voting, stacking, calibration and target transforms aren't read as their parts. "
            "Those need a remote scoring URL or pre-computed attributions.",
            code="unsupported_estimator",
        )
    if framework is None:
        extracted = detect_framework(best_source)
        if extracted != "custom":
            best["framework"] = extracted
        else:
            outer = detect_framework(estimator)
            if outer != "custom":
                best["framework"] = outer
    return best


def _direct_spec(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Convert ``estimator`` if it already has a known fitted shape. No unwrapping."""
    if _is_nnx_module(estimator):
        from .nnx_reader import nnx_to_spec

        return nnx_to_spec(estimator, names, task, framework, input_shape, preprocess)
    if _is_pipeline(estimator):
        return _pipeline_to_spec(estimator, names, task, framework)
    if hasattr(estimator, "coefs_") and hasattr(estimator, "intercepts_"):
        return _mlp_to_spec(estimator, names, task, framework)
    try:
        combined = ensemble_spec(estimator, names, task, framework, _read_member)
        if combined is not None:
            return combined
    except Unreadable:
        pass
    except StructureError as exc:
        if exc.code != "unsupported_estimator":
            raise
    if hasattr(estimator, "estimators_"):
        try:
            return _forest_to_spec(estimator, names, task, framework)
        except StructureError as exc:
            if exc.code != "unsupported_estimator":
                raise
    if hasattr(estimator, "tree_"):
        if int(estimator.tree_.node_count) > FLAT_TREE_NODES:
            try:
                return flat_tree_spec(estimator, names, task, framework)
            except Unreadable as exc:
                raise StructureError(str(exc), code="unsupported_estimator") from exc
        return _tree_to_spec(estimator, names, task, framework)
    if hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
        return _linear_to_spec(estimator, names, task, framework)
    if _is_keras_model(estimator):
        try:
            return _keras_to_spec(estimator, names, task, framework, input_shape, preprocess)
        except StructureError as exc:
            if exc.code != "unsupported_estimator":
                raise
            return None
    if _is_torch_module(estimator):
        try:
            return _torch_to_spec(estimator, names, task, framework, input_shape, preprocess)
        except StructureError as exc:
            if exc.code != "unsupported_estimator":
                raise
            return None
    if hasattr(estimator, "feature_importances_"):
        return _importance_to_spec(estimator, names, task, framework)
    return None


def _iter_estimators(root: Any, parts: bool = False) -> List[Any]:
    """Breadth-first walk of conventional wrapper attributes and fitted children.

    Only what predicts as ``root`` does is walked, unless ``parts`` also asks for ensemble members.
    """
    found: List[Any] = []
    queue: List[tuple] = [(root, 0)]
    seen = {id(root)}
    while queue and len(found) < _MAX_UNWRAP:
        current, depth = queue.pop(0)
        found.append(current)
        if depth >= _MAX_UNWRAP_DEPTH:
            continue
        for child in _child_estimators(current, parts):
            marker = id(child)
            if marker in seen:
                continue
            seen.add(marker)
            queue.append((child, depth + 1))
    return found


def _child_estimators(estimator: Any, parts: bool = False) -> List[Any]:
    children: List[Any] = []
    seen: set = set()

    def _add(value: Any) -> None:
        if not parts and isinstance(value, (list, tuple, dict)):
            return
        for item in _expand_estimator(value):
            marker = id(item)
            if marker in seen or item is estimator:
                continue
            seen.add(marker)
            children.append(item)

    if not parts and str(type(estimator).__module__).startswith("sklearn."):
        # sklearn's meta-estimators calibrate, transform or select around the estimator they hold,
        # so it predicts differently from them. A search's best estimator and these two don't.
        delegates = type(estimator).__name__ in {"RANSACRegressor", "SelfTrainingClassifier"}
        _add(_safe_attr(estimator, "estimator_" if delegates else "best_estimator_"))
        return children
    for name in _WRAPPER_ATTRS:
        if name in _SKIP_UNWRAP_ATTRS or (not parts and name in _PART_ATTRS):
            continue
        _add(_safe_attr(estimator, name))
    values = getattr(estimator, "__dict__", None)
    if isinstance(values, dict):
        for name, value in values.items():
            if name in _SKIP_UNWRAP_ATTRS or name in _WRAPPER_ATTRS:
                continue
            if name.startswith("__"):
                continue
            if name.endswith("_") or name in {"model", "module", "network", "net", "estimator"}:
                _add(value)
    return children


def _expand_estimator(value: Any) -> List[Any]:
    if value is None or value is True or value is False:
        return []
    if isinstance(value, dict):
        return [item for item in value.values() if _is_estimator_candidate(item)]
    if isinstance(value, (list, tuple)):
        out: List[Any] = []
        for item in value:
            if isinstance(item, (list, tuple)) and item:
                item = item[-1] if _is_estimator_candidate(item[-1]) else item[0]
            if _is_estimator_candidate(item):
                out.append(item)
        return out
    return [value] if _is_estimator_candidate(value) else []


def _is_estimator_candidate(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, bytearray, int, float, complex, bool, type)):
        return False
    module = str(getattr(type(obj), "__module__", "") or "")
    if module in {"builtins", "numpy", "pandas"} or module.startswith(("numpy.", "pandas.")):
        return False
    if np is not None and isinstance(obj, np.ndarray):
        return False
    return (
        _has_known_shape(obj)
        or any(_safe_attr(obj, name) is not None and name not in _SKIP_UNWRAP_ATTRS for name in _WRAPPER_ATTRS)
        or hasattr(obj, "predict")
        or _is_keras_model(obj)
        or _is_torch_module(obj)
        or _is_pipeline(obj)
    )


def _has_known_shape(obj: Any) -> bool:
    return (
        (hasattr(obj, "coefs_") and hasattr(obj, "intercepts_"))
        or hasattr(obj, "estimators_")
        or hasattr(obj, "tree_")
        or (hasattr(obj, "coef_") and hasattr(obj, "intercept_"))
        or hasattr(obj, "feature_importances_")
        or _is_keras_model(obj)
        or _is_torch_module(obj)
        or _is_nnx_module(obj)
        or _is_pipeline(obj)
    )


def _safe_attr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return None


def _input_width(estimator: Any) -> Optional[int]:
    """How many features the fitted estimator says it reads, when it says."""
    for name in ("n_features_in_", "num_feature", "num_features"):
        try:
            value = getattr(estimator, name, None)
            value = value() if callable(value) else value
        except Exception:
            continue
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
    return None


def _infer_names(estimator: Any) -> List[str]:
    existing = _names_it_was_fitted_on(estimator)
    if existing is not None:
        return [str(name) for name in list(existing)]
    width = _input_width(estimator)
    if width is None and hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        width = int(coef.shape[-1])
    if width is None and hasattr(estimator, "coefs_"):
        width = int(np.asarray(estimator.coefs_[0]).shape[0])
    if width is None:
        raise StructureError(
            "Pass feature_names; this estimator does not say how many inputs it has.",
            code="invalid_structure",
            param="feature_names",
        )
    return [f"x{i}" for i in range(int(width))]


def _is_pipeline(estimator: Any) -> bool:
    steps = getattr(estimator, "steps", None)
    return isinstance(steps, (list, tuple)) and bool(steps)


def _linear_to_spec(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str]
) -> Dict[str, Any]:
    weight = np.asarray(estimator.coef_, dtype=float)
    if weight.ndim == 1:
        weight = weight.reshape(1, -1)
    bias = np.asarray(estimator.intercept_, dtype=float).ravel()
    classes = _classes(estimator)
    resolved_task, activation, labels = _supervised_head(classes, task, weight.shape[0])
    if weight.shape[1] != len(names):
        raise StructureError(
            f"coef_ expects {weight.shape[1]} features, got {len(names)} names.",
            code="invalid_structure",
            param="feature_names",
        )
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "sklearn",
        "architecture": "linear",
        "task": resolved_task,
        "feature_names": names,
        "summary": "Linear layer read from coef_ and intercept_.",
        "layers": [
            {"id": "input", "type": "input", "names": names},
            {
                "id": "linear",
                "type": "dense",
                "units": int(weight.shape[0]),
                "activation": activation,
                "weight": weight,
                "bias": bias,
                "label": "Linear",
                "output_labels": labels,
            },
        ],
    }
    if labels:
        spec["labels"] = labels
        spec["outputs"] = {"labels": labels}
    if classes is not None and not callable(_safe_attr(estimator, "predict_proba")):
        # Scores this model only separates with. It has no probabilities for them to match.
        spec["uncalibrated"] = True
    return spec


def _mlp_to_spec(estimator: Any, names: List[str], task: Optional[str], framework: Optional[str]) -> Dict[str, Any]:
    coefs = [np.asarray(weight, dtype=float) for weight in estimator.coefs_]
    intercepts = [np.asarray(bias, dtype=float).ravel() for bias in estimator.intercepts_]
    if coefs[0].shape[0] != len(names):
        raise StructureError(
            f"First MLP layer expects {coefs[0].shape[0]} features, got {len(names)} names.",
            code="invalid_structure",
            param="feature_names",
        )
    hidden_name = str(getattr(estimator, "activation", "relu"))
    hidden = _MLP_ACTIVATIONS.get(hidden_name, hidden_name)
    output_activation = _OUT_ACTIVATIONS.get(str(getattr(estimator, "out_activation_", "identity")))
    classes = _classes(estimator)
    resolved = task
    if classes is not None and resolved is None:
        resolved = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    resolved = resolved or "regression"
    layers: List[Dict[str, Any]] = [{"id": "input", "type": "input", "names": names}]
    for index, (weight_in, bias) in enumerate(zip(coefs, intercepts)):
        weight = weight_in.T  # sklearn stores (in, out)
        last = index == len(coefs) - 1
        activation = output_activation if last else hidden
        layer: Dict[str, Any] = {
            "id": f"dense_{index + 1}",
            "type": "dense",
            "units": int(weight.shape[0]),
            "weight": weight,
            "bias": bias,
            "label": "Output" if last else f"Hidden {index + 1}",
        }
        if activation:
            layer["activation"] = activation
        if last and classes is not None:
            layer["output_labels"] = classes
        layers.append(layer)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "sklearn",
        "architecture": "mlp",
        "task": resolved,
        "feature_names": names,
        "summary": "Multilayer perceptron read from coefs_ and intercepts_.",
        "layers": layers,
    }
    if classes is not None:
        spec["labels"] = classes
        spec["outputs"] = {"labels": classes}
    return spec


def _tree_to_spec(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str], *, id_prefix: str = "n"
) -> Dict[str, Any]:
    tree = estimator.tree_
    classes = _classes(estimator)
    resolved = task
    if classes is not None and resolved is None:
        resolved = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    resolved = resolved or "regression"
    nodes = []
    for index in range(int(tree.node_count)):
        feature = int(tree.feature[index])
        left = int(tree.children_left[index])
        right = int(tree.children_right[index])
        leaf = feature < 0 or left < 0
        raw = np.asarray(tree.value[index], dtype=float)
        while raw.ndim > 1:
            raw = raw[0]
        raw = np.asarray(raw, dtype=float).ravel()
        if classes is not None:
            total = float(raw.sum())
            output = (raw / total).tolist() if total else [1.0 / max(raw.size, 1)] * int(raw.size)
        else:
            output = [float(raw.reshape(-1)[0])]
        node: Dict[str, Any] = {"id": f"{id_prefix}{index}", "leaf": leaf, "output": output}
        if not leaf:
            node["feature"] = feature
            node["threshold"] = max(-NO_LIMIT, min(NO_LIMIT, float(tree.threshold[index])))
            if getattr(tree, "missing_go_to_left", None) is not None:
                node["missing_left"] = bool(tree.missing_go_to_left[index])
            node["left"] = f"{id_prefix}{left}"
            node["right"] = f"{id_prefix}{right}"
        nodes.append(node)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "tree",
        "framework": framework or "sklearn",
        "architecture": "tree",
        "task": resolved,
        "feature_names": names,
        "root": f"{id_prefix}0",
        "nodes": nodes,
        "summary": f"Decision tree with {len(nodes)} nodes, read from tree_.",
        "float32": True,
    }
    if classes is not None:
        spec["classes"] = classes
        spec["outputs"] = {"labels": classes}
    return spec


def _averages_its_trees(estimator: Any, width: int) -> bool:
    """Whether the estimator predicts the plain mean of its members, which is how a forest spec runs."""
    classes = {cls.__name__ for cls in type(estimator).__mro__}
    if classes & {"ForestClassifier", "ForestRegressor"}:
        return True
    if classes & {"BaggingClassifier", "BaggingRegressor"}:
        # Each member sees its own columns, which line up with the inputs only when all are kept in order.
        columns = _safe_attr(estimator, "estimators_features_")
        return columns is not None and all(np.array_equal(item, np.arange(width)) for item in columns)
    if classes & {"VotingClassifier", "VotingRegressor"}:
        return _safe_attr(estimator, "weights") is None and getattr(estimator, "voting", "soft") == "soft"
    if classes & {"BaseEnsemble", "_BaseHeterogeneousEnsemble"}:
        return False
    return not str(type(estimator).__module__).startswith("sklearn.")


def _forest_to_spec(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str]
) -> Dict[str, Any]:
    if not _averages_its_trees(estimator, len(names)):
        raise StructureError("This ensemble is not a plain average of its members.", code="unsupported_estimator")
    members = []
    for member in estimator.estimators_:
        if hasattr(member, "tree_"):
            members.append(member)
        elif isinstance(member, (list, tuple)) and member and hasattr(member[0], "tree_"):
            members.append(member[0])
        else:
            raise StructureError("Forest member is not a decision tree.", code="unsupported_estimator")
    total = sum(int(member.tree_.node_count) for member in members)
    classes = _classes(estimator)
    resolved = task
    if classes is not None and resolved is None:
        resolved = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    resolved = resolved or "regression"
    if len(members) <= INLINE_TREES and total <= INLINE_NODES:
        trees = []
        for index, member in enumerate(members):
            spec = _tree_to_spec(member, names, resolved, framework, id_prefix=f"t{index}_")
            trees.append({"root": spec["root"], "nodes": spec["nodes"]})
        return {
            "format": "kaimei.structure.v1",
            "family": "ensemble",
            "framework": framework or "sklearn",
            "architecture": "ensemble",
            "task": resolved,
            "feature_names": names,
            "classes": classes,
            "outputs": {"labels": classes} if classes else None,
            "trees": trees,
            "summary": f"Forest of {len(members)} trees.",
            "float32": True,
        }
    try:
        return flat_forest_spec(estimator, members, names, task, framework)
    except Unreadable as exc:
        raise StructureError(str(exc), code="unsupported_estimator") from exc


def _flat_steps(steps: List[Any]) -> List[Any]:
    """A pipeline's steps, with any pipeline among them opened up."""
    flat: List[Any] = []
    for name, step in steps:
        inner = getattr(step, "steps", None)
        flat.extend(_flat_steps(list(inner)) if inner else [(name, step)])
    return flat


def _pipeline_to_spec(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str]
) -> Dict[str, Any]:
    steps = list(estimator.steps)
    if len(steps) < 2:
        return _read_estimator(steps[-1][1], names, task, framework)
    *preprocessors, final = steps
    preprocessors = _flat_steps(preprocessors)
    center = None
    scale = None
    scalers: List[Any] = []
    imputed: Any = None
    for step_name, step in preprocessors:
        if step is None or step == "passthrough":
            continue
        if type(step).__name__ == "SimpleImputer":
            if getattr(step, "add_indicator", False):
                raise StructureError(f"Pipeline step '{step_name}' adds columns.", code="unsupported_estimator", param="steps")
            marker = getattr(step, "missing_values", float("nan"))
            if not (isinstance(marker, float) and marker != marker):
                # Then real numbers get replaced, which a reading without the imputer would get wrong.
                raise StructureError(
                    f"Pipeline step '{step_name}' replaces the value {marker!r}, which can't be read as part of the model.",
                    code="unsupported_estimator",
                    param="steps",
                )
            if imputed is None:
                # In the units of what comes in, undoing any scaler before it.
                fills = np.asarray(getattr(step, "statistics_", []), dtype=float)
                if fills.size != len(names) or np.isnan(fills).any():
                    raise StructureError(f"Pipeline step '{step_name}' drops columns.", code="unsupported_estimator", param="steps")
                imputed = fills if center is None or scale is None else center + scale * fills
            continue
        found = _scaler_arrays(step)
        if found is None:
            raise StructureError(
                f"Pipeline step '{step_name}' is not a supported scaler.",
                code="unsupported_estimator",
                param="steps",
            )
        # Two in a row fold into one: (x - a) / b, then (that - c) / d.
        center, scale = found if center is None or scale is None else (center + scale * found[0], scale * found[1])
        scalers.append(step)
    final_estimator = final[1]
    spec = _read_estimator(final_estimator, names, task, framework)
    if center is not None and scale is not None and spec.get("baselines"):
        # An imputer further in fills in that pipeline's units, and what comes in is in these.
        spec["baselines"] = {
            name: float(center[names.index(name)] + scale[names.index(name)] * value)
            for name, value in spec["baselines"].items()
        }
    if imputed is not None:
        # A missing value takes what the imputer fills in, which is what a feature's baseline does with a null.
        spec["missing_values"] = False
        spec["baselines"] = {name: float(value) for name, value in zip(names, imputed)}
    if center is None or scale is None:
        return spec
    return _apply_scaler(spec, names, center, scale, through_scalers(scalers, len(names)))


def _apply_scaler(spec: Dict[str, Any], names: List[str], center: Any, scale: Any, scaled: Any) -> Dict[str, Any]:
    """The same model reading unscaled inputs: folded into splits, or as a first layer."""
    family = spec.get("family")
    own = [str(name) for name in spec.get("feature_names") or names]
    picks = [names.index(name) for name in own if name in names]
    if len(picks) != len(own):
        raise StructureError("A pipeline's scaler doesn't line up with its model's inputs.", code="invalid_structure")
    center = np.asarray(center, dtype=float)[picks]
    scale = np.asarray(scale, dtype=float)[picks]

    def own_scaled(column: int, values: Any) -> Any:
        return scaled(picks[column], values)

    if family == "ensemble_summary":
        return spec  # Importances belong to the input columns, which a scaler doesn't reorder.
    if family == "tree":
        _fold_scaler(spec["nodes"], center, scale, own_scaled, bool(spec.get("float32")))
        spec["float32"] = False
        spec["summary"] = "Standardizer folded into the split thresholds, so the tree reads raw features."
        return spec
    if family == "ensemble" and spec.get("trees"):
        for tree in spec["trees"]:
            _fold_scaler(tree["nodes"], center, scale, own_scaled, bool(spec.get("float32")))
        spec["float32"] = False
        count = len(spec["trees"])
        spec["summary"] = f"Standardizer folded into the split thresholds, so all {count} trees read raw features."
        return spec
    if family == "ensemble" and spec.get("forest") is not None:
        forest = dict(spec["forest"])
        feature = np.asarray(forest["feature"], dtype=np.int64)
        threshold = np.asarray(forest["threshold"], dtype=float).copy()
        split = feature >= 0
        # A threshold standing in for infinity stays where it is: it separates missing values, not numbers.
        real = split & (np.abs(threshold) < NO_LIMIT)
        threshold[real] = moved_thresholds(
            feature[real],
            threshold[real],
            center,
            scale,
            own_scaled,
            single=bool(forest.get("float32")),
            strict=bool(forest.get("strict")),
        )
        forest["threshold"] = threshold
        forest["float32"] = False
        spec["forest"] = forest
        if forest.get("missing_value") is not None:
            # A row holds the library's marker only once it's scaled, so no one number coming in stands for it.
            spec["approximate"] = True
            spec["summary"] = (
                str(spec.get("summary") or "")
                + " Its marker for a missing value can't be read past the scaler, so it is drawn, not run."
            )
        return spec
    if family == "composite":
        combine = spec.get("combine") or {}
        final = combine.get("final")
        members = list(spec["members"])
        for index, member in enumerate(members):
            if index != final:
                members[index] = _apply_scaler(member, own, center, scale, own_scaled)
        if combine.get("passthrough") and final is not None:
            members[final] = _scale_what_passes_through(members[final], combine, own, center, scale, own_scaled)
        spec["members"] = members
        return spec
    if family not in {None, "network"}:
        raise StructureError(
            "A scaler can precede a linear model, an MLP, a tree or a forest.",
            code="unsupported_estimator",
        )
    layers = list(spec["layers"])
    taken = {str(layer.get("id")) for layer in layers}
    scaler_id = next(
        candidate
        for candidate in ("standardize", *(f"standardize_{at}" for at in range(2, len(taken) + 3)))
        if candidate not in taken
    )
    scaler_layer = {
        "id": scaler_id,
        "type": "standardize",
        "center": center,
        "scale": scale,
        "label": "Standardize",
    }
    # Insert after the input layer.
    insert_at = 1 if layers and layers[0].get("type") == "input" else 0
    layers.insert(insert_at, scaler_layer)
    spec["layers"] = layers
    spec["summary"] = "Pipeline: standardize, then the fitted estimator."
    return spec


def _scale_what_passes_through(
    final: Dict[str, Any], combine: Dict[str, Any], names: List[str], center: Any, scale: Any, scaled: Any
) -> Dict[str, Any]:
    """A stack's last model reads its members' outputs as they are, and the inputs it passes through scaled."""
    inputs = [str(name) for name in combine["final_inputs"]]
    passed = {str(name) for name in combine["passthrough"]}
    where = [names.index(name) if name in passed else -1 for name in inputs]

    def final_scaled(column: int, values: Any) -> Any:
        return scaled(where[column], values) if where[column] >= 0 else values

    return _apply_scaler(
        final,
        inputs,
        np.array([center[at] if at >= 0 else 0.0 for at in where]),
        np.array([scale[at] if at >= 0 else 1.0 for at in where]),
        final_scaled,
    )


def _scaler_arrays(step: Any) -> Optional[tuple]:
    if hasattr(step, "mean_") and hasattr(step, "scale_"):
        # with_mean=False still fits mean_ but never subtracts it; with_std=False leaves scale_ empty.
        fitted = step.mean_ if step.mean_ is not None else step.scale_
        width = int(np.size(fitted)) if fitted is not None else int(step.n_features_in_)
        keep_center = getattr(step, "with_mean", True) and step.mean_ is not None
        keep_scale = getattr(step, "with_std", True) and step.scale_ is not None
        return (
            np.asarray(step.mean_, dtype=float) if keep_center else np.zeros(width),
            np.asarray(step.scale_, dtype=float) if keep_scale else np.ones(width),
        )
    if hasattr(step, "center_") and hasattr(step, "scale_"):
        # RobustScaler: either step can be switched off, which leaves its attribute empty.
        width = int(np.size(step.center_ if step.center_ is not None else step.scale_))
        return (
            np.asarray(step.center_, dtype=float) if step.center_ is not None else np.zeros(width),
            np.asarray(step.scale_, dtype=float) if step.scale_ is not None else np.ones(width),
        )
    if hasattr(step, "max_abs_") and hasattr(step, "scale_"):
        scale = np.asarray(step.scale_, dtype=float)
        return np.zeros(scale.size), scale
    if hasattr(step, "data_min_") and hasattr(step, "data_max_"):
        if getattr(step, "clip", False):
            raise StructureError("A clipping MinMaxScaler can't be folded into the structure.", code="unsupported_estimator")
        feature_range = tuple(getattr(step, "feature_range", (0, 1)))
        if feature_range != (0, 1):
            # x * scale_ + min_, written as (x - center) / scale.
            factor = np.asarray(step.scale_, dtype=float)
            return -np.asarray(step.min_, dtype=float) / factor, 1.0 / factor
        low = np.asarray(step.data_min_, dtype=float)
        span = np.asarray(step.data_max_, dtype=float) - low
        return low, np.where(np.abs(span) < 10 * np.finfo(float).eps, 1.0, span)
    return None


def _fold_scaler(nodes: List[Dict[str, Any]], center: np.ndarray, scale: np.ndarray, scaled: Any, single: bool) -> None:
    splits = [node for node in nodes if not node.get("leaf") and abs(float(node["threshold"])) < NO_LIMIT]
    if not splits:
        return
    feature = [int(node["feature"]) for node in splits]
    threshold = [float(node["threshold"]) for node in splits]
    moved = moved_thresholds(feature, threshold, center, scale, scaled, single=single)
    for node, value in zip(splits, moved.tolist()):
        node["threshold"] = value


def _classes(estimator: Any) -> Optional[List[str]]:
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        return None
    # A CatBoost regressor has an empty classes_.
    return [str(label) for label in list(classes)] or None


def _supervised_head(classes: Optional[List[str]], task: Optional[str], n_rows: int) -> tuple:
    if classes is not None:
        if len(classes) == 2:
            return task or "binary_classification", "sigmoid", classes
        return task or "multiclass_classification", "softmax", classes
    if task == "binary_classification" and n_rows == 1:
        return task, "sigmoid", ["negative", "positive"]
    if task == "multiclass_classification":
        return task, "softmax", [f"class_{i}" for i in range(n_rows)]
    return task or "regression", None, None


#: Packages whose objects are PyTorch's own: a package whose name merely begins with "torch" is not one of them.
_TORCH_PACKAGES = ("torch", "torchvision", "torchaudio", "torchtext")


def _is_torch_module(estimator: Any) -> bool:
    package = str(estimator.__class__.__module__ or "").split(".")[0]
    return package in _TORCH_PACKAGES or hasattr(estimator, "named_parameters") and hasattr(estimator, "forward")


def _is_nnx_module(estimator: Any) -> bool:
    """A Flax NNX module, read by :mod:`kaimei.nnx_reader` (Flax is not imported to tell)."""
    from .nnx_reader import is_nnx_module

    return is_nnx_module(estimator)


class _Unsupported(Exception):
    """A layer or operation the structure spec cannot express exactly."""


_FUSED_TYPES = {"dense", "conv2d", "add", "batchnorm"}


def _out(layer: Dict[str, Any]) -> str:
    """The node that carries a layer's output: ``id__act`` when an activation is fused into it."""
    act = layer.get("activation")
    if act and layer.get("type") in _FUSED_TYPES and str(act).lower() not in ("linear", "identity", "none"):
        return f"{layer['id']}__{act}"
    return str(layer["id"])


_TORCH_ACTIVATIONS = {
    "ReLU": "relu",
    "ReLU6": "relu6",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "GELU": "gelu",
    "SiLU": "silu",
    "Softmax": "softmax",
    "LeakyReLU": "leaky_relu",
    "ELU": "elu",
    "Hardswish": "hardswish",
    "Hardsigmoid": "hardsigmoid",
}
_TORCH_FUNCTIONS = {
    "relu": "relu",
    "relu_": "relu",
    "relu6": "relu6",
    "sigmoid": "sigmoid",
    "sigmoid_": "sigmoid",
    "tanh": "tanh",
    "tanh_": "tanh",
    "gelu": "gelu",
    "silu": "silu",
    "silu_": "silu",
    "softmax": "softmax",
    "leaky_relu": "leaky_relu",
    "leaky_relu_": "leaky_relu",
    "elu": "elu",
    "elu_": "elu",
    "hardswish": "hardswish",
    "hardswish_": "hardswish",
    "hardsigmoid": "hardsigmoid",
    "hardsigmoid_": "hardsigmoid",
}
#: Calls that return their input unchanged at inference (casts and moves included: Kaimei runs in
#: float64 whatever the model's dtype, and its inputs are finite, so nan_to_num has nothing to do).
_TORCH_PASSTHROUGH = {
    "dropout",
    "dropout2d",
    "contiguous",
    "clone",
    "detach",
    "float",
    "double",
    "half",
    "bfloat16",
    "to",
    "type_as",
    "cpu",
    "cuda",
    "requires_grad_",
    "nan_to_num",
    "nan_to_num_",
    "alpha_dropout",
}
#: Calls that compute shapes or indices, never activations.
_TORCH_SHAPE_CALLS = {"size", "dim", "getattr", "numel"}
#: Arithmetic call names (operator, torch and Tensor-method spellings) → operation.
_ARITHMETIC = {
    "add": "add",
    "iadd": "add",
    "add_": "add",
    "radd": "add",
    "sub": "sub",
    "isub": "sub",
    "sub_": "sub",
    "mul": "mul",
    "imul": "mul",
    "mul_": "mul",
    "rmul": "mul",
    "truediv": "div",
    "itruediv": "div",
    "div": "div",
    "div_": "div",
}


def _arr(value: Any) -> Any:
    """A tensor or array as a float numpy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _two(value: Any) -> List[int]:
    if isinstance(value, (list, tuple)):
        items = [int(item) for item in value]
        return items * 2 if len(items) == 1 else items[:2]
    return [int(value), int(value)]


def _hwc(shape: Optional[Sequence[int]]) -> Optional[List[int]]:
    """A torch ``(C, H, W)`` / ``(F,)`` shape as Kaimei's ``[H, W, C]`` / ``[F]``."""
    if shape is None:
        return None
    dims = [int(dim) for dim in shape]
    if len(dims) == 3:
        return [dims[1], dims[2], dims[0]]
    return dims


def _torch_module_layers(name: str, module: Any, in_shape: Optional[Sequence[int]]) -> List[Dict[str, Any]]:
    """One leaf module as spec layers (``[]`` when it is the identity at inference).

    ``in_shape`` is the torch shape of the module's input without the batch axis, when known.
    Raises :class:`_Unsupported` for anything the spec cannot reproduce exactly.
    """
    cls = type(module).__name__
    base: Dict[str, Any] = {"id": _safe_id(name), "path": name, "label": name}
    rank = len(in_shape) if in_shape is not None else None
    if cls == "Linear":
        if rank is not None and rank != 1:
            raise _Unsupported(f"{cls} on a {rank + 1}-D tensor")
        weight = _arr(module.weight)
        bias = _arr(module.bias).ravel() if module.bias is not None else np.zeros(weight.shape[0])
        return [{**base, "type": "dense", "units": int(weight.shape[0]), "weight": weight, "bias": bias}]
    if cls == "Conv2d":
        if getattr(module, "padding_mode", "zeros") != "zeros":
            raise _Unsupported(f"Conv2d padding_mode='{module.padding_mode}'")
        weight = _arr(module.weight)
        padding = module.padding if isinstance(module.padding, str) else _two(module.padding)
        return [
            {
                **base,
                "type": "conv2d",
                "weight": weight,
                "bias": _arr(module.bias).ravel() if module.bias is not None else np.zeros(weight.shape[0]),
                "stride": _two(module.stride),
                "padding": padding,
                "dilation": _two(module.dilation),
                "groups": int(module.groups),
            }
        ]
    if cls in ("BatchNorm2d", "BatchNorm1d"):
        if module.running_mean is None or module.running_var is None:
            raise _Unsupported(f"{cls} without running statistics")
        if rank is not None and rank != (3 if cls == "BatchNorm2d" else 1):
            raise _Unsupported(f"{cls} on a {rank + 1}-D tensor")
        layer = {
            **base,
            "type": "batchnorm",
            "mean": _arr(module.running_mean),
            "var": _arr(module.running_var),
            "eps": float(module.eps),
        }
        if module.affine:
            layer["gamma"] = _arr(module.weight)
            layer["beta"] = _arr(module.bias)
        return [layer]
    if cls in ("MaxPool2d", "AvgPool2d"):
        if cls == "MaxPool2d" and _two(module.dilation) != [1, 1]:
            raise _Unsupported("MaxPool2d with dilation")
        if cls == "AvgPool2d" and getattr(module, "divisor_override", None):
            raise _Unsupported("AvgPool2d divisor_override")
        kernel = _two(module.kernel_size)
        layer = {
            **base,
            "type": "maxpool" if cls == "MaxPool2d" else "avgpool",
            "kernel": kernel,
            "stride": _two(module.stride) if module.stride is not None else kernel,
            "padding": _two(module.padding),
            "ceil_mode": bool(module.ceil_mode),
        }
        if cls == "AvgPool2d":
            layer["count_include_pad"] = bool(module.count_include_pad)
        return [layer]
    if cls in ("AdaptiveAvgPool2d", "AdaptiveMaxPool2d"):
        return [
            {
                **base,
                "type": "adaptive_avgpool" if cls == "AdaptiveAvgPool2d" else "adaptive_maxpool",
                "output_size": _adaptive_size(module.output_size, in_shape),
            }
        ]
    if cls == "Flatten":
        if int(module.start_dim) != 1 or int(module.end_dim) != -1:
            raise _Unsupported("Flatten that keeps more than the batch axis")
        if rank == 3:
            return [{**base, "type": "flatten", "order": "chw"}]
        return []
    if cls in _TORCH_ACTIVATIONS:
        act = _TORCH_ACTIVATIONS[cls]
        if cls == "GELU" and getattr(module, "approximate", "none") != "tanh":
            raise _Unsupported("GELU in its exact form")  # Kaimei runs the tanh form, too close for a check to tell.
        if cls == "Softmax" and (rank not in (None, 1) or getattr(module, "dim", -1) not in (None, 1, -1)):
            raise _Unsupported("Softmax over a spatial tensor")
        layer = {**base, "type": "activation", "activation": act}
        if cls == "LeakyReLU":
            layer["alpha"] = float(module.negative_slope)
        if cls == "ELU":
            layer["alpha"] = float(module.alpha)
        return [layer]
    if cls in ("Dropout", "Dropout2d", "AlphaDropout"):
        return [{**base, "type": "dropout", "rate": float(getattr(module, "p", 0.0))}]
    if cls == "Identity":
        return []
    if cls == "ZeroPad2d":
        left, right, top, bottom = (int(item) for item in module.padding)
        return [{**base, "type": "pad2d", "padding": [top, bottom, left, right]}]
    if cls == "LayerNorm":
        if rank not in (None, 1):
            raise _Unsupported("LayerNorm over a spatial tensor")
        layer = {**base, "type": "layernorm", "eps": float(module.eps)}
        if module.elementwise_affine:
            layer["gamma"] = _arr(module.weight)
            layer["beta"] = _arr(module.bias)
        return [layer]
    if cls == "Embedding":
        return [{**base, "type": "embedding", "weight": _arr(module.weight)}]
    raise _Unsupported(cls)


def _adaptive_size(output_size: Any, in_shape: Optional[Sequence[int]]) -> List[int]:
    sizes = list(output_size) if isinstance(output_size, (list, tuple)) else [output_size, output_size]
    if len(sizes) == 1:
        sizes = sizes * 2
    resolved = []
    for axis, size in enumerate(sizes[:2]):
        if size is None:
            if in_shape is None or len(in_shape) != 3:
                raise _Unsupported("adaptive pooling with an open output size")
            size = in_shape[1 + axis]
        resolved.append(int(size))
    return resolved


def _torch_image_shape(estimator: Any, input_shape: Optional[Sequence[int]]) -> Optional[List[int]]:
    """``(C, H, W)`` for a convolutional module, ``None`` for a vector model."""
    if input_shape is not None:
        dims = [int(dim) for dim in input_shape]
        if len(dims) == 4:
            dims = dims[1:]
        if len(dims) == 3:
            return dims
        if len(dims) == 1:
            return None
        raise StructureError(
            "input_shape must be (channels, height, width) for a PyTorch image model.",
            code="invalid_structure",
            param="input_shape",
        )
    for _name, module in estimator.named_modules():
        if type(module).__name__ in ("Conv2d", "BatchNorm2d", "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d"):
            raise StructureError(
                "This PyTorch model is convolutional. Pass input_shape=(channels, height, width) so Kaimei "
                "knows the image size, e.g. input_shape=(3, 224, 224).",
                code="invalid_structure",
                param="input_shape",
            )
    return None


def _torch_to_spec(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise StructureError("torch is not installed.", code="unsupported_estimator") from exc
    from .graphs import restore_modes, training_modes

    # The readers run the module in eval mode. Each part gets its own flag back after: a frozen backbone stays
    # frozen, and a part that was training trains on.
    modes = training_modes(estimator) if callable(getattr(estimator, "modules", None)) else []
    try:
        return _read_torch_module(estimator, names, task, framework, input_shape, preprocess, torch)
    finally:
        restore_modes(modes)


def _torch_zeros(module: Any, torch: Any, *shape: int) -> Any:
    """An all-zero example for ``module``, made on the device and in the float type it computes in, so a model on a
    GPU (a checkpoint taken mid-training) or in half precision is read as it runs."""
    from . import graphs

    device, floats = graphs._placement(module, torch)
    return torch.zeros(*shape, device=device, dtype=floats)


def _read_torch_module(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]],
    preprocess: Optional[Mapping[str, Any]],
    torch: Any,
) -> Dict[str, Any]:
    image = _torch_image_shape(estimator, input_shape)
    if image is not None:
        return _torch_image_spec(estimator, names, task, framework, image, preprocess, torch)
    if not names and _GUESS_FLAT_WIDTH.get():
        width = _torch_flat_width(estimator, input_shape, torch)
        if width:
            names = [f"x{i}" for i in range(width)]
    traced = _torch_traced_tabular(estimator, names, task, framework, torch)
    if traced is not None:
        return traced
    leaves = [
        (name, module)
        for name, module in estimator.named_modules()
        if module is not estimator and not list(module.children())
    ]
    if not leaves:
        raise StructureError("Torch module has no leaf layers.", code="unsupported_estimator")
    example = None
    if names:
        example = _torch_zeros(estimator, torch, 1, len(names))
    seen: List[str] = []
    outputs: Dict[str, Optional[List[int]]] = {}
    handles = []

    def _hook(name: str):
        def _record(_module: Any, _inputs: Any, output: Any) -> None:
            seen.append(name)
            # What each leaf gives, so a module Kaimei cannot replay is still drawn at its true width.
            outputs[name] = list(output.shape)[1:] if hasattr(output, "shape") else None

        return _record

    for name, module in leaves:
        handles.append(module.register_forward_hook(_hook(name)))
    trainable = getattr(estimator, "eval", lambda: estimator)()
    try:
        if example is not None:
            with torch.no_grad():
                trainable(example)
    except Exception:
        seen = [name for name, _module in leaves]
    finally:
        for handle in handles:
            handle.remove()
    if not seen:
        seen = [name for name, _module in leaves]
    modules = dict(leaves)
    layers: List[Dict[str, Any]] = [{"id": "input", "type": "input", "names": names or [f"x{i}" for i in range(1)]}]
    unsupported = False
    uses: Dict[str, int] = {}
    for name in seen:
        module = modules.get(name)
        if module is None:
            continue
        uses[name] = uses.get(name, 0) + 1
        # A layer called twice is two steps of the same weights, and each step needs its own node.
        step = name if uses[name] == 1 else f"{name}.{uses[name]}"
        try:
            layers.extend(_torch_module_layers(step, module, None))
        except _Unsupported as exc:
            unsupported = True
            layers.append(_opaque_module(step, module, outputs.get(name), str(exc)))
    if not _layers_line_up(layers, len(names)):
        raise StructureError(
            "This model's forward() gives a layer something other than the layer before it, in a way Kaimei can't "
            "read. Register it with a remote inference endpoint instead.",
            code="unsupported_layers",
        )
    resolved, labels, _added = _classification_head(layers, task, None)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "pytorch",
        "architecture": "mlp" if not unsupported else "network",
        "task": resolved,
        "feature_names": names,
        "summary": "PyTorch module read in forward-hook order. Module names group the layers into blocks."
        + _drawn_note(layers),
        "layers": layers,
    }
    if labels:
        spec["labels"] = labels
        spec["outputs"] = {"labels": labels}
    if unsupported:
        spec["approximate"] = True
    return spec


#: Off while :func:`extract_structure` reads a module the caller gave a ``sample`` for (see there).
_GUESS_FLAT_WIDTH: contextvars.ContextVar[bool] = contextvars.ContextVar("kaimei_guess_flat_width", default=True)


def _torch_flat_width(estimator: Any, input_shape: Optional[Sequence[int]], torch: Any) -> Optional[int]:
    """How many inputs a module on flat vectors takes, when no feature names say: a one-dimensional ``input_shape``,
    else the first ``Linear`` layer's ``in_features`` when nothing before it but flattening, dropout or an identity
    changes the width. ``None`` when it can't be told (a model is then read with one input)."""
    if input_shape is not None and len(input_shape) == 1 and int(input_shape[0]) > 0:
        return int(input_shape[0])
    nn = torch.nn
    passing = (nn.Flatten, nn.Dropout, nn.Identity)
    for module in estimator.modules():
        if module is estimator or list(module.children()):
            continue
        if isinstance(module, nn.Linear):
            return int(module.in_features) if int(module.in_features) > 0 else None
        if not isinstance(module, passing):
            return None
    return None


def _layers_line_up(layers: List[Dict[str, Any]], width: int) -> bool:
    """Whether each dense layer in order takes what the one before gives. ``True`` for layers that aren't all dense."""
    for layer in layers:
        kind = layer.get("type")
        if kind == "dense":
            shape: Tuple[int, ...] = np.shape(layer["weight"]) if layer.get("weight") is not None else ()
            if width and len(shape) == 2 and shape[1] != width:
                return False
            width = int(layer.get("units") or width)
        elif kind not in {"input", "activation", "dropout", "batchnorm", "layernorm"}:
            return True
    return True


def _torch_image_spec(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    image: List[int],
    preprocess: Optional[Mapping[str, Any]],
    torch: Any,
) -> Dict[str, Any]:
    channels, height, width = image
    name = names[0] if names else "image"
    estimator = getattr(estimator, "eval", lambda: estimator)()
    example = _torch_zeros(estimator, torch, 1, channels, height, width)
    layers: List[Dict[str, Any]] = [
        {"id": "input", "type": "input", "names": [name], "shape": [height, width, channels], "label": "Image"}
    ]
    entry = _preprocess_layer(layers, preprocess, "input")
    how = "traced"
    try:
        body, approximate, final_shape = _torch_fx_layers(estimator, example, entry, torch)
    except _Untraceable:
        body, approximate, final_shape = _torch_hook_layers(estimator, example, entry, torch)
        how = "hooks"
    layers.extend(body)
    resolved, labels, added = _classification_head(layers, task, final_shape)
    summary = (
        "PyTorch module traced op by op; residual adds, concatenations and pooling are kept."
        if how == "traced"
        else "PyTorch module read in forward-hook order (it could not be traced), so functional "
        "operations such as residual adds are not visible; the graph is drawn but not executed."
    )
    if added:
        summary += f" A {added} turns the final logits into probabilities."
    summary += _drawn_note(layers)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "pytorch",
        "architecture": "cnn",
        "task": resolved,
        "feature_names": [name],
        "summary": summary,
        "layers": layers,
    }
    if labels:
        spec["labels"] = labels
        spec["outputs"] = {"labels": labels}
    if approximate or how == "hooks":
        spec["approximate"] = True
    return spec


class _Untraceable(Exception):
    """``torch.fx`` could not trace the module."""


def _torch_traced_tabular(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str], torch: Any
) -> Optional[Dict[str, Any]]:
    """A tabular module read op by op, so ``F.relu`` and a residual add are seen. ``None`` when it can't be."""
    if not names:
        return None
    module = getattr(estimator, "eval", lambda: estimator)()
    try:
        body, approximate, final_shape = _torch_fx_layers(module, _torch_zeros(module, torch, 2, len(names)), "input", torch)
    except (_Untraceable, StructureError):
        return None
    if not body:
        return None
    previous = "input"
    layers: List[Dict[str, Any]] = [{"id": "input", "type": "input", "names": names}]
    for layer in body:
        sources = list(layer.get("inputs") or []) if "inputs" in layer else [previous]
        item = {key: value for key, value in layer.items() if key != "inputs"}
        if sources != [previous]:
            item["inputs"] = sources
        layers.append(item)
        previous = _out(layer)
    resolved, labels, added = _classification_head(layers, task, final_shape)
    summary = "PyTorch module traced op by op."
    if added:
        summary += f" A {added} turns the final logits into probabilities."
    summary += _drawn_note(layers)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "pytorch",
        "architecture": "mlp" if not approximate else "network",
        "task": resolved,
        "feature_names": names,
        "summary": summary,
        "layers": layers,
    }
    if labels:
        spec["labels"] = labels
        spec["outputs"] = {"labels": labels}
    if approximate:
        spec["approximate"] = True
    return spec


def _torch_fx_layers(estimator: Any, example: Any, entry: str, torch: Any) -> tuple:
    """Layers from a ``torch.fx`` trace: every module call and functional op, in graph order."""
    try:
        from torch.fx import symbolic_trace
        from torch.fx.passes.shape_prop import ShapeProp

        traced = symbolic_trace(estimator)
        with torch.no_grad():
            ShapeProp(traced).propagate(example)
    except Exception as exc:
        raise _Untraceable(str(exc)) from exc
    modules = dict(traced.named_modules())
    produced: Dict[str, str] = {}
    shapes: Dict[str, Optional[List[int]]] = {}
    paths: Dict[str, str] = {}
    layers: List[Dict[str, Any]] = []
    taken: set = {"input", entry}
    approximate = False
    final: Optional[str] = None
    final_shape: Optional[List[int]] = None

    def tensor_shape(node: Any) -> Optional[List[int]]:
        meta = node.meta.get("tensor_meta") if hasattr(node, "meta") else None
        if isinstance(meta, (list, tuple)) and not hasattr(meta, "shape"):
            # A step returning several tensors (attention and its weights) is read by its first.
            meta = next((item for item in meta if hasattr(item, "shape")), None)
        shape = getattr(meta, "shape", None)
        if shape is None:
            return None
        # A stored tensor has no batch axis to drop; a computed one does.
        dims = [int(dim) for dim in shape]
        return dims if node.op == "get_attr" else dims[1:]

    def unique(raw: str) -> str:
        base = _safe_id(raw)
        candidate, index = base, 1
        while candidate in taken:
            index += 1
            candidate = f"{base}_{index}"
        taken.add(candidate)
        return candidate

    for node in traced.graph.nodes:
        if node.op == "placeholder":
            if "placeholder" in paths:
                raise StructureError(
                    "PyTorch models with more than one input are not supported.", code="invalid_structure"
                )
            paths["placeholder"] = node.name
            produced[node.name] = entry
            shapes[node.name] = tensor_shape(node)
            continue
        if node.op == "output":
            result = node.args[0]
            if isinstance(result, (list, tuple)):
                result = result[0]
            if isinstance(result, dict) or not hasattr(result, "name") or result.name not in produced:
                raise StructureError("The model must return one tensor.", code="invalid_structure")
            final = produced[result.name]
            final_shape = shapes.get(result.name)
            continue
        out_shape = tensor_shape(node)
        inputs = [arg for arg in _fx_args(node) if hasattr(arg, "name") and arg.name in produced]
        if out_shape is None:
            # sizes, shapes and other bookkeeping values; only tensor nodes become layers
            continue
        in_shapes = [shapes.get(arg.name) for arg in inputs]
        sources = [produced[arg.name] for arg in inputs]
        if node.op == "call_module":
            path = str(node.target)
        else:
            parent = paths.get(inputs[0].name, "") if inputs else ""
            path = f"{parent.rsplit('.', 1)[0]}.{node.name}" if "." in parent else node.name
        try:
            if node.op == "call_module":
                converted = _torch_module_layers(path, modules[node.target], in_shapes[0] if in_shapes else None)
            elif node.op in ("call_function", "call_method"):
                converted = _torch_call_layers(node, in_shapes, out_shape)
                if not converted and not sources:
                    raise _Unsupported("a tensor made here")  # an identity of nothing Kaimei computed
            elif node.op == "get_attr":
                raise _Unsupported("a stored tensor")
            else:
                raise _Unsupported(f"{node.op} {node.target}")
        except _Unsupported as exc:
            # Drawn from its name, attributes, output shape and tensors; the model is then drawn, not run.
            approximate = True
            if node.op == "call_module":
                converted = [_opaque_module(path, modules[node.target], out_shape, str(exc))]
            elif node.op == "get_attr":
                converted = [_opaque_constant(_fx_attr(traced, node.target), out_shape)]
            else:
                converted = [_opaque_call(node, out_shape, str(exc))]
            sources = list(dict.fromkeys(sources))  # self-attention reads one tensor three times: one edge
        if not converted:
            produced[node.name] = sources[0]
            shapes[node.name] = out_shape
            paths[node.name] = paths.get(inputs[0].name, path)
            continue
        previous = sources
        for index, layer in enumerate(converted):
            layer = dict(layer)
            layer["id"] = unique(layer.get("id") or (node.name if index == 0 else f"{node.name}_{index}"))
            layer.setdefault("path", path)
            layer.setdefault("label", path)
            layer["inputs"] = list(previous)
            layers.append(layer)
            previous = [_out(layer)]
        produced[node.name] = previous[0]
        shapes[node.name] = out_shape
        paths[node.name] = path
    if final is None:
        raise StructureError("The traced model has no output.", code="invalid_structure")
    if not layers or _out(layers[-1]) != final:
        layers.append({"id": unique("output"), "type": "dropout", "rate": 0, "label": "Output", "inputs": [final]})
    return layers, approximate, _hwc(final_shape)


def _fx_args(node: Any) -> List[Any]:
    found: List[Any] = []

    def walk(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif hasattr(value, "op") and hasattr(value, "name") and hasattr(value, "meta"):
            found.append(value)

    walk(node.args)
    walk(node.kwargs)
    return found


def _call_name(node: Any) -> str:
    target = node.target
    name = target if isinstance(target, str) else getattr(target, "__name__", str(target))
    return name.strip("_") if name.startswith("__") else name


def _arg(node: Any, index: int, key: str, default: Any = None) -> Any:
    if key in node.kwargs:
        return node.kwargs[key]
    if len(node.args) > index:
        return node.args[index]
    return default


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _torch_call_layers(node: Any, in_shapes: List[Optional[List[int]]], out_shape: List[int]) -> List[Dict[str, Any]]:
    """A ``call_function`` / ``call_method`` node as spec layers (``[]`` when it is the identity)."""
    name = _call_name(node)
    rank = len(in_shapes[0]) if in_shapes and in_shapes[0] is not None else None
    tensors = len(in_shapes)
    if name in _TORCH_PASSTHROUGH:
        return []
    if name == "stochastic_depth" and not _arg(node, 3, "training", False):
        return []  # torchvision StochasticDepth is the identity at inference
    if name in _TORCH_FUNCTIONS:
        act = _TORCH_FUNCTIONS[name]
        if act == "gelu" and _arg(node, 1, "approximate", "none") != "tanh":
            raise _Unsupported("GELU in its exact form")  # Kaimei runs the tanh form, too close for a check to tell.
        layer: Dict[str, Any] = {"type": "activation", "activation": act}
        if act == "softmax" and (rank != 1 or _arg(node, 1, "dim", -1) not in (1, -1)):
            raise _Unsupported("softmax over a spatial tensor")
        if act == "leaky_relu":
            layer["alpha"] = float(_arg(node, 1, "negative_slope", 0.01))
        if act == "elu":
            layer["alpha"] = float(_arg(node, 1, "alpha", 1.0))
        return [layer]
    if name in ("clamp", "clamp_", "hardtanh", "hardtanh_"):
        low = _number(_arg(node, 1, "min", _arg(node, 1, "min_val", None)))
        high = _number(_arg(node, 2, "max", _arg(node, 2, "max_val", None)))
        if low == 0.0 and high is None:
            return [{"type": "activation", "activation": "relu"}]
        if low == 0.0 and high == 6.0:
            return [{"type": "activation", "activation": "relu6"}]
        raise _Unsupported(f"{name}({low}, {high})")
    if name in _ARITHMETIC:
        return _torch_arithmetic(node, name, in_shapes, out_shape)
    if name in ("cat", "concat"):
        dim = int(_arg(node, 1, "dim", 0))
        if rank is None or dim not in (1, -rank):
            raise _Unsupported(f"cat along dim {dim}")
        return [{"type": "concat"}] if tensors > 1 else []
    if name in ("flatten", "view", "reshape", "squeeze", "unsqueeze", "view_as", "reshape_as"):
        if name == "flatten" and int(_arg(node, 1, "start_dim", 0)) != 1:
            raise _Unsupported("flatten that merges the batch axis")
        in_shape = in_shapes[0] if in_shapes else None
        if in_shape is None or int(np.prod(out_shape)) != int(np.prod(in_shape)):
            raise _Unsupported(f"{name} to {tuple(out_shape)}")
        if list(out_shape) == list(in_shape):
            return []
        if len(out_shape) == 1:
            # (C, H, W) → (C·H·W) reads channels first; (C, 1, 1) → (C) keeps the order either way.
            if rank == 3 and int(in_shape[1]) * int(in_shape[2]) != 1:
                return [{"type": "flatten", "order": "chw"}]
            return []
        if rank == 1 and len(out_shape) == 3 and int(out_shape[1]) * int(out_shape[2]) == 1:
            return []  # (C) → (C, 1, 1): a per-channel gate; multiply broadcasts it
        raise _Unsupported(f"{name} to {tuple(out_shape)}")
    if name in ("expand_as", "expand") and len(in_shapes) >= 1:
        return []  # broadcasting is implicit in multiply
    if name in ("adaptive_avg_pool2d", "adaptive_max_pool2d"):
        return [
            {
                "type": "adaptive_avgpool" if "avg" in name else "adaptive_maxpool",
                "output_size": _adaptive_size(_arg(node, 1, "output_size", 1), in_shapes[0] if in_shapes else None),
            }
        ]
    if name in ("max_pool2d", "avg_pool2d"):
        kernel = _two(_arg(node, 1, "kernel_size"))
        stride = _arg(node, 2, "stride", None)
        layer = {
            "type": "maxpool" if name == "max_pool2d" else "avgpool",
            "kernel": kernel,
            "stride": _two(stride) if stride not in (None, [], ()) else kernel,
            "padding": _two(_arg(node, 3, "padding", 0)),
        }
        if name == "max_pool2d":
            if _two(_arg(node, 4, "dilation", 1)) != [1, 1]:
                raise _Unsupported("max_pool2d with dilation")
            layer["ceil_mode"] = bool(_arg(node, 5, "ceil_mode", False))
        else:
            layer["ceil_mode"] = bool(_arg(node, 4, "ceil_mode", False))
            layer["count_include_pad"] = bool(_arg(node, 5, "count_include_pad", True))
            if _arg(node, 6, "divisor_override", None):
                raise _Unsupported("avg_pool2d divisor_override")
        return [layer]
    if name == "mean" and rank == 3:
        dims = _arg(node, 1, "dim", None)
        dims = [dims] if isinstance(dims, int) else list(dims or [])
        if sorted(int(dim) % 4 for dim in dims) == [2, 3]:
            return [{"type": "adaptive_avgpool", "output_size": [1, 1]}]
        raise _Unsupported(f"mean over dims {dims}")
    if name == "pad" and rank == 3:
        pad = list(_arg(node, 1, "pad", []))
        mode = _arg(node, 2, "mode", "constant")
        if len(pad) != 4 or mode != "constant":
            raise _Unsupported(f"pad {pad} mode={mode}")
        left, right, top, bottom = (int(item) for item in pad)
        return [
            {"type": "pad2d", "padding": [top, bottom, left, right], "value": float(_arg(node, 3, "value", 0.0) or 0.0)}
        ]
    if tensors == 0 or name in _TORCH_SHAPE_CALLS:
        raise _Unsupported(name)
    raise _Unsupported(name)


def _torch_arithmetic(
    node: Any, name: str, in_shapes: List[Optional[List[int]]], out_shape: List[int]
) -> List[Dict[str, Any]]:
    """Tensor ± tensor (residual), tensor × tensor (gating), or tensor with a constant (rescaling)."""
    operands = list(node.args[:2])
    tensors = [operand for operand in operands if hasattr(operand, "meta")]
    kind = _ARITHMETIC[name]
    if len(tensors) == 2:
        if node.kwargs.get("alpha", 1) != 1:
            raise _Unsupported(f"{name} with alpha")
        if kind == "add":
            if in_shapes[0] != in_shapes[1]:
                raise _Unsupported("add with broadcasting")
            return [{"type": "add"}]
        if kind == "mul":
            if len(in_shapes[0] or []) == 1 and in_shapes[0] != in_shapes[1]:
                raise _Unsupported("multiply with broadcasting")
            return [{"type": "multiply"}]
        raise _Unsupported(f"{kind} of two tensors")
    constant = next((_number(operand) for operand in operands if not hasattr(operand, "meta")), None)
    if len(tensors) != 1 or constant is None:
        raise _Unsupported(name)
    first_is_tensor = hasattr(operands[0], "meta")
    if kind == "add":
        return [{"type": "normalize", "offset": constant, "label": f"+ {constant:g}"}]
    if kind == "sub" and first_is_tensor:
        return [{"type": "normalize", "offset": -constant, "label": f"− {constant:g}"}]
    if kind == "mul":
        return [{"type": "normalize", "scale": constant, "label": f"× {constant:g}"}]
    if kind == "div" and first_is_tensor and constant != 0:
        return [{"type": "normalize", "scale": 1.0 / constant, "label": f"÷ {constant:g}"}]
    raise _Unsupported(f"{name} with a constant")


#: How many entries of a list an opaque step's attribute keeps, how long a string may be, how deep
#: nesting may go, and how many bytes the whole set may take (the API's limit).
_ATTR_ITEMS = 64
_ATTR_CHARS = 200
_ATTR_DEPTH = 8
MAX_OPAQUE_ATTR_BYTES = 16_384


def _attr_value(value: Any, depth: int = 0) -> Any:
    """``value`` as plain JSON for an opaque step's attributes, or ``None`` when it has no JSON form."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value[:_ATTR_CHARS]
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else str(value)
    if hasattr(value, "op") and hasattr(value, "name") and hasattr(value, "meta"):
        return f"${value.name}"  # a tensor computed earlier, named by the step that made it
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return None  # a tensor travels as a parameter, not an attribute
    if depth >= _ATTR_DEPTH:
        return None
    if isinstance(value, (list, tuple)) or type(value).__name__ == "Size":
        items = [_attr_value(item, depth + 1) for item in list(value)[:_ATTR_ITEMS]]
        return items if all(item is not None for item in items) else None
    if isinstance(value, dict):
        kept = {str(key): _attr_value(item, depth + 1) for key, item in list(value.items())[:_ATTR_ITEMS]}
        return {key: item for key, item in kept.items() if item is not None}
    if type(value).__module__.split(".")[0] == "torch" and type(value).__name__ in ("dtype", "device", "memory_format", "layout"):
        return str(value)
    return None


def _module_attrs(module: Any) -> Dict[str, Any]:
    """A module's configuration: its plain public attributes, and what it prints about itself."""
    attrs: Dict[str, Any] = {}
    for key, value in vars(module).items():
        if key.startswith("_") or key == "training" or callable(value):
            continue
        plain = _attr_value(value)
        if plain is not None:
            attrs[key] = plain
        if len(attrs) >= _ATTR_ITEMS:
            break
    try:
        printed = str(module.extra_repr() or "")
    except Exception:
        printed = ""
    if printed:
        attrs.setdefault("repr", printed[:_ATTR_CHARS])
    return attrs


def _module_tensors(module: Any) -> Dict[str, Any]:
    """Every parameter and buffer below a module, by its dotted name."""
    tensors: Dict[str, Any] = {}
    for name, value in list(module.named_parameters(recurse=True)) + list(module.named_buffers(recurse=True)):
        try:
            tensors[str(name)] = _arr(value)
        except (TypeError, ValueError):
            continue  # a complex or otherwise non-numeric buffer
    return tensors


def _opaque_module(name: str, module: Any, out_shape: Optional[Sequence[int]], reason: str) -> Dict[str, Any]:
    """A module Kaimei cannot replay, drawn from its class, configuration, output shape and tensors."""
    layer: Dict[str, Any] = {
        "id": _safe_id(name),
        "path": name,
        "label": name,
        "type": "opaque",
        "op": type(module).__name__,
        "reason": reason,
        "attrs": _fit_attrs(_module_attrs(module)),
    }
    if out_shape is not None:
        layer["shape"] = _hwc(list(out_shape)) or [1]
    tensors = _module_tensors(module)
    if tensors:
        layer["params"] = tensors
    return layer


def _opaque_call(node: Any, out_shape: Optional[Sequence[int]], reason: str) -> Dict[str, Any]:
    """A functional op Kaimei cannot replay, drawn from its name, arguments and output shape."""
    attrs: Dict[str, Any] = {}
    positional = [_attr_value(arg) for arg in node.args]
    if any(item is not None for item in positional):
        attrs["args"] = [item if item is not None else "…" for item in positional]
    for key, value in node.kwargs.items():
        plain = _attr_value(value)
        if plain is not None:
            attrs[str(key)] = plain
    name = _call_name(node)
    layer: Dict[str, Any] = {"type": "opaque", "op": name, "label": name, "reason": reason, "attrs": _fit_attrs(attrs)}
    if out_shape is not None:
        layer["shape"] = _hwc(list(out_shape)) or [1]  # a scalar result is one value
    return layer


def _opaque_constant(value: Any, shape: Optional[Sequence[int]]) -> Dict[str, Any]:
    """A tensor the model stores and reads in its forward pass, drawn as a step with no inputs.

    ``shape`` is the tensor's own shape (no batch axis, no picture convention): a buffer is what it is.
    """
    layer: Dict[str, Any] = {"type": "opaque", "op": "constant", "label": "constant", "reason": "a stored tensor", "attrs": {}}
    if shape is not None:
        layer["shape"] = [int(dim) for dim in shape] or [1]
    try:
        layer["params"] = {"value": _arr(value)}
    except (TypeError, ValueError):
        pass
    return layer


def _fit_attrs(attrs: Dict[str, Any]) -> Dict[str, Any]:
    """Attributes within the API's size limit: the largest entries go first, and ``repr`` stays."""
    size = lambda value: len(json.dumps(value, default=str))  # noqa: E731
    while size(attrs) > MAX_OPAQUE_ATTR_BYTES:
        biggest = max((key for key in attrs if key != "repr"), key=lambda key: size(attrs[key]), default=None)
        if biggest is None:
            attrs["repr"] = str(attrs.get("repr", ""))[:_ATTR_CHARS]
            break
        del attrs[biggest]
    return attrs


def _fx_attr(root: Any, target: str) -> Any:
    """The parameter or buffer a ``get_attr`` node reads, by its dotted path."""
    value = root
    for part in str(target).split("."):
        value = getattr(value, part)
    return value


def _drawn_note(layers: List[Dict[str, Any]]) -> str:
    """For a spec summary: how many steps are drawn but not replayed, and which."""
    drawn = [layer for layer in layers if layer.get("type") == "opaque"]
    if not drawn:
        return ""
    names = list(dict.fromkeys(str(layer.get("op") or layer.get("label") or "step") for layer in drawn))
    listed = ", ".join(names[:5]) + (", …" if len(names) > 5 else "")
    steps = "step" if len(drawn) == 1 else "steps"
    return (
        f" {len(drawn)} {steps} Kaimei cannot replay ({listed}) are drawn from their shapes and attributes, "
        "so the model is drawn, not run."
    )


def _torch_hook_layers(estimator: Any, example: Any, entry: str, torch: Any) -> tuple:
    """Fallback for untraceable modules: leaf modules in call order, shapes from hooks."""
    calls: List[tuple] = []
    handles = []
    leaves = [
        (name, module)
        for name, module in estimator.named_modules()
        if module is not estimator and not list(module.children())
    ]

    def hook(name: str):
        def record(module: Any, inputs: Any, output: Any) -> None:
            first = inputs[0] if isinstance(inputs, (list, tuple)) and inputs else inputs
            in_shape = list(first.shape)[1:] if hasattr(first, "shape") else None
            out_shape = list(output.shape)[1:] if hasattr(output, "shape") else None
            calls.append((name, module, in_shape, out_shape))

        return record

    for name, module in leaves:
        handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            estimator(example)
    finally:
        for handle in handles:
            handle.remove()
    layers: List[Dict[str, Any]] = []
    previous = entry
    current: Optional[List[int]] = list(example.shape)[1:]
    for name, module, in_shape, out_shape in calls:
        if in_shape is not None and current is not None and len(current) == 3 and len(in_shape) == 1:
            layers.append({"id": f"{_safe_id(name)}__flatten", "type": "flatten", "order": "chw", "inputs": [previous]})
            previous = layers[-1]["id"]
        try:
            converted = _torch_module_layers(name, module, in_shape)
        except _Unsupported as exc:
            converted = [_opaque_module(name, module, out_shape, str(exc))]
        for layer in converted:
            layer = dict(layer)
            layer["inputs"] = [previous]
            layers.append(layer)
            previous = _out(layer)
        current = out_shape
    return layers, True, _hwc(current)


def _preprocess_layer(layers: List[Dict[str, Any]], preprocess: Optional[Mapping[str, Any]], entry: str) -> str:
    """Prepend a ``normalize`` layer (torchvision ``Normalize`` / Keras ``Rescaling``) when asked."""
    if not preprocess:
        return entry
    layer: Dict[str, Any] = {"id": "preprocess", "type": "normalize", "label": "Preprocess", "inputs": [entry]}
    for key in ("mean", "std", "scale", "offset"):
        if preprocess.get(key) is not None:
            value = preprocess[key]
            layer[key] = np.asarray(value, dtype=float) if isinstance(value, (list, tuple)) else float(value)
    unknown = set(preprocess) - {"mean", "std", "scale", "offset"}
    if unknown:
        raise StructureError(
            f"preprocess takes mean, std, scale and offset; got {sorted(unknown)}.",
            code="invalid_structure",
            param="preprocess",
        )
    layers.append(layer)
    return "preprocess"


def _output_width(layers: List[Dict[str, Any]]) -> int:
    """How many numbers the layers end in, following what keeps a width and what joins several."""
    places = {key: at for at, layer in enumerate(layers) for key in (str(layer.get("id")), _out(layer))}

    def width(at: int) -> int:
        layer = layers[at]
        kind = layer.get("type")
        if layer.get("units"):
            return int(layer["units"])
        if kind == "input":
            return len(layer.get("names") or [])
        if at == 0 or kind not in ("activation", "dropout", "add", "multiply", "concat", "concatenate"):
            return 0
        sources = [places[str(source)] for source in layer.get("inputs") or [] if str(source) in places] or [at - 1]
        return sum(width(source) for source in sources) if kind in ("concat", "concatenate") else width(sources[0])

    return width(len(layers) - 1) if layers else 0


def _classification_head(layers: List[Dict[str, Any]], task: Optional[str], final_shape: Optional[List[int]]) -> tuple:
    """Resolve the task and, for classifiers that end in logits, append the softmax / sigmoid."""
    last = layers[-1] if layers else {}
    # Dropout does nothing here, so what comes before it says what the output is.
    shown: Dict[str, Any] = next((layer for layer in reversed(layers) if layer.get("type") != "dropout"), {})
    if shown.get("type") == "opaque":
        # The model ends in a step Kaimei only draws: nothing is read off it, so no head is added to it.
        return task or "regression", None, None
    act = shown.get("activation") if shown.get("type") in ("dense", "conv2d", "activation") else None
    width = int(np.prod(final_shape)) if final_shape else _output_width(layers)
    resolved = task
    if resolved is None:
        if act == "softmax" and width > 1:
            resolved = "multiclass_classification"
        elif act == "sigmoid" and width <= 1:
            resolved = "binary_classification"
        else:
            resolved = "regression"
    labels = None
    added = None
    if resolved == "multiclass_classification":
        labels = [f"class_{i}" for i in range(width)] if width else None
        if act != "softmax":
            layers.append(
                {
                    "id": "softmax",
                    "type": "activation",
                    "activation": "softmax",
                    "label": "softmax",
                    "inputs": [_out(last)],
                }
            )
            added = "softmax"
    elif resolved == "binary_classification":
        if width == 1 and act != "sigmoid":
            layers.append(
                {
                    "id": "sigmoid",
                    "type": "activation",
                    "activation": "sigmoid",
                    "label": "sigmoid",
                    "inputs": [_out(last)],
                }
            )
            added = "sigmoid"
        elif width == 2 and act != "softmax":
            layers.append(
                {
                    "id": "softmax",
                    "type": "activation",
                    "activation": "softmax",
                    "label": "softmax",
                    "inputs": [_out(last)],
                }
            )
            added = "softmax"
        if width == 2:
            labels = ["negative", "positive"]  # Two numbers for two classes, not two outputs.
    return resolved, labels, added


def _safe_id(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "_.-" else "_" for char in name)
    return cleaned or "layer"


#: Frameworks a model object's own classes name beyond doubt. A scikit-learn wrapper can hold any other's model.
_SURE_FRAMEWORKS = ("pytorch", "keras", "tensorflow", "xgboost", "lightgbm", "catboost")
#: Frameworks that name the same models: ``keras`` for a TensorFlow model is no mistake, nor ``flax`` for JAX.
_SAME_FRAMEWORKS = ({"keras", "tensorflow"}, {"jax", "flax"})
#: Other words for a framework, as the API reads them.
_FRAMEWORK_ALIASES = {"torch": "pytorch", "scikit-learn": "sklearn", "scikit_learn": "sklearn", "tf": "tensorflow",
                      "tf.keras": "keras", "onnxruntime": "onnx", "transformers": "huggingface", "hf": "huggingface"}


def _check_framework(estimator: Any, framework: Optional[str]) -> None:
    """Refuse a ``framework`` that is not the one the model object itself is made in.

    The structure carries the framework it is given, and the API takes a structure's framework as the model's, so a
    wrong one would be kept. It is only checked where the object says beyond doubt (a PyTorch module, a Keras model,
    an XGBoost, LightGBM or CatBoost model): anything else is taken as given.
    """
    if framework is None:
        return
    said = str(framework).strip().lower()
    said = _FRAMEWORK_ALIASES.get(said, said)
    detected = detect_framework(estimator)
    if detected not in _SURE_FRAMEWORKS or said in ("", "custom", detected):
        return
    if any(said in group and detected in group for group in _SAME_FRAMEWORKS):
        return
    raise StructureError(
        f"framework={framework!r} was given for a {detected} model ({type(estimator).__name__}). Leave framework "
        "out, and it is read from the model.",
        code="framework_mismatch",
        param="framework",
    )


def detect_framework(estimator: Any) -> str:
    """Label from this class or a core-framework base class, not from vendor package names."""
    for cls in getattr(type(estimator), "__mro__", (type(estimator),)):
        found = _framework_from_module(str(getattr(cls, "__module__", "") or ""))
        if found:
            return found
    if _is_keras_model(estimator):
        return "keras"
    if _is_torch_module(estimator):
        return "pytorch"
    return "custom"


def _framework_from_module(module: str) -> Optional[str]:
    if module.startswith("sklearn") or ".sklearn." in module:
        return "sklearn"
    if module.startswith("torch") or ".torch." in module:
        return "pytorch"
    if module.startswith("xgboost") or "xgboost" in module:
        return "xgboost"
    if module.startswith("lightgbm") or "lightgbm" in module:
        return "lightgbm"
    if module.startswith("catboost") or "catboost" in module:
        return "catboost"
    if module.startswith("keras") or ".keras" in module:
        return "keras"
    if "tensorflow" in module:
        return "tensorflow"
    return None


def features_from_spec(spec: Dict[str, Any], value_range: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
    """Build a model feature schema from an extracted structure document.

    ``value_range`` (e.g. ``[0, 255]``) is the pixel units an image model reads; Kaimei's
    default is ``[0, 1]``.
    """
    declared = spec.get("features")
    if isinstance(declared, list) and declared:
        if all(isinstance(item, Mapping) and item.get("name") for item in declared):
            # A general model graph says what each of its inputs is: a column, a picture, text, a series, a tensor.
            features = [dict(item) for item in declared]
            if value_range is not None:
                for item in features:
                    if str(item.get("type") or "") == "image":
                        item["value_range"] = [float(value_range[0]), float(value_range[1])]
            return features
    names = [str(name) for name in spec.get("feature_names") or []]
    shape = image_shape_of(spec)
    if shape and names:
        feature: Dict[str, Any] = {
            "name": names[0],
            "type": "image",
            "height": int(shape[0]),
            "width": int(shape[1]),
            "channels": int(shape[2]),
        }
        if value_range is not None:
            feature["value_range"] = [float(value_range[0]), float(value_range[1])]
        return [feature]
    if spec.get("missing_values"):
        # The check found the library scores these, and this reading takes the same branches for them.
        return [{"name": name, "type": "numeric", "allow_missing": True} for name in names]
    fills = spec.get("baselines") or {}
    return [{"name": name, "type": "numeric", **({"baseline": fills[name]} if name in fills else {})} for name in names]


def image_shape_of(spec: Mapping[str, Any]) -> Optional[List[int]]:
    """``[height, width, channels]`` when the spec's input is an image."""
    declared = spec.get("features")
    if isinstance(declared, list) and declared and all(isinstance(item, Mapping) for item in declared):
        # A general model graph: one picture and nothing else.
        only = declared[0] if len(declared) == 1 else {}
        if str(only.get("type") or "") == "image" and only.get("height") and only.get("width") and only.get("channels"):
            return [int(only["height"]), int(only["width"]), int(only["channels"])]
        return None
    layers = list(spec.get("layers") or [])
    first = layers[0] if layers else {}
    shape = first.get("shape") if str(first.get("type") or "") == "input" else None
    if shape and len(shape) == 3:
        return [int(dim) for dim in shape]
    return None


def _importance_to_spec(
    estimator: Any, names: List[str], task: Optional[str], framework: Optional[str]
) -> Dict[str, Any]:
    importances = np.asarray(getattr(estimator, "feature_importances_", []), dtype=float).ravel()
    if importances.size and importances.size != len(names):
        raise StructureError(
            f"feature_importances_ has {importances.size} entries, got {len(names)} names.",
            code="invalid_structure",
            param="feature_names",
        )
    classes = _classes(estimator)
    resolved = task
    if classes is not None and resolved is None:
        resolved = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    resolved = resolved or "regression"
    return {
        "format": "kaimei.structure.v1",
        "family": "ensemble_summary",
        "framework": framework or detect_framework(estimator) or "custom",
        "task": resolved,
        "feature_names": names,
        "n_estimators": int(getattr(estimator, "n_estimators", 0) or 0),
        "importances": importances.tolist(),
        "classes": classes,
        "outputs": {"labels": classes} if classes else None,
        "summary": "Feature importances read from the fitted estimator. Individual trees were not inlined.",
    }


_KERAS_LAYER_TYPES = {
    "Activation",
    "Add",
    "AveragePooling2D",
    "BatchNormalization",
    "Concatenate",
    "Conv2D",
    "Dense",
    "DepthwiseConv2D",
    "Dropout",
    "ELU",
    "Flatten",
    "GELU",
    "GlobalAveragePooling2D",
    "GlobalMaxPooling2D",
    "InputLayer",
    "LayerNormalization",
    "LeakyReLU",
    "MaxPool2D",
    "MaxPooling2D",
    "Multiply",
    "ReLU",
    "Rescaling",
    "SeparableConv2D",
    "Softmax",
    "ZeroPadding2D",
}
#: Keras activation function names → Kaimei activations (``None`` = linear).
_KERAS_ACTIVATIONS = {
    "linear": None,
    "identity": None,
    "none": None,
    "relu": "relu",
    "relu6": "relu6",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
    "softmax": "softmax",
    "gelu": "gelu",
    "silu": "silu",
    "swish": "silu",
    "elu": "elu",
    "leaky_relu": "leaky_relu",
    "hard_sigmoid": "hardsigmoid",
    "hard_silu": "hardswish",
    "hard_swish": "hardswish",
}
_KERAS_PASSTHROUGH = {
    "Dropout",
    "SpatialDropout1D",
    "SpatialDropout2D",
    "GaussianNoise",
    "GaussianDropout",
    "AlphaDropout",
    "ActivityRegularization",
}


def _is_keras_model(estimator: Any) -> bool:
    layers = getattr(estimator, "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        return False
    module = str(getattr(type(estimator), "__module__", "") or "")
    if module.startswith(("keras", "tensorflow")) or ".keras" in module:
        return True
    return any(type(layer).__name__ in _KERAS_LAYER_TYPES and hasattr(layer, "get_weights") for layer in layers)


def _keras_activation_of(value: Any) -> tuple:
    """``(activation, alpha)`` for a Keras activation function or name; raises for unknown ones."""
    if value is None:
        return None, None
    if isinstance(value, str):
        name = value
    else:
        name = str(getattr(value, "__name__", None) or getattr(value, "name", "") or "")
    name = name.lower()
    if name not in _KERAS_ACTIVATIONS:
        raise _Unsupported(f"activation '{name}'")
    act = _KERAS_ACTIVATIONS[name]
    alpha = {"leaky_relu": 0.2, "elu": 1.0}.get(act or "")
    return act, alpha


def _keras_activation(layer: Any) -> Optional[str]:
    """The activation applied by ``layer`` (a fused one, or an activation layer), for task inference."""
    try:
        if getattr(layer, "activation", None) is not None:
            return _keras_activation_of(layer.activation)[0]
        converted = _keras_layer(layer, type(layer).__name__)
    except (_Unsupported, StructureError):
        return None
    if converted and converted[-1].get("type") == "activation":
        return converted[-1].get("activation")
    return None


def _keras_input_shape(estimator: Any) -> Optional[List[int]]:
    raw = getattr(estimator, "input_shape", None)
    if raw is None and getattr(estimator, "inputs", None):
        first = estimator.inputs[0] if isinstance(estimator.inputs, (list, tuple)) else estimator.inputs
        raw = getattr(first, "shape", None)
    if raw is None:
        layers = list(getattr(estimator, "layers", None) or [])
        if layers and type(layers[0]).__name__ == "InputLayer":
            raw = getattr(layers[0], "batch_shape", None) or getattr(layers[0], "input_shape", None)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    dims = [dim for dim in list(raw) if dim is not None]
    return [int(dim) for dim in dims] if dims else None


def _keras_to_spec(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    shape = [int(dim) for dim in input_shape] if input_shape is not None else _keras_input_shape(estimator)
    if shape and len(shape) == 4:
        shape = shape[1:]
    if not names:
        if shape and len(shape) == 1:
            names = [f"x{i}" for i in range(shape[0])]
        elif shape and len(shape) >= 3:
            names = ["image"]
        else:
            names = _infer_names(estimator)
    classes = _classes(estimator)
    resolved = task
    if classes is not None and resolved is None:
        resolved = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    if resolved is None:
        # Dropout does nothing here, so what comes before it says what the output is.
        kept = [layer for layer in estimator.layers if type(layer).__name__ not in _KERAS_PASSTHROUGH]
        last = kept[-1] if kept else list(estimator.layers)[-1]
        units = int(getattr(last, "units", 0) or 0)
        act = _keras_activation(last)
        if act == "sigmoid" and units <= 1:
            resolved = "binary_classification"
            classes = classes or ["negative", "positive"]
        elif act == "softmax" and (units > 1 or units == 0):
            resolved = "multiclass_classification"
        else:
            resolved = "regression"
    image = shape is not None and len(shape) >= 3
    layers: List[Dict[str, Any]] = []
    if image and shape is not None:
        layers.append(
            {"id": "input", "type": "input", "names": names[:1] or ["image"], "shape": shape[-3:], "label": "Image"}
        )
        names = names[:1] or ["image"]
    else:
        layers.append({"id": "input", "type": "input", "names": names})
    entry = _preprocess_layer(layers, preprocess, "input")
    state = _KerasState(layers)
    outputs = _keras_emit_model(estimator, [entry], "", state)
    if len(outputs) != 1:
        raise StructureError("Keras models with more than one output are not supported.", code="invalid_structure")
    if _out(layers[-1]) != outputs[0]:
        layers.append({"id": "output", "type": "dropout", "rate": 0, "label": "Output", "inputs": [outputs[0]]})
    conv = any(layer.get("type") == "conv2d" for layer in layers)
    added = None
    width = _output_width(layers) or (len(classes) if classes else 0)
    resolved_head, head_labels, added = _classification_head(layers, resolved, [width] if width else None)
    if classes is None and head_labels:
        classes = head_labels
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or detect_framework(estimator) or "keras",
        "architecture": "cnn" if conv else "mlp",
        "task": resolved,
        "feature_names": names,
        "summary": "Keras / TensorFlow model read from layer weights."
        + (f" A {added} turns the final logits into probabilities." if added else ""),
        "layers": layers,
    }
    if classes is not None:
        spec["labels"] = classes
        spec["outputs"] = {"labels": classes}
        if layers[-1].get("type") == "dense":
            layers[-1]["output_labels"] = classes
    if state.approximate:
        spec["approximate"] = True
        spec["summary"] = "Keras / TensorFlow model read from layer weights." + (
            _drawn_note(layers) or " Its exact GELU runs as the tanh form, so it is drawn, not run."
        )
    return spec


class _KerasState:
    def __init__(self, layers: List[Dict[str, Any]]):
        self.layers = layers
        self.taken = {layer["id"] for layer in layers}
        self.approximate = False
        self.graph = False

    def unique(self, raw: str) -> str:
        base = _safe_id(raw)
        candidate, index = base, 1
        while candidate in self.taken:
            index += 1
            candidate = f"{base}_{index}"
        self.taken.add(candidate)
        return candidate


def _keras_graph(model: Any) -> Optional[tuple]:
    """``([(layer, inbound layer names)], output names)`` for a functional model, ``None`` if sequential."""
    try:
        config = model.get_config() if hasattr(model, "get_config") else None
    except Exception:
        return None
    entries = config.get("layers") if isinstance(config, dict) else None
    if not isinstance(entries, list) or not any(
        isinstance(item, dict) and item.get("inbound_nodes") for item in entries
    ):
        return None
    by_name = {str(getattr(layer, "name", "")): layer for layer in model.layers}
    order = []
    for item in entries:
        name = str(item.get("name") or (item.get("config") or {}).get("name") or "")
        layer = by_name.get(name)
        if layer is None:
            continue
        nodes = item.get("inbound_nodes") or []
        if len(nodes) > 1:
            raise StructureError(
                f"Keras layer '{name}' is shared between branches, which the structure spec cannot express.",
                code="unsupported_layers",
            )
        order.append((layer, _keras_inbound(nodes)))
    raw_outputs = (config or {}).get("output_layers") or []
    if raw_outputs and isinstance(raw_outputs[0], str):
        raw_outputs = [raw_outputs]  # one output, written flat
    outputs = [_keras_history_name(item) for item in raw_outputs]
    return order, [name for name in outputs if name]


def _keras_history_name(item: Any) -> Optional[str]:
    if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
        return item[0]
    return None


def _keras_inbound(nodes: Any) -> List[str]:
    """Inbound layer names in order, for both the Keras 2 and Keras 3 config formats."""
    found: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            history = (
                (value.get("config") or {}).get("keras_history")
                if value.get("class_name") == "__keras_tensor__"
                else None
            )
            if history:
                found.append(str(history[0]))
                return
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            if (
                len(value) >= 3
                and isinstance(value[0], str)
                and isinstance(value[1], int)
                and isinstance(value[2], int)
            ):
                found.append(value[0])
                return
            for item in value:
                walk(item)

    walk(nodes)
    return found


def _keras_emit_model(model: Any, entry: List[str], prefix: str, state: _KerasState) -> List[str]:
    """Emit the layers of a (possibly nested) Keras model; returns the ids of its outputs."""
    graph = _keras_graph(model)
    if graph is None:
        current = list(entry)
        for layer in model.layers:
            if type(layer).__name__ == "InputLayer":
                continue
            current = _keras_emit_layer(layer, current, prefix, state)
        return current
    state.graph = True
    order, outputs = graph
    produced: Dict[str, List[str]] = {}
    for layer, inbound in order:
        name = str(getattr(layer, "name", ""))
        if type(layer).__name__ == "InputLayer":
            produced[name] = list(entry)
            continue
        sources = [source for item in inbound for source in produced.get(item, [])]
        produced[name] = _keras_emit_layer(layer, sources, prefix, state)
    if not outputs:
        return produced[str(getattr(order[-1][0], "name", ""))]
    return [source for name in outputs for source in produced.get(name, [])]


def _keras_emit_layer(layer: Any, sources: List[str], prefix: str, state: _KerasState) -> List[str]:
    kind = type(layer).__name__
    name = str(getattr(layer, "name", kind))
    if _is_keras_model(layer) and hasattr(layer, "get_config"):
        return _keras_emit_model(layer, sources, f"{prefix}{name}.", state)
    try:
        converted = _keras_layer(layer, kind)
    except _Unsupported as exc:
        converted = None
        reason = str(exc)
    else:
        reason = kind
    if converted is None:
        # Drawn from its class, configuration, output shape and weights; the model is then drawn, not run.
        state.approximate = True
        converted = [_opaque_keras(layer, kind, reason)]
    if not converted:
        return sources[:1]
    if any(item.get("activation") == "gelu" for item in converted):
        state.approximate = True  # Keras means the exact form. Kaimei runs the tanh form, too close to tell apart.
    previous = list(sources)
    for layer_spec in converted:
        layer_spec = dict(layer_spec)
        layer_spec["id"] = state.unique(f"{prefix}{layer_spec.get('id') or name}")
        layer_spec["path"] = f"{prefix}{layer_spec.get('path') or name}"
        layer_spec["inputs"] = previous
        state.layers.append(layer_spec)
        previous = [_out(layer_spec)]
    return previous


def _opaque_keras(layer: Any, kind: str, reason: str) -> Dict[str, Any]:
    """A Keras layer Kaimei cannot replay, drawn from its class, configuration, output shape and weights."""
    name = str(getattr(layer, "name", kind))
    attrs: Dict[str, Any] = {}
    try:
        config = dict(layer.get_config() or {})
    except Exception:
        config = {}
    for key, value in config.items():
        if key in ("name", "trainable"):
            continue
        plain = _attr_value(value)
        if plain is not None:
            attrs[str(key)] = plain
    spec: Dict[str, Any] = {"id": name, "path": name, "label": name, "type": "opaque", "op": kind, "reason": reason, "attrs": _fit_attrs(attrs)}
    try:
        shape = [int(dim) for dim in list(layer.output.shape)[1:]]
        if shape and min(shape) > 0:
            spec["shape"] = shape
    except Exception:
        pass  # a layer that was never called has no output
    try:
        names = _keras_weight_names(layer)
        values = [np.asarray(value, dtype=float) for value in layer.get_weights()]
    except Exception:
        names, values = [], []
    if names and len(names) == len(values):
        spec["params"] = {name: value for name, value in zip(names, values)}
    return spec


def _keras_weight_names(layer: Any) -> List[str]:
    """Each weight by its path inside the layer (``query.kernel``), unique, without the layer's own prefix.

    Keras 3 keeps the path on ``weight.path`` and only the leaf on ``weight.name``; tf.keras 2 puts the
    path, with a ``:0``, on ``name``. Attention has eight weights that would otherwise all read ``kernel``.
    """
    prefix = f"{getattr(layer, 'name', '')}/"
    names: List[str] = []
    for weight in layer.weights:
        raw = str(getattr(weight, "path", None) or getattr(weight, "name", "") or "weight")
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
        raw = raw.split(":")[0].replace("/", ".") or "weight"
        name, k = raw, 1
        while name in names:
            k += 1
            name = f"{raw}_{k}"
        names.append(name)
    return names


def _keras_weights(layer: Any, node_id: str) -> List[Any]:
    weights = list(layer.get_weights())
    if not weights:
        raise StructureError(
            f"Keras layer '{node_id}' has no weights. Fit the model before uploading.",
            code="unsupported_estimator",
        )
    return [np.asarray(weight, dtype=float) for weight in weights]


def _keras_padding(layer: Any) -> str:
    padding = str(getattr(layer, "padding", "valid")).lower()
    if padding not in ("same", "valid"):
        raise _Unsupported(f"padding='{padding}'")
    return padding


def _keras_channels_last(layer: Any) -> None:
    data_format = getattr(layer, "data_format", None)
    if data_format not in (None, "channels_last"):
        raise _Unsupported(f"data_format='{data_format}'")


def _with_activation(payload: Dict[str, Any], layer: Any) -> Dict[str, Any]:
    act, alpha = _keras_activation_of(getattr(layer, "activation", None))
    if act:
        payload["activation"] = act
        if alpha is not None:
            payload["alpha"] = alpha
    return payload


def _keras_layer(layer: Any, kind: str) -> Optional[List[Dict[str, Any]]]:
    """One Keras layer as spec layers (``[]`` for the identity, ``None`` when unknown)."""
    node_id = _safe_id(str(getattr(layer, "name", kind)))
    label = str(getattr(layer, "name", None) or kind)
    base: Dict[str, Any] = {"id": node_id, "path": label, "label": label}
    if kind == "Dense":
        try:
            rank = len(layer.input.shape)
        except Exception:
            rank = None
        if rank is not None and rank > 2:
            raise _Unsupported("Dense on a spatial tensor (add Flatten or global pooling first)")
        weights = _keras_weights(layer, node_id)
        weight = weights[0].T
        bias = weights[1].ravel() if len(weights) > 1 else np.zeros(weight.shape[0])
        return [
            _with_activation(
                {**base, "type": "dense", "units": int(weight.shape[0]), "weight": weight, "bias": bias}, layer
            )
        ]
    if kind == "Conv2D":
        _keras_channels_last(layer)
        weights = _keras_weights(layer, node_id)
        if weights[0].ndim != 4:
            return None
        # Keras (kh, kw, in / groups, out) → Kaimei (out, in / groups, kh, kw)
        weight = np.transpose(weights[0], (3, 2, 0, 1))
        bias = weights[1].ravel() if len(weights) > 1 else np.zeros(weight.shape[0])
        payload = {
            **base,
            "type": "conv2d",
            "weight": weight,
            "bias": bias,
            "padding": _keras_padding(layer),
            "stride": _two(getattr(layer, "strides", 1)),
            "dilation": _two(getattr(layer, "dilation_rate", 1)),
            "groups": int(getattr(layer, "groups", 1) or 1),
        }
        return [_with_activation(payload, layer)]
    if kind in ("DepthwiseConv2D", "SeparableConv2D"):
        _keras_channels_last(layer)
        weights = _keras_weights(layer, node_id)
        depthwise = weights[0]  # (kh, kw, in, multiplier)
        kh, kw, channels, multiplier = depthwise.shape
        # output channel c·m + j reads input channel c with kernel [:, :, c, j]
        dw_weight = np.transpose(depthwise, (2, 3, 0, 1)).reshape(channels * multiplier, 1, kh, kw)
        common = {
            "type": "conv2d",
            "padding": _keras_padding(layer),
            "stride": _two(getattr(layer, "strides", 1)),
            "dilation": _two(getattr(layer, "dilation_rate", 1)),
            "groups": int(channels),
        }
        if kind == "DepthwiseConv2D":
            bias = weights[1].ravel() if len(weights) > 1 else np.zeros(channels * multiplier)
            return [_with_activation({**base, **common, "weight": dw_weight, "bias": bias}, layer)]
        pointwise = weights[1]  # (1, 1, in·multiplier, out)
        pw_weight = np.transpose(pointwise, (3, 2, 0, 1))
        bias = weights[2].ravel() if len(weights) > 2 else np.zeros(pw_weight.shape[0])
        return [
            {
                **base,
                **common,
                "id": f"{node_id}.depthwise",
                "path": f"{label}.depthwise",
                "weight": dw_weight,
                "bias": np.zeros(channels * multiplier),
            },
            _with_activation(
                {
                    **base,
                    "id": f"{node_id}.pointwise",
                    "path": f"{label}.pointwise",
                    "type": "conv2d",
                    "weight": pw_weight,
                    "bias": bias,
                    "padding": "valid",
                },
                layer,
            ),
        ]
    if kind == "BatchNormalization":
        axis = getattr(layer, "axis", -1)
        axis = axis[0] if isinstance(axis, (list, tuple)) and len(axis) == 1 else axis
        try:
            rank = len(layer.input.shape)
        except Exception:
            rank = None
        if axis != -1 and (rank is None or axis != rank - 1):
            raise _Unsupported(f"BatchNormalization over axis {axis}")
        weights = list(layer.get_weights())
        values = [np.asarray(weight, dtype=float).ravel() for weight in weights]
        index = 0
        payload = {**base, "type": "batchnorm", "eps": float(getattr(layer, "epsilon", 1e-3))}
        if getattr(layer, "scale", True):
            payload["gamma"] = values[index]
            index += 1
        if getattr(layer, "center", True):
            payload["beta"] = values[index]
            index += 1
        payload["mean"], payload["var"] = values[index], values[index + 1]
        return [payload]
    if kind in ("MaxPooling2D", "MaxPool2D", "AveragePooling2D", "AvgPool2D"):
        _keras_channels_last(layer)
        pool = _two(getattr(layer, "pool_size", 2))
        strides = getattr(layer, "strides", None)
        padding = _keras_padding(layer)
        payload = {
            **base,
            "type": "maxpool" if kind.startswith("Max") else "avgpool",
            "kernel": pool,
            "stride": _two(strides) if strides is not None else pool,
            "padding": padding,
        }
        if payload["type"] == "avgpool":
            payload["count_include_pad"] = False  # TensorFlow averages only the real pixels
        return [payload]
    if kind in ("GlobalAveragePooling2D", "GlobalAvgPool2D", "GlobalMaxPooling2D", "GlobalMaxPool2D"):
        _keras_channels_last(layer)
        return [{**base, "type": "global_avgpool" if "Av" in kind else "global_maxpool"}]
    if kind == "Flatten":
        return [{**base, "type": "flatten"}]
    if kind == "Reshape":
        target = [int(dim) for dim in getattr(layer, "target_shape", ())]
        if len(target) == 1:
            return [{**base, "type": "flatten"}]
        if len(target) == 3 and target[0] * target[1] == 1:
            return []  # (C) → (1, 1, C): a per-channel gate, already 1×1×C in Kaimei
        raise _Unsupported(f"Reshape to {tuple(target)}")
    if kind in _KERAS_PASSTHROUGH:
        return [{**base, "type": "dropout", "rate": float(getattr(layer, "rate", 0.0) or 0.0)}]
    if kind in ("Activation", "Softmax", "GELU"):
        source = getattr(layer, "activation", None) if kind == "Activation" else kind.lower()
        act, alpha = _keras_activation_of(source)
        if not act:
            return []
        payload = {**base, "type": "activation", "activation": act}
        if alpha is not None:
            payload["alpha"] = alpha
        return [payload]
    if kind == "ReLU":
        max_value = getattr(layer, "max_value", None)
        slope = float(getattr(layer, "negative_slope", 0.0) or 0.0)
        threshold = float(getattr(layer, "threshold", 0.0) or 0.0)
        if threshold != 0.0:
            raise _Unsupported("ReLU with a threshold")
        if slope and max_value is None:
            return [{**base, "type": "activation", "activation": "leaky_relu", "alpha": slope}]
        if not slope and max_value is None:
            return [{**base, "type": "activation", "activation": "relu"}]
        if not slope and max_value is not None and float(max_value) == 6.0:
            return [{**base, "type": "activation", "activation": "relu6"}]
        raise _Unsupported(f"ReLU(max_value={max_value}, negative_slope={slope})")
    if kind == "LeakyReLU":
        negative: Any = getattr(layer, "negative_slope", None)
        if negative is None:
            negative = getattr(layer, "alpha", 0.3)
        return [{**base, "type": "activation", "activation": "leaky_relu", "alpha": float(negative)}]
    if kind == "ELU":
        return [{**base, "type": "activation", "activation": "elu", "alpha": float(getattr(layer, "alpha", 1.0))}]
    if kind == "Add":
        return [{**base, "type": "add"}]
    if kind == "Multiply":
        return [{**base, "type": "multiply"}]
    if kind == "Concatenate":
        if int(getattr(layer, "axis", -1)) not in (-1, 3):
            raise _Unsupported(f"Concatenate along axis {layer.axis}")
        return [{**base, "type": "concat"}]
    if kind == "ZeroPadding2D":
        _keras_channels_last(layer)
        (top, bottom), (left, right) = getattr(layer, "padding", ((1, 1), (1, 1)))
        return [{**base, "type": "pad2d", "padding": [int(top), int(bottom), int(left), int(right)]}]
    if kind == "Rescaling":
        return [
            {
                **base,
                "type": "normalize",
                "scale": _keras_scalar_or_array(getattr(layer, "scale", 1.0)),
                "offset": _keras_scalar_or_array(getattr(layer, "offset", 0.0)),
            }
        ]
    if kind == "Normalization":
        if getattr(layer, "invert", False):
            raise _Unsupported("Normalization(invert=True)")
        mean = np.asarray(layer.mean, dtype=float).ravel()
        variance = np.asarray(layer.variance, dtype=float).ravel()
        return [{**base, "type": "normalize", "mean": mean, "std": np.maximum(np.sqrt(variance), 1e-7)}]
    if kind == "LayerNormalization":
        weights = list(layer.get_weights()) if hasattr(layer, "get_weights") else []
        payload = {**base, "type": "layernorm", "eps": float(getattr(layer, "epsilon", 1e-5))}
        if len(weights) >= 2:
            payload["gamma"] = np.asarray(weights[0], dtype=float)
            payload["beta"] = np.asarray(weights[1], dtype=float)
        return [payload]
    return None


def _keras_scalar_or_array(value: Any) -> Any:
    array = np.asarray(value, dtype=float).ravel()
    return float(array[0]) if array.size == 1 else array


def rows_from_inputs(
    X: Any, names: Optional[Sequence[str]] = None, *, image_shape: Optional[Sequence[int]] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Turn a DataFrame, 2D array, or list of dicts into reference-data rows.

    With ``image_shape=[height, width, channels]``, ``X`` may be a batch of images:
    ``(n, h, w, c)``, PyTorch's ``(n, c, h, w)`` (transposed here), or ``(n, h, w)`` grayscale.
    """
    if X is None:
        raise StructureError("X is required.", code="invalid_reference_rows", param="X")
    if image_shape is not None and not (isinstance(X, list) and X and isinstance(X[0], Mapping)):
        return _image_rows(X, names, image_shape)
    if hasattr(X, "to_dict") and hasattr(X, "columns"):
        resolved = [str(name) for name in names] if names is not None else [str(col) for col in list(X.columns)]
        absent = [name for name in resolved if name not in {str(col) for col in list(X.columns)}]
        if absent:
            # Each row would hold nothing for it, and on a model that reads gaps that looks like real data.
            raise StructureError(
                f"X has no column {absent[0]!r}. Its columns have to be the model's features: {resolved[:6]}.",
                code="invalid_reference_rows",
                param="X",
            )
        records = X.to_dict(orient="records")
        return [{key: row.get(key) for key in resolved} for row in records], resolved
    if isinstance(X, list) and X and isinstance(X[0], Mapping):
        resolved = [str(name) for name in names] if names is not None else [str(key) for key in X[0].keys()]
        return [{key: dict(row).get(key) for key in resolved} for row in X], resolved
    numpy = _require_numpy()
    array = numpy.asarray(X)
    if array.ndim != 2:
        raise StructureError("X must be a 2D array of rows.", code="invalid_reference_rows", param="X")
    resolved = [str(name) for name in names] if names is not None else [f"x{i}" for i in range(array.shape[1])]
    if array.shape[1] != len(resolved):
        raise StructureError(
            f"X has {array.shape[1]} columns, but {len(resolved)} feature names were given.",
            code="invalid_reference_rows",
            param="X",
        )
    rows = []
    for raw in array:
        rows.append({name: _json_number(value) for name, value in zip(resolved, raw.tolist())})
    return rows, resolved


def _image_rows(
    X: Any, names: Optional[Sequence[str]], image_shape: Sequence[int]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    numpy = _require_numpy()
    height, width, channels = (int(dim) for dim in image_shape)
    array = numpy.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X, dtype=float)
    if array.ndim == 3 and channels == 1:
        array = array[..., None]
    if array.ndim != 4:
        raise StructureError(
            f"Image reference data must be a batch of {height}×{width}×{channels} images; got shape {array.shape}.",
            code="invalid_reference_rows",
            param="X",
        )
    if tuple(array.shape[1:]) != (height, width, channels):
        if tuple(array.shape[1:]) == (channels, height, width):
            array = array.transpose(0, 2, 3, 1)
        else:
            raise StructureError(
                f"Images are {tuple(array.shape[1:])}; the model reads {height}×{width}×{channels} "
                f"(or {channels}×{height}×{width} channels first).",
                code="invalid_reference_rows",
                param="X",
            )
    name = str(list(names)[0]) if names else "image"
    return [{name: image.round(6).tolist()} for image in array], [name]


def _json_number(value: Any) -> Any:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int):
        return int(value)
    return value


def labels_from_target(y: Any) -> List[Any]:
    if hasattr(y, "tolist"):
        return [_json_number(value) for value in list(y.tolist())]
    return [_json_number(value) for value in list(y)]
