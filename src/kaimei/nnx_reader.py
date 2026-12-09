"""Flax NNX modules read by Kaimei's own readers: their layers, in the order the module set them, with their weights.

An NNX module holds its layers as attributes and calls them in ``__call__``. What it does between them, its
activations (``jax.nn.relu(x)``), its reshapes, pooling and residual adds, are plain function calls that the module
does not hold, and the order it calls its layers in is its code's, not the order of its attributes. So a reading of
the module's attributes is drawn, never run: it is always ``approximate``. A structure Kaimei runs is read through
ONNX (``jax2onnx``) from an example input, ``sample=`` or ``input_shape=`` (see :mod:`kaimei.converters`).

``nnx.Linear``, ``nnx.Conv`` (two-dimensional), ``nnx.LayerNorm``, ``nnx.BatchNorm``, ``nnx.Embed`` and
``nnx.Dropout`` are read as Kaimei's own layers where they take what the step before gives; any other Flax module is
one opaque step, drawn from its class, configuration and parameters. The user's own modules are walked into, and
their own parameters (an ``nnx.Param`` set on the module itself) are an opaque step of the module. In an
``nnx.Sequential``, which calls what it holds in order, the functions it holds are steps too.
"""

from __future__ import annotations

import collections.abc
import contextlib
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .structure import (
    StructureError,
    _attr_value,
    _classification_head,
    _drawn_note,
    _fit_attrs,
    _preprocess_layer,
    _safe_id,
)

#: Flax's layers read as Kaimei's own, by their class name.
_READ = ("Linear", "Conv", "LayerNorm", "BatchNorm", "Embed", "Dropout")
#: Flax's modules that only hold others.
_CONTAINERS = ("Sequential", "List", "Dict")
#: Functions an ``nnx.Sequential`` may hold, by name, and the activation Kaimei calls each.
_ACTIVATIONS = {
    "relu": "relu",
    "relu6": "relu6",
    "sigmoid": "sigmoid",
    "tanh": "tanh",
    "gelu": "gelu",
    "silu": "silu",
    "swish": "silu",
    "softmax": "softmax",
    "leaky_relu": "leaky_relu",
    "elu": "elu",
    "hard_sigmoid": "hardsigmoid",
    "hard_silu": "hardswish",
    "hard_swish": "hardswish",
}
#: Tensors one opaque step may carry (the API's limit).
_MAX_OPAQUE_PARAMS = 64


def is_nnx_module(estimator: Any) -> bool:
    """A Flax NNX module: the user's class, made from ``flax.nnx.Module``. Flax is not imported to tell."""
    for kind in getattr(type(estimator), "__mro__", ()):
        parts = str(getattr(kind, "__module__", "") or "").split(".")
        if kind.__name__ == "Module" and parts[0] == "flax" and "nnx" in parts:
            return True
    return False


@contextlib.contextmanager
def as_it_predicts(model: Any) -> Iterator[None]:
    """While Kaimei calls an NNX module (to convert it, and to check the conversion against it), it runs as it
    predicts: Dropout off, BatchNorm on its running statistics. After, it is as it was: those flags, and every
    variable a call may have changed (a random counter, a statistic). A checkpoint taken mid-training changes
    nothing the training goes on with. Anything else is called as it is."""
    if not is_nnx_module(model):
        yield
        return
    from flax import nnx

    variables = [(node, _raw(node)) for _path, node in nnx.iter_graph(model) if isinstance(node, nnx.Variable)]
    flags: List[Tuple[Any, str, Any]] = []
    found = getattr(nnx, "iter_modules", None)
    modules = [module for _path, module in (found(model) if callable(found) else model.iter_modules())]
    try:
        for module in modules:
            for name in ("deterministic", "use_running_average"):
                if isinstance(getattr(module, name, False), (bool, type(None))) and hasattr(module, name):
                    flags.append((module, name, getattr(module, name)))
                    setattr(module, name, True)
        yield
    finally:
        for module, name, value in reversed(flags):
            setattr(module, name, value)
        for variable, value in variables:
            setter = getattr(variable, "set_value", None)
            if callable(setter):
                setter(value)
            else:
                variable.value = value


def _flax_kind(module: Any, names: Sequence[str]) -> Optional[str]:
    """The Flax class among ``names`` a module is, when it calls as that class does (a subclass with a ``__call__``
    of its own is the user's module, not Flax's)."""
    found = type(module).__mro__
    for at, kind in enumerate(found):
        if kind.__name__ in names and str(kind.__module__ or "").startswith("flax."):
            overridden = any("__call__" in vars(base) for base in found[:at])
            return None if overridden else kind.__name__
    return None


def _is_flax_class(module: Any) -> bool:
    return str(type(module).__module__ or "").startswith("flax.")


class _Reader:
    """Walks a module's attributes into steps, then reads each step as layers, following the shape it is given."""

    def __init__(self, nnx: Any) -> None:
        self.nnx = nnx
        self.steps: List[Tuple[str, str, Any]] = []  # (kind, path, object)
        self.seen: Set[int] = set()
        self.ids: Set[str] = {"input", "preprocess"}

    # --- walking ------------------------------------------------------------------------------------------------

    def walk(self, module: Any, path: str, functions: bool = False) -> None:
        """``functions``: a function held here is a step (in what an ``nnx.Sequential`` calls in order)."""
        if id(module) in self.seen:
            return  # one module held twice is one set of weights
        self.seen.add(id(module))
        if _flax_kind(module, _READ):
            self.steps.append(("layer", path, module))
            return
        container = _flax_kind(module, _CONTAINERS)
        if container is None and _is_flax_class(module):
            self.steps.append(("opaque", path, module))  # Flax's own: attention, a recurrent cell, a norm...
            return
        if container in ("List", "Dict"):
            items = module.items() if isinstance(module, collections.abc.Mapping) else enumerate(list(module))
            for key, item in items:
                self.item(item, _join(path, str(key)), functions)
            return
        own = False
        for key, value in _attributes(module):
            if isinstance(value, self.nnx.Variable):
                if not own and _own_variables(module, self.nnx):
                    self.steps.append(("own", path, module))
                own = True
                continue
            self.item(value, _join(path, key), functions=container == "Sequential" and key == "layers")

    def item(self, value: Any, path: str, functions: bool) -> None:
        if is_nnx_module(value):
            self.walk(value, path, functions)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                self.item(item, _join(path, str(index)), functions)
        elif isinstance(value, dict):
            for key, item in value.items():
                self.item(item, _join(path, str(key)), functions)
        elif functions and callable(value):
            self.steps.append(("function", path, value))

    # --- reading ------------------------------------------------------------------------------------------------

    def unique(self, path: str, fallback: str) -> str:
        base = _safe_id(path or fallback)
        found, at = base, 2
        while found in self.ids:
            found, at = f"{base}.{at}", at + 1
        self.ids.add(found)
        return found

    def read(self, kind: str, path: str, item: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        """The layers of one step, and the shape it gives (``None`` when it cannot be told)."""
        if kind == "function":
            name = str(getattr(item, "__name__", "") or type(item).__name__)
            base = {"id": self.unique(path, name), "path": path, "label": name}
            if name in _ACTIVATIONS:
                return [{**base, "type": "activation", "activation": _ACTIVATIONS[name]}], shape
            return [_opaque(base, name, "a function Kaimei does not replay", {}, {}, None)], shape
        name = type(item).__name__
        base = {"id": self.unique(path, name), "path": path or name, "label": path or name}
        if kind == "own":
            tensors = _own_variables(item, self.nnx)
            return [_opaque(base, name, "parameters the module uses in its own code", _config(item), tensors, None)], shape
        if kind == "opaque":
            reason = f"{name} is not one of the layers Kaimei reads"
            return [_opaque(base, name, reason, _config(item), _tensors(item, self.nnx), None)], shape
        flax = _flax_kind(item, _READ)
        reader = getattr(self, f"_{str(flax).lower()}")
        return reader(base, item, shape)

    def _linear(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        kernel = _value(module.kernel)
        if kernel.ndim != 2:
            return [self._mismatch(base, module, None)], None
        n_in, n_out = (int(dim) for dim in kernel.shape)
        bias = _optional(module, "bias")
        dense = {
            **base,
            "type": "dense",
            "units": n_out,
            "weight": kernel.T,  # Kaimei's dense weight is (out, in); Flax's kernel is (in, out)
            "bias": bias.ravel() if bias is not None else np.zeros(n_out),
        }
        if shape is not None and len(shape) == 1 and shape[0] == n_in:
            return [dense], [n_out]
        if shape is not None and len(shape) == 3 and int(np.prod(shape)) == n_in:
            # A picture made a vector in __call__ (a reshape the module does not hold), row by row as JAX lays it out.
            flatten = {"id": self.unique(f"{base['path']}__flatten", "flatten"), "type": "flatten", "order": "hwc",
                       "label": "flatten", "path": f"{base['path']}__flatten"}
            return [flatten, dense], [n_out]
        out = [*shape[:-1], n_out] if shape is not None and shape[-1] == n_in else [n_out]
        return [self._mismatch(base, module, out)], out

    def _conv(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        kernel = _value(module.kernel)
        groups = int(getattr(module, "feature_group_count", 1) or 1)
        out_c = int(kernel.shape[-1])
        two_d = kernel.ndim == 4 and getattr(module, "mask", None) is None and _pair(getattr(module, "input_dilation", 1)) == [1, 1]
        if not two_d or shape is None or len(shape) != 3 or int(shape[2]) != int(kernel.shape[2]) * groups:
            return [self._mismatch(base, module, None)], None
        padding = _padding(getattr(module, "padding", "SAME"))
        stride = _pair(getattr(module, "strides", 1))
        dilation = _pair(getattr(module, "kernel_dilation", 1))
        if padding is None or stride is None or dilation is None:
            return [self._mismatch(base, module, None)], None
        kh, kw = int(kernel.shape[0]), int(kernel.shape[1])
        pads = _resolve_padding(padding, shape[:2], (kh, kw), stride, dilation)
        out_h = (shape[0] + pads[0] + pads[1] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
        out_w = (shape[1] + pads[2] + pads[3] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        if out_h < 1 or out_w < 1:
            return [self._mismatch(base, module, None)], None
        bias = _optional(module, "bias")
        layer = {
            **base,
            "type": "conv2d",
            "weight": np.transpose(kernel, (3, 2, 0, 1)),  # Flax (kh, kw, in / groups, out); Kaimei (out, in / groups, kh, kw)
            "bias": bias.ravel() if bias is not None else np.zeros(out_c),
            "stride": stride,
            "padding": padding,
            "dilation": dilation,
            "groups": groups,
        }
        return [layer], [int(out_h), int(out_w), out_c]

    def _batchnorm(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        mean, var = _value(module.mean), _value(module.var)
        axis = getattr(module, "axis", -1)
        if shape is None or mean.ndim != 1 or int(shape[-1]) != mean.shape[0] or axis not in (-1, len(shape)):
            return [self._mismatch(base, module, shape)], shape
        layer = {**base, "type": "batchnorm", "mean": mean, "var": var, "eps": float(module.epsilon)}
        scale, bias = _optional(module, "scale"), _optional(module, "bias")
        if scale is not None:
            layer["gamma"] = scale
        if bias is not None:
            layer["beta"] = bias
        return [layer], shape

    def _layernorm(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        width = int(getattr(module, "num_features", 0) or 0)
        last = all(_axes(getattr(module, name, -1)) == [-1] for name in ("reduction_axes", "feature_axes"))
        if shape is None or len(shape) != 1 or shape[0] != width or not last:
            return [self._mismatch(base, module, shape)], shape
        layer = {**base, "type": "layernorm", "eps": float(module.epsilon)}
        scale, bias = _optional(module, "scale"), _optional(module, "bias")
        if scale is not None:
            layer["gamma"] = scale
        if bias is not None:
            layer["beta"] = bias
        return [layer], shape

    def _embed(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        table = _value(module.embedding)
        features = int(table.shape[-1])
        if shape == [1] and table.ndim == 2:
            return [{**base, "type": "embedding", "weight": table}], [features]
        out = [*shape, features] if shape is not None else [features]
        return [self._mismatch(base, module, out)], out

    def _dropout(self, base: Dict[str, Any], module: Any, shape: Optional[List[int]]) -> Tuple[List[Dict[str, Any]], Optional[List[int]]]:
        return [{**base, "type": "dropout", "rate": float(getattr(module, "rate", 0.0) or 0.0)}], shape

    def _mismatch(self, base: Dict[str, Any], module: Any, out: Optional[List[int]]) -> Dict[str, Any]:
        """A layer Kaimei reads, drawn as an opaque step: it does not take what the step before it gives (the module's
        attributes are not the order it calls them in), or it is set up in a way Kaimei's own layer is not."""
        reason = f"{type(module).__name__} that does not follow the step before it as the module's attributes are ordered, or is set up in a way Kaimei does not replay"
        return _opaque(base, type(module).__name__, reason, _config(module), _tensors(module, self.nnx), out)


def nnx_to_spec(
    estimator: Any,
    names: List[str],
    task: Optional[str],
    framework: Optional[str],
    input_shape: Optional[Sequence[int]] = None,
    preprocess: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """A Flax NNX module as a drawn ``network`` spec (see the module): never run, whatever it holds."""
    from flax import nnx

    reader = _Reader(nnx)
    reader.walk(estimator, "")
    if not reader.steps:
        raise StructureError("This Flax NNX module holds no layers or parameters to read.", code="unsupported_estimator")
    dims: Optional[List[int]] = None
    if input_shape is not None:
        try:
            dims = [int(dim) for dim in input_shape]
        except (TypeError, ValueError) as exc:
            raise StructureError(
                "input_shape is one example's shape, without the batch axis: a list of whole numbers.",
                code="invalid_structure",
                param="input_shape",
            ) from exc
    convolutional = any(  # over pictures: a 2-D convolution's kernel is (height, width, in, out)
        kind == "layer" and _flax_kind(item, _READ) == "Conv" and getattr(_raw(item.kernel), "ndim", 0) == 4
        for kind, _path, item in reader.steps
    )
    layers: List[Dict[str, Any]]
    shape: Optional[List[int]] = None
    if convolutional and dims is not None and len(dims) == 3:
        name = names[0] if names else "image"
        names = [name]
        layers = [{"id": "input", "type": "input", "names": [name], "shape": list(dims), "label": "Image"}]
        _preprocess_layer(layers, preprocess, "input")
        shape = list(dims)
    elif convolutional and not names:
        raise StructureError(
            "This Flax model is convolutional. Pass input_shape=(height, width, channels) so Kaimei knows the "
            "image size, e.g. input_shape=(224, 224, 3).",
            code="invalid_structure",
            param="input_shape",
        )
    else:
        if not names:
            width = dims[-1] if dims else _first_width(reader.steps, nnx)
            if width is None or width < 1:
                raise StructureError(
                    "Pass feature_names or input_shape; this Flax module does not say how many inputs it has.",
                    code="invalid_structure",
                    param="feature_names",
                )
            names = [f"x{index}" for index in range(width)]
        layers = [{"id": "input", "type": "input", "names": list(names)}]
        shape = [len(names)]
    for kind, path, item in reader.steps:
        read, shape = reader.read(kind, path, item, shape)
        layers.extend(read)
    resolved, labels, added = _classification_head(layers, task, None)
    summary = (
        "Flax NNX module read from its attributes, in the order they were set. Its activations, reshapes and "
        "residual adds are function calls in __call__, which the module does not hold, and the order it calls its "
        "layers in is not known from them, so this reading is drawn, not run. For a structure Kaimei runs, pass "
        "input_shape= or sample= with jax2onnx installed (pip install jax2onnx)."
    )
    if added:
        summary += f" A {added} turns the final logits into probabilities."
    summary += _drawn_note(layers)
    spec: Dict[str, Any] = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "framework": framework or "flax",
        "architecture": "cnn" if convolutional else "network",
        "task": resolved,
        "feature_names": list(names),
        "summary": summary,
        "layers": layers,
        "approximate": True,
    }
    if labels:
        spec["labels"] = labels
        spec["outputs"] = {"labels": labels}
    return spec


# --- helpers -------------------------------------------------------------------------------------------------------


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _attributes(module: Any) -> List[Tuple[str, Any]]:
    """A module's attributes in the order they were set, without NNX's own bookkeeping."""
    return [
        (str(key), value)
        for key, value in vars(module).items()
        if not str(key).startswith(("_pytree__", "_object__", "__"))
    ]


def _raw(variable: Any) -> Any:
    getter = getattr(variable, "get_value", None)
    return getter() if callable(getter) else getattr(variable, "value", variable)


def _value(variable: Any) -> Any:
    """A variable's value as a NumPy array, in its own number type where NumPy has it (a summary of a large model
    must not need a copy of it in double precision); bfloat16 and the like as float32."""
    array = np.asarray(_raw(variable))
    return array if array.dtype.kind in "fiub" else np.asarray(array, dtype=np.float32)


def _numbers(value: Any) -> Optional[Any]:
    """A variable's value as a NumPy array (see :func:`_value`), or ``None`` for one that holds no numbers: a random
    key, nothing, or a value this process cannot read (one held on another host)."""
    try:
        raw = _raw(value)
        kind = str(getattr(raw, "dtype", ""))
        if raw is None or "key" in kind or "complex" in kind:
            return None
        return _value(value)
    except Exception:  # noqa: BLE001 - drawn without it
        return None


def _optional(module: Any, name: str) -> Optional[Any]:
    """A parameter a layer may go without (``use_bias=False``): its value, or ``None``."""
    found = getattr(module, name, None)
    return None if found is None else _numbers(found)


def _own_variables(module: Any, nnx: Any) -> Dict[str, Any]:
    """The variables set on a module itself, by name, that hold numbers."""
    found: Dict[str, Any] = {}
    for key, value in _attributes(module):
        if isinstance(value, nnx.Variable) and not isinstance(value, getattr(nnx, "RngState", ())):
            array = _numbers(value)
            if array is not None:
                found[key] = array
    return dict(list(found.items())[:_MAX_OPAQUE_PARAMS])


def _tensors(module: Any, nnx: Any) -> Dict[str, Any]:
    """Every variable below a module that holds numbers, by its dotted path (random keys left out)."""
    found: Dict[str, Any] = {}
    rng = getattr(nnx, "RngState", ())
    for path, node in nnx.iter_graph(module):
        if len(found) >= _MAX_OPAQUE_PARAMS:
            break
        if isinstance(node, nnx.Variable) and not isinstance(node, rng):
            array = _numbers(node)
            if array is not None:
                found[".".join(str(part) for part in path)] = array
    return found


def _config(module: Any) -> Dict[str, Any]:
    """A module's configuration: its plain attributes (sizes, rates, flags), not its variables or modules."""
    attrs: Dict[str, Any] = {}
    for key, value in _attributes(module):
        if key.startswith("_") or callable(value) or is_nnx_module(value):
            continue
        plain = _attr_value(value)
        if plain is not None:
            attrs[key] = plain
    return _fit_attrs(attrs)


def _opaque(
    base: Dict[str, Any],
    op: str,
    reason: str,
    attrs: Dict[str, Any],
    tensors: Dict[str, Any],
    out: Optional[List[int]],
) -> Dict[str, Any]:
    layer: Dict[str, Any] = {**base, "type": "opaque", "op": op, "reason": reason, "attrs": attrs}
    if out is not None:
        layer["shape"] = [int(dim) for dim in out] or [1]
    if tensors:
        layer["params"] = tensors
    return layer


def _first_width(steps: List[Tuple[str, str, Any]], nnx: Any) -> Optional[int]:
    """How many numbers the first layer the module holds takes, when that layer says."""
    for kind, _path, item in steps:
        if kind == "function":
            continue
        if kind != "layer":
            return None
        flax = _flax_kind(item, _READ)
        if flax == "Linear":
            return int(getattr(item, "in_features", 0) or 0) or None
        if flax == "Embed":
            return 1
        if flax in ("LayerNorm", "BatchNorm"):
            return int(getattr(item, "num_features", 0) or 0) or None
        if flax == "Dropout":
            continue
        return None
    return None


def _axes(value: Any) -> List[int]:
    return [int(item) for item in value] if isinstance(value, (list, tuple)) else [int(value)]


def _pair(value: Any) -> Optional[List[int]]:
    """A stride or dilation as ``[vertical, horizontal]``; ``None`` for anything else."""
    if value is None:
        return [1, 1]
    if isinstance(value, (list, tuple)):
        items = [int(item) for item in value]
        if len(items) == 1:
            return items * 2
        return items if len(items) == 2 else None
    return [int(value), int(value)]


def _padding(value: Any) -> Any:
    """Flax's padding as Kaimei's: ``"same"``, ``"valid"`` or ``[top, bottom, left, right]``; ``None`` for a padding
    Kaimei does not have (circular, reflected, causal)."""
    if isinstance(value, str):
        mode = value.strip().lower()
        return mode if mode in ("same", "valid") else None
    if isinstance(value, int):
        return [value] * 4
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if all(isinstance(item, int) for item in value):
            return [int(value[0]), int(value[0]), int(value[1]), int(value[1])]
        if all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
            return [int(value[0][0]), int(value[0][1]), int(value[1][0]), int(value[1][1])]
    return None


def _resolve_padding(padding: Any, size: Sequence[int], kernel: Tuple[int, int], stride: List[int], dilation: List[int]) -> List[int]:
    """``[top, bottom, left, right]``, with ``"same"`` as JAX (and the API) pads: the extra row at the bottom."""
    if padding == "valid":
        return [0, 0, 0, 0]
    if padding == "same":
        pads: List[int] = []
        for axis in range(2):
            out = -(-int(size[axis]) // stride[axis])
            total = max((out - 1) * stride[axis] + (kernel[axis] - 1) * dilation[axis] + 1 - int(size[axis]), 0)
            pads.extend([total // 2, total - total // 2])
        return pads
    return [int(item) for item in padding]


__all__ = ["as_it_predicts", "is_nnx_module", "nnx_to_spec"]
