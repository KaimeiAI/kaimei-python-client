"""What ``log`` accepts, read without waiting on a device.

Python and NumPy numbers become floats at once. A one-value tensor from PyTorch, JAX or TensorFlow is kept as a
reference (detached, and for PyTorch copied on its device, which is asynchronous) and read on the journal thread,
so the training thread never calls ``.item()`` and never waits for the GPU. Arrays become distributions: the 9
quantiles and a 64-bin histogram, also computed on the journal thread.
"""

from __future__ import annotations

import math
import numbers
import random
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
BINS = 64
#: Quantiles of a larger array come from a random sample this big (the minimum and maximum stay exact).
SAMPLE = 1 << 20

Hist = Tuple[List[float], List[int]]


class Deferred:
    """One number to be read later from device values: ``value`` (the one ref), ``mean`` of the refs, ``any``
    (1 when any ref is non-zero) or ``gt`` (1 when the ref is above ``arg``). With ``finite_only``, a non-finite
    ref makes no point at all (``None``): a mixed-precision overflow the loss scaler skips is not a NaN to report."""

    __slots__ = ("refs", "how", "arg", "finite_only")

    def __init__(self, refs: Sequence[Any], how: str = "value", arg: float = 0.0, finite_only: bool = False) -> None:
        self.refs = list(refs)
        self.how = how
        self.arg = arg
        self.finite_only = finite_only


def _framework(value: Any) -> str:
    return type(value).__module__.split(".", 1)[0]


def classify(value: Any) -> Tuple[str, Any]:
    """``("num", float)``, ``("ref", Deferred)``, ``("array", copy)``, ``("media", obj)`` or ``("skip", why)``.

    Runs on the training thread, so it never reads a device value."""
    from .media import Media, Text

    if value is None:
        return "skip", "None"
    if isinstance(value, bool):
        return "num", 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        try:
            return "num", float(value)
        except OverflowError:
            return "skip", "too large for a float"
    if isinstance(value, Deferred):
        return "ref", value
    if isinstance(value, Media):
        return "media", value
    if isinstance(value, str):
        return "media", Text(value)
    kind = _framework(value)
    if kind == "torch" and hasattr(value, "detach"):
        count = value.numel()
        if count == 0:
            return "skip", "empty tensor"
        if value.is_complex():
            return "skip", "complex tensor"
        # detach: never keep the autograd graph alive; clone: a later in-place update can't change what was logged.
        copy = value.detach().clone()
        return ("ref", Deferred([copy])) if count == 1 else ("array", copy)
    if kind in ("jax", "jaxlib") and hasattr(value, "shape"):
        count = int(getattr(value, "size", 0) or 0)
        if count == 0:
            return "skip", "empty array"
        return ("ref", Deferred([value])) if count == 1 else ("array", value)
    if kind == "tensorflow" and hasattr(value, "shape"):
        try:
            count = int(value.shape.num_elements() or 0)
        except Exception:  # noqa: BLE001
            count = 0
        if count == 0:
            return "skip", "empty tensor"
        return ("ref", Deferred([value])) if count == 1 else ("array", value)
    if kind == "numpy":
        import numpy as np

        if isinstance(value, np.ndarray):
            if value.size == 0:
                return "skip", "empty array"
            if value.dtype.kind not in "biuf":
                return "skip", f"array of {value.dtype}"
            if value.size == 1:
                return "num", float(value.reshape(-1)[0])
            return "array", np.array(value, dtype=np.float64, copy=True)
        if isinstance(value, (np.bool_, np.number)):
            if isinstance(value, np.complexfloating):
                return "skip", "complex number"
            return "num", float(value)
    if isinstance(value, numbers.Real):
        try:
            return "num", float(value)
        except (TypeError, ValueError, OverflowError):
            return "skip", "not a number"
    if isinstance(value, (list, tuple)) and value and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        return "array", [float(item) for item in value]
    if hasattr(value, "__array__") and hasattr(value, "shape"):
        try:
            import numpy as np

            arr = np.asarray(value, dtype=np.float64)
            if arr.size == 1:
                return "num", float(arr.reshape(-1)[0])
            if arr.size:
                return "array", np.array(arr, copy=True)
        except Exception:  # noqa: BLE001
            pass
    return "skip", type(value).__name__


def flatten(data: Mapping[str, Any], prefix: str = "") -> Iterator[Tuple[str, Any]]:
    """Nested dicts as ``outer/inner`` keys."""
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from flatten(value, name + "/")
        else:
            yield name, value


# --- read on the journal thread ---------------------------------------------------------------------------------


def _number(ref: Any) -> float:
    kind = _framework(ref)
    if kind == "tensorflow" and hasattr(ref, "numpy"):
        ref = ref.numpy()
    try:
        return float(ref)
    except TypeError:
        return float(ref.reshape(-1)[0]) if hasattr(ref, "reshape") else math.nan


def resolve_many(deferred: Sequence[Deferred]) -> List[Optional[float]]:
    """Each value's number (``None`` for a ``finite_only`` value that isn't finite). PyTorch refs are stacked per
    device and copied to the host in one transfer, so a second of logged losses costs one device sync on this
    thread instead of one per value."""
    numbers_by_ref: Dict[int, float] = {}
    torch_refs = [ref for item in deferred for ref in item.refs if _framework(ref) == "torch"]
    if torch_refs:
        try:
            import torch

            groups: Dict[Any, List[Any]] = {}
            for ref in torch_refs:
                groups.setdefault(ref.device, []).append(ref)
            for refs in groups.values():
                stacked = torch.stack([ref.reshape(()).to(torch.float64) for ref in refs]).cpu().tolist()
                for ref, number in zip(refs, stacked):
                    numbers_by_ref[id(ref)] = float(number)
        except Exception:  # noqa: BLE001 - fall back to one read each
            numbers_by_ref.clear()
    out: List[Optional[float]] = []
    for item in deferred:
        values: List[float] = []
        for ref in item.refs:
            got = numbers_by_ref.get(id(ref))
            if got is None:
                try:
                    got = _number(ref)
                except Exception:  # noqa: BLE001
                    got = math.nan
            values.append(got)
        if getattr(item, "finite_only", False) and not all(math.isfinite(v) for v in values):
            out.append(None)
            continue
        out.append(_combine(item, values))
    return out


def _combine(item: Deferred, values: List[float]) -> float:
    if not values:
        return math.nan
    if item.how == "mean":
        return sum(values) / len(values)
    if item.how == "any":
        return 1.0 if any(v != 0 for v in values) else 0.0
    if item.how == "gt":
        return 1.0 if values[0] > item.arg else 0.0
    return values[0]


def _as_numpy(value: Any) -> Any:
    import numpy as np

    kind = _framework(value)
    if kind == "torch":
        return value.detach().to("cpu").double().numpy().ravel()
    if kind == "tensorflow" and hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64).ravel()


def distribution(value: Any, hist: bool = True) -> Tuple[List[float], Optional[Hist]]:
    """The 9 quantiles (``QUANTILES``, minimum and maximum exact) and, with ``hist``, 64 equal bins over the finite
    range. Non-finite values are left out; an array with none finite has NaN quantiles and no histogram."""
    try:
        import numpy as np
    except ImportError:
        return _distribution_plain(value, hist)
    if isinstance(value, list):
        arr = np.asarray(value, dtype=np.float64)
    else:
        arr = _as_numpy(value)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return [math.nan] * len(QUANTILES), None
    lo, hi = float(np.min(finite)), float(np.max(finite))  # NumPy 2.5's stubs match no overload of finite.min()
    sample = finite
    if finite.size > SAMPLE:
        sample = np.random.default_rng(0).choice(finite, SAMPLE, replace=False)
    quantiles = [float(q) for q in np.quantile(sample, QUANTILES)]
    quantiles[0], quantiles[-1] = lo, hi
    if not hist:
        return quantiles, None
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(finite, bins=BINS, range=(lo, hi))
    return quantiles, ([float(e) for e in edges], [int(c) for c in counts])


def _distribution_plain(value: Any, hist: bool) -> Tuple[List[float], Optional[Hist]]:
    raw = value.tolist() if hasattr(value, "tolist") else list(value)
    flat: List[float] = []
    stack = [raw]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        else:
            flat.append(float(item))
    finite = sorted(v for v in flat if math.isfinite(v))
    if not finite:
        return [math.nan] * len(QUANTILES), None
    if len(finite) > SAMPLE:
        finite = sorted(random.Random(0).sample(finite[1:-1], SAMPLE - 2) + [finite[0], finite[-1]])
    quantiles = []
    for q in QUANTILES:
        pos = q * (len(finite) - 1)
        low = int(math.floor(pos))
        high = min(low + 1, len(finite) - 1)
        quantiles.append(finite[low] + (finite[high] - finite[low]) * (pos - low))
    if not hist:
        return quantiles, None
    lo, hi = finite[0], finite[-1]
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    width = (hi - lo) / BINS
    edges = [lo + width * i for i in range(BINS)] + [hi]
    counts = [0] * BINS
    for v in finite:
        counts[min(int((v - lo) / width), BINS - 1)] += 1
    return quantiles, (edges, counts)


__all__ = ["BINS", "Deferred", "QUANTILES", "classify", "distribution", "flatten", "resolve_many"]
