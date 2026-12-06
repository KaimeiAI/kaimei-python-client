"""Fixed evaluation batches: every point of a landscape is evaluated on the same examples, chosen by a seed, and the
examples' fingerprint is stored with the result (two runs are drawn on one plane only when their fingerprints
match)."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Iterable, List, Optional, Sequence


class EvalSet:
    """The batches a landscape is evaluated on, with their fingerprint (``sha256:…`` of every array's dtype, shape
    and bytes, in order) and how they were chosen."""

    def __init__(self, batches: Sequence[Any], seed: int = 0, source: str = "batches") -> None:
        if not batches:
            raise ValueError("no evaluation batches: give data= with at least one example.")
        self.batches = list(batches)
        self.seed = int(seed)
        self.source = source
        self.fingerprint = fingerprint(self.batches)
        self.sizes = [batch_size(b) for b in self.batches]
        self.examples = int(sum(self.sizes))

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self) -> Any:
        return iter(self.batches)

    def __repr__(self) -> str:
        return f"<EvalSet {len(self.batches)} batches, {self.examples} examples, {self.fingerprint[:19]}…>"


def _leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _leaves(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _bytes(leaf: Any) -> bytes:
    module = type(leaf).__module__.split(".", 1)[0]
    if module == "torch" and hasattr(leaf, "detach"):
        tensor = leaf.detach().cpu().contiguous()
        head = f"{tensor.dtype}|{tuple(tensor.shape)}|".encode()
        try:
            return head + tensor.numpy().tobytes()
        except (TypeError, RuntimeError):
            return head + tensor.float().numpy().tobytes()
    if hasattr(leaf, "tobytes") and hasattr(leaf, "dtype"):
        import numpy as np

        array = np.ascontiguousarray(np.asarray(leaf))
        return f"{array.dtype}|{array.shape}|".encode() + array.tobytes()
    if hasattr(leaf, "__array__"):
        import numpy as np

        array = np.ascontiguousarray(np.asarray(leaf))
        return f"{array.dtype}|{array.shape}|".encode() + array.tobytes()
    return repr(leaf).encode("utf-8", "replace")


def fingerprint(batches: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    for batch in batches:
        digest.update(b"<batch>")
        for leaf in _leaves(batch):
            digest.update(_bytes(leaf))
    return "sha256:" + digest.hexdigest()


def batch_size(batch: Any) -> int:
    """Examples in a batch: the length of its first array (1 when it has none)."""
    for leaf in _leaves(batch):
        shape = getattr(leaf, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
        if isinstance(leaf, (list, tuple)):
            return len(leaf)
    return 1


def _length(value: Any) -> Optional[int]:
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) > 0:
        return int(shape[0])
    return None


def _take(value: Any, index: Sequence[int]) -> Any:
    module = type(value).__module__.split(".", 1)[0]
    if module == "torch":
        import torch

        return value[torch.as_tensor(list(index), dtype=torch.long, device=value.device)]
    if module == "pandas":
        return value.iloc[list(index)]
    import numpy as np

    return np.asarray(value)[np.asarray(index, dtype=np.int64)]


def fixed_batches(data: Any, batches: int = 4, batch_size: Optional[int] = None, seed: int = 0) -> EvalSet:
    """Choose ``batches`` evaluation batches from ``data`` by ``seed``:

    - arrays or tensors ``X``, ``(X, y)``, ``(X, y, w)`` or a dict of equal-length arrays: rows chosen by a seeded
      permutation, ``batch_size`` each (default: up to 256);
    - a PyTorch ``DataLoader`` over an indexable dataset, or such a dataset: examples chosen the same way and collated
      by the loader's ``collate_fn`` (``batch_size`` defaults to the loader's);
    - a list of batches: ``batches`` of them, chosen by the seed;
    - any other iterable, or a function returning one: its first ``batches`` batches;
    - an :class:`EvalSet`: itself."""
    if isinstance(data, EvalSet):
        return data
    if callable(data) and not hasattr(data, "__len__") and not hasattr(data, "__iter__"):
        data = data()
    count = max(1, int(batches))
    rng = random.Random(seed)
    arrays = _as_arrays(data)
    if arrays is not None:
        parts, keys = arrays
        n = _length(parts[0]) or 0
        size = int(batch_size or min(256, max(1, n // count)))
        order = list(range(n))
        rng.shuffle(order)
        chosen: List[Any] = []
        for b in range(count):
            index = sorted(order[b * size : (b + 1) * size])
            if not index:
                break
            taken = [_take(p, index) for p in parts]
            if keys is not None:
                chosen.append(dict(zip(keys, taken)))
            elif len(taken) == 1 and not isinstance(data, (tuple, list)):
                chosen.append(taken[0])
            else:
                chosen.append(tuple(taken))
        return EvalSet(chosen, seed, "arrays")
    dataset = getattr(data, "dataset", None)
    if dataset is not None and hasattr(dataset, "__getitem__") and hasattr(dataset, "__len__"):
        collate = getattr(data, "collate_fn", None)
        size = int(batch_size or getattr(data, "batch_size", None) or 64)
        return _from_dataset(dataset, collate, size, count, rng, seed)
    if hasattr(data, "__getitem__") and hasattr(data, "__len__") and type(data).__module__.split(".", 1)[0] == "torch":
        return _from_dataset(data, None, int(batch_size or 64), count, rng, seed)
    if isinstance(data, list) and data and not isinstance(data[0], (int, float)):
        picked = sorted(rng.sample(range(len(data)), count)) if len(data) > count else list(range(len(data)))
        return EvalSet([data[i] for i in picked], seed, "list")
    first: List[Any] = []
    for batch in data:
        first.append(batch)
        if len(first) >= count:
            break
    return EvalSet(first, seed, "iterable")


def _as_arrays(data: Any) -> Optional[tuple]:
    """``(parts, keys)`` when ``data`` is arrays of one length (keys for a dict), else None."""
    if isinstance(data, dict):
        values = list(data.values())
        lengths = {_length(v) for v in values}
        if values and None not in lengths and len(lengths) == 1:
            return values, list(data.keys())
        return None
    if isinstance(data, (tuple, list)) and data and all(_length(v) is not None for v in data):
        lengths = {_length(v) for v in data}
        if len(lengths) == 1 and len(data) <= 4:
            return list(data), None
        return None
    if _length(data) is not None and not hasattr(data, "dataset"):
        return [data], None
    return None


def _from_dataset(dataset: Any, collate: Any, size: int, count: int, rng: random.Random, seed: int) -> EvalSet:
    if collate is None:
        from torch.utils.data import default_collate

        collate = default_collate
    order = list(range(len(dataset)))
    rng.shuffle(order)
    chosen: List[Any] = []
    for b in range(count):
        index = sorted(order[b * size : (b + 1) * size])
        if not index:
            break
        chosen.append(collate([dataset[i] for i in index]))
    return EvalSet(chosen, seed, "dataset")


__all__ = ["EvalSet", "batch_size", "fingerprint", "fixed_batches"]
