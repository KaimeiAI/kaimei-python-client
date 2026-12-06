"""Statistics of lists of PyTorch tensors, computed on their device without reading a value on the host.

Every function returns device tensors; a capture concatenates them and makes one host transfer (see
:mod:`internals_torch`). The per-tensor sums (sum of squares, element count, non-zero count, non-finite count) add
up across shards, so the same code gives whole-tensor numbers for FSDP, ZeRO-3 and tensor-parallel training after
one ``all_reduce``; extremes combine by maximum, and histograms over agreed edges add up too.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from .._values import QUANTILES

#: Bins of the fine histogram that sharded quantiles are read from (8 × the 64 bins the contract sends).
FINE_BINS = 512
BINS = 64
#: Elements bincounted at once (bounds the temporary index tensor).
CHUNK = 1 << 24


def _torch() -> Any:
    import torch

    return torch


def local(tensor: Any) -> Any:
    """The part of a tensor this process holds: a DTensor's local shard, a DeepSpeed ZeRO-3 partition, or the tensor
    itself."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    if to_local is not None and type(tensor).__name__ == "DTensor":
        return to_local()
    partition = getattr(tensor, "ds_tensor", None)
    if partition is not None:
        return partition
    return tensor


def sums(tensors: Sequence[Optional[Any]], sizes: Optional[Sequence[int]] = None) -> Any:
    """``(T, 4)`` float64: sum of squares, element count, non-zero count and non-finite count of each tensor. A
    missing tensor (a parameter without a gradient) counts as ``sizes[i]`` zeros. Norms come from
    ``torch._foreach_norm`` (one launch for all of them), non-zeros from its order-0 form."""
    torch = _torch()
    present = [t for t in tensors if t is not None]
    device = present[0].device if present else torch.device("cpu")
    count = len(tensors)
    out = torch.zeros((count, 4), dtype=torch.float64, device=device)
    if present:
        flat = [t.detach() for t in present]
        norms = _foreach_norm(flat, 2.0)
        nonzero = _foreach_norm(flat, 0.0)
        bad = [(~torch.isfinite(t)).sum() if t.is_floating_point() else t.new_zeros((), dtype=torch.int64) for t in flat]
        rows = [i for i, t in enumerate(tensors) if t is not None]
        index = torch.tensor(rows, device=device)
        out[index, 0] = torch.stack(norms).to(torch.float64) ** 2
        out[index, 1] = torch.tensor([float(t.numel()) for t in flat], dtype=torch.float64, device=device)
        out[index, 2] = torch.stack(nonzero).to(torch.float64)
        out[index, 3] = torch.stack(bad).to(torch.float64)
    if sizes is not None:
        for i, t in enumerate(tensors):
            if t is None:
                out[i, 1] = float(sizes[i])
    return out


def _foreach_norm(tensors: List[Any], order: float) -> List[Any]:
    torch = _torch()
    low = any(t.dtype in (torch.float16, torch.bfloat16) for t in tensors)
    try:
        if low:
            return list(torch._foreach_norm(tensors, order, dtype=torch.float32))
        return list(torch._foreach_norm(tensors, order))
    except (TypeError, RuntimeError, AttributeError):
        return [torch.linalg.vector_norm(t.float() if low else t, order) for t in tensors]


def finish(totals: Any) -> Tuple[Any, Any, Any]:
    """Norms, shares of exact zeros, and non-finite counts from :func:`sums` (added up over shards first)."""
    torch = _torch()
    norm = torch.sqrt(totals[:, 0])
    numel = totals[:, 1].clamp_min(1.0)
    zero = (totals[:, 1] - totals[:, 2]) / numel
    return norm, zero, totals[:, 3]


def extremes(tensors: Sequence[Optional[Any]]) -> Any:
    """``(T, 2)`` float64: each tensor's largest finite value and the negated smallest (so one ``max`` reduction
    combines both across shards). ``-inf`` where a tensor has no finite value."""
    torch = _torch()
    present = [t for t in tensors if t is not None]
    device = present[0].device if present else torch.device("cpu")
    out = torch.full((len(tensors), 2), float("-inf"), dtype=torch.float64, device=device)
    for i, t in enumerate(tensors):
        if t is None or t.numel() == 0:
            continue
        x = t.detach().reshape(-1)
        if not x.is_floating_point():
            x = x.double()
        finite = torch.isfinite(x)
        out[i, 0] = torch.where(finite, x, x.new_tensor(float("-inf"))).amax().to(torch.float64)
        out[i, 1] = (-torch.where(finite, x, x.new_tensor(float("inf")))).amax().to(torch.float64)
    return out


def edges_from(extreme: Any) -> Tuple[Any, Any]:
    """Histogram ranges ``(lo, hi)`` per tensor from :func:`extremes`: the exact finite range, widened by half a unit
    each way when it is one value (as a logged array's histogram is)."""
    torch = _torch()
    hi = extreme[:, 0]
    lo = -extreme[:, 1]
    same = hi <= lo
    lo = torch.where(same, lo - 0.5, lo)
    hi = torch.where(same, hi + 0.5, hi)
    return lo, hi


def histogram(tensor: Optional[Any], lo: Any, hi: Any, bins: int = BINS) -> Any:
    """Counts of the tensor's finite values in ``bins`` equal bins over ``[lo, hi]`` (device scalars), the last bin
    closed, as ``numpy.histogram`` counts. Read in chunks so the temporary index tensor stays small."""
    torch = _torch()
    device = lo.device
    counts = torch.zeros(bins, dtype=torch.float64, device=device)
    if tensor is None or tensor.numel() == 0:
        return counts
    x = tensor.detach().reshape(-1)
    width = (hi - lo).to(torch.float64)
    for start in range(0, x.numel(), CHUNK):
        part = x[start : start + CHUNK].to(torch.float64)
        finite = torch.isfinite(part)
        position = ((part - lo) / width * bins).floor()
        position = torch.where(finite, position.clamp(0, bins - 1), torch.full_like(position, bins))
        counts += torch.bincount(position.long(), minlength=bins + 1)[:bins].to(torch.float64)
    return counts


def quantiles_from_histogram(counts: Sequence[float], lo: float, hi: float, minimum: float, maximum: float) -> List[float]:
    """The contract's 9 quantiles read from a fine histogram over ``[lo, hi]`` (linear within a bin), the extremes
    exact. How sharded captures get quantiles: histograms add across shards, samples do not."""
    total = float(sum(counts))
    if total <= 0 or minimum > maximum:
        return [float("nan")] * len(QUANTILES)
    width = (hi - lo) / len(counts)
    out: List[float] = []
    cumulative = [0.0]
    for c in counts:
        cumulative.append(cumulative[-1] + float(c))
    for q in QUANTILES:
        if q <= 0:
            out.append(minimum)
            continue
        if q >= 1:
            out.append(maximum)
            continue
        target = q * total
        b = 0
        while b < len(counts) - 1 and cumulative[b + 1] < target:
            b += 1
        inside = float(counts[b])
        share = 0.0 if inside <= 0 else (target - cumulative[b]) / inside
        value = lo + (b + min(max(share, 0.0), 1.0)) * width
        out.append(min(max(value, minimum), maximum))
    return out


def coarsen(counts: Sequence[float], into: int = BINS) -> List[int]:
    """A fine histogram's counts summed into ``into`` bins (512 → 64: every 8 fine bins make one)."""
    group = len(counts) // into
    return [int(round(sum(counts[i * group : (i + 1) * group]))) for i in range(into)]


def sample(tensor: Any, size: int, generator: Any) -> Any:
    """At most ``size`` values of the tensor (all of them when it has fewer), drawn with replacement by ``generator``
    so the training's own random streams are never touched; non-finite values become NaN."""
    torch = _torch()
    x = tensor.detach().reshape(-1)
    if x.numel() > size:
        index = torch.randint(x.numel(), (size,), generator=generator, device=x.device)
        x = x[index]
    x = x.to(torch.float32) if x.dtype != torch.float64 else x
    return torch.where(torch.isfinite(x), x, torch.full_like(x, float("nan")))


def quantiles(values: Any) -> Any:
    """The 9 contract quantiles of a sample (NaN-ignoring; linear interpolation, as numpy's default)."""
    torch = _torch()
    levels = torch.tensor(QUANTILES, dtype=values.dtype, device=values.device)
    if values.numel() == 0:
        return torch.full((len(QUANTILES),), float("nan"), dtype=torch.float64, device=values.device)
    return torch.nanquantile(values, levels).to(torch.float64)


def describe(tensor: Optional[Any], size: int, generator: Any, hist: bool) -> List[Any]:
    """One tensor's distribution as device values: 9 quantiles (inner ones from a sample, extremes exact), the exact
    finite range ``(lo, hi)`` and, with ``hist``, 64 bin counts over that range: ``9 + 2 (+ 64)`` numbers."""
    torch = _torch()
    if tensor is None or tensor.numel() == 0:
        device = tensor.device if tensor is not None else torch.device("cpu")
        nan = torch.full((9 + 2 + (BINS if hist else 0),), float("nan"), dtype=torch.float64, device=device)
        return [nan]
    extreme = extremes([tensor])
    q = quantiles(sample(tensor, size, generator))
    parts = [q, extreme[0, 0:1], -extreme[0, 1:2]]
    if hist:
        lo, hi = edges_from(extreme)
        parts.append(histogram(tensor, lo[0], hi[0]))
    return [torch.cat([p.reshape(-1).to(torch.float64) for p in parts])]


class Distributions:
    """A capture's distributions, described together: each tensor's exact extremes and (every 10th capture) its
    histogram as it is added, and the quantiles of every sample in one ``nanquantile`` over a NaN-padded matrix at
    :meth:`finish` (one sort launch instead of one per tensor)."""

    def __init__(self, size: int, generator: Any) -> None:
        self.size = int(size)
        self.generator = generator
        self.items: List[Tuple[str, Any, Any, Any]] = []

    def add(self, key: str, tensor: Any, hist: bool, extreme: Any = None) -> None:
        """``extreme`` (``[max, -min]``) when the caller has it already (activations take it from ``aminmax``)."""
        torch = _torch()
        if tensor is None or tensor.numel() == 0:
            return
        if extreme is None:
            extreme = extremes([tensor])[0]
        counts = None
        if hist:
            lo, hi = edges_from(extreme.reshape(1, 2))
            counts = histogram(tensor, lo[0], hi[0])
        sample_values = sample(tensor, self.size, self.generator(tensor.device))
        self.items.append((key, sample_values, extreme.to(torch.float64), counts))

    def add_sample(self, key: str, sampled: Any, extreme: Any) -> None:
        """A sample taken earlier (an activation's, in its forward hook) with its exact extremes."""
        self.items.append((key, sampled, extreme, None))

    def finish(self) -> List[Tuple[str, Any, bool]]:
        """``(key, values, hist)`` per tensor, as :func:`read_description` reads them."""
        torch = _torch()
        if not self.items:
            return []
        width = max(int(item[1].numel()) for item in self.items)
        device = self.items[0][1].device
        padded = torch.full((len(self.items), width), float("nan"), dtype=torch.float32, device=device)
        for row, item in enumerate(self.items):
            padded[row, : item[1].numel()] = item[1].to(torch.float32)
        levels = torch.tensor(QUANTILES, dtype=torch.float32, device=device)
        table = torch.nanquantile(padded, levels, dim=1).transpose(0, 1).to(torch.float64)
        out = []
        for row, (key, _sample, extreme, counts) in enumerate(self.items):
            parts = [table[row], extreme[0:1], -extreme[1:2]]
            if counts is not None:
                parts.append(counts)
            out.append((key, torch.cat([p.reshape(-1) for p in parts]), counts is not None))
        self.items = []
        return out


def read_description(values: Sequence[float], hist: bool) -> Tuple[List[float], Optional[Tuple[List[float], List[int]]]]:
    """:func:`describe`'s numbers, back on the host, as the run's ``(quantiles, hist)``."""
    import math

    quantile = [float(v) for v in values[:9]]
    hi, lo = float(values[9]), float(values[10])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        return [math.nan] * 9, None
    quantile[0], quantile[-1] = lo, hi
    if not hist:
        return quantile, None
    counts = [int(round(c)) for c in values[11 : 11 + BINS]]
    a, b = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
    width = (b - a) / BINS
    edges = [a + width * i for i in range(BINS)] + [b]
    return quantile, (edges, counts)


__all__ = [
    "BINS",
    "Distributions",
    "FINE_BINS",
    "coarsen",
    "describe",
    "edges_from",
    "extremes",
    "finish",
    "histogram",
    "local",
    "quantiles",
    "quantiles_from_histogram",
    "read_description",
    "sample",
    "sums",
]
