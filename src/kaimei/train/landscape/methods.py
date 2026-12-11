"""The landscape methods. Each takes a :class:`~kaimei.train.landscape.models.Model` and an
:class:`~kaimei.train.landscape.data.EvalSet`, leaves the model's parameters exactly as it found them, and returns
plain numbers; :func:`compute` turns them into the body ``POST /v1/runs/{id}/landscapes`` takes (contract §7).

- **Random plane** (Li et al. 2018, https://arxiv.org/abs/1712.09913): two random directions, normalised filter by
  filter to the weights' own scale (1-D tensors, biases and norm gains, get no movement unless ``bias=True``).
- **Trajectory plane** (also Li et al.): the two leading principal directions of the snapshots' differences from
  the final point; snapshots project onto that plane exactly (the coordinates come from the Gram matrix's
  eigenvectors), with the share of movement each direction explains. A path that leaves the plane also gets each
  snapshot's coordinate along the third direction (``z``); the grid stays on the first two.
- **Zoom levels** (planes): besides the whole grid, finer grids on the same plane around the final point
  (``insets``), since the end of a trajectory is often smaller than one cell of the grid that holds its start.
- **Line** (Goodfellow et al. 2015): the loss along ``(1 − α)·a + α·b``.
- **Hessian** (Yao et al. 2019, PyHessian): top eigenvalues by Lanczos on Hessian-vector products (with full
  reorthogonalisation while the basis fits in memory), the trace by Hutchinson's estimator, and the spectral density
  by stochastic Lanczos quadrature.
- **Gradient noise scale** (McCandlish et al. 2018): ``B_simple = tr(Σ) / |G|²`` from per-batch and whole-set gradient
  norms.
- **Step probe**: the loss after 0, 0.25, 0.5, 1, 2 and 4 times an update, on one fixed batch.

Grids are row by y: ``loss[j][i]`` is the loss at ``(x[i], y[j])``.
"""

from __future__ import annotations

import math
import operator
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .data import EvalSet
from .models import Model, Vector

STEP_MULTIPLES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
#: A random plane's reach for a model that is only vectors (each number moves by up to this share of itself).
VECTOR_REACH = 0.1
#: Points along a line, from α = 0 to 1.
LINE_POINTS = 51
#: Lanczos keeps its whole basis (full reorthogonalisation) while it takes at most this many bytes.
REORTH_BYTES = 2 * 1024**3
#: A plane carries at most this many insets, and its grid and insets together this many cells (contract §18).
MAX_INSETS = 8
MAX_CELLS = 1_048_576
#: A trajectory's inset holds its share of the path with this much room around it, and is this share of the main
#: grid's span on a side at least and at most.
ZOOM_MARGIN = 0.35
ZOOM_SMALLEST = 1.0 / 64.0
ZOOM_LARGEST = 1.0 / 3.0


def evaluate(model: Model, data: EvalSet, metrics: Optional[Dict[str, Callable[..., Any]]] = None) -> Tuple[float, Dict[str, float]]:
    """The loss (and metrics) averaged over the evaluation batches, weighted by their sizes."""
    total = sum(data.sizes) or 1
    loss = 0.0
    found: Dict[str, float] = {}
    for batch, size in zip(data.batches, data.sizes):
        loss += model.loss(batch) * size / total
        if metrics:
            for name, value in model.metrics(batch, metrics).items():
                found[name] = found.get(name, 0.0) + value * size / total
    return loss, found


# --- directions -------------------------------------------------------------------------------------------------------


def _ndim(x: Any) -> int:
    return len(getattr(x, "shape", ()))


def _norm_rows(x: Any) -> Any:
    """Norm of each slice along the first axis."""
    if hasattr(x, "detach"):
        return x.reshape(x.shape[0], -1).norm(dim=1)
    import numpy as np

    return np.linalg.norm(np.asarray(x).reshape(np.shape(x)[0], -1), axis=1)


def _norm(x: Any) -> float:
    if hasattr(x, "detach"):
        return float(x.double().norm())
    import numpy as np

    return float(np.linalg.norm(np.asarray(x)))


def _per_number(w: Any, d: Any) -> Any:
    """``d`` with each number scaled to the size of the same number of ``w`` (filter normalisation where every number
    is a filter), keeping ``d``'s random sizes relative to one another so two directions are never alike. A weight of
    zero moves by the vector's typical size instead, so no coordinate is left still."""
    if hasattr(w, "detach"):
        import torch

        size = w.detach().abs().to(d.dtype)
        typical = float(size.pow(2).mean().sqrt()) if size.numel() else 0.0
        size = torch.where(size > 0, size, torch.full_like(size, typical or 1.0))
        spread = float(d.pow(2).mean().sqrt()) if d.numel() else 0.0
        return d / (spread or 1.0) * size
    import numpy as np

    weights = np.abs(np.asarray(w, dtype=np.float64))
    typical = float(np.sqrt(np.mean(weights**2))) if weights.size else 0.0
    weights = np.where(weights > 0, weights, typical or 1.0)
    raw = np.asarray(d, dtype=np.float64)
    spread = float(np.sqrt(np.mean(raw**2))) if raw.size else 0.0
    out = raw / (spread or 1.0) * weights
    return out.reshape(np.shape(d)) if np.ndim(d) else float(out)


def random_directions(
    model: Model,
    center: Vector,
    seed: int = 0,
    normalization: str = "filter",
    bias: bool = False,
    count: int = 2,
) -> List[Vector]:
    """``count`` random directions (seeds ``seed``, ``seed + 1``, …), normalised: ``"filter"`` (each filter, a slice
    along the first axis, scaled to the norm of the same filter of the weights), ``"layer"`` (each tensor to its
    weights' norm) or ``"none"``."""
    if normalization not in ("filter", "layer", "none"):
        raise ValueError('normalization is "filter", "layer" or "none".')
    # Filter normalisation leaves biases and other vectors still, as is usual, since the weight matrices carry the
    # plane. A model that is only vectors (a SciPy parameter vector, say) has none: each of its numbers is then a filter
    # of its own, moved in proportion to its size, rather than every direction being zero and the plane flat.
    vectors_only = not any(_ndim(w) >= 2 for w in center)
    out = []
    for k in range(count):
        direction = model.random(seed + k)
        normalised = []
        for w, d in zip(center, direction):
            if normalization == "none":
                normalised.append(d)
            elif _ndim(w) <= 1 and normalization == "filter" and vectors_only:
                normalised.append(_per_number(w, d))
            elif _ndim(w) <= 1 and normalization == "filter" and not bias:
                normalised.append(d * 0)
            elif normalization == "layer" or _ndim(w) <= 1:
                normalised.append(d * (_norm(w) / (_norm(d) + 1e-10)))
            else:
                scale = _norm_rows(w) / (_norm_rows(d) + 1e-10)
                shape = (-1,) + (1,) * (_ndim(d) - 1)
                normalised.append(d * scale.reshape(shape))
        out.append(normalised)
    return out


# --- grids and lines --------------------------------------------------------------------------------------------------


def axis(lo: float, hi: float, n: int) -> List[float]:
    if n <= 1:
        return [float(lo)]
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def grid(
    model: Model,
    center: Vector,
    d1: Vector,
    d2: Vector,
    xs: Sequence[float],
    ys: Sequence[float],
    data: EvalSet,
    metrics: Optional[Dict[str, Callable[..., Any]]] = None,
) -> Tuple[List[List[float]], Dict[str, List[List[float]]]]:
    """The loss at ``center + x·d1 + y·d2`` for every ``x`` in ``xs`` and ``y`` in ``ys`` (rows by y)."""
    loss: List[List[float]] = []
    found: Dict[str, List[List[float]]] = {name: [] for name in metrics or {}}
    with model.evaluating():
        for y in ys:
            row: List[float] = []
            rows: Dict[str, List[float]] = {name: [] for name in found}
            for x in xs:
                model.set_combination([(1.0, center), (float(x), d1), (float(y), d2)])
                value, extra = evaluate(model, data, metrics)
                row.append(value)
                for name in rows:
                    rows[name].append(extra.get(name, math.nan))
            loss.append(row)
            for name in found:
                found[name].append(rows[name])
    return loss, found


def line(
    model: Model,
    start: Vector,
    end: Vector,
    alphas: Sequence[float],
    data: EvalSet,
    metrics: Optional[Dict[str, Callable[..., Any]]] = None,
) -> Tuple[List[float], Dict[str, List[float]]]:
    """The loss at ``(1 − α)·start + α·end`` for each α."""
    losses: List[float] = []
    found: Dict[str, List[float]] = {name: [] for name in metrics or {}}
    with model.evaluating():
        for alpha in alphas:
            model.set_combination([(1.0 - float(alpha), start), (float(alpha), end)])
            value, extra = evaluate(model, data, metrics)
            losses.append(value)
            for name in found:
                found[name].append(extra.get(name, math.nan))
    return losses, found


# --- the trajectory plane ------------------------------------------------------------------------------------------------


def pca_plane(model: Model, snapshots: Any, final: Optional[List[Any]] = None) -> Dict[str, Any]:
    """The plane of the trajectory: the two leading principal directions of ``θ_i − θ_final`` over the snapshots.
    Returns ``directions`` (two model vectors of unit length), ``coords`` (each snapshot's exact ``(x, y)``; or
    ``(x, y, z)`` when the path has a third direction, an eigenvalue above 1e-12 of the total, ``z`` being the
    snapshot's coordinate along it), ``explained_variance`` (a share for each coordinate) and ``steps``."""
    import numpy as np

    if final is None:
        final = model.numpy(model.get())
    gram = snapshots.gram(final)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = np.clip(values[order], 0.0, None), vectors[:, order]
    total = float(values.sum())
    if total <= 0:
        raise ValueError("the snapshots are all the final point: the trajectory has no plane.")
    k = 2 if len(values) > 1 and values[1] > total * 1e-12 else 1
    third = k == 2 and len(values) > 2 and bool(values[2] > total * 1e-12)
    coefficients = np.zeros((len(values), 2))
    for j in range(k):
        coefficients[:, j] = vectors[:, j] / math.sqrt(values[j])
    arrays = snapshots.combine(final, coefficients)
    directions = [model.from_numpy(arrays[0])]
    if k == 2:
        directions.append(model.from_numpy(arrays[1]))
    else:
        # A straight trajectory spans one direction; the second is any unit direction across it.
        other = model.random(7)
        projection = model.dot(other, directions[0])
        other = model.combine([(1.0, other), (-projection, directions[0])])
        directions.append(model.combine([(1.0 / max(model.norm(other), 1e-30), other)]))
    # A snapshot's coordinate along principal direction j is sqrt(λ_j) times its entry in eigenvector j: the third
    # needs no direction of its own to be built.
    reach = [float(math.sqrt(values[j])) for j in range(3 if third else k)]
    coords = [
        tuple(reach[j] * float(vectors[i, j]) if j < len(reach) else 0.0 for j in range(3 if third else 2))
        for i in range(len(values))
    ]
    explained = [float(values[0] / total), float(values[1] / total) if len(values) > 1 else 0.0]
    if third:
        explained.append(float(values[2] / total))
    return {"directions": directions, "coords": coords, "explained_variance": explained, "steps": snapshots.steps}


# --- the Hessian ----------------------------------------------------------------------------------------------------------


def _hvp(model: Model, data: EvalSet, vector: Vector) -> Vector:
    """The Hessian-vector product of the loss averaged over the batches (weighted by their sizes)."""
    total = sum(data.sizes) or 1
    out: Optional[Vector] = None
    for batch, size in zip(data.batches, data.sizes):
        product = model.hvp(batch, vector)
        if out is None:
            out = model.combine([(size / total, product)])
        else:
            out = model.combine([(1.0, out), (size / total, product)])
    return out if out is not None else model.zeros()


def gradient(model: Model, data: EvalSet) -> Tuple[float, Vector]:
    total = sum(data.sizes) or 1
    loss = 0.0
    out: Optional[Vector] = None
    for batch, size in zip(data.batches, data.sizes):
        value, grads = model.grad(batch)
        loss += value * size / total
        out = model.combine([(size / total, grads)]) if out is None else model.combine([(1.0, out), (size / total, grads)])
    return loss, out if out is not None else model.zeros()


def lanczos(
    model: Model, data: EvalSet, iterations: int = 20, seed: int = 0, reorthogonalize: Optional[bool] = None
) -> Tuple[List[float], List[float]]:
    """Lanczos tridiagonalisation of the Hessian (averaged over the evaluation batches) from a random Rademacher start:
    the diagonal and off-diagonal of ``T``. With ``reorthogonalize`` (the default while the basis fits in 2 GB) every
    new vector is made orthogonal to all earlier ones, twice."""
    if reorthogonalize is None:
        reorthogonalize = iterations * model.count() * 8 <= REORTH_BYTES
    v = model.random(seed, "rademacher")
    v = model.combine([(1.0 / max(model.norm(v), 1e-30), v)])
    basis = [v] if reorthogonalize else []
    previous: Optional[Vector] = None
    beta = 0.0
    alphas: List[float] = []
    betas: List[float] = []
    for j in range(max(1, int(iterations))):
        w = _hvp(model, data, v)
        alpha = model.dot(w, v)
        terms = [(1.0, w), (-alpha, v)]
        if previous is not None:
            terms.append((-beta, previous))
        w = model.combine(terms)
        for _round in range(2 if reorthogonalize else 0):
            for q in basis:
                w = model.combine([(1.0, w), (-model.dot(w, q), q)])
        alphas.append(alpha)
        beta = model.norm(w)
        if j == iterations - 1 or beta <= 1e-10 * max(1.0, abs(alpha)):
            break
        betas.append(beta)
        previous, v = v, model.combine([(1.0 / beta, w)])
        if reorthogonalize:
            basis.append(v)
    return alphas, betas


def _tridiagonal(alphas: Sequence[float], betas: Sequence[float]) -> Tuple[Any, Any]:
    import numpy as np

    m = len(alphas)
    t = np.diag(np.asarray(alphas, dtype=np.float64))
    for i, b in enumerate(betas[: m - 1]):
        t[i, i + 1] = t[i + 1, i] = b
    return np.linalg.eigh(t)


def top_eigenvalues(model: Model, data: EvalSet, k: int = 1, iterations: int = 20, seed: int = 0) -> List[float]:
    """The ``k`` largest Hessian eigenvalues (Ritz values of Lanczos), largest first."""
    alphas, betas = lanczos(model, data, iterations=max(iterations, k + 1), seed=seed)
    values, _vectors = _tridiagonal(alphas, betas)
    return sorted((float(v) for v in values), reverse=True)[:k]


def hutchinson(model: Model, data: EvalSet, samples: int = 20, seed: int = 0) -> float:
    """``tr(H) ≈ mean zᵀHz`` over Rademacher vectors ``z``."""
    total = 0.0
    for s in range(samples):
        z = model.random(seed + 1000 + s, "rademacher")
        total += model.dot(z, _hvp(model, data, z))
    return total / max(1, samples)


def density(model: Model, data: EvalSet, runs: int = 4, iterations: int = 40, seed: int = 0, points: int = 200) -> Dict[str, Any]:
    """The Hessian's spectral density by stochastic Lanczos quadrature: Ritz values weighted by the squared first
    components of their vectors, averaged over ``runs`` starts and smoothed by a Gaussian."""
    import numpy as np

    nodes: List[float] = []
    weights: List[float] = []
    for r in range(runs):
        alphas, betas = lanczos(model, data, iterations=iterations, seed=seed + 100 + r)
        values, vectors = _tridiagonal(alphas, betas)
        nodes.extend(float(v) for v in values)
        weights.extend(float(w) / runs for w in vectors[0, :] ** 2)
    lo, hi = min(nodes), max(nodes)
    pad = 0.05 * (hi - lo) + 1e-12
    xs = np.linspace(lo - pad, hi + pad, points)
    sigma = max((hi - lo + 2 * pad) / points * 2.0, 1e-12)
    node_array, weight_array = np.asarray(nodes), np.asarray(weights)
    ys = (weight_array[None, :] * np.exp(-((xs[:, None] - node_array[None, :]) ** 2) / (2 * sigma**2))).sum(axis=1)
    ys /= sigma * math.sqrt(2 * math.pi)
    area = float(np.sum((ys[1:] + ys[:-1]) * np.diff(xs)) / 2.0)
    if area > 0:
        ys = ys / area
    return {"grid": [float(x) for x in xs], "values": [float(y) for y in ys], "nodes": nodes, "weights": weights}


# --- noise scale and step probe ---------------------------------------------------------------------------------------------


def noise_scale(model: Model, data: EvalSet) -> Dict[str, float]:
    """McCandlish et al.'s simple noise scale from the batches' gradients (small batches) and their average (the
    whole set): ``B_simple = b·n·(S − |G_n|²) / (n·|G_n|² − S)`` with ``S`` the mean squared norm of the per-batch
    gradients, ``b`` the batch size and ``n`` the number of batches."""
    if len(data.batches) < 2:
        raise ValueError("the noise scale needs at least 2 evaluation batches (batches=).")
    with model.evaluating():
        grads = [model.grad(batch)[1] for batch in data.batches]
    n = len(grads)
    total = sum(data.sizes)
    small = sum(model.dot(g, g) for g in grads) / n
    whole = model.combine([(size / total, g) for g, size in zip(grads, data.sizes)])
    big = model.dot(whole, whole)
    b = total / n
    noise = b * n * (small - big) / (n - 1)
    signal = (n * big - small) / (n - 1)
    return {
        "noise_scale": noise / signal if signal > 0 else math.nan,
        "trace_sigma": noise,
        "gradient_norm_sq": signal,
        "batch_size": b,
        "batches": n,
    }


def step_probe(model: Model, before: Vector, update: Vector, batch: Any, multiples: Sequence[float] = STEP_MULTIPLES) -> Dict[float, float]:
    """The loss on ``batch`` at ``before + k·update`` for each ``k``."""
    out: Dict[float, float] = {}
    with model.evaluating():
        for k in multiples:
            model.set_combination([(1.0, before), (float(k), update)])
            out[float(k)] = model.loss(batch)
    return out


def probe_key(multiple: float) -> str:
    return f"landscape/step_probe/x{multiple:g}"


# --- whole computations, as contract bodies ---------------------------------------------------------------------------------


def _ranges(values: Sequence[float], margin: float) -> List[float]:
    lo, hi = min(list(values) + [0.0]), max(list(values) + [0.0])
    span = hi - lo or 1.0
    return [lo - margin * span, hi + margin * span]


# --- zoom levels ---------------------------------------------------------------------------------------------------------


def zoom_levels(levels: Any, kind: str = "pca-plane") -> int:
    """How many zoom levels a plane is computed at: ``levels`` (a whole number from 1, the grid alone; each one more
    is an inset around the final point, and more than 9 count as 9), or by default 2 for a trajectory plane and 1 for
    a random one."""
    if levels is None:
        return 2 if kind == "pca-plane" else 1
    try:
        count = operator.index(levels)
    except TypeError:
        count = 0
    if isinstance(levels, bool) or count < 1:
        raise ValueError("levels is a whole number, 1 or more: 1 is the grid alone, each one more an inset around the final point.")
    return min(count, MAX_INSETS + 1)


def path_zooms(
    coords: Sequence[Sequence[float]], rx: Sequence[float], ry: Sequence[float], count: int
) -> List[Tuple[str, List[List[float]]]]:
    """The ranges of a trajectory plane's insets, widest first, as ``(label, [[x0, x1], [y0, y1]])``. Inset ``i``
    is centred on the final point (0, 0), has the main ranges' proportions, and holds the last ``1 / 4**i`` of the
    snapshots (``coords``, in step order) with 35% of room around them: between 1/64 and 1/3 of the main span on a
    side, and never past the main ranges. There are fewer than ``count`` when the path is too short for a level
    (fewer than ``4**i`` snapshots), when it ends where it stands, when the final point is at the edge of the main
    ranges, or when a level would be no finer than the one before it."""
    out: List[Tuple[str, List[List[float]]]] = []
    span_x, span_y = float(rx[1]) - float(rx[0]), float(ry[1]) - float(ry[0])
    if count < 1 or not (span_x > 0 and span_y > 0 and math.isfinite(span_x) and math.isfinite(span_y)):
        return out
    # The share of the main spans a rectangle about the final point may take and stay inside them.
    room = min(2 * min(-float(rx[0]), float(rx[1])) / span_x, 2 * min(-float(ry[0]), float(ry[1])) / span_y)
    n = len(coords)
    last = 1.0
    for level in range(1, count + 1):
        if 4**level > n:
            break
        tail = coords[n - math.ceil(n / 4**level) :]
        reach = max(2 * max(abs(c[0]) for c in tail) / span_x, 2 * max(abs(c[1]) for c in tail) / span_y)
        if not (reach > 0 and math.isfinite(reach)):
            break
        share = min(max((1 + ZOOM_MARGIN) * reach, ZOOM_SMALLEST), ZOOM_LARGEST, room)
        if share < ZOOM_SMALLEST:
            break
        if share > 0.75 * last:
            continue
        # (The limits again, so a rounding in the last place never puts an inset past the main ranges.)
        half_x = min(share * span_x / 2, -float(rx[0]), float(rx[1]))
        half_y = min(share * span_y / 2, -float(ry[0]), float(ry[1]))
        out.append((f"last {100 / 4**level:.3g}% of the path", [[-half_x, half_x], [-half_y, half_y]]))
        last = share
    return out


def range_zooms(rx: Sequence[float], ry: Sequence[float], count: int) -> List[Tuple[str, List[List[float]]]]:
    """The ranges of a random plane's insets: inset ``i`` spans the main ranges over ``4**i``, about the weights' own
    point (0, 0), or about the ranges' middle when they don't hold it."""
    out: List[Tuple[str, List[List[float]]]] = []
    for level in range(1, count + 1):
        ranges = []
        for lo, hi in ((float(rx[0]), float(rx[1])), (float(ry[0]), float(ry[1]))):
            about = 0.0 if min(lo, hi) <= 0.0 <= max(lo, hi) else (lo + hi) / 2
            ranges.append([about + (lo - about) / 4**level, about + (hi - about) / 4**level])
        if any(lo == hi or not (math.isfinite(lo) and math.isfinite(hi)) for lo, hi in ranges):
            break
        out.append((f"1/{4**level} of the range", ranges))
    return out


def _inset_count(levels: Any, kind: str, nx: int, ny: int) -> int:
    """Insets asked for (``levels`` less the grid itself) that fit: the grid and its insets share 1,048,576 cells."""
    return max(0, min(zoom_levels(levels, kind) - 1, MAX_CELLS // max(1, nx * ny) - 1))


def _insets(
    model: Model,
    center: Vector,
    d1: Vector,
    d2: Vector,
    zooms: Sequence[Tuple[str, List[List[float]]]],
    nx: int,
    ny: int,
    data: EvalSet,
    metrics: Optional[Dict[str, Callable[..., Any]]],
) -> List[Dict[str, Any]]:
    """Each zoom's grid: the plane's own directions and resolution, over finer ranges."""
    out = []
    for label, ((x0, x1), (y0, y1)) in zooms:
        xs, ys = axis(x0, x1, nx), axis(y0, y1, ny)
        loss, found = grid(model, center, d1, d2, xs, ys, data, metrics)
        out.append({"label": label, "ranges": [[x0, x1], [y0, y1]], "grid": {"x": xs, "y": ys, "loss": loss, "metrics": found}})
    return out


def _point(step: Any, coords: Sequence[float], loss: float) -> Dict[str, Any]:
    """A trajectory point: ``z`` only when the path has a third direction."""
    point: Dict[str, Any] = {"step": int(step), "x": coords[0], "y": coords[1]}
    if len(coords) > 2:
        point["z"] = coords[2]
    point["loss"] = loss
    return point


def compute(
    kind: str,
    model: Model,
    data: EvalSet,
    *,
    center_step: Optional[int] = None,
    resolution: Any = 31,
    ranges: Any = None,
    normalization: str = "filter",
    bias: bool = False,
    seed: int = 0,
    metrics: Optional[Dict[str, Callable[..., Any]]] = None,
    snapshots: Any = None,
    start: Optional[Vector] = None,
    end: Optional[Vector] = None,
    from_step: Optional[int] = None,
    to_step: Optional[int] = None,
    other_run: Optional[str] = None,
    alphas: Optional[Sequence[float]] = None,
    top: int = 5,
    iterations: int = 30,
    trace_samples: int = 20,
    density_runs: int = 4,
    lr: Optional[float] = None,
    label: Optional[str] = None,
    margin: float = 0.2,
    levels: Optional[int] = None,
) -> Dict[str, Any]:
    """One landscape (``pca-plane``, ``random-plane``, ``line`` or ``hessian``) as the body of
    ``POST /v1/runs/{id}/landscapes``. A plane is computed at ``levels`` zoom levels (2 for a trajectory plane, 1 for
    a random one, unless given): its grid, and for each level more an inset on the same plane around the final point
    (``insets``; see :func:`path_zooms` and :func:`range_zooms`). ``stats`` says how many there are (``levels``)
    and, for a model with batch norm, on which statistics it was evaluated (``batchnorm``)."""
    began = time.perf_counter()
    nx, ny = (resolution, resolution) if isinstance(resolution, int) else (int(resolution[0]), int(resolution[1]))
    model.batchnorm_used()  # from here on: what this computation's evaluations ran on
    body: Dict[str, Any] = {
        "kind": kind,
        "label": label,
        "center_step": center_step,
        "resolution": None,
        "ranges": None,
        "normalization": None,
        "eval_fingerprint": data.fingerprint,
        "compute_seconds": None,
        "grid": None,
        "line": None,
        "trajectory": [],
        "explained_variance": None,
        "stats": {"lr": lr, "eval_examples": data.examples, "eval_batches": len(data.batches), "seed": seed, "tensors": len(model.names)},
    }
    center = model.get()
    if kind == "random-plane":
        zooms = _inset_count(levels, kind, nx, ny)
        d1, d2 = random_directions(model, center, seed=seed, normalization=normalization, bias=bias)
        # A model that is only vectors moves each number in proportion to itself (random_directions): +-1 would take
        # every parameter to zero or double it, so its plane spans +-10% unless asked otherwise.
        reach = VECTOR_REACH if normalization == "filter" and not any(_ndim(w) >= 2 for w in center) else 1.0
        (x0, x1), (y0, y1) = ranges or ((-reach, reach), (-reach, reach))
        rx, ry = [float(x0), float(x1)], [float(y0), float(y1)]
        xs, ys = axis(rx[0], rx[1], nx), axis(ry[0], ry[1], ny)
        loss, found = grid(model, center, d1, d2, xs, ys, data, metrics)
        insets = _insets(model, center, d1, d2, range_zooms(rx, ry, zooms), nx, ny, data, metrics)
        body.update(
            resolution=[nx, ny],
            ranges=[rx, ry],
            normalization=normalization,
            grid={"x": xs, "y": ys, "loss": loss, "metrics": found},
            insets=insets,
        )
        body["stats"]["levels"] = 1 + len(insets)
    elif kind == "pca-plane":
        zooms = _inset_count(levels, kind, nx, ny)
        if snapshots is None or len(snapshots) < 2:
            raise ValueError("a trajectory plane needs at least 2 snapshots besides the final point.")
        plane = pca_plane(model, snapshots)
        d1, d2 = plane["directions"]
        coords = plane["coords"]
        if ranges is None:
            rx, ry = _ranges([c[0] for c in coords], margin), _ranges([c[1] for c in coords], margin)
        else:
            rx, ry = [float(v) for v in ranges[0]], [float(v) for v in ranges[1]]
        xs, ys = axis(rx[0], rx[1], nx), axis(ry[0], ry[1], ny)
        loss, found = grid(model, center, d1, d2, xs, ys, data, metrics)
        insets = _insets(model, center, d1, d2, path_zooms(coords, rx, ry, zooms), nx, ny, data, metrics)
        trajectory = []
        with model.evaluating():
            final_loss, _extra = evaluate(model, data)
            for i, (step, point) in enumerate(zip(plane["steps"], coords)):
                model.set(model.from_numpy(snapshots.read(i)))
                value, _extra = evaluate(model, data)
                trajectory.append(_point(step, point, value))
        if center_step is not None and (not trajectory or trajectory[-1]["step"] != center_step):
            trajectory.append(_point(center_step, (0.0,) * len(coords[0]), final_loss))
        body.update(
            resolution=[nx, ny],
            ranges=[rx, ry],
            normalization="pca",
            grid={"x": xs, "y": ys, "loss": loss, "metrics": found},
            insets=insets,
            trajectory=trajectory,
            explained_variance=plane["explained_variance"],
        )
        body["stats"]["levels"] = 1 + len(insets)
    elif kind == "line":
        a = start if start is not None else center
        b = end if end is not None else center
        points = [float(v) for v in alphas] if alphas is not None else axis(0.0, 1.0, LINE_POINTS)
        losses, along = line(model, a, b, points, data, metrics)
        body.update(
            # Contract §7: a line's resolution is [points]; the API refuses [points, 1].
            resolution=[len(points)],
            line={"alpha": points, "loss": losses, "metrics": along, "from_step": from_step, "to_step": to_step, "other_run": other_run},
        )
    elif kind == "hessian":
        with model.evaluating():
            tops = top_eigenvalues(model, data, k=top, iterations=iterations, seed=seed)
            trace = hutchinson(model, data, samples=trace_samples, seed=seed) if trace_samples else None
            spectrum = density(model, data, runs=density_runs, iterations=iterations, seed=seed) if density_runs else None
        body["stats"].update(top_eigenvalues=tops, trace=trace, density=spectrum, stability_line=(2.0 / lr) if lr else None)
    else:
        raise ValueError(f"no landscape kind {kind!r}: pca-plane, random-plane, line or hessian.")
    statistics = model.batchnorm_used()
    if statistics is not None:
        body["stats"]["batchnorm"] = statistics
    body["compute_seconds"] = round(time.perf_counter() - began, 4)
    return body


__all__ = [
    "STEP_MULTIPLES",
    "compute",
    "density",
    "evaluate",
    "gradient",
    "grid",
    "hutchinson",
    "lanczos",
    "line",
    "noise_scale",
    "path_zooms",
    "pca_plane",
    "probe_key",
    "random_directions",
    "range_zooms",
    "step_probe",
    "top_eigenvalues",
    "zoom_levels",
]
