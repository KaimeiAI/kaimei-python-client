"""JAX, Flax, Equinox and Optax: ``kaimei.jax.monitor(...)``, an Optax transformation that measures per-layer
internals inside ``jit``.

::

    import kaimei, optax

    run = kaimei.init(project="credit-risk")
    tx = kaimei.jax.monitor(optax.adam(1e-3))          # wraps the optimizer: gradients, weights and updates
    # or: optax.chain(kaimei.jax.monitor(), optax.adam(1e-3))   # first in a chain: gradients and weights

On a capture step (the first update, every 10th to update 500, then every ``every``-th) the statistics are computed
inside the compiled step under ``lax.cond`` and handed to the host by ``jax.debug.callback``; other steps pay one
comparison. Per leaf of the parameter pytree (named by its path, ``params.Dense_0.kernel``): ``layers/grad_norm``,
``weight_norm``, ``update_ratio`` (when wrapping an optimizer), ``grad_zero_frac`` and ``nonfinite``; at
``detail="full"`` also the 9 quantiles of the gradients and weights (``dist/grad|weight/<leaf>``, from at most 65,536
evenly strided values, extremes exact). Rows are recorded at step ``n - 1`` for update ``n``: the step a loop that
logs once per iteration (``run.log`` without ``step=``) gives that iteration. The governor doesn't apply: the
schedule is part of the compiled step.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, NamedTuple, Optional

from .._util import warn_once
from .internals import (
    EARLY_EVERY,
    EARLY_UNTIL,
    EVERY,
    MAX_TENSORS,
    SAMPLE,
    emit,
    level,
    now_ms,
    select,
)

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


class MonitorState(NamedTuple):
    count: Any
    inner: Any


def _leaf_names(tree: Any) -> List[str]:
    import jax

    from ..landscape.models import _dotted

    return [_dotted(jax.tree_util.keystr(path)) for path, _leaf in jax.tree_util.tree_flatten_with_path(tree)[0]]


def monitor(
    inner: Any = None,
    *,
    every: int = EVERY,
    early_every: int = EARLY_EVERY,
    early_until: int = EARLY_UNTIL,
    detail: Optional[str] = None,
    layers: Any = None,
    max_tensors: int = MAX_TENSORS,
    run: Any = None,
) -> Any:
    """The Optax transformation (see the module docstring). ``inner`` is the optimizer to wrap (its updates give the
    update ratio); without it the transformation passes gradients through unchanged. ``run`` defaults to the current
    run when a capture arrives; ``detail`` to that run's."""
    import jax
    import jax.numpy as jnp
    import optax

    state: Dict[str, Any] = {"names": None, "chosen": None, "level": None, "sizes": None}

    def chosen_level() -> int:
        if state["level"] is None:
            target = run if run is not None else _current()
            state["level"] = level(detail if detail is not None else getattr(target, "detail", None))
        return int(state["level"])

    def init(params: Any) -> MonitorState:
        return MonitorState(count=jnp.zeros([], jnp.int32), inner=inner.init(params) if inner is not None else optax.EmptyState())

    def rows(grads: List[Any], params: Optional[List[Any]], updates: Optional[List[Any]], full: bool) -> Any:
        out = []
        for i in state["chosen"]:
            g = grads[i].astype(jnp.float32)
            nan = jnp.asarray(jnp.nan, jnp.float32)
            w = params[i].astype(jnp.float32) if params is not None else None
            u = updates[i].astype(jnp.float32) if updates is not None else None
            parts = [
                jnp.sum(g * g),
                jnp.sum((g != 0).astype(jnp.float32)),
                jnp.sum((~jnp.isfinite(g)).astype(jnp.float32)),
                jnp.sum(w * w) if w is not None else nan,
                jnp.sum((~jnp.isfinite(w)).astype(jnp.float32)) if w is not None else nan,
                jnp.sum(u * u) if u is not None else nan,
            ]
            if full:
                parts.extend(_quantiles(jnp, g))
                parts.extend(_quantiles(jnp, w) if w is not None else [nan] * len(QUANTILES))
            out.append(jnp.stack(parts))
        return jnp.stack(out)

    def update(updates: Any, monitor_state: MonitorState, params: Any = None) -> Any:
        grads = updates
        if inner is not None:
            new_updates, inner_state = inner.update(updates, monitor_state.inner, params)
        else:
            new_updates, inner_state = updates, monitor_state.inner
        n = monitor_state.count + 1
        try:
            leaves = jax.tree_util.tree_leaves(grads)
            if state["names"] is None:
                names = _leaf_names(grads)
                state["names"] = names
                state["chosen"] = select(names, layers, max_tensors)
                state["sizes"] = [int(leaves[i].size) for i in state["chosen"]]
            full = chosen_level() >= 2
            if chosen_level() >= 1 and state["chosen"]:
                due = (n == 1) | ((n <= early_until) & (n % early_every == 0)) | ((n > early_until) & (n % every == 0))
                param_leaves = jax.tree_util.tree_leaves(params) if params is not None else None
                update_leaves = jax.tree_util.tree_leaves(new_updates) if inner is not None else None

                def capture(operands: Any) -> None:
                    g, p, u, count = operands
                    jax.debug.callback(_host, rows(g, p, u, full), count, full)

                jax.lax.cond(due, capture, lambda operands: None, (leaves, param_leaves, update_leaves, n))
        except Exception as exc:  # noqa: BLE001 - never break the user's step
            warn_once("jax-monitor", "Kaimei: kaimei.jax.monitor couldn't measure this step: %s", exc)
        return new_updates, MonitorState(count=n, inner=inner_state)

    def _host(values: Any, count: Any, full: Any) -> None:
        import numpy as np

        target = run if run is not None else _current()
        if target is None or getattr(target, "finished", False):
            return
        values = np.asarray(values, dtype=np.float64)
        n = int(np.asarray(count))
        step = n - 1
        when = now_ms()
        names = [state["names"][i] for i in state["chosen"]]
        sizes = np.maximum(np.asarray(state["sizes"], dtype=np.float64), 1.0)
        grad_norm = np.sqrt(values[:, 0])
        weight_norm = np.sqrt(values[:, 3])
        update_norm = np.sqrt(values[:, 5])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(weight_norm > 0, update_norm / weight_norm, np.nan)
        matrices = [
            ("layers/grad_norm", names, step, when, grad_norm.tolist()),
            ("layers/grad_zero_frac", names, step, when, ((sizes - values[:, 1]) / sizes).tolist()),
            ("layers/nonfinite", names, step, when, np.nan_to_num(values[:, 2] + values[:, 4], nan=0.0).tolist()),
        ]
        if not np.all(np.isnan(weight_norm)):
            matrices.insert(1, ("layers/weight_norm", names, step, when, weight_norm.tolist()))
        if not np.all(np.isnan(update_norm)):
            matrices.insert(2, ("layers/update_ratio", names, step, when, ratio.tolist()))
        dists = []
        if bool(np.asarray(full)):
            width = len(QUANTILES)
            for row, name in zip(values, names):
                for kind, start in (("grad", 6), ("weight", 6 + width)):
                    quantiles = [float(v) for v in row[start : start + width]]
                    if all(math.isnan(v) for v in quantiles):
                        continue
                    dists.append((f"dist/{kind}/{name}", step, when, quantiles, None))
        emit(target, lambda: {"matrices": matrices, "dists": dists})

    return optax.GradientTransformation(init, update)


def _quantiles(jnp: Any, x: Any) -> List[Any]:
    """The 9 quantiles of at most ``SAMPLE`` evenly strided values (the extremes over every finite value)."""
    flat = x.reshape(-1)
    stride = max(1, int(math.ceil(flat.size / SAMPLE)))
    sample = jnp.where(jnp.isfinite(flat[::stride]), flat[::stride], jnp.nan)
    inner = jnp.nanquantile(sample, jnp.asarray(QUANTILES, jnp.float32))
    finite = jnp.isfinite(flat)
    lo = jnp.min(jnp.where(finite, flat, jnp.inf))
    hi = jnp.max(jnp.where(finite, flat, -jnp.inf))
    return [lo] + [inner[k] for k in range(1, len(QUANTILES) - 1)] + [hi]


def _current() -> Any:
    from ..run import current_run

    return current_run()


__all__ = ["MonitorState", "monitor"]
