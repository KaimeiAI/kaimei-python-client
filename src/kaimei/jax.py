"""Kaimei Training for JAX, Flax, Equinox and Optax: ``kaimei.jax.monitor(...)``, an Optax transformation that
measures per-layer gradients, weights and updates inside ``jit`` on capture steps and hands them to the current run.

::

    tx = kaimei.jax.monitor(optax.adam(1e-3))

See :mod:`kaimei.train.capture.internals_jax`. JAX and Optax load only when ``monitor`` is called.
"""

from __future__ import annotations

from typing import Any


def monitor(inner: Any = None, **options: Any) -> Any:
    from .train.capture.internals_jax import monitor as _monitor

    return _monitor(inner, **options)


__all__ = ["monitor"]
