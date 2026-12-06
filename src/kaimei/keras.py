"""Kaimei Training for Keras 3: ``kaimei.keras.instrument(model)`` measures per-layer gradients, weights and updates
on capture steps of ``model.fit`` and hands them to the current run (``kaimei.init`` first).

::

    run = kaimei.init(project="credit-risk", detail="standard")
    kaimei.keras.instrument(model)
    model.fit(x, y, epochs=10)

With ``kaimei.autolog()`` this happens by itself. See :mod:`kaimei.train.capture.internals_keras`. Keras loads only
when ``instrument`` is called.
"""

from __future__ import annotations

from typing import Any


def instrument(model: Any, **options: Any) -> Any:
    from .train.capture.internals_keras import instrument as _instrument

    return _instrument(model, **options)


__all__ = ["instrument"]
