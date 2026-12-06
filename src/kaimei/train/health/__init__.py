"""Health checks that run in the client, on every batch the journal writes.

The API runs all 30 detectors on every run. The five that may need to act at once also run here, so
``run.policy(stop_on=...)`` can stop a run with no network at all: ``non_finite`` (NaN or infinity in a loss or
the gradient norm), ``divergence``, ``loss_spike``, ``exploding_gradients`` and ``loss_scale_collapse``. Their code
is :mod:`kaimei.train.health._detectors`, a standard-library module meant to be a byte-for-byte copy of the API's
(``services/training/health/detectors.py``); this module is the hook that drives it.

Each flush's scalars arrive as ``{key: (steps, times, values)}``; the findings come back in the contract's shape
(``detector``, ``severity``, ``title``, ``summary``, ``step_lo``, ``step_hi``, ``evidence``, ``advice``,
``layer``). The run journals them (they reach Kaimei in the next batch, with ``source`` client), calls its
``on_finding`` callbacks, and applies its stop policy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import _detectors

Scalars = Mapping[str, Tuple[Sequence[int], Sequence[int], Sequence[float]]]
Finding = Dict[str, Any]

#: Detector ids the client runs (the API's detectors 1, 2, 3, 10 and 24).
MIRRORED: Tuple[str, ...] = tuple(_detectors.CLIENT)


class Health:
    """The client's detectors for one run. Never raises: a detector that fails is left out from then on."""

    def __init__(self, detectors: Optional[Sequence[str]] = None) -> None:
        self.monitor = _detectors.Monitor(tuple(detectors) if detectors is not None else MIRRORED)
        self.failed = False

    def check(self, scalars: Scalars) -> List[Finding]:
        if self.failed:
            return []
        found: List[Finding] = []
        # Series in the order of their first point, so the run's first step is known before any check needs it.
        ordered = sorted(scalars.items(), key=lambda item: min(item[1][0]) if item[1][0] else 0)
        for key, (steps, times, values) in ordered:
            try:
                found.extend(self.monitor.feed(key, steps, times, values))
            except Exception:  # noqa: BLE001 - a detector must never stop training
                self.failed = True
                return found
        return found


__all__ = ["Health", "MIRRORED"]
