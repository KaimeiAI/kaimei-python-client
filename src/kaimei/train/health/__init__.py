"""Health checks that run in the client, on every batch the journal writes.

The API runs all 30 detectors on every run. The ones that may need to act at once (non-finite values,
divergence, loss spikes, exploding gradients and loss-scale collapse) also run here, so ``run.policy(stop_on=...)``
can stop a run with no network at all. Their code lives in the API and is mirrored here byte for byte as each
arrives (phase 3); this module is the hook that runs them. Today it holds ``non_finite``.

A detector sees each flush's scalars as ``{key: (steps, times, values)}`` and returns findings in the contract's
shape (``detector``, ``severity``, ``title``, ``summary``, ``step_lo``, ``step_hi``, ``evidence``, ``advice``,
``layer``). The run journals them (they reach Kaimei in the next batch, with ``source`` client), calls its
``on_finding`` callbacks, and applies its stop policy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .._util import wire_float

Scalars = Mapping[str, Tuple[Sequence[int], Sequence[int], Sequence[float]]]
Finding = Dict[str, Any]

#: Detector ids the client runs. The API's detectors 2, 3, 10 and 24 join this list as they are mirrored.
MIRRORED = ("non_finite",)


class Detector:
    id = ""

    def check(self, scalars: Scalars) -> List[Finding]:
        raise NotImplementedError


class NonFinite(Detector):
    """Detector 1: NaN or infinity in a loss (any step) or in the gradient norm. Fires at once, once per series."""

    id = "non_finite"
    advice = "Lower the learning rate, clip gradients, check the inputs for NaN, and guard logs and divisions."

    def __init__(self) -> None:
        self._fired: set = set()

    @staticmethod
    def watches(key: str) -> bool:
        low = key.lower()
        return "loss" in low or low in ("opt/grad_norm",) or low.startswith("layers/nonfinite")

    def check(self, scalars: Scalars) -> List[Finding]:
        found: List[Finding] = []
        for key, (steps, _times, values) in scalars.items():
            if key in self._fired or not self.watches(key):
                continue
            for step, value in zip(steps, values):
                bad = not math.isfinite(value) or (key.lower().startswith("layers/nonfinite") and value > 0)
                if not bad:
                    continue
                self._fired.add(key)
                shown = wire_float(value)
                found.append(
                    {
                        "detector": self.id,
                        "severity": "critical",
                        "title": f"{key} became {shown} at step {step}",
                        "summary": (
                            f"{key} was {shown} at step {step}. From here on the weights it updates are likely "
                            "no longer finite either."
                        ),
                        "step_lo": int(step),
                        "step_hi": int(step),
                        "evidence": {"series": [key], "values": {key: shown}, "step": int(step)},
                        "advice": self.advice,
                        "layer": None,
                    }
                )
                break
        return found


class Health:
    """The client's detectors for one run."""

    def __init__(self) -> None:
        self.detectors: List[Detector] = [NonFinite()]

    def check(self, scalars: Scalars) -> List[Finding]:
        found: List[Finding] = []
        for detector in self.detectors:
            try:
                found.extend(detector.check(scalars))
            except Exception:  # noqa: BLE001 - a detector must never stop training
                continue
        return found


__all__ = ["Detector", "Health", "MIRRORED", "NonFinite"]
