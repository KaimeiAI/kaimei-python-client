"""Health checks that run in the client, on the journal thread, as points arrive.

The API runs all 30 detectors on every run. The five that may need to act at once also run here, so
``run.policy(stop_on=...)`` can stop a run with no network at all: ``non_finite`` (NaN or infinity in a loss or
the gradient norm), ``divergence``, ``loss_spike``, ``exploding_gradients`` and ``loss_scale_collapse``. Their code
is :mod:`kaimei.train.health._detectors`, a byte-for-byte copy of the API's standard-library
``services/training/health/detectors.py`` (keep it so: copy the file again when the API's changes); this module
is the hook that drives it, with ``evaluate(data, "normal", detectors=CLIENT_DETECTORS)``.

The hook keeps the history of the series those detectors read (losses, gradient norms, the loss scale and skipped
steps; the most recent 100,000 points of each; and the last 16 captures of ``layers/nonfinite``, so a non-finite
finding names the tensor where it started), evaluates it as new points arrive (at once for a non-finite value;
otherwise no more often than keeps the checks under a twentieth of the journal thread's time), and returns only
findings that are new or changed (by detector, layer and first step; a change is a new severity or the condition
ending). The run journals them (they reach Kaimei in the next batch, with ``source`` client), calls its
``on_finding`` callbacks, and applies its stop policy.
"""

from __future__ import annotations

import math
import time
from array import array
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import _detectors

Scalars = Mapping[str, Tuple[Sequence[int], Sequence[int], Sequence[float]]]
#: One capture of a per-layer measure: key, column names, step, time, values (as the run's flush collects them).
Matrices = Sequence[Tuple[str, Sequence[str], int, int, Sequence[Optional[float]]]]
Finding = Dict[str, Any]

#: Detector ids the client runs (the API's detectors 1, 2, 3, 10 and 24).
MIRRORED: Tuple[str, ...] = tuple(_detectors.CLIENT_DETECTORS)
#: Points of each series the checks keep; past this the older half is let go.
MAX_POINTS = 100_000
#: The per-layer measure the client's non_finite check reads, so its finding names the tensor where it started.
NONFINITE = "layers/nonfinite"
#: Recent captures of it kept (the check looks at streaks and the last two rows).
MAX_ROWS = 16
#: Evaluations take at most this share of the time between them.
BUDGET = 0.05

_WORDS = ("loss", "perplexity", "grad_norm", "gradient_norm", "loss_scale", "skipped")


def watched(key: str) -> bool:
    """Whether the client's detectors read this series."""
    low = key.lower()
    if low.startswith(("system/", "perf/", "axis/", "dist/", "landscape/")):
        return False
    return any(word in low for word in _WORDS) or low.startswith("layers/nonfinite")


class Health:
    """The client's detectors for one run. Never raises: detectors that keep failing are left out from then on."""

    def __init__(self, detectors: Optional[Sequence[str]] = None, meta: Optional[Dict[str, Any]] = None) -> None:
        self.detectors = tuple(detectors) if detectors is not None else MIRRORED
        self.sensitivity = "normal"
        #: Each detector's own sensitivity, where the project sets one.
        self.overrides: Dict[str, str] = {}
        self.meta = dict(meta or {})
        self.series: Dict[str, Tuple["array[int]", "array[float]"]] = {}
        #: The recent captures of ``layers/nonfinite``: column names, steps, rows (aligned to the names).
        self.nonfinite: Tuple[List[str], List[int], List[List[Optional[float]]]] = ([], [], [])
        self.seen: Dict[Tuple[str, Optional[str], Optional[int]], Tuple[str, bool]] = {}
        self.pending = False
        self.urgent = False
        self.due = 0.0
        self.failures = 0
        self.evaluations = 0

    def configure(self, settings: Any) -> None:
        """Take the project's health settings, as ``POST /v1/runs`` answers them (``health``: ``sensitivity`` and
        ``detectors``, each detector's own). Unknown levels and detectors are ignored."""
        if not isinstance(settings, Mapping):
            return
        levels = tuple(_detectors.SENSITIVITIES)
        sensitivity = settings.get("sensitivity")
        if sensitivity in levels:
            self.sensitivity = str(sensitivity)
        own = settings.get("detectors")
        if isinstance(own, Mapping):
            self.overrides = {str(name): str(level) for name, level in own.items() if name in _detectors.DETECTORS and level in levels}

    def _keep(self, scalars: Scalars) -> None:
        for key, (steps, _times, values) in scalars.items():
            if not watched(key) or not steps:
                continue
            new_steps = array("q", [int(s) for s in steps])
            new_values = array("d", [float(v) for v in values])
            kept = self.series.get(key)
            if kept is None:
                kept = self.series[key] = (array("q"), array("d"))
            kept[0].extend(new_steps)
            kept[1].extend(new_values)
            self.pending = True
            if not self.urgent and any(not math.isfinite(v) for v in values):
                self.urgent = True
            if len(kept[0]) > MAX_POINTS:
                half = len(kept[0]) // 2
                del kept[0][:half]
                del kept[1][:half]

    def _keep_nonfinite(self, matrices: Matrices) -> None:
        names, steps, rows = self.nonfinite
        for key, layers, step, _moment, values in matrices:
            if key != NONFINITE:
                continue
            index = {name: column for column, name in enumerate(names)}
            for name in layers:
                if name not in index:
                    index[name] = len(names)
                    names.append(name)
                    for old in rows:
                        old.append(None)
            row: List[Optional[float]] = [None] * len(names)
            for name, value in zip(layers, values):
                row[index[name]] = None if value is None else float(value)
            steps.append(int(step))
            rows.append(row)
            if len(rows) > MAX_ROWS:
                del steps[0]
                del rows[0]
            self.pending = True
            if any(value is not None and value > 0 for value in row):
                self.urgent = True

    def check(self, scalars: Scalars, force: bool = False, matrices: Optional[Matrices] = None) -> List[Finding]:
        """The findings these new points make that weren't reported before. ``force`` evaluates now (a run's end);
        ``matrices`` are this flush's per-layer captures, of which the checks read ``layers/nonfinite``."""
        if self.failures > 3:
            return []
        try:
            self._keep(scalars)
            if matrices:
                self._keep_nonfinite(matrices)
        except Exception:  # noqa: BLE001 - a detector must never stop training
            self.failures += 1
            return []
        now = time.monotonic()
        if not self.pending or (not (self.urgent or force) and now < self.due):
            return []
        self.pending = self.urgent = False
        try:
            data = _detectors.RunData(
                meta=_detectors.RunMeta(**{k: v for k, v in self.meta.items() if k in ("status", "sync", "framework", "config")}),
                scalars={
                    key: _detectors.Series(key, step=list(steps), value=list(values))
                    for key, (steps, values) in self.series.items()
                },
                matrices=self._matrices(),
            )
            report = _detectors.evaluate(data, self.sensitivity, detectors=self.detectors, overrides=self.overrides)
        except Exception:  # noqa: BLE001
            self.failures += 1
            return []
        spent = time.monotonic() - now
        self.due = now + spent / BUDGET
        self.evaluations += 1
        return self._new(report.findings)

    def _matrices(self) -> Dict[str, Any]:
        names, steps, rows = self.nonfinite
        if not rows:
            return {}
        return {NONFINITE: _detectors.Matrix(NONFINITE, layers=list(names), step=list(steps), rows=[list(r) for r in rows])}

    def _new(self, findings: Sequence[Any]) -> List[Finding]:
        out: List[Finding] = []
        for finding in findings:
            raw = finding.as_dict() if hasattr(finding, "as_dict") else dict(finding)
            key = (str(raw.get("detector")), raw.get("layer"), raw.get("step_lo"))
            signature = (str(raw.get("severity")), bool(getattr(finding, "active", True)))
            if self.seen.get(key) == signature:
                continue
            self.seen[key] = signature
            out.append(raw)
        return out


__all__ = ["Health", "MAX_POINTS", "MIRRORED", "watched"]
