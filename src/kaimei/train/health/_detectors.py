"""The training health detectors that may need to act at once: ``non_finite``, ``divergence``, ``loss_spike``,
``exploding_gradients`` and ``loss_scale_collapse`` (detectors 1, 2, 3, 10 and 24 of the plan).

Standard library only, and nothing from the rest of the package, so the client can carry a byte-for-byte copy of
the API's ``services/training/health/detectors.py``. Until that copy lands, this file is the client's own
implementation of the same five, behind the same narrow interface:

    monitor = Monitor()                                  # one per run (per writer)
    findings = monitor.feed(key, steps, times, values)   # new points of one series, in the order logged

``feed`` returns the findings that are new or changed, each in the wire contract's shape (``detector``,
``severity``, ``title``, ``summary``, ``step_lo``, ``step_hi``, ``evidence``, ``advice``, ``layer``).

False alarms are kept rare the way the plan says: no detector but ``non_finite`` fires in the first 200 steps of a
run, a condition must hold for several consecutive checks, and thresholds come from each series' own robust
statistics (median and median absolute deviation), not fixed numbers alone.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

CLIENT = ("non_finite", "divergence", "loss_spike", "exploding_gradients", "loss_scale_collapse")

#: No detector but ``non_finite`` fires before this many steps from the run's first.
WARMUP_STEPS = 200

ADVICE = {
    "non_finite": "Lower the learning rate, clip gradients, check the inputs for NaN, and guard logs and divisions.",
    "divergence": "Lower the learning rate, add warmup, and clip gradients.",
    "loss_spike": "Add warmup or gradient clipping, and look at the batch that made the spike.",
    "exploding_gradients": "Clip gradients, lower the learning rate, and check the normalisation layers.",
    "loss_scale_collapse": "Switch to bf16, lower the learning rate, or find the layer that overflows.",
}

Finding = Dict[str, Any]

_VALIDATION = ("val/", "valid/", "validation/", "eval/", "val_", "valid_", "eval_", "test/", "test_")


def is_loss(key: str) -> bool:
    """A loss series: its name says loss, and it is not the mixed-precision loss scale."""
    low = key.lower()
    return "loss" in low and "loss_scale" not in low and "lossscale" not in low


def is_training_loss(key: str) -> bool:
    low = key.lower()
    return is_loss(key) and not low.startswith(_VALIDATION) and "/val" not in low and "/eval" not in low


def is_grad_norm(key: str) -> bool:
    low = key.lower()
    if low.startswith(("layers/", "dist/")):
        return False
    last = low.rsplit("/", 1)[-1]
    return last in ("grad_norm", "gradient_norm", "grad_norm_total", "global_grad_norm")


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def _median_mad(values: Sequence[float]) -> Tuple[float, float]:
    median = _median(values)
    return median, _median([abs(v - median) for v in values])


def _shown(value: float) -> Any:
    if value != value:
        return "NaN"
    if value == math.inf:
        return "Infinity"
    if value == -math.inf:
        return "-Infinity"
    return float(f"{value:.6g}")


def _finding(
    detector: str,
    severity: str,
    title: str,
    summary: str,
    step_lo: int,
    step_hi: int,
    series: Sequence[str],
    values: Mapping[str, Any],
) -> Finding:
    return {
        "detector": detector,
        "severity": severity,
        "title": title,
        "summary": summary,
        "step_lo": int(step_lo),
        "step_hi": int(step_hi),
        "evidence": {"series": list(series), "values": dict(values)},
        "advice": ADVICE[detector],
        "layer": None,
    }


class _Detector:
    id = ""

    def __init__(self, monitor: "Monitor") -> None:
        self.monitor = monitor

    def watches(self, key: str) -> bool:
        raise NotImplementedError

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        raise NotImplementedError


class NonFinite(_Detector):
    """1. NaN or infinity in a loss (at any step) or in the gradient norm. Fires at once, once per series."""

    id = "non_finite"

    def __init__(self, monitor: "Monitor") -> None:
        super().__init__(monitor)
        self.fired: set = set()

    def watches(self, key: str) -> bool:
        return is_loss(key) or is_grad_norm(key) or key.lower().startswith("layers/nonfinite")

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        if key in self.fired:
            return []
        bad = not math.isfinite(value) or (key.lower().startswith("layers/nonfinite") and value > 0)
        if not bad:
            return []
        self.fired.add(key)
        shown = _shown(value)
        return [
            _finding(
                self.id,
                "critical",
                f"{key} became {shown} at step {step}",
                f"{key} was {shown} at step {step}. From here on the weights it updates are likely no longer "
                "finite either.",
                step,
                step,
                [key],
                {key: shown, "step": int(step)},
            )
        ]


class _Divergence:
    __slots__ = ("count", "ema", "previous", "low", "low_step", "start", "rising", "rise_step", "fired", "times")

    def __init__(self) -> None:
        self.count = 0
        self.ema: Optional[float] = None
        self.previous: Optional[float] = None
        self.low = math.inf
        self.low_step = 0
        self.start: Optional[float] = None
        self.rising = 0
        self.rise_step = 0
        self.fired = False
        self.times = 0


class Divergence(_Detector):
    """2. The smoothed training loss is above 3× its running minimum (for a minimum near zero or below, the same
    distance in its own scale) and has risen for 5 checks in a row."""

    id = "divergence"
    ALPHA = 2.0 / 21.0  # an exponential average over about 20 points
    MIN_POINTS = 20
    RISING = 5
    FACTOR = 3.0
    MOST = 3

    def __init__(self, monitor: "Monitor") -> None:
        super().__init__(monitor)
        self.state: Dict[str, _Divergence] = {}

    def watches(self, key: str) -> bool:
        return is_training_loss(key)

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        if not math.isfinite(value):
            return []
        s = self.state.get(key)
        if s is None:
            s = self.state[key] = _Divergence()
        s.count += 1
        s.previous = s.ema
        s.ema = value if s.ema is None else s.ema + self.ALPHA * (value - s.ema)
        if s.start is None and s.count >= 5:
            s.start = s.ema
        if s.previous is not None and s.ema > s.previous:
            if s.rising == 0:
                s.rise_step = step
            s.rising += 1
        else:
            s.rising = 0
        if s.count >= self.MIN_POINTS and s.ema < s.low:
            s.low, s.low_step = s.ema, step
        if s.count < self.MIN_POINTS or not math.isfinite(s.low):
            return []
        margin = (self.FACTOR - 1.0) * max(abs(s.low), 0.05 * abs(s.start or 0.0), 1e-8)
        above = s.ema > s.low + margin
        if s.fired:
            if s.ema < s.low + margin / 2:
                s.fired = False  # back down: it may fire again if it climbs once more
            return []
        if not (above and s.rising >= self.RISING and self.monitor.past_warmup(step)) or s.times >= self.MOST:
            return []
        s.fired = True
        s.times += 1
        ratio = s.ema / s.low if s.low > 0 else None
        how = f"{ratio:.1f}× its lowest" if ratio is not None else "far above its lowest"
        return [
            _finding(
                self.id,
                "critical",
                f"{key} is diverging",
                f"The smoothed {key} rose to {_shown(s.ema)} at step {step}, {how} ({_shown(s.low)} at step "
                f"{s.low_step}), and kept rising for {s.rising} checks.",
                s.rise_step,
                step,
                [key],
                {
                    "smoothed": _shown(s.ema),
                    "minimum": _shown(s.low),
                    "minimum_step": int(s.low_step),
                    "ratio": None if ratio is None else _shown(ratio),
                    "rising_checks": s.rising,
                },
            )
        ]


class _Spike:
    __slots__ = ("window", "since", "median", "mad", "open", "escalated", "times")

    def __init__(self, size: int) -> None:
        self.window: Deque[float] = deque(maxlen=size)
        self.since = 0
        self.median = 0.0
        self.mad = 0.0
        self.open: Optional[Dict[str, Any]] = None
        self.escalated = False
        self.times = 0


class LossSpike(_Detector):
    """3. A point above the rolling median plus 6 median absolute deviations (at least 12% above the median), most of
    it in one jump from the point before (a steady climb is divergence, not a spike). Medium; a spike that has not
    come back down within 20 points is raised to high."""

    id = "loss_spike"
    WINDOW = 100
    MIN_POINTS = 20
    MADS = 6.0
    FLOOR = 0.02
    RECOVER = 20
    MOST = 10
    REFRESH = 8

    def __init__(self, monitor: "Monitor") -> None:
        super().__init__(monitor)
        self.state: Dict[str, _Spike] = {}

    def watches(self, key: str) -> bool:
        return is_loss(key)

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        if not math.isfinite(value):
            return []
        s = self.state.get(key)
        if s is None:
            s = self.state[key] = _Spike(self.WINDOW)
        found: List[Finding] = []
        if len(s.window) >= self.MIN_POINTS:
            if s.since >= self.REFRESH or s.since == 0:
                s.median, s.mad = _median_mad(s.window)
                s.since = 0
            spread = max(s.mad, self.FLOOR * abs(s.median), 1e-12)
            limit = s.median + self.MADS * spread
            if s.open is not None:
                s.open["points"] += 1
                if value <= s.median + 0.5 * self.MADS * spread:
                    s.open = None
                elif not s.escalated and s.open["points"] >= self.RECOVER:
                    s.escalated = True
                    opened = s.open
                    found.append(
                        _finding(
                            self.id,
                            "high",
                            f"{key} spiked at step {opened['step']} and has not recovered",
                            f"{key} jumped to {_shown(opened['value'])} at step {opened['step']} (its recent median was "
                            f"{_shown(opened['median'])}) and is still at {_shown(value)} {opened['points']} points later.",
                            opened["step"],
                            step,
                            [key],
                            {"value": _shown(opened["value"]), "median": _shown(opened["median"]), "now": _shown(value)},
                        )
                    )
            elif (
                value > limit
                and s.window
                and value - s.window[-1] >= 0.5 * (value - s.median)
                and self.monitor.past_warmup(step)
                and s.times < self.MOST
            ):
                s.times += 1
                s.escalated = False
                s.open = {"step": int(step), "value": value, "median": s.median, "points": 0}
                deviations = (value - s.median) / spread
                found.append(
                    _finding(
                        self.id,
                        "medium",
                        f"{key} spiked at step {step}",
                        f"{key} jumped to {_shown(value)} at step {step}, {deviations:.0f} median absolute deviations above "
                        f"its recent median of {_shown(s.median)}.",
                        step,
                        step,
                        [key],
                        {"value": _shown(value), "median": _shown(s.median), "mad": _shown(s.mad), "deviations": _shown(deviations)},
                    )
                )
        s.window.append(value)
        s.since += 1
        return found


class _Gradients:
    __slots__ = ("window", "recent", "since", "median", "above", "calm", "fired", "times")

    def __init__(self, size: int, recent: int) -> None:
        self.window: Deque[float] = deque(maxlen=size)
        self.recent: Deque[float] = deque(maxlen=recent)
        self.since = 0
        self.median = 0.0
        self.above = 0
        self.calm = 0
        self.fired = False
        self.times = 0


class ExplodingGradients(_Detector):
    """10. The global gradient norm is above 10× its running median for 3 checks in a row, or has grown
    exponentially (doubling every 5 checks or faster over the last 20) to 5× its median."""

    id = "exploding_gradients"
    WINDOW = 200
    RECENT = 20
    MIN_POINTS = 20
    FACTOR = 10.0
    CONSECUTIVE = 3
    REFRESH = 10
    MOST = 3

    def __init__(self, monitor: "Monitor") -> None:
        super().__init__(monitor)
        self.state: Dict[str, _Gradients] = {}

    def watches(self, key: str) -> bool:
        return is_grad_norm(key)

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        if not math.isfinite(value):
            return []
        s = self.state.get(key)
        if s is None:
            s = self.state[key] = _Gradients(self.WINDOW, self.RECENT)
        found: List[Finding] = []
        if len(s.window) >= self.MIN_POINTS:
            if s.since >= self.REFRESH or s.since == 0:
                s.median = _median(s.window)
                s.since = 0
            median = max(s.median, 1e-12)
            s.above = s.above + 1 if value > self.FACTOR * median else 0
            growth = self._growth(s, value)
            if s.fired:
                s.calm = s.calm + 1 if value < 3.0 * median else 0
                if s.calm >= self.RECENT:
                    s.fired = False
            elif self.monitor.past_warmup(step) and s.times < self.MOST:
                exploding = s.above >= self.CONSECUTIVE
                if exploding or (growth is not None and value >= 5.0 * median):
                    s.fired = True
                    s.calm = 0
                    s.times += 1
                    how = (
                        f"{value / median:.0f}× its running median of {_shown(median)} for {s.above} checks in a row"
                        if exploding
                        else f"doubling every {growth:.1f} checks, now {value / median:.0f}× its running median"
                    )
                    found.append(
                        _finding(
                            self.id,
                            "high",
                            f"Gradients are exploding ({key})",
                            f"{key} reached {_shown(value)} at step {step}: {how}.",
                            step,
                            step,
                            [key],
                            {
                                "value": _shown(value),
                                "median": _shown(median),
                                "ratio": _shown(value / median),
                                "doubling_checks": None if growth is None else _shown(growth),
                            },
                        )
                    )
        s.window.append(value)
        s.recent.append(value)
        s.since += 1
        return found

    def _growth(self, s: _Gradients, value: float) -> Optional[float]:
        """Checks per doubling when the last 20 norms (this one included) grow exponentially, else None."""
        points = list(s.recent)[1:] + [value]
        if len(points) < self.RECENT or min(points) <= 0:
            return None
        logs = [math.log(v) for v in points]
        n = len(logs)
        mean_x = (n - 1) / 2.0
        mean_y = sum(logs) / n
        sxx = sum((i - mean_x) ** 2 for i in range(n))
        sxy = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(logs))
        syy = sum((y - mean_y) ** 2 for y in logs)
        if sxx <= 0 or syy <= 0:
            return None
        slope = sxy / sxx
        r2 = (sxy * sxy) / (sxx * syy)
        if slope <= 0 or r2 < 0.9:
            return None
        doubling = math.log(2.0) / slope
        return doubling if doubling <= 5.0 else None


class LossScaleCollapse(_Detector):
    """24. The mixed-precision loss scale sits at its floor (1 or below) for 3 checks in a row, or over 5% of the
    last 200 steps were skipped for overflow."""

    id = "loss_scale_collapse"
    FLOOR = 1.0
    CONSECUTIVE = 3
    WINDOW = 200
    MIN_POINTS = 100
    SHARE = 0.05

    def __init__(self, monitor: "Monitor") -> None:
        super().__init__(monitor)
        self.low = 0
        self.floor_fired = False
        self.skips: Deque[float] = deque(maxlen=self.WINDOW)
        self.skip_fired = False

    def watches(self, key: str) -> bool:
        low = key.lower()
        return low.endswith("loss_scale") or low in ("opt/skipped",) or low.endswith("/skipped")

    def point(self, key: str, step: int, value: float) -> List[Finding]:
        if not math.isfinite(value):
            return []
        if key.lower().endswith("loss_scale"):
            self.low = self.low + 1 if value <= self.FLOOR else 0
            if self.floor_fired:
                if value > 4 * self.FLOOR:
                    self.floor_fired = False
                return []
            if self.low >= self.CONSECUTIVE and self.monitor.past_warmup(step):
                self.floor_fired = True
                return [
                    _finding(
                        self.id,
                        "high",
                        "The mixed-precision loss scale collapsed",
                        f"{key} has been at {_shown(value)} (its floor) for {self.low} checks by step {step}: almost every "
                        "step overflows in half precision.",
                        step,
                        step,
                        [key],
                        {"value": _shown(value), "floor": self.FLOOR, "checks": self.low},
                    )
                ]
            return []
        self.skips.append(1.0 if value > 0 else 0.0)
        if len(self.skips) < self.MIN_POINTS:
            return []
        share = sum(self.skips) / len(self.skips)
        if self.skip_fired:
            if share < self.SHARE / 2:
                self.skip_fired = False
            return []
        if share > self.SHARE and self.monitor.past_warmup(step):
            self.skip_fired = True
            return [
                _finding(
                    self.id,
                    "high",
                    "Many steps are skipped for overflow",
                    f"{share:.0%} of the last {len(self.skips)} optimizer steps were skipped because the gradients "
                    f"overflowed in half precision (by step {step}).",
                    step,
                    step,
                    [key],
                    {"skipped_share": _shown(share), "steps": len(self.skips)},
                )
            ]
        return []


DETECTORS = {
    "non_finite": NonFinite,
    "divergence": Divergence,
    "loss_spike": LossSpike,
    "exploding_gradients": ExplodingGradients,
    "loss_scale_collapse": LossScaleCollapse,
}


class Monitor:
    """Every client detector for one run, fed one series at a time as points arrive."""

    def __init__(self, detectors: Sequence[str] = CLIENT, warmup: int = WARMUP_STEPS) -> None:
        unknown = [name for name in detectors if name not in DETECTORS]
        if unknown:
            raise ValueError(f"Unknown detector {', '.join(unknown)}; the client runs {', '.join(DETECTORS)}.")
        self.detectors: List[_Detector] = [DETECTORS[name](self) for name in detectors]
        self.warmup = int(warmup)
        self.first_step: Optional[int] = None
        self._routes: Dict[str, List[_Detector]] = {}

    def past_warmup(self, step: int) -> bool:
        return self.first_step is not None and step - self.first_step >= self.warmup

    def feed(
        self, key: str, steps: Sequence[int], times: Optional[Sequence[int]], values: Sequence[float]
    ) -> List[Finding]:
        """The findings these new points of ``key`` make, in order. ``times`` (epoch milliseconds) may be None."""
        route = self._routes.get(key)
        if route is None:
            route = self._routes[key] = [d for d in self.detectors if d.watches(key)]
        if steps and (self.first_step is None or min(steps) < self.first_step):
            self.first_step = int(min(steps))
        if not route:
            return []
        found: List[Finding] = []
        for step, value in zip(steps, values):
            for detector in route:
                found.extend(detector.point(key, int(step), float(value)))
        return found


__all__ = ["CLIENT", "DETECTORS", "Monitor", "WARMUP_STEPS", "is_grad_norm", "is_loss", "is_training_loss"]
