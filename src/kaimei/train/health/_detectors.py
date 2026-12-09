"""Health checks of a training run: thirty detectors over its curves, its internals and its timeline.

This module is self-contained on purpose: the standard library only (no numpy), and nothing from Kaimei. It is copied
byte for byte into the Apache-licensed Python client, where the detectors that may have to act at once
(:data:`CLIENT_DETECTORS`: 1, 2, 3, 10 and 24) also run on the client's own journal, so a stop policy works with no
network. The API runs all thirty on every run.

**Use.** Describe what the run recorded in a :class:`RunData` and call :func:`evaluate`::

    data = RunData(scalars={"train/loss": Series("train/loss", step=[1, 2, 3], value=[2.3, 2.1, float("nan")])})
    report = evaluate(data)
    for finding in report.findings:
        print(finding.detector, finding.severity, finding.title)

``evaluate(data, sensitivity="normal", detectors=None, overrides=None)`` runs every detector (or those named in
``detectors``) and returns a :class:`Report`: the findings, and which detectors had the data they read
(``checked``). A detector that lacks its data does not run. :meth:`Finding.as_dict` is the shape a records batch
carries (``detector``, ``severity``, ``title``, ``summary``, ``step_lo``, ``step_hi``, ``evidence``, ``advice``,
``layer``).

**Rules every detector keeps**, so that false alarms stay rare:

- Nothing but ``non_finite`` fires in the run's first 200 steps or 2% of its steps, whichever is more. A run that has
  ended with fewer than 2,000 steps keeps a tenth of them instead, so a short run is still checked. ``stalled_run``
  reports a crash at any step (a crash is a fact, not a noisy curve); its "no new step" branch keeps the grace,
  because a run often loads data or compiles for a long time before its first steps.
- A condition must hold at several consecutive checks to fire, and fail at several to resolve. A check is a point of
  the data (an evaluation, a capture, or a cell of a grid of 400 over the run's steps), so a verdict depends on the
  data alone, not on when it was evaluated.
- Thresholds use the run's own robust statistics (median and median absolute deviation) besides fixed numbers.
- Each detector has a low, normal and high sensitivity (:data:`THRESHOLDS`). A project sets one for all of them, and
  may set another for any one (``overrides``).

A finding's ``active`` says whether its condition still holds at the latest check. An inactive one describes an
episode that is over (a spike that recovered, a plateau that ended).

**Series keys read** (the wire contract's conventions): the training loss (``train/loss``, ``loss``, else any
non-validation key with "loss"), validation series (``val/``, ``valid/``, ``validation/``, ``eval/``, ``val_``),
``opt/lr``, ``opt/grad_norm``, ``opt/clipped``, ``opt/loss_scale``, ``opt/skipped`` (and for which steps the loss
scaler skipped, ``loss_scale``, ``train/loss_scale``, ``amp/loss_scale``, ``scaler/scale`` and ``amp/skipped``, as
other clients name them), ``perf/steps_per_sec``,
``perf/step_time``, ``perf/data_wait_frac`` (and ``perf/rank<r>/...`` for other ranks), ``system/gpu<i>/util`` and
``system/gpu<i>/memory_percent`` (and ``system/rank<r>/gpu<i>/...``), ``landscape/sharpness``,
``landscape/stability_line``, ``landscape/step_probe/x<k>``, ``retain/<metric>`` (skills a fine-tune should keep),
the matrices ``layers/<measure>``, events (``checkpoint``, ``lr_change``, ``exception``, ``custom``), and probe
evaluations.
"""

from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = [
    "ADVICE",
    "CLIENT_DETECTORS",
    "DETECTORS",
    "Event",
    "Finding",
    "Matrix",
    "ProbeEval",
    "Report",
    "RunData",
    "RunMeta",
    "SENSITIVITIES",
    "SEVERITIES",
    "SEVERITY",
    "Series",
    "THRESHOLDS",
    "evaluate",
    "goal_of",
]

#: The thirty detectors, in the plan's order. These are the ``detector`` ids of the findings they make.
DETECTORS: Tuple[str, ...] = (
    "non_finite",
    "divergence",
    "loss_spike",
    "overfitting",
    "generalization_gap",
    "not_learning",
    "plateau",
    "oscillation",
    "lr_too_low",
    "exploding_gradients",
    "vanishing_gradients",
    "clipping_saturated",
    "update_ratio_band",
    "frozen_parameters",
    "dead_units",
    "saturated_activations",
    "weight_norm_runaway",
    "attention_collapse",
    "prediction_collapse",
    "overconfidence",
    "possible_leakage",
    "mislabeled_examples",
    "forgetting",
    "loss_scale_collapse",
    "dataloader_bottleneck",
    "memory_pressure",
    "throughput_drop",
    "edge_of_stability",
    "stalled_run",
    "best_stop",
)
#: The detectors that also run in the client, so a stop policy works offline.
CLIENT_DETECTORS: Tuple[str, ...] = (
    "non_finite",
    "divergence",
    "loss_spike",
    "exploding_gradients",
    "loss_scale_collapse",
)
SEVERITIES: Tuple[str, ...] = ("critical", "high", "medium", "low", "info")
SENSITIVITIES: Tuple[str, ...] = ("low", "normal", "high")

#: Each detector's severity. ``loss_spike`` rises to high when the loss has not come back down.
SEVERITY: Dict[str, str] = {
    "non_finite": "critical",
    "divergence": "critical",
    "loss_spike": "medium",
    "overfitting": "high",
    "generalization_gap": "medium",
    "not_learning": "high",
    "plateau": "low",
    "oscillation": "medium",
    "lr_too_low": "low",
    "exploding_gradients": "high",
    "vanishing_gradients": "medium",
    "clipping_saturated": "medium",
    "update_ratio_band": "medium",
    "frozen_parameters": "medium",
    "dead_units": "medium",
    "saturated_activations": "medium",
    "weight_norm_runaway": "low",
    "attention_collapse": "medium",
    "prediction_collapse": "high",
    "overconfidence": "low",
    "possible_leakage": "medium",
    "mislabeled_examples": "low",
    "forgetting": "medium",
    "loss_scale_collapse": "high",
    "dataloader_bottleneck": "low",
    "memory_pressure": "medium",
    "throughput_drop": "low",
    "edge_of_stability": "info",
    "stalled_run": "high",
    "best_stop": "info",
}

ADVICE: Dict[str, str] = {
    "non_finite": "Lower the learning rate, clip gradients, check the inputs for NaN, and guard logs and divisions.",
    "divergence": "Lower the learning rate, add warmup, and clip gradients.",
    "loss_spike": "Add warmup or gradient clipping, and inspect the batch at that step.",
    "overfitting": "Stop at the best step named here, regularise, or add data or augmentation.",
    "generalization_gap": "Regularise (weight decay, dropout), add data or augmentation, or plan to stop early.",
    "not_learning": "Check the learning rate, the labels, frozen parameters and the data pipeline.",
    "plateau": "Decay the learning rate, or change the schedule.",
    "oscillation": "Lower the learning rate, or raise the batch size or the momentum.",
    "lr_too_low": "Raise the learning rate, and check that the scheduler does what you meant.",
    "exploding_gradients": "Clip gradients, lower the learning rate, and check normalisation.",
    "vanishing_gradients": "Add residual connections or normalisation, revisit the initialisation, or change the "
    "activation.",
    "clipping_saturated": "The learning rate is likely too high, or the clipping threshold too low.",
    "update_ratio_band": "Give this layer its own learning rate, and check the optimizer's parameter groups.",
    "frozen_parameters": "Add these parameters to the optimizer, or look for a stray detach() or requires_grad=False.",
    "dead_units": "Lower the learning rate, use LeakyReLU or GELU, or initialise better.",
    "saturated_activations": "Add normalisation before the activation, or start from smaller weights.",
    "weight_norm_runaway": "Add weight decay.",
    "attention_collapse": "Add warmup, lower the learning rate, and check the attention masks.",
    "prediction_collapse": "Weight the classes, lower the learning rate, and check the output layer.",
    "overconfidence": "Use label smoothing or temperature scaling. This is not overfitting in accuracy terms.",
    "possible_leakage": "Look for duplicates across the splits, and for features that encode the label.",
    "mislabeled_examples": "Review the labels of the listed examples.",
    "forgetting": "Lower the learning rate, mix in earlier data, or freeze the early layers.",
    "loss_scale_collapse": "Switch to bf16, lower the learning rate, or find the layer that overflows.",
    "dataloader_bottleneck": "Use more data-loader workers, pinned memory and prefetching.",
    "memory_pressure": "Use a smaller batch, or activation checkpointing.",
    "throughput_drop": "Check the host for contention, thermal throttling or slow I/O.",
    "edge_of_stability": "Often normal: it explains the oscillation. Lower the learning rate if the loss suffers.",
    "stalled_run": "Check the job. `kaimei sync` sends anything the client kept.",
    "best_stop": "Keep that checkpoint.",
}

#: ``(low, normal, high)`` sensitivity values of each detector's settings. Low sensitivity fires least.
THRESHOLDS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    # The smoothed loss above ``ratio`` times its running minimum, having given back ``given_back`` of its progress.
    "divergence": {"ratio": (5.0, 3.0, 2.0), "given_back": (0.2, 0.1, 0.05), "checks": (7, 5, 3)},
    # A point this many scaled median absolute deviations above the median of the points before it, and at least
    # ``jump`` (a share of that median) above it.
    "loss_spike": {"mads": (9.0, 6.0, 4.5), "jump": (0.5, 0.25, 0.15)},
    "overfitting": {"rise": (0.1, 0.05, 0.03), "evals": (4, 3, 2)},
    "generalization_gap": {"evals": (6, 5, 4), "widen": (0.1, 0.05, 0.03)},
    "not_learning": {"moved": (0.005, 0.01, 0.02), "chance": (0.01, 0.02, 0.03)},
    "plateau": {"share": (0.2, 0.1, 0.05), "evals": (8, 5, 4)},
    # Lag-1 autocorrelation of the loss's step-to-step changes: -0.5 for noise, -1 for a zigzag.
    "oscillation": {"autocorr": (-0.85, -0.78, -0.7), "probe": (0.05, 0.01, 0.0)},
    "lr_too_low": {"ratio": (3e-6, 1e-5, 3e-5)},
    "exploding_gradients": {"times": (20.0, 10.0, 5.0)},
    "vanishing_gradients": {"ratio": (1e-4, 1e-3, 1e-2)},
    "clipping_saturated": {"share": (0.75, 0.5, 0.3)},
    # ``below``: decades under the median of the run's layers.
    "update_ratio_band": {"high": (0.3, 0.1, 0.05), "below": (4.0, 3.0, 2.5)},
    "frozen_parameters": {"captures": (5, 3, 2)},
    "dead_units": {"share": (0.95, 0.9, 0.8)},
    "saturated_activations": {"share": (0.98, 0.95, 0.9)},
    "weight_norm_runaway": {"growth": (20.0, 10.0, 5.0)},
    "attention_collapse": {"share": (0.05, 0.1, 0.2)},
    "prediction_collapse": {"share": (0.98, 0.95, 0.9), "spread": (0.005, 0.01, 0.02)},
    "overconfidence": {"rise": (0.05, 0.03, 0.02)},
    "possible_leakage": {"score": (0.999, 0.995, 0.99), "ratio": (0.33, 0.5, 0.67)},
    "mislabeled_examples": {"confidence": (0.8, 0.7, 0.6)},
    "forgetting": {"share": (0.2, 0.1, 0.05), "drop": (0.1, 0.05, 0.03)},
    "loss_scale_collapse": {"floor": (0.25, 1.0, 4.0), "skipped": (0.1, 0.05, 0.02)},
    "dataloader_bottleneck": {"wait": (0.5, 0.3, 0.2), "busy": (30.0, 50.0, 60.0)},
    "memory_pressure": {"percent": (98.0, 95.0, 90.0)},
    "throughput_drop": {"fall": (0.5, 0.3, 0.2), "straggler": (0.3, 0.2, 0.1)},
    "edge_of_stability": {"margin": (1.1, 1.0, 0.9)},
    "stalled_run": {"minutes": (60.0, 30.0, 15.0)},
}

#: Cells of the grid that trend detectors read a long series through.
GRID = 400
#: Findings one per-layer detector makes at most; the rest are counted in the last one's evidence.
MAX_LAYER_FINDINGS = 5
_GRACE_STEPS = 200
_GRACE_SHARE = 0.02
_SHORT_RUN = 2000
_SHORT_GRACE = 0.1


# --- what a run recorded --------------------------------------------------------------------------------------------


@dataclass
class Series:
    """A scalar series: raw points in step order (``value`` may hold NaN and infinities).

    A long series may also carry an envelope of its older part, before its first raw point: one bucket each, ending
    at ``env_step``, with the mean, min and max of its finite values (``None`` when it had none), how many points it
    held and how many were not finite. The client gives raw points only.
    """

    key: str
    step: List[int] = field(default_factory=list)
    value: List[float] = field(default_factory=list)
    env_step: List[int] = field(default_factory=list)
    env_mean: List[Optional[float]] = field(default_factory=list)
    env_min: List[Optional[float]] = field(default_factory=list)
    env_max: List[Optional[float]] = field(default_factory=list)
    env_count: List[int] = field(default_factory=list)
    env_nonfinite: List[int] = field(default_factory=list)
    #: ``min``, ``max`` or ``none``; left out, it follows the key (losses ``min``, accuracies ``max``).
    goal: Optional[str] = None


@dataclass
class Matrix:
    """A per-layer measure (``layers/<measure>``): one row a capture, columns named by ``layers``, ``None`` where a
    capture had no value for a column."""

    key: str
    layers: List[str]
    step: List[int] = field(default_factory=list)
    rows: List[List[Optional[float]]] = field(default_factory=list)


@dataclass
class Event:
    kind: str
    step: Optional[int] = None
    #: Epoch milliseconds.
    time: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeEval:
    """One evaluation of a probe set: each example's class probabilities (classification) or value (regression)."""

    step: int
    predictions: List[Any]
    labels: List[Any]
    ids: Optional[List[Any]] = None
    task: str = "classification"


@dataclass
class RunMeta:
    #: running | finished | failed | crashed | stopped
    status: str = "running"
    #: live | after | offline
    sync: str = "live"
    framework: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)
    #: The module tree the client sent (contract section 1), for layer order, types and shapes.
    module_tree: Optional[Dict[str, Any]] = None
    #: Epoch milliseconds: now, the last batch or heartbeat, and when the run's step last advanced.
    now_ms: Optional[int] = None
    last_seen_ms: Optional[int] = None
    step_seen_ms: Optional[int] = None
    #: The largest step the run has reached.
    last_step: Optional[int] = None


@dataclass
class RunData:
    meta: RunMeta = field(default_factory=RunMeta)
    scalars: Dict[str, Series] = field(default_factory=dict)
    matrices: Dict[str, Matrix] = field(default_factory=dict)
    events: List[Event] = field(default_factory=list)
    probes: List[ProbeEval] = field(default_factory=list)


@dataclass
class Finding:
    detector: str
    severity: str
    title: str
    summary: str
    advice: str
    step_lo: Optional[int]
    step_hi: Optional[int]
    #: ``{"series": [keys], "values": {name: value}, ...}``, JSON-safe (non-finite numbers as words).
    evidence: Dict[str, Any]
    layer: Optional[str] = None
    #: Whether the condition still holds at the latest check.
    active: bool = True

    def as_dict(self) -> Dict[str, Any]:
        """The finding as a records batch carries it (wire contract, section 3)."""
        return {
            "detector": self.detector,
            "severity": self.severity,
            "title": self.title,
            "summary": self.summary,
            "step_lo": self.step_lo,
            "step_hi": self.step_hi,
            "evidence": self.evidence,
            "advice": self.advice,
            "layer": self.layer,
        }


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)
    #: The detectors that had what they read and ran.
    checked: List[str] = field(default_factory=list)
    #: A detector that failed, and why. It never stops the others.
    errors: Dict[str, str] = field(default_factory=dict)


# --- numbers ---------------------------------------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any) -> Optional[float]:
    """A finite number as a float, else ``None``."""
    return float(value) if _finite(value) else None


def _word(value: float) -> str:
    if value != value:
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _wire(value: Optional[float]) -> Any:
    """A number as JSON carries it: six significant digits, non-finite ones as words."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return _word(number)
    return float(f"{number:.6g}")


def _fmt(value: Optional[float]) -> str:
    """A number for a sentence."""
    if value is None:
        return "none"
    number = float(value)
    if not math.isfinite(number):
        return _word(number)
    size = abs(number)
    if size and (size >= 1e5 or size < 1e-3):
        return f"{number:.3g}"
    return f"{number:.4g}"


def _pct(share: float) -> str:
    return f"{100 * share:.1f}%" if abs(share) < 0.1 else f"{100 * share:.0f}%"


def _steps(step: Optional[int]) -> str:
    return f"{int(step):,}" if step is not None else "?"


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return math.nan
    middle = count // 2
    return ordered[middle] if count % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])


def _sorted_median(ordered: Sequence[float]) -> float:
    count = len(ordered)
    middle = count // 2
    return ordered[middle] if count % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])


def _mad(values: Sequence[float], center: Optional[float] = None) -> float:
    """The median absolute deviation, scaled to estimate a standard deviation."""
    if not values:
        return math.nan
    middle = _median(values) if center is None else center
    return 1.4826 * _median([abs(value - middle) for value in values])


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _ema(values: Sequence[float], weight: float) -> List[float]:
    """A debiased exponential moving average (TensorBoard's smoothing; ``weight`` 0 is no smoothing)."""
    out: List[float] = []
    total = 0.0
    norm = 0.0
    for value in values:
        total = weight * total + (1 - weight) * value
        norm = weight * norm + (1 - weight)
        out.append(total / norm)
    return out


def _autocorr1(values: Sequence[float]) -> float:
    count = len(values)
    if count < 3:
        return 0.0
    middle = _mean(values)
    centered = [value - middle for value in values]
    var = sum(value * value for value in centered)
    if var <= 0:
        return 0.0
    return sum(centered[i] * centered[i + 1] for i in range(count - 1)) / var


def _linfit(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Slope and R² of a least-squares line."""
    count = len(xs)
    if count < 3:
        return 0.0, 0.0
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return 0.0, 0.0
    slope = sxy / sxx
    return slope, (sxy * sxy) / (sxx * syy)


def _rel(change: float, base: float) -> float:
    """``change`` as a share of ``base``'s size."""
    return change / max(abs(base), 1e-12)


# --- series keys -----------------------------------------------------------------------------------------------------

_VAL_PREFIXES = ("val/", "valid/", "validation/", "eval/", "val_")
_NOT_METRICS = ("layers/", "dist/", "landscape/", "opt/", "perf/", "system/", "axis/", "tree/", "retain/")
_MIN_WORDS = ("loss", "error", "perplexity", "mse", "mae", "rmse")
_MAX_WORDS = ("acc", "auc", "f1", "precision", "recall", "reward", "return", "r2", "map", "bleu", "rouge")
_LR_KEYS = ("opt/lr", "lr", "learning_rate", "train/lr", "train/learning_rate", "opt/lr/group0")
_GRAD_KEYS = ("opt/grad_norm", "grad_norm", "train/grad_norm", "opt/gradient_norm")


def goal_of(key: str, given: Optional[str] = None) -> str:
    """A series' goal: as given, else ``min`` for losses and errors, ``max`` for accuracy-like keys, else ``none``."""
    if given in ("min", "max", "none"):
        return str(given)
    lowered = key.lower()
    if any(word in lowered for word in _MIN_WORDS):
        return "min"
    if any(word in lowered for word in _MAX_WORDS):
        return "max"
    return "none"


def _is_val(key: str) -> bool:
    return key.lower().startswith(_VAL_PREFIXES)


def _is_test(key: str) -> bool:
    return key.lower().startswith(("test/", "test_"))


def _train_loss_key(keys: Iterable[str]) -> Optional[str]:
    every = list(keys)
    for exact in ("train/loss", "loss", "train_loss", "training/loss", "train/total_loss"):
        if exact in every:
            return exact
    found = sorted(
        key
        for key in every
        if "loss" in key.lower() and not _is_val(key) and not _is_test(key) and not key.lower().startswith(_NOT_METRICS)
    )
    trained = [key for key in found if key.lower().startswith("train")]
    chosen = trained or found
    return chosen[0] if chosen else None


def _val_loss_key(keys: Iterable[str]) -> Optional[str]:
    every = list(keys)
    for exact in ("val/loss", "valid/loss", "validation/loss", "eval/loss", "val_loss"):
        if exact in every:
            return exact
    found = sorted(key for key in every if _is_val(key) and "loss" in key.lower())
    return found[0] if found else None


def _class_count(config: Mapping[str, Any]) -> Optional[int]:
    """The number of classes a config names (``num_classes``, ``n_classes``, ``classes``)."""
    for name in ("num_classes", "n_classes", "num_labels", "nclasses"):
        value = config.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 2:
            return int(value)
    classes = config.get("classes")
    if isinstance(classes, list) and len(classes) >= 2:
        return len(classes)
    if isinstance(classes, int) and not isinstance(classes, bool) and classes >= 2:
        return int(classes)
    return None


# --- a series as detectors read it -----------------------------------------------------------------------------------


class _Curve:
    """A scalar series in step order: one point a raw value, or a bucket of the envelope of its older part. Finite
    values only; ``bad`` holds where values were not finite (``(step, word, count)``)."""

    def __init__(self, series: Series) -> None:
        self.key = series.key
        self.goal = goal_of(series.key, series.goal)
        self.step: List[int] = []
        self.mean: List[float] = []
        self.low: List[float] = []
        self.high: List[float] = []
        self.weight: List[int] = []
        self.bad: List[Tuple[int, str, int]] = []
        for index, step in enumerate(series.env_step):
            count = int(series.env_count[index]) if index < len(series.env_count) else 1
            nonfinite = int(series.env_nonfinite[index]) if index < len(series.env_nonfinite) else 0
            mean = series.env_mean[index] if index < len(series.env_mean) else None
            if nonfinite:
                self.bad.append((int(step), "NaN or infinite", nonfinite))
            if mean is None or not _finite(mean):
                continue
            low = _number(series.env_min[index]) if index < len(series.env_min) else None
            high = _number(series.env_max[index]) if index < len(series.env_max) else None
            middle = float(mean)
            self._add(
                int(step),
                middle,
                low if low is not None else middle,
                high if high is not None else middle,
                max(1, count - nonfinite),
            )
        #: Where the raw points start.
        self.raw_from = len(self.step)
        #: Raw points that were not finite, by their place among the raw points.
        self.raw_bad_after: List[int] = []
        for step, raw in zip(series.step, series.value):
            value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else math.nan
            if not math.isfinite(value):
                self.bad.append((int(step), _word(value), 1))
                self.raw_bad_after.append(len(self.step) - self.raw_from)
                continue
            self._add(int(step), value, value, value, 1)

    def _add(self, step: int, mean: float, low: float, high: float, weight: int) -> None:
        self.step.append(step)
        self.mean.append(mean)
        self.low.append(low)
        self.high.append(high)
        self.weight.append(weight)

    def __len__(self) -> int:
        return len(self.step)

    @property
    def raw_steps(self) -> List[int]:
        return self.step[self.raw_from :]

    @property
    def raw_values(self) -> List[float]:
        return self.mean[self.raw_from :]

    def at(self, step: float) -> Optional[float]:
        """The value of the last point at or before ``step``."""
        index = bisect.bisect_right(self.step, step) - 1
        return self.mean[index] if index >= 0 else None

    def level(self, step: float, width: float) -> Optional[float]:
        """The median of the points in ``(step - width, step]``, or the last point before it."""
        hi = bisect.bisect_right(self.step, step)
        lo = bisect.bisect_right(self.step, step - width)
        if hi > lo:
            return _median(self.mean[lo:hi])
        return self.mean[hi - 1] if hi > 0 else None


def _grid(curve: _Curve, cells: int = GRID) -> Tuple[List[int], List[float], List[float], List[float]]:
    """The curve in at most ``cells`` aligned blocks of steps: each block's last step, weighted mean, min and max."""
    count = len(curve)
    if count <= cells:
        return list(curve.step), list(curve.mean), list(curve.low), list(curve.high)
    first = curve.step[0]
    width = max(1, -(-(curve.step[-1] - first + 1) // cells))
    steps: List[int] = []
    means: List[float] = []
    lows: List[float] = []
    highs: List[float] = []
    current: Optional[int] = None
    total = 0.0
    weight = 0
    low = math.inf
    high = -math.inf
    last = first
    for index in range(count):
        cell = (curve.step[index] - first) // width
        if cell != current:
            if current is not None:
                steps.append(last)
                means.append(total / weight)
                lows.append(low)
                highs.append(high)
            current, total, weight, low, high = cell, 0.0, 0, math.inf, -math.inf
        each = curve.weight[index]
        total += curve.mean[index] * each
        weight += each
        low = min(low, curve.low[index])
        high = max(high, curve.high[index])
        last = curve.step[index]
    steps.append(last)
    means.append(total / weight)
    lows.append(low)
    highs.append(high)
    return steps, means, lows, highs


def _episodes(
    fire: Sequence[bool], hold: Sequence[bool], need: int, clear: int
) -> List[Tuple[int, int, Optional[int]]]:
    """Episodes of a condition: it fires once ``fire`` held at ``need`` consecutive checks, and ends once ``hold``
    failed at ``clear`` consecutive ones. Each is ``(first check of the streak, check it fired at, check it ended at
    or None while it lasts)``."""
    need = max(1, int(need))
    clear = max(1, int(clear))
    out: List[Tuple[int, int, Optional[int]]] = []
    streak = 0
    start = 0
    firing: Optional[Tuple[int, int]] = None
    failed = 0
    for index in range(len(fire)):
        if firing is None:
            if fire[index]:
                if streak == 0:
                    start = index
                streak += 1
                if streak >= need:
                    firing = (start, index)
                    failed = 0
            else:
                streak = 0
        elif hold[index]:
            failed = 0
        else:
            failed += 1
            if failed >= clear:
                out.append((firing[0], firing[1], index - clear + 1))
                firing = None
                streak = 0
                failed = 0
    if firing is not None:
        out.append((firing[0], firing[1], None))
    return out


# --- the context of one evaluation -----------------------------------------------------------------------------------


class _Context:
    def __init__(self, data: RunData, sensitivity: str, overrides: Mapping[str, str]) -> None:
        self.data = data
        self.meta = data.meta
        self.default = sensitivity if sensitivity in SENSITIVITIES else "normal"
        self.overrides = {key: value for key, value in (overrides or {}).items() if value in SENSITIVITIES}
        self.scalars = {key: series for key, series in data.scalars.items() if series.step or series.env_step}
        self.matrices = {key: matrix for key, matrix in data.matrices.items() if matrix.step and matrix.layers}
        self.keys = sorted(self.scalars)
        self._curves: Dict[str, _Curve] = {}
        self.train_key = _train_loss_key(self.keys)
        self.val_key = _val_loss_key(self.keys)
        # The run starts where its training loss does; without one, where its first record is.
        firsts: List[int] = []
        lasts: List[int] = []
        for series in self.scalars.values():
            steps = [int(step) for step in (series.env_step[:1] + series.step)]
            firsts.append(min(steps))
            lasts.append(max(steps + [int(step) for step in series.env_step[-1:]]))
        for matrix in self.matrices.values():
            firsts.append(int(min(matrix.step)))
            lasts.append(int(max(matrix.step)))
        if self.meta.last_step is not None:
            lasts.append(int(self.meta.last_step))
        train = self.curve(self.train_key)
        if train is not None and len(train):
            firsts = [train.step[0]]
        self.first = min(firsts) if firsts else 0
        self.last = max(lasts) if lasts else self.first
        self.span = max(0, self.last - self.first)
        self.over = (self.meta.status or "running") != "running"
        grace = max(float(_GRACE_STEPS), _GRACE_SHARE * self.span)
        if self.over and self.span < _SHORT_RUN:
            grace = _SHORT_GRACE * self.span
        self.grace_end = self.first + grace
        self.lr_rises = self._lr_rises()

    def level(self, detector: str) -> int:
        return SENSITIVITIES.index(self.overrides.get(detector, self.default))

    def t(self, detector: str, name: str) -> float:
        return THRESHOLDS[detector][name][self.level(detector)]

    def curve(self, key: Optional[str]) -> Optional[_Curve]:
        if key is None or key not in self.scalars:
            return None
        found = self._curves.get(key)
        if found is None:
            found = self._curves[key] = _Curve(self.scalars[key])
        return found

    def first_key(self, names: Iterable[str]) -> Optional[str]:
        for name in names:
            if name in self.scalars:
                return name
        return None

    def after_grace(self, step: float) -> bool:
        return step > self.grace_end

    def _lr_rises(self) -> List[int]:
        """Steps where the learning rate rose sharply (warmup, a warm restart): loss rises after them are expected."""
        rises: List[int] = []
        key = self.first_key(_LR_KEYS) or next((key for key in self.keys if key.startswith("opt/lr/")), None)
        curve = self.curve(key)
        if curve is not None and len(curve) > 1:
            steps, means, _lows, _highs = _grid(curve)
            for index in range(1, len(steps)):
                before = min(means[max(0, index - 3) : index])
                # The rise happened after the previous cell's last step: date it there, so what follows is covered.
                if (before > 0 and means[index] > 1.5 * before) or before <= 0 < means[index]:
                    rises.append(steps[index - 1])
        for event in self.data.events:
            if event.kind != "lr_change" or event.step is None:
                continue
            old, new = _number(event.payload.get("from")), _number(event.payload.get("to"))
            if old is not None and new is not None and new > 1.5 * old:
                rises.append(int(event.step))
        return sorted(rises)

    def near_lr_rise(self, step: float) -> bool:
        """Whether ``step`` follows a sharp rise of the learning rate closely enough to be its effect."""
        if not self.lr_rises:
            return False
        window = max(100.0, 0.1 * self.span)
        index = bisect.bisect_right(self.lr_rises, step) - 1
        return index >= 0 and step - self.lr_rises[index] <= window


def _finding(
    ctx: _Context,
    detector: str,
    title: str,
    summary: str,
    step_lo: Optional[int],
    step_hi: Optional[int],
    evidence: Dict[str, Any],
    *,
    layer: Optional[str] = None,
    active: bool = True,
    severity: Optional[str] = None,
) -> Finding:
    return Finding(
        detector=detector,
        severity=severity or SEVERITY[detector],
        title=title,
        summary=summary,
        advice=ADVICE[detector],
        step_lo=int(step_lo) if step_lo is not None else None,
        step_hi=int(step_hi) if step_hi is not None else None,
        evidence=evidence,
        layer=layer,
        active=active,
    )


def _ends(steps: Sequence[int], episode: Tuple[int, int, Optional[int]]) -> Tuple[int, int, bool]:
    """An episode's first and last step, and whether it lasts."""
    start, _fired, end = episode
    if end is None:
        return steps[start], steps[-1], True
    return steps[start], steps[max(start, end - 1)], False


# --- 1 to 8: the loss curves -----------------------------------------------------------------------------------------


def _lossy(key: str) -> bool:
    lowered = key.lower()
    return ("loss" in lowered or "perplexity" in lowered) and not lowered.startswith(("layers/", "dist/", "landscape/"))


#: Where a client says its loss scaler skipped a step (1) or not (0), and what its loss scale was: the contract's keys,
#: and names other clients log them under.
_SKIPPED_KEYS = ("opt/skipped", "amp/skipped")
_SCALE_KEYS = ("opt/loss_scale", "loss_scale", "train/loss_scale", "amp/loss_scale", "scaler/scale")


class _Skips:
    """The steps a run's loss scaler skipped for overflow, as any client may say it: a ``skipped`` flag at the step, or
    the loss scale falling there (one halving for each overflow). Each is a span ``(first step, last step, how many
    skipped)``; the count is ``None`` where an envelope shows the scale fell but not how often."""

    def __init__(self, ctx: _Context) -> None:
        flags_key, scale_key = ctx.first_key(_SKIPPED_KEYS), ctx.first_key(_SCALE_KEYS)
        #: Whether the run says anything of a loss scaler.
        self.known = flags_key is not None or scale_key is not None
        self.spans: List[Tuple[int, int, Optional[int]]] = []
        if flags_key is not None:
            flags = ctx.scalars[flags_key]
            for index, (lo, hi) in enumerate(_buckets(flags)):
                mean = _number(flags.env_mean[index]) if index < len(flags.env_mean) else None
                count = int(flags.env_count[index]) if index < len(flags.env_count) else 1
                nonfinite = int(flags.env_nonfinite[index]) if index < len(flags.env_nonfinite) else 0
                skipped = round((mean or 0.0) * max(0, count - nonfinite))
                if skipped:
                    self.spans.append((lo, hi, skipped))
            for step, value in zip(flags.step, flags.value):
                if _finite(value) and value >= 0.5:
                    self.spans.append((int(step), int(step), 1))
        if scale_key is not None:
            scale = ctx.scalars[scale_key]
            highs = [_number(value) for value in scale.env_max]
            for index, (lo, hi) in enumerate(_buckets(scale)):
                low = _number(scale.env_min[index]) if index < len(scale.env_min) else None
                before = [high for high in highs[max(0, index - 1) : index + 1] if high is not None]
                if low is not None and before and low < max(before):
                    self.spans.append((lo, hi, None))
            previous: Optional[Tuple[int, float]] = None
            for step, value in zip(scale.step, scale.value):
                if not _finite(value) or value <= 0:
                    continue
                if previous is not None and value < previous[1]:
                    # Logged after the scaler's update the drop shows at the skipped step, before it at the next.
                    halvings = max(1, round(math.log2(previous[1] / value)))
                    self.spans.append((previous[0], int(step), halvings))
                previous = (int(step), float(value))
        self.spans.sort()
        self._starts = [span[0] for span in self.spans]

    def explain(self, lo: int, hi: int, count: int) -> bool:
        """Whether skipped steps account for ``count`` non-finite values between steps ``lo`` and ``hi``."""
        if not self.spans:
            return False
        found = 0
        end = bisect.bisect_right(self._starts, hi)
        for _first, last, skipped in self.spans[:end]:
            if last < lo:
                continue
            if skipped is None:
                return True
            found += skipped
            if found >= count:
                return True
        return False


def _buckets(series: Series) -> List[Tuple[int, int]]:
    """The step range of each bucket of a series' envelope: after the bucket before it, up to its own last step."""
    out: List[Tuple[int, int]] = []
    before = -(2**62)
    for step in series.env_step:
        out.append((before + 1, int(step)))
        before = int(step)
    return out


def _non_finite(ctx: _Context) -> Optional[List[Finding]]:
    losses = [key for key in ctx.keys if _lossy(key)]
    grads = [key for key in _GRAD_KEYS if key in ctx.scalars]
    measures = [name for name in ("layers/weight_norm", "layers/nonfinite", "layers/grad_norm") if name in ctx.matrices]
    if not (losses or grads or measures):
        return None
    skips = _Skips(ctx)
    amp = skips.known
    hits: List[Tuple[int, str, str, int]] = []
    active = False
    last_bad: Optional[int] = None
    for key in losses:
        curve = ctx.curve(key)
        if curve is None or not curve.bad:
            continue
        first = min(curve.bad)
        hits.append((first[0], key, first[1], sum(count for _step, _word, count in curve.bad)))
        newest = max(step for step, _word, _count in curve.bad)
        last_bad = newest if last_bad is None else max(last_bad, newest)
        recovered = sum(1 for step in curve.raw_steps if step > newest)
        if recovered < 20:
            active = True
    loss_hit = bool(hits)
    for key in grads:
        curve = ctx.curve(key)
        if curve is None or not curve.bad:
            continue
        counted = curve.bad
        if amp and not loss_hit:
            # Mixed precision: a step the loss scaler skipped for overflow has a non-finite norm by design, whichever
            # client logged it. What no skip accounts for counts only when it keeps coming.
            counted, places = _unexplained(ctx.scalars[key], curve, skips)
            if not counted or not _keeps_coming(places, len(curve.raw_steps), [n for _s, _w, n in counted]):
                continue
        first = min(counted)
        hits.append((first[0], key, first[1], sum(count for _step, _word, count in counted)))
        newest = max(step for step, _word, _count in counted)
        last_bad = newest if last_bad is None else max(last_bad, newest)
        if sum(1 for step in curve.raw_steps if step > newest) < 20:
            active = True
    layers: List[str] = []
    for name in measures:
        matrix = ctx.matrices[name]
        streaks: Dict[int, int] = {}
        for row_index, row in enumerate(matrix.rows):
            for column, value in enumerate(row):
                if value is None:
                    continue
                bad = (value > 0) if name == "layers/nonfinite" else not math.isfinite(value)
                streaks[column] = streaks.get(column, 0) + 1 if bad else 0
                needed = 1 if (name == "layers/weight_norm" or not amp) else 2
                if bad and streaks[column] >= needed:
                    step = matrix.step[row_index]
                    layer = matrix.layers[column]
                    if layer not in layers:
                        layers.append(layer)
                    hits.append((step, name, "not finite" if name != "layers/nonfinite" else _fmt(value), 1))
                    last_bad = step if last_bad is None else max(last_bad, step)
                    if row_index >= len(matrix.rows) - 2:
                        active = True
    if not hits:
        return []
    hits.sort()
    step, key, word, _count = hits[0]
    total = sum(count for _step, hit_key, _word, count in hits if hit_key == key)
    keys = sorted({hit_key for _step, hit_key, _word, _count in hits})
    shown = word if key not in ctx.matrices else "not finite"
    summary = f"{key} was {shown} at step {_steps(step)}"
    if total > 1:
        summary += f", and {total - 1:,} more values after it were not finite"
    summary += "."
    if layers:
        summary += f" Non-finite values appear first in {', '.join(layers[:3])}."
    summary += " Once the loss is not finite, the weights it updates usually are not either."
    title = (
        f"{key} became {shown} at step {_steps(step)}"
        if key not in ctx.matrices
        else (
            f"Non-finite values in {layers[0]} at step {_steps(step)}"
            if layers
            else f"Non-finite values at {_steps(step)}"
        )
    )
    evidence = {"series": keys, "values": {key: shown}, "step": step, "count": total, "layers": layers[:10]}
    return [_finding(ctx, "non_finite", title, summary, step, last_bad, evidence, active=active)]


def _persistent(curve: _Curve) -> bool:
    """Whether non-finite values of a series keep coming: three in a row, or half of its last twenty points."""
    return _keeps_coming(curve.raw_bad_after, len(curve.raw_steps), [count for _step, _word, count in curve.bad])


def _keeps_coming(raw_places: Sequence[int], raw_points: int, counts: Sequence[int]) -> bool:
    """:func:`_persistent` of some of a series' non-finite values: their places among its ``raw_points`` finite raw
    points, or without raw ones, their envelope buckets' ``counts``."""
    if not raw_places:
        return any(count >= 3 for count in counts)
    places = sorted(raw_places)
    run = 1
    for index in range(1, len(places)):
        run = run + 1 if places[index] == places[index - 1] else 1
        if run >= 3:
            return True
    total = raw_points + len(places)
    recent = [place for place in places if place >= raw_points - 20]
    return total >= 4 and len(recent) >= 10


def _unexplained(series: Series, curve: _Curve, skips: _Skips) -> Tuple[List[Tuple[int, str, int]], List[int]]:
    """A series' non-finite values that no skipped step accounts for, and the places of the raw ones among them."""
    env_bad = len(curve.bad) - len(curve.raw_bad_after)
    spans = {hi: lo for lo, hi in _buckets(series)}
    kept: List[Tuple[int, str, int]] = []
    for step, word, count in curve.bad[:env_bad]:
        if not skips.explain(spans.get(step, step), step, count):
            kept.append((step, word, count))
    places: List[int] = []
    for (step, word, count), place in zip(curve.bad[env_bad:], curve.raw_bad_after):
        if not skips.explain(step, step, count):
            kept.append((step, word, count))
            places.append(place)
    return kept, places


def _divergence(ctx: _Context) -> Optional[List[Finding]]:
    curve = ctx.curve(ctx.train_key)
    if curve is None:
        return None
    if len(curve) < 10:
        return []
    steps, means, _lows, _highs = _grid(curve)
    smooth = _ema(means, 0.6)
    ratio = ctx.t("divergence", "ratio")
    given_back = ctx.t("divergence", "given_back")
    checks = int(ctx.t("divergence", "checks"))
    fire: List[bool] = []
    hold: List[bool] = []
    lowest = math.inf
    lowest_at = 0
    peak = -math.inf
    peak_before = -math.inf
    thresholds: List[float] = []
    for index, value in enumerate(smooth):
        peak = max(peak, value)
        if value < lowest:
            lowest, lowest_at, peak_before = value, index, peak
        progress = max(0.0, peak_before - lowest)
        if lowest > 0:
            threshold = max(ratio * lowest, lowest + given_back * progress)
        elif progress > 0:
            threshold = lowest + progress
        else:
            threshold = math.inf
        thresholds.append(threshold)
        above = ctx.after_grace(steps[index]) and value > threshold and not ctx.near_lr_rise(steps[index])
        rising = value > smooth[max(0, index - checks)]
        fire.append(above and rising and lowest_at < index)
        hold.append(ctx.after_grace(steps[index]) and value > threshold)
    episodes = _episodes(fire, hold, checks, checks)
    if not episodes:
        return []
    episode = episodes[-1]
    lo, hi, active = _ends(steps, episode)
    at = len(steps) - 1 if active else max(episode[0], (episode[2] or 1) - 1)
    floor = min(smooth[: at + 1])
    floor_at = steps[smooth.index(floor)]
    times = smooth[at] / floor if floor > 0 else None
    how = f", {_fmt(times)} times its lowest value so far" if times is not None else ", far above its lowest value"
    summary = (
        f"The smoothed {curve.key} rose to {_fmt(smooth[at])} by step {_steps(steps[at])}{how} ({_fmt(floor)} at step "
        f"{_steps(floor_at)}), and kept rising for {checks} checks."
    )
    if not active:
        summary += f" It came back down by step {_steps(hi)}."
    evidence = {
        "series": [curve.key],
        "values": {curve.key: _wire(smooth[at]), "lowest": _wire(floor), "ratio": _wire(times)},
        "lowest_step": floor_at,
    }
    title = f"{curve.key} is diverging" if active else f"{curve.key} diverged"
    return [_finding(ctx, "divergence", title, summary, lo, hi, evidence, active=active)]


class _Window:
    """The last ``size`` values seen, kept sorted, for rolling medians."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.order: List[float] = []
        self.ring: List[float] = []

    def add(self, value: float) -> None:
        if len(self.ring) == self.size:
            old = self.ring.pop(0)
            del self.order[bisect.bisect_left(self.order, old)]
        self.ring.append(value)
        bisect.insort(self.order, value)

    def __len__(self) -> int:
        return len(self.ring)

    def median(self) -> float:
        return _sorted_median(self.order)

    def spread(self) -> float:
        """A quick robust spread (from the quartiles), to rule points out before the exact one is worked out."""
        count = len(self.order)
        return (self.order[(3 * count) // 4] - self.order[count // 4]) / 1.349


def _spikes(
    ctx: _Context, steps: Sequence[int], values: Sequence[float], window: int, mads: float, jump: float
) -> List[Dict[str, Any]]:
    """Points far above the rolling median of the ones before them. A positive series is read on a log scale, where
    the noise of a loss is about symmetric; ``back`` is the level the series has recovered to once under it."""
    found: List[Dict[str, Any]] = []
    seen = _Window(window)
    least = max(10, window // 5)
    positive = bool(values) and min(values) > 0
    xs = [math.log(value) for value in values] if positive else list(values)
    for index, x in enumerate(xs):
        if len(seen) >= least and ctx.after_grace(steps[index]):
            middle = seen.median()
            quick = seen.spread()
            gap = x - middle
            relative = math.expm1(gap) if positive else gap / max(abs(middle), 1e-12)
            if relative > jump and gap > mads * 0.5 * quick:
                floor = 1e-3 if positive else 1e-3 * max(abs(middle), 1e-12)
                scale = max(_mad(seen.ring, middle), floor, 1e-12)
                score = gap / scale
                if score > mads and not ctx.near_lr_rise(steps[index]):
                    back = middle + 3 * scale
                    found.append(
                        {
                            "index": index,
                            "step": steps[index],
                            "value": values[index],
                            "median": math.exp(middle) if positive else middle,
                            "mads": score,
                            "back": math.exp(back) if positive else back,
                        }
                    )
        seen.add(x)
    merged: List[Dict[str, Any]] = []
    for spike in found:
        if merged and spike["index"] - merged[-1]["index"] <= 2:
            if spike["value"] > merged[-1]["value"]:
                spike["first"] = merged[-1].get("first", merged[-1]["step"])
                merged[-1] = spike
            continue
        merged.append(spike)
    return merged


def _loss_spike(ctx: _Context) -> Optional[List[Finding]]:
    curve = ctx.curve(ctx.train_key)
    if curve is None:
        return None
    mads = ctx.t("loss_spike", "mads")
    jump = ctx.t("loss_spike", "jump")
    spikes: List[Dict[str, Any]] = []
    if curve.raw_from:
        old_steps = curve.step[: curve.raw_from]
        spikes.extend(_spikes(ctx, old_steps, curve.high[: curve.raw_from], 50, mads, jump))
        for spike in spikes:
            index = spike["index"]
            after = curve.high[index + 1 : index + 4]
            spike["recovered"] = bool(after) and _median(after) <= spike["back"]
            spike["pending"] = not after
    raw_steps, raw_values = curve.raw_steps, curve.raw_values
    for spike in _spikes(ctx, raw_steps, raw_values, 100, mads, jump):
        index = spike["index"]
        after = raw_values[index + 1 : index + 21]
        spike["pending"] = len(after) < 10
        spike["recovered"] = bool(after) and _median(after) <= spike["back"]
        spikes.append(spike)
    if not spikes:
        return []
    latest = spikes[-1]
    recent = latest["step"] >= ctx.last - max(0.1 * ctx.span, 50) or latest["pending"]
    stuck = not latest["recovered"] and not latest["pending"]
    severity = "high" if stuck else "medium"
    listed = sorted(spikes, key=lambda spike: -spike["mads"])[:10]
    if len(spikes) == 1:
        title = f"{curve.key} spiked at step {_steps(latest['step'])}"
    else:
        title = f"{curve.key} spiked {len(spikes)} times"
    summary = (
        f"{curve.key} jumped to {_fmt(latest['value'])} at step {_steps(latest['step'])}, against a median of "
        f"{_fmt(latest['median'])} before it ({latest['mads']:.0f} median absolute deviations above)."
    )
    if len(spikes) > 1:
        summary += f" That is the latest of {len(spikes)} spikes since step {_steps(spikes[0]['step'])}."
    if stuck:
        summary += " It has not come back down."
    elif latest["recovered"]:
        summary += " It came back down."
    evidence = {
        "series": [curve.key],
        "values": {curve.key: _wire(latest["value"]), "median": _wire(latest["median"])},
        "spikes": [
            {
                "step": spike["step"],
                "value": _wire(spike["value"]),
                "median": _wire(spike["median"]),
                "mads": _wire(spike["mads"]),
                "recovered": bool(spike["recovered"]),
            }
            for spike in sorted(listed, key=lambda spike: spike["step"])
        ],
        "count": len(spikes),
    }
    active = stuck or recent
    return [
        _finding(
            ctx,
            "loss_spike",
            title,
            summary,
            spikes[0]["step"],
            latest["step"],
            evidence,
            active=active,
            severity=severity,
        )
    ]


def _evals(curve: _Curve) -> Tuple[List[int], List[float]]:
    """A validation series' evaluations (bucket means for an enveloped part)."""
    return list(curve.step), list(curve.mean)


def _noise(values: Sequence[float]) -> float:
    """A series' relative noise: the standard deviation its second differences imply (a straight trend leaves none),
    estimated robustly, over its level."""
    if len(values) < 5:
        return 0.0
    second = [values[i + 1] - 2 * values[i] + values[i - 1] for i in range(1, len(values) - 1)]
    level = abs(_median(values)) or 1e-12
    return _mad(second, 0.0) / math.sqrt(6.0) / level


def _smoothed(values: Sequence[float]) -> List[float]:
    """Each value as the median of it and the two before it."""
    return [_median(values[max(0, index - 2) : index + 1]) for index in range(len(values))]


def _tau(values: Sequence[float]) -> float:
    """Kendall's tau of the values against their order: 1 when they only rise, about 0 for noise."""
    count = len(values)
    if count < 2:
        return 0.0
    score = 0
    for a in range(count):
        for b in range(a + 1, count):
            if values[b] > values[a]:
                score += 1
            elif values[b] < values[a]:
                score -= 1
    return score / (count * (count - 1) / 2)


def _rising_since_low(
    ctx: _Context, steps: Sequence[int], raw: Sequence[float], rise: float
) -> Tuple[List[bool], List[bool], List[int], List[float]]:
    """For each evaluation of a validation loss: whether it has risen past its lowest (smoothed) value by ``rise`` or
    by its noise, steadily (a rising trend since the low, not a noisy excursion); whether it is still above half that;
    where the low was; and the smoothed values."""
    smooth = _smoothed(raw)
    margin_share = max(rise, 2.0 * _noise(raw))
    fire: List[bool] = []
    hold: List[bool] = []
    lows: List[int] = []
    lowest = math.inf
    low_index = 0
    for index, value in enumerate(smooth):
        if value < lowest:
            lowest, low_index = value, index
        lows.append(low_index)
        margin = margin_share * max(abs(lowest), 1e-12)
        since = raw[low_index : index + 1][-30:]
        after = ctx.after_grace(steps[index]) and index - low_index >= 2
        fire.append(after and value > lowest + margin and _tau(since) >= 0.5)
        hold.append(after and value > lowest + 0.5 * margin)
    return fire, hold, lows, smooth


def _overfit_episodes(ctx: _Context) -> Optional[Tuple[_Curve, List[int], List[float], List[int], List[Any]]]:
    """The validation loss's overfitting episodes (it rises steadily from its low while training loss falls), with
    its steps, values and where its low was at each evaluation; ``None`` without a validation loss, and no episodes
    with fewer than 4 evaluations."""
    val = ctx.curve(ctx.val_key)
    if val is None:
        return None
    steps, values = _evals(val)
    if len(values) < 4:
        return val, steps, values, [], []
    train = ctx.curve(ctx.train_key)
    width = max(1.0, ctx.span / 100.0)
    need = int(ctx.t("overfitting", "evals"))
    rising, hold, lows, _smooth = _rising_since_low(ctx, steps, values, ctx.t("overfitting", "rise"))
    fire: List[bool] = []
    for index in range(len(values)):
        falling = True
        if train is not None:
            then = train.level(steps[lows[index]], width)
            now = train.level(steps[index], width)
            falling = then is not None and now is not None and now < then - 0.005 * max(abs(then), 1e-12)
        fire.append(rising[index] and falling)
    return val, steps, values, lows, _episodes(fire, hold, need, 2)


def _memorising_from(ctx: _Context) -> Optional[int]:
    """The step from which the model memorises its training data: where the validation loss was lowest before its
    first overfitting episode (as ``overfitting`` judges one). Examples it learns only after that step were learned
    by heart, which is how a wrong label gets learned. ``None`` while it hasn't overfitted."""
    found = _overfit_episodes(ctx)
    if found is None or not found[4]:
        return None
    _val, steps, values, lows, episodes = found
    fired = episodes[0][1]
    return steps[min(range(lows[fired] + 1), key=lambda index: values[index])]


def memorising_from(
    data: RunData, sensitivity: str = "medium", overrides: Optional[Mapping[str, str]] = None
) -> Optional[int]:
    """The step from which the run memorises its training data (where its validation loss was best before it
    overfitted), or ``None``: the examples judged likely mislabeled are judged on the evaluations up to it."""
    try:
        return _memorising_from(_Context(data, sensitivity, overrides or {}))
    except Exception:  # noqa: BLE001 - judged on every evaluation, as without a validation loss
        return None


def _overfitting(ctx: _Context) -> Optional[List[Finding]]:
    found = _overfit_episodes(ctx)
    if found is None:
        return None
    val, steps, values, lows, episodes = found
    if not episodes:
        return []
    train = ctx.curve(ctx.train_key)
    width = max(1.0, ctx.span / 100.0)
    episode = episodes[-1]
    lo, hi, active = _ends(steps, episode)
    at = len(values) - 1 if active else max(episode[1], (episode[2] or 1) - 1)
    best = min(range(lows[at] + 1), key=lambda index: values[index])
    best_step = steps[best]
    summary = (
        f"{val.key} rose from {_fmt(values[best])} at step {_steps(best_step)} to {_fmt(values[at])} at step "
        f"{_steps(steps[at])} ({'+' + _pct(_rel(values[at] - values[best], values[best]))})"
    )
    values_out: Dict[str, Any] = {val.key: _wire(values[at]), "best": _wire(values[best])}
    series = [val.key]
    if train is not None:
        then = train.level(best_step, width)
        now = train.level(steps[at], width)
        summary += f" while {train.key} fell from {_fmt(then)} to {_fmt(now)}"
        values_out[train.key] = _wire(now)
        series.append(train.key)
    summary += f". The best step so far is {_steps(best_step)}."
    evidence = {"series": series, "values": values_out, "best_step": best_step}
    title = "Validation loss is rising while training loss falls"
    return [_finding(ctx, "overfitting", title, summary, lo, hi, evidence, active=active)]


def _generalization_gap(ctx: _Context) -> Optional[List[Finding]]:
    val = ctx.curve(ctx.val_key)
    train = ctx.curve(ctx.train_key)
    if val is None or train is None:
        return None
    steps, values = _evals(val)
    span = int(ctx.t("generalization_gap", "evals"))
    if len(values) < span + 1:
        return []
    width = max(1.0, ctx.span / 100.0)
    widen = ctx.t("generalization_gap", "widen")
    gaps: List[Optional[float]] = []
    levels: List[float] = []
    for step, value in zip(steps, values):
        level = train.level(step, width)
        gaps.append(None if level is None else value - level)
        if level is not None:
            levels.append(level)
    # How much the training level moves by noise alone between evaluations.
    level_noise = _noise(levels)
    flags: List[bool] = []
    for index in range(len(values)):
        start = index - span + 1
        if start < 0 or not ctx.after_grace(steps[start]):
            flags.append(False)
            continue
        window = gaps[start : index + 1]
        if any(gap is None for gap in window):
            flags.append(False)
            continue
        known = [float(gap) for gap in window if gap is not None]
        rises = sum(1 for a, b in zip(known, known[1:]) if b > a)
        noise = _noise(values) * abs(values[index])
        grew = known[-1] - known[0]
        stalled = values[index] >= values[start] - 0.005 * max(abs(values[start]), 1e-12)
        before, after = train.level(steps[start], width), train.level(steps[index], width)
        # The gap widens because training keeps improving while validation does not.
        improving = (
            before is not None
            and after is not None
            and after < before - max(0.01, 2 * level_noise) * max(abs(before), 1e-12)
        )
        flags.append(
            rises >= span - 2
            and grew > max(widen * max(abs(values[index]), 1e-12), 2 * noise)
            and stalled
            and improving
            and known[-1] > 0
        )
    episodes = _episodes(flags, flags, 2, 2)
    if not episodes:
        return []
    episode = episodes[-1]
    lo, hi, active = _ends(steps, episode)
    at = len(values) - 1 if active else max(episode[1], (episode[2] or 1) - 1)
    start = max(0, at - span + 1)
    then, now = gaps[start], gaps[at]
    summary = (
        f"{val.key} minus {train.key} widened from {_fmt(then)} at step {_steps(steps[start])} to {_fmt(now)} at step "
        f"{_steps(steps[at])}, over {span} evaluations, while {val.key} stopped improving."
    )
    evidence = {
        "series": [val.key, train.key],
        "values": {"gap": _wire(now), "gap_before": _wire(then), val.key: _wire(values[at])},
    }
    title = "The gap between validation and training loss is widening"
    return [
        _finding(ctx, "generalization_gap", title, summary, steps[start] if active else lo, hi, evidence, active=active)
    ]


def _fine_tune(config: Mapping[str, Any]) -> bool:
    """Whether a config says the run starts from trained weights, whose loss may rightly move little."""
    words = ("pretrained", "model_name_or_path", "base_model", "lora", "peft", "fine_tune", "finetune", "init_from")
    for key, value in config.items():
        lowered = str(key).lower()
        if any(word in lowered for word in words) and value not in (None, False, "", 0):
            return True
    return False


def _not_learning(ctx: _Context) -> Optional[List[Finding]]:
    findings: List[Finding] = []
    ran = False
    curve = ctx.curve(ctx.train_key)
    if curve is not None and len(curve) >= 20:
        ran = True
        steps, means, _lows, _highs = _grid(curve)
        first = steps[0]
        moved_limit = ctx.t("not_learning", "moved")
        verdicts: List[Optional[Tuple[bool, float, float, float, float, float]]] = []
        for back in (2, 1, 0):
            end = len(steps) - back
            if end < 20:
                verdicts.append(None)
                continue
            last = steps[end - 1]
            span = last - first
            cut = first + 0.1 * span
            early = [means[i] for i in range(end) if steps[i] <= cut]
            if len(early) < 6 or not ctx.after_grace(last) or span < 50:
                verdicts.append(None)
                continue
            quarter = max(2, len(early) // 4)
            start = _median(early[:quarter])
            closing = _median(early[-quarter:])
            recent = means[max(0, end - max(3, (end + 19) // 20)) : end]
            moved = abs(_rel(closing - start, start))
            low_bar = _quantile(early, 0.1) if curve.goal != "max" else _quantile(early, 0.9)
            level = _median(recent)
            learning = level < low_bar if curve.goal != "max" else level > low_bar
            learning = learning or abs(_rel(level - start, start)) >= 0.05
            verdicts.append((moved < moved_limit and not learning, start, closing, level, moved, cut))
        if all(verdict is not None and verdict[0] for verdict in verdicts) and not _fine_tune(ctx.meta.config):
            _flag, start, closing, level, moved, cut = verdicts[-1]  # type: ignore[misc]
            summary = (
                f"{curve.key} moved {_pct(moved)} in the first tenth of the run (from {_fmt(start)} to "
                f"{_fmt(closing)} by step {_steps(int(cut))}), and is at {_fmt(level)} now."
            )
            evidence = {
                "series": [curve.key],
                "values": {"start": _wire(start), "now": _wire(level)},
                "moved": _wire(moved),
            }
            findings.append(
                _finding(ctx, "not_learning", f"{curve.key} is not moving", summary, steps[0], steps[-1], evidence)
            )
    chance_tolerance = ctx.t("not_learning", "chance")
    classes = _class_count(ctx.meta.config)
    for key in ctx.keys:
        if not _is_val(key):
            continue
        lowered = key.lower().split("/")[-1]
        if lowered in ("acc", "accuracy", "top1", "top1_acc") and classes:
            chance = 1.0 / classes
        elif lowered in ("auc", "roc_auc", "auroc"):
            chance = 0.5
        else:
            continue
        metric = ctx.curve(key)
        if metric is None:
            continue
        ran = True
        steps, values = _evals(metric)
        late = [i for i, step in enumerate(steps) if step >= ctx.first + 0.2 * ctx.span and ctx.after_grace(step)]
        if len(late) < 3:
            continue
        tail = [values[i] for i in late[-3:]]
        tolerance = max(chance_tolerance, 0.1 * chance)
        # A model that learned and then fell back to chance diverged; "not learning" is one that never left it.
        never_learned = max(values) <= chance + max(0.05, 3 * tolerance)
        if never_learned and all(abs(value - chance) <= tolerance for value in tail):
            summary = (
                f"{key} has been {', '.join(_fmt(value) for value in tail)} over the last 3 evaluations: chance is "
                f"{_fmt(chance)}" + (f" with {classes} classes." if lowered != "auc" and classes else ".")
            )
            evidence = {"series": [key], "values": {key: _wire(tail[-1]), "chance": _wire(chance)}}
            findings.append(
                _finding(
                    ctx,
                    "not_learning",
                    f"{key} sits at chance",
                    summary,
                    steps[late[-3]],
                    steps[late[-1]],
                    evidence,
                    layer=None,
                )
            )
            break
    if not ran:
        return None
    return findings[:1]


def _plateau(ctx: _Context) -> Optional[List[Finding]]:
    val = ctx.curve(ctx.val_key) if ctx.val_key else None
    if val is None:
        metrics = [key for key in ctx.keys if _is_val(key) and goal_of(key, ctx.scalars[key].goal) == "max"]
        val = ctx.curve(metrics[0]) if metrics else None
    need = int(ctx.t("plateau", "evals"))
    if val is not None and len(val) >= need + 2:
        steps, values = _evals(val)
        better = (
            (lambda a, b: a < b - 0.001 * max(abs(b), 1e-12))
            if val.goal != "max"
            else (lambda a, b: a > b + 0.001 * max(abs(b), 1e-12))
        )
        best = values[0]
        best_index = 0
        flags: List[bool] = []
        bests: List[int] = []
        for index, value in enumerate(values):
            if index and better(value, best):
                best, best_index = value, index
            bests.append(best_index)
            flags.append(ctx.after_grace(steps[index]) and index - best_index >= need)
        episodes = _episodes(flags, flags, 1, 1)
        if not episodes:
            return []
        episode = episodes[-1]
        lo, hi, active = _ends(steps, episode)
        at = len(values) - 1 if active else max(episode[1], (episode[2] or 1) - 1)
        since = steps[bests[at]]
        summary = (
            f"{val.key} has not improved on {_fmt(values[bests[at]])} (step {_steps(since)}) for "
            f"{at - bests[at]} evaluations."
        )
        evidence = {"series": [val.key], "values": {"best": _wire(values[bests[at]])}, "best_step": since}
        return [_finding(ctx, "plateau", f"{val.key} has plateaued", summary, since, hi, evidence, active=active)]
    curve = ctx.curve(ctx.train_key)
    if curve is None:
        return None
    if len(curve) < 20:
        return []
    steps, means, _lows, _highs = _grid(curve)
    smooth = _ema(means, 0.6)
    share = ctx.t("plateau", "share")
    best = smooth[0]
    best_step = steps[0]
    flags = []
    best_steps: List[int] = []
    for index, value in enumerate(smooth):
        if value < best - 0.002 * max(abs(best), 1e-12):
            best, best_step = value, steps[index]
        best_steps.append(best_step)
        since = steps[index] - best_step
        flags.append(ctx.after_grace(steps[index]) and since >= share * max(1, steps[index] - steps[0]) and since > 0)
    episodes = _episodes(flags, flags, 3, 1)
    if not episodes:
        return []
    episode = episodes[-1]
    lo, hi, active = _ends(steps, episode)
    at = len(steps) - 1 if active else max(episode[1], (episode[2] or 1) - 1)
    summary = (
        f"The smoothed {curve.key} has not set a new low since step {_steps(best_steps[at])} "
        f"({_pct((steps[at] - best_steps[at]) / max(1, steps[at] - steps[0]))} of the run so far)."
    )
    evidence = {"series": [curve.key], "values": {"best": _wire(min(smooth[: at + 1]))}, "best_step": best_steps[at]}
    return [
        _finding(ctx, "plateau", f"{curve.key} has plateaued", summary, best_steps[at], hi, evidence, active=active)
    ]


def _probe_keys(ctx: _Context) -> Dict[float, str]:
    found: Dict[float, str] = {}
    for key in ctx.keys:
        if key.startswith("landscape/step_probe/x"):
            try:
                found[float(key[len("landscape/step_probe/x") :])] = key
            except ValueError:
                continue
    return found


def _oscillation_score(values: Sequence[float]) -> float:
    """The lag-1 autocorrelation of step-to-step changes: about -0.5 for noise, near -1 for a zigzag."""
    changes = [b - a for a, b in zip(values, values[1:])]
    return _autocorr1(changes)


def _oscillation(ctx: _Context) -> Optional[List[Finding]]:
    findings: List[Finding] = []
    ran = False
    curve = ctx.curve(ctx.train_key)
    limit = ctx.t("oscillation", "autocorr")
    if curve is not None:
        ran = True
        steps = [step for step in curve.raw_steps]
        values = curve.raw_values
        keep = [i for i, step in enumerate(steps) if ctx.after_grace(step)]
        size = 50
        if len(keep) >= 3 * size:
            scores = []
            for part in range(3):
                window = [values[i] for i in keep[len(keep) - (3 - part) * size : len(keep) - (2 - part) * size]]
                changes = [b - a for a, b in zip(window, window[1:])]
                level = abs(_median(window)) or 1e-12
                spread = (sum(change * change for change in changes) / len(changes)) ** 0.5
                scores.append(_autocorr1(changes) if spread / level > 0.005 else 0.0)
            if all(score < limit for score in scores):
                lo = steps[keep[-3 * size]]
                summary = (
                    f"{curve.key} goes up and down on alternate steps: the correlation of its successive changes is "
                    f"{scores[-1]:.2f} (noise gives about -0.5), over its last {3 * size} points."
                )
                evidence = {"series": [curve.key], "values": {"autocorrelation": _wire(scores[-1])}}
                findings.append(
                    _finding(ctx, "oscillation", f"{curve.key} is oscillating", summary, lo, steps[-1], evidence)
                )
    probes = _probe_keys(ctx)
    full = probes.get(1.0)
    smaller = [probes[k] for k in sorted(probes) if 0 < k < 1]
    if full and (smaller or 0.0 in probes):
        ran = True
        base_key = probes.get(0.0) or smaller[0]
        full_curve, base_curve = ctx.curve(full), ctx.curve(base_key)
        if full_curve is not None and base_curve is not None:
            margin = ctx.t("oscillation", "probe")
            steps = [step for step in full_curve.step if ctx.after_grace(step)]
            flags = []
            for step in steps:
                a, b = full_curve.at(step), base_curve.at(step)
                flags.append(a is not None and b is not None and a > b + margin * max(abs(b), 1e-12))
            episodes = _episodes(flags, flags, 3, 2)
            if episodes and not findings:
                lo, hi, active = _ends(steps, episodes[-1])
                a, b = full_curve.at(hi), base_curve.at(hi)
                summary = (
                    f"At step {_steps(hi)} a full update raised the probe loss to {_fmt(a)}, against {_fmt(b)} with a "
                    f"smaller step ({base_key}), at several probes in a row."
                )
                evidence = {"series": [full, base_key], "values": {full: _wire(a), base_key: _wire(b)}}
                findings.append(
                    _finding(
                        ctx, "oscillation", "The full step raises the loss", summary, lo, hi, evidence, active=active
                    )
                )
    if not ran:
        return None
    return findings[:1]


# --- 9 to 18: gradients, updates, weights and activations -----------------------------------------------------------


def _numels(tree: Optional[Mapping[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for module in (tree or {}).get("modules") or []:
        for param in module.get("params") or []:
            shape = param.get("shape")
            if isinstance(shape, list) and all(isinstance(size, int) for size in shape):
                count = 1
                for size in shape:
                    count *= max(1, size)
                out[str(param.get("name"))] = count
    return out


def _module_types(tree: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """Module name, and each parameter's name, to the module's type."""
    out: Dict[str, str] = {}
    for module in (tree or {}).get("modules") or []:
        kind = str(module.get("type") or "")
        out[str(module.get("name"))] = kind
        for param in module.get("params") or []:
            out[str(param.get("name"))] = kind
    return out


def _trainable(tree: Optional[Mapping[str, Any]]) -> Dict[str, Tuple[bool, Optional[bool]]]:
    """Each parameter's ``trainable`` and ``in_optimizer`` (``None`` when the tree doesn't say)."""
    out: Dict[str, Tuple[bool, Optional[bool]]] = {}
    for module in (tree or {}).get("modules") or []:
        for param in module.get("params") or []:
            held = param.get("in_optimizer")
            out[str(param.get("name"))] = (
                param.get("trainable") is not False,
                held if isinstance(held, bool) else None,
            )
    return out


_NORM_WORDS = ("norm", ".ln", "ln_", "layernorm", "batchnorm", "bn")


def _weight_like(name: str, kind: str = "") -> bool:
    lowered = name.lower()
    if lowered.endswith("bias") or "norm" in kind.lower():
        return False
    return not any(word in lowered for word in _NORM_WORDS)


def _captures(ctx: _Context, matrix: Matrix) -> List[int]:
    return [index for index, step in enumerate(matrix.step) if ctx.after_grace(step)]


def _column(matrix: Matrix, column: int, rows: Sequence[int]) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for row in rows:
        values = matrix.rows[row]
        out.append(values[column] if column < len(values) else None)
    return out


def _lr_too_low(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/update_ratio")
    if matrix is None:
        return None
    rows = _captures(ctx, matrix)
    if len(rows) < 3:
        return []
    limit = ctx.t("lr_too_low", "ratio")
    tops: List[Optional[float]] = []
    for row in rows:
        finite = [value for value in matrix.rows[row] if value is not None and math.isfinite(value) and value > 0]
        tops.append(max(finite) if finite else None)
    lr_key = ctx.first_key(_LR_KEYS)
    lr = ctx.curve(lr_key)
    annealed = False
    if lr is not None and len(lr):
        annealed = lr.mean[-1] < 0.1 * max(lr.mean)
    train = ctx.curve(ctx.train_key)
    slow = True
    if train is not None and len(train) >= 10:
        cut = ctx.last - 0.2 * ctx.span
        before = train.level(cut, max(1.0, ctx.span / 50))
        now = train.level(ctx.last, max(1.0, ctx.span / 50))
        slow = before is not None and now is not None and abs(_rel(before - now, before)) < 0.02
    flags = [top is not None and top < limit and slow and not annealed for top in tops]
    steps = [matrix.step[row] for row in rows]
    episodes = _episodes(flags, flags, 3, 3)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    top = tops[-1] if active else tops[max(0, (episodes[-1][2] or 1) - 1)]
    summary = (
        f"Every layer's update ratio has been below {_fmt(limit)} (the largest is {_fmt(top)}) at {len(rows)} captures "
        "while the loss falls slowly: the steps barely move the weights."
    )
    evidence = {"series": ["layers/update_ratio"], "values": {"largest": _wire(top), "limit": _wire(limit)}}
    return [_finding(ctx, "lr_too_low", "The learning rate looks too low", summary, lo, hi, evidence, active=active)]


def _global_grad(ctx: _Context) -> Tuple[Optional[str], List[int], List[float]]:
    key = ctx.first_key(_GRAD_KEYS)
    curve = ctx.curve(key)
    if curve is not None and len(curve):
        return key, list(curve.step), list(curve.mean)
    matrix = ctx.matrices.get("layers/grad_norm")
    if matrix is None:
        return None, [], []
    steps: List[int] = []
    values: List[float] = []
    for step, row in zip(matrix.step, matrix.rows):
        finite = [value for value in row if value is not None and math.isfinite(value)]
        if finite:
            steps.append(step)
            values.append(math.sqrt(sum(value * value for value in finite)))
    return "layers/grad_norm", steps, values


#: A gradient norm is judged against its running median, held at least at a tenth of the largest running median it has
#: had (:data:`_GRAD_DAMP`) and at :data:`_GRAD_FLOOR`: once a run has converged its norms are tiny, and a batch at
#: twenty times a median of 0.0003 (0.006) is no explosion. So no norm under ``times`` x 0.01 ever counts.
_GRAD_FLOOR = 0.01
_GRAD_DAMP = 10.0


def _exploding_gradients(ctx: _Context) -> Optional[List[Finding]]:
    key, steps, values = _global_grad(ctx)
    if key is None:
        return None
    if len(values) < 10:
        return []
    times = ctx.t("exploding_gradients", "times")
    need = 3 if key != "layers/grad_norm" else 2
    window = _Window(100)
    fire: List[bool] = []
    hold: List[bool] = []
    baselines: List[float] = []
    medians: List[float] = []
    baseline = median = math.nan
    #: The largest running median since the grace ended: what the run's gradients were while it learned.
    reference = 0.0
    streak = 0
    for index, value in enumerate(values):
        after = ctx.after_grace(steps[index])
        if len(window) >= 10:
            if streak == 0:
                median = window.median()
                reference = max(reference, median)
                baseline = max(median, _GRAD_FLOOR, reference / _GRAD_DAMP)
            high = value > times * baseline and after
        else:
            high = False
        streak = streak + 1 if high else 0
        fire.append(high)
        hold.append(len(window) >= 10 and value > 0.5 * times * baseline)
        baselines.append(baseline)
        medians.append(median)
        # The baseline is learned once the grace is over: the first steps' norms say little of the run's.
        if not high and after:
            window.add(value)
    episodes = _episodes(fire, hold, need, 10 if key != "layers/grad_norm" else 3)
    # A smooth exponential rise drags a running median along with it: fit the growth over the last tenth of the run.
    curve = ctx.curve(key) if key != "layers/grad_norm" else None
    grid_steps, grid_values = _grid(curve)[:2] if curve is not None else (steps, values)
    recent = max(0.1 * ctx.span, 1.0)
    tail = [i for i, step in enumerate(grid_steps) if ctx.after_grace(step) and step >= ctx.last - recent]
    if len(tail) < 20:
        tail = [i for i, step in enumerate(grid_steps) if ctx.after_grace(step)][-20:]
    grown: Optional[Tuple[int, int, float]] = None
    # Growth counts when it ends where an explosion would: tiny norms growing tenfold are still tiny.
    least = times * max(_GRAD_FLOOR, reference / _GRAD_DAMP)
    if len(tail) >= 10 and all(grid_values[i] > 0 for i in tail) and grid_values[tail[-1]] > least:
        logs = [math.log(grid_values[i]) for i in tail]
        slope, fit = _linfit([float(grid_steps[i]) for i in tail], logs)
        growth = math.exp(slope * (grid_steps[tail[-1]] - grid_steps[tail[0]])) if slope > 0 else 1.0
        if fit >= 0.9 and growth >= times:
            grown = (grid_steps[tail[0]], grid_steps[tail[-1]], growth)
    if not episodes and grown is None:
        return []
    if episodes:
        lo, hi, active = _ends(steps, episodes[-1])
        at = len(values) - 1 if active else episodes[-1][1]
        base = baselines[episodes[-1][1]]
        middle = medians[episodes[-1][1]]
        ratio = _fmt(values[at] / base if base else None)
        if base == middle:
            against = f"{ratio} times its running median of {_fmt(base)}"
        else:
            against = (
                f"{ratio} times {_fmt(base)}, the least it is judged against (its running median is {_fmt(middle)})"
            )
        summary = (
            f"The gradient norm ({key}) reached {_fmt(values[at])} at step {_steps(steps[at])}, {against}, for "
            f"{need} or more checks in a row."
        )
        evidence = {
            "series": [key],
            "values": {key: _wire(values[at]), "median": _wire(middle), "baseline": _wire(base)},
        }
    else:
        assert grown is not None
        lo, hi, active = grown[0], grown[1], True
        summary = (
            f"The gradient norm ({key}) grew exponentially, {_fmt(grown[2])} times between steps {_steps(lo)} and "
            f"{_steps(hi)}."
        )
        evidence = {"series": [key], "values": {key: _wire(values[-1]), "growth": _wire(grown[2])}}
    return [_finding(ctx, "exploding_gradients", "Gradients are exploding", summary, lo, hi, evidence, active=active)]


def _vanishing_gradients(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/grad_norm")
    if matrix is None:
        return None
    rows = _captures(ctx, matrix)
    kinds = _module_types(ctx.meta.module_tree)
    numels = _numels(ctx.meta.module_tree)
    columns = [
        index
        for index, name in enumerate(matrix.layers)
        if _weight_like(name, kinds.get(name, ""))
        and "embed" not in name.lower()
        and "embedding" not in kinds.get(name, "").lower()
    ]
    if len(columns) < 4:
        return None
    if len(rows) < 3:
        return []
    limit = ctx.t("vanishing_gradients", "ratio")
    flags: List[bool] = []
    ratios: List[Optional[float]] = []
    names: List[str] = []
    for row in rows:
        values = matrix.rows[row]
        usable = []
        for column in columns:
            value = values[column] if column < len(values) else None
            if value is not None and math.isfinite(value) and value > 0:
                name = matrix.layers[column]
                usable.append((column, value / math.sqrt(numels.get(name, 1)), name))
        if len(usable) < 4:
            flags.append(False)
            ratios.append(None)
            continue
        early = usable[:2]
        late = usable[-2:]
        ratio = _median([value for _c, value, _n in early]) / max(_median([value for _c, value, _n in late]), 1e-300)
        ratios.append(ratio)
        flags.append(ratio < limit)
        names = [name for _c, _v, name in early]
    steps = [matrix.step[row] for row in rows]
    episodes = _episodes(flags, flags, 3, 3)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    latest = next((r for r in reversed(ratios) if r is not None), None)
    summary = (
        f"Per parameter, the gradients of the first layers ({', '.join(names)}) are {_fmt(latest)} of the last "
        f"layers' at {len(rows)} captures: the early layers barely learn."
    )
    evidence = {"series": ["layers/grad_norm"], "values": {"ratio": _wire(latest)}, "layers": names}
    return [
        _finding(
            ctx,
            "vanishing_gradients",
            "Gradients vanish in the early layers",
            summary,
            lo,
            hi,
            evidence,
            layer=names[0] if names else None,
            active=active,
        )
    ]


def _window_share(curve: _Curve, steps: Sequence[int], width: float) -> List[float]:
    """At each step, the mean of the curve's points in the window of ``width`` steps that ends there."""
    out = []
    for step in steps:
        lo = bisect.bisect_right(curve.step, step - width)
        hi = bisect.bisect_right(curve.step, step)
        if hi > lo:
            weights = curve.weight[lo:hi]
            out.append(sum(m * w for m, w in zip(curve.mean[lo:hi], weights)) / sum(weights))
        else:
            out.append(math.nan)
    return out


def _check_steps(ctx: _Context, curve: _Curve) -> List[int]:
    steps, _means, _lows, _highs = _grid(curve)
    return [step for step in steps if ctx.after_grace(step)]


def _clipping_saturated(ctx: _Context) -> Optional[List[Finding]]:
    curve = ctx.curve("opt/clipped")
    if curve is None:
        return None
    steps = _check_steps(ctx, curve)
    if len(steps) < 3:
        return []
    share = ctx.t("clipping_saturated", "share")
    width = max(20.0, 0.05 * ctx.span)
    shares = _window_share(curve, steps, width)
    flags = [value == value and value > share for value in shares]
    episodes = _episodes(flags, flags, 3, 3)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(steps) - 1 if active else episodes[-1][1]
    summary = f"Gradient clipping was active on {_pct(shares[at])} of the steps up to step {_steps(steps[at])}."
    evidence = {"series": ["opt/clipped"], "values": {"share": _wire(shares[at])}}
    return [
        _finding(
            ctx,
            "clipping_saturated",
            "Gradient clipping is active on most steps",
            summary,
            lo,
            hi,
            evidence,
            active=active,
        )
    ]


Flag = Callable[[int, List[Optional[float]], int], bool]


def _per_layer(
    ctx: _Context,
    detector: str,
    matrix: Matrix,
    columns: Sequence[int],
    flag: Flag,
    describe: Callable[[str, List[Optional[float]], int, int], Tuple[str, str, Dict[str, Any]]],
    *,
    hold: Optional[Flag] = None,
    need: int = 3,
    clear: int = 3,
    rank: Optional[Callable[[List[Optional[float]]], float]] = None,
) -> List[Finding]:
    """One finding per layer whose condition fired. ``flag(column, values, i)`` says whether it fires at capture i
    and ``hold`` whether it still holds (``flag`` when left out); ``describe(layer, values, i, first)`` gives the
    title, summary and evidence; ``rank`` orders the layers, the most striking first."""
    rows = _captures(ctx, matrix)
    if len(rows) < need:
        return []
    steps = [matrix.step[row] for row in rows]
    found: List[Tuple[float, Finding]] = []
    keeps = hold or flag
    for column in columns:
        values = _column(matrix, column, rows)
        flags = [flag(column, values, index) for index in range(len(values))]
        holds = [keeps(column, values, index) for index in range(len(values))]
        episodes = _episodes(flags, holds, need, clear)
        if not episodes:
            continue
        episode = episodes[-1]
        lo, hi, active = _ends(steps, episode)
        at = len(values) - 1 if active else max(episode[1], (episode[2] or 1) - 1)
        title, summary, evidence = describe(matrix.layers[column], values, at, episode[0])
        weight = rank(values) if rank is not None else 0.0
        found.append(
            (
                weight,
                _finding(ctx, detector, title, summary, lo, hi, evidence, layer=matrix.layers[column], active=active),
            )
        )
    found.sort(key=lambda item: -item[0])
    out = [finding for _weight, finding in found[:MAX_LAYER_FINDINGS]]
    if len(found) > MAX_LAYER_FINDINGS:
        out[-1].evidence["more_layers"] = len(found) - MAX_LAYER_FINDINGS
        out[-1].summary += f" {len(found) - MAX_LAYER_FINDINGS} more layers show the same."
    return out


def _log10(value: float) -> float:
    return math.log10(value) if value > 0 else -math.inf


def _update_ratio_band(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/update_ratio")
    if matrix is None:
        return None
    kinds = _module_types(ctx.meta.module_tree)
    columns = [index for index, name in enumerate(matrix.layers) if _weight_like(name, kinds.get(name, ""))]
    if not columns:
        return []
    high = ctx.t("update_ratio_band", "high")
    below = ctx.t("update_ratio_band", "below")
    rows = _captures(ctx, matrix)
    bands: Dict[int, float] = {}
    for position, row in enumerate(rows):
        logs = [
            _log10(value)
            for column, value in enumerate(matrix.rows[row])
            if column in columns and value is not None and math.isfinite(value) and value > 0
        ]
        bands[position] = _median(logs) if len(logs) >= 3 else math.nan

    def flag(_column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        if value is None or not math.isfinite(value) or value <= 0:
            return False
        band = bands.get(index, math.nan)
        return value > high or (band == band and _log10(value) < band - below)

    def describe(layer: str, values: List[Optional[float]], index: int, _first: int) -> Tuple[str, str, Dict[str, Any]]:
        value = values[index]
        band = bands.get(index, math.nan)
        if value is not None and value > high:
            summary = f"{layer}'s update ratio is {_fmt(value)}: each step changes it by more than {_pct(high)}."
        else:
            summary = (
                f"{layer}'s update ratio is {_fmt(value)}, more than {below:g} decades under the run's median layer "
                f"({_fmt(10**band if band == band else None)})."
            )
        evidence = {
            "series": ["layers/update_ratio"],
            "values": {layer: _wire(value), "band": _wire(10**band if band == band else None)},
        }
        return f"{layer}'s update ratio is out of band", summary, evidence

    def rank(values: List[Optional[float]]) -> float:
        finite = [
            abs(_log10(value) + 3) for value in values if value is not None and math.isfinite(value) and value > 0
        ]
        return max(finite) if finite else 0.0

    return _per_layer(ctx, "update_ratio_band", matrix, columns, flag, describe, rank=rank)


def _frozen_parameters(ctx: _Context) -> Optional[List[Finding]]:
    tree = _trainable(ctx.meta.module_tree)
    grads = ctx.matrices.get("layers/grad_norm")
    zeros = ctx.matrices.get("layers/grad_zero_frac")
    updates = ctx.matrices.get("layers/update_ratio")
    outside = [name for name, (trainable, held) in tree.items() if trainable and held is False]
    if grads is None and zeros is None and not outside:
        return None
    need = int(ctx.t("frozen_parameters", "captures"))
    frozen: List[str] = []
    for matrix, test in ((grads, lambda v: v == 0.0), (zeros, lambda v: v >= 1.0)):
        if matrix is None:
            continue
        rows = _captures(ctx, matrix)
        if len(rows) < need:
            continue
        for column, name in enumerate(matrix.layers):
            if name in frozen or tree.get(name, (True, None))[0] is False:
                continue
            values = [value for value in _column(matrix, column, rows) if value is not None]
            if len(values) >= need and all(math.isfinite(value) and test(value) for value in values):
                frozen.append(name)
    if updates is not None and grads is not None:
        rows = _captures(ctx, updates)
        grad_rows = _captures(ctx, grads)
        if len(rows) >= need and len(grad_rows) >= need:
            positions = {name: index for index, name in enumerate(grads.layers)}
            for column, name in enumerate(updates.layers):
                if name in frozen or name not in positions:
                    continue
                ratios = [value for value in _column(updates, column, rows) if value is not None]
                moved = [value for value in _column(grads, positions[name], grad_rows) if value is not None]
                if (
                    len(ratios) >= need
                    and all(value == 0.0 for value in ratios)
                    and moved
                    and all(math.isfinite(value) and value > 0 for value in moved)
                ):
                    frozen.append(name)
    for name in outside:
        if name not in frozen:
            frozen.append(name)
    if not frozen:
        return []
    shown = ", ".join(frozen[:5]) + (f" and {len(frozen) - 5} more" if len(frozen) > 5 else "")
    summary = (
        f"{len(frozen)} trainable parameter tensor{'s' if len(frozen) != 1 else ''} never changed: {shown}. Their "
        "gradient was always zero, or no optimizer holds them."
    )
    matrix = grads or zeros or updates
    steps = matrix.step if matrix is not None else []
    evidence = {
        "series": [key for key in ("layers/grad_norm", "layers/grad_zero_frac") if key in ctx.matrices],
        "values": {"tensors": len(frozen)},
        "layers": frozen[:50],
    }
    return [
        _finding(
            ctx,
            "frozen_parameters",
            "Some parameters are not training",
            summary,
            steps[0] if steps else None,
            steps[-1] if steps else None,
            evidence,
        )
    ]


_RELU = ("relu", "relu6", "rrelu", "threshold", "hardshrink", "softshrink")
_SATURATING = ("tanh", "sigmoid", "hardtanh", "hardsigmoid", "softsign", "logsigmoid")


def _typed_columns(ctx: _Context, matrix: Matrix, types: Sequence[str]) -> List[int]:
    kinds = _module_types(ctx.meta.module_tree)
    columns = []
    for index, name in enumerate(matrix.layers):
        kind = kinds.get(name)
        if kind is None or not kinds or kind.lower() in types:
            columns.append(index)
    return columns


def _dead_units(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/act_zero_frac")
    if matrix is None:
        return None
    share = ctx.t("dead_units", "share")
    rows = _captures(ctx, matrix)
    columns = _typed_columns(ctx, matrix, _RELU)

    def flag(_column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        if value is None or not math.isfinite(value) or value <= share:
            return False
        earlier = [v for v in values[:index] if v is not None and math.isfinite(v)]
        if all(v > share for v in earlier):
            return True  # dead since the first capture (a bad initialisation), not only units that die later
        return value >= min(earlier) + 0.02 and value >= earlier[-1] - 0.005

    def hold(_column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        return value is not None and math.isfinite(value) and value > share

    def describe(layer: str, values: List[Optional[float]], index: int, first: int) -> Tuple[str, str, Dict[str, Any]]:
        earliest = next((v for v in values if v is not None), None)
        step = _steps(matrix.step[rows[index]])
        at = f"{_pct(values[index] or 0.0)} of {layer}'s outputs are exactly zero at step {step}"
        if earliest is not None and earliest > share:
            summary = f"{at}, and {_pct(earliest)} were at the first check: these units never came alive."
        else:
            summary = f"{at}, up from {_pct(earliest or 0.0)}."
        return (
            f"Most units of {layer} are dead",
            summary,
            {"series": ["layers/act_zero_frac"], "values": {layer: _wire(values[index]), "first": _wire(earliest)}},
        )

    return _per_layer(
        ctx,
        "dead_units",
        matrix,
        columns,
        flag,
        describe,
        hold=hold,
        rank=lambda values: max((v for v in values if v is not None), default=0.0),
    )


def _saturated_activations(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/act_sat_frac")
    if matrix is None:
        return None
    share = ctx.t("saturated_activations", "share")
    rows = _captures(ctx, matrix)
    columns = _typed_columns(ctx, matrix, _SATURATING)

    def flag(_column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        return value is not None and math.isfinite(value) and value > share

    def describe(layer: str, values: List[Optional[float]], index: int, _first: int) -> Tuple[str, str, Dict[str, Any]]:
        summary = (
            f"{_pct(values[index] or 0.0)} of {layer}'s outputs are at the activation's limits at step "
            f"{_steps(matrix.step[rows[index]])}: their gradient is nearly zero."
        )
        return (
            f"{layer} is saturated",
            summary,
            {"series": ["layers/act_sat_frac"], "values": {layer: _wire(values[index])}},
        )

    return _per_layer(
        ctx,
        "saturated_activations",
        matrix,
        columns,
        flag,
        describe,
        rank=lambda values: max((v for v in values if v is not None), default=0.0),
    )


def _weight_norm_runaway(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/weight_norm")
    if matrix is None:
        return None
    growth = ctx.t("weight_norm_runaway", "growth")
    kinds = _module_types(ctx.meta.module_tree)
    columns = [index for index, name in enumerate(matrix.layers) if _weight_like(name, kinds.get(name, ""))]
    rows = _captures(ctx, matrix)
    starts: Dict[int, Optional[float]] = {}
    for column in columns:
        values = _column(matrix, column, list(range(len(matrix.rows))))
        starts[column] = next((v for v in values if v is not None and math.isfinite(v) and v > 1e-8), None)

    def flag(column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        start = starts.get(column)
        if value is None or start is None or not math.isfinite(value) or value <= growth * start or index < 2:
            return False
        before = [values[index - 2], values[index - 1]]
        return all(b is not None and b < value for b in before) and (before[0] or 0) < (before[1] or 0)

    def hold(column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        start = starts.get(column)
        return value is not None and start is not None and math.isfinite(value) and value > growth * start

    def describe(layer: str, values: List[Optional[float]], index: int, _first: int) -> Tuple[str, str, Dict[str, Any]]:
        column = matrix.layers.index(layer)
        start = starts.get(column)
        value = values[index]
        summary = (
            f"{layer}'s weight norm grew from {_fmt(start)} to {_fmt(value)} "
            f"({_fmt((value or 0) / start if start else None)} times) and is still growing."
        )
        return (
            f"{layer}'s weights keep growing",
            summary,
            {"series": ["layers/weight_norm"], "values": {layer: _wire(value), "first": _wire(start)}},
        )

    if len(rows) < 3:
        return []
    return _per_layer(
        ctx,
        "weight_norm_runaway",
        matrix,
        columns,
        flag,
        describe,
        hold=hold,
        need=1,
        rank=lambda values: max((v for v in values if v is not None and math.isfinite(v)), default=0.0),
    )


def _attention_collapse(ctx: _Context) -> Optional[List[Finding]]:
    matrix = ctx.matrices.get("layers/attn_entropy")
    if matrix is None:
        return None
    share = ctx.t("attention_collapse", "share")
    every = [v for row in matrix.rows for v in row if v is not None and math.isfinite(v)]
    normalized = bool(every) and max(every) <= 1.0 + 1e-9
    baselines: Dict[int, Optional[float]] = {}
    for column in range(len(matrix.layers)):
        values = [v for v in _column(matrix, column, list(range(min(3, len(matrix.rows))))) if v is not None]
        baselines[column] = 1.0 if normalized else (max(values) if values else None)

    def flag(column: int, values: List[Optional[float]], index: int) -> bool:
        value = values[index]
        base = baselines.get(column)
        if value is None or base is None or base <= 0 or not math.isfinite(value) or value >= share * base:
            return False
        earlier = [v for v in values[max(0, index - 3) : index] if v is not None]
        return not earlier or value <= max(earlier)

    def describe(layer: str, values: List[Optional[float]], index: int, _first: int) -> Tuple[str, str, Dict[str, Any]]:
        base = baselines.get(matrix.layers.index(layer))
        summary = (
            f"{layer}'s attention entropy fell to {_fmt(values[index])}, under {_pct(share)} of "
            f"{'uniform' if normalized else 'its value at the start'} ({_fmt(base)}), and keeps falling: it attends "
            "to almost one position."
        )
        return (
            f"Attention head {layer} collapsed",
            summary,
            {"series": ["layers/attn_entropy"], "values": {layer: _wire(values[index]), "start": _wire(base)}},
        )

    return _per_layer(
        ctx,
        "attention_collapse",
        matrix,
        list(range(len(matrix.layers))),
        flag,
        describe,
        rank=lambda values: -min((v for v in values if v is not None), default=0.0),
    )


# --- 19 to 23: predictions, validation and probes -------------------------------------------------------------------


def _argmax(values: Sequence[Any]) -> int:
    """The place of the largest finite value: the class predicted. -1 when none is finite (no prediction)."""
    best = -1
    for index, value in enumerate(values):
        if _finite(value) and (best < 0 or value > values[best]):
            best = index
    return best


def _classified(probe: ProbeEval) -> bool:
    return probe.task != "regression" and bool(probe.predictions) and isinstance(probe.predictions[0], (list, tuple))


def _label_index(label: Any, width: int) -> Optional[int]:
    if isinstance(label, bool):
        return int(label)
    if isinstance(label, int) and 0 <= label < width:
        return label
    if isinstance(label, float) and label.is_integer() and 0 <= int(label) < width:
        return int(label)
    return None


def _prediction_collapse(ctx: _Context) -> Optional[List[Finding]]:
    probes = [probe for probe in ctx.data.probes if probe.predictions and probe.labels]
    if not probes:
        return None
    share_limit = ctx.t("prediction_collapse", "share")
    spread_limit = ctx.t("prediction_collapse", "spread")
    flags: List[bool] = []
    notes: List[Tuple[str, float]] = []
    for probe in probes:
        if _classified(probe):
            picks = [pick for pick in (_argmax(row) for row in probe.predictions) if pick >= 0]
            if not picks:
                flags.append(False)
                notes.append(("class", math.nan))
                continue
            counts: Dict[int, int] = {}
            for pick in picks:
                counts[pick] = counts.get(pick, 0) + 1
            top, top_count = max(counts.items(), key=lambda item: item[1])
            share = top_count / len(picks)
            labels: Dict[Any, int] = {}
            for label in probe.labels:
                labels[label] = labels.get(label, 0) + 1
            mixed = max(labels.values()) / len(probe.labels) <= 0.8 and len(labels) > 1
            flags.append(share >= share_limit and mixed and ctx.after_grace(probe.step))
            notes.append((f"class {top}", share))
        else:
            predictions = [float(value) for value in probe.predictions if _finite(value)]
            targets = [float(value) for value in probe.labels if _finite(value)]
            if len(predictions) < 3 or len(targets) < 3:
                flags.append(False)
                notes.append(("spread", math.nan))
                continue
            spread = _std(predictions)
            wanted = _std(targets)
            ratio = spread / wanted if wanted > 0 else math.inf
            flags.append(wanted > 0 and ratio < spread_limit and ctx.after_grace(probe.step))
            notes.append(("spread", ratio))
    steps = [probe.step for probe in probes]
    episodes = _episodes(flags, flags, 2, 2)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(probes) - 1 if active else episodes[-1][1]
    what, value = notes[at]
    if what == "spread":
        summary = (
            f"The predictions' spread is {_pct(value)} of the labels' at step {_steps(steps[at])}: the model answers "
            "almost the same value for every example."
        )
    else:
        summary = (
            f"{_pct(value)} of the predictions are {what} at step {_steps(steps[at])}, while the labels are mixed."
        )
    evidence = {"series": [], "values": {what: _wire(value)}, "probe_step": steps[at]}
    return [
        _finding(
            ctx, "prediction_collapse", "Predictions collapsed to one answer", summary, lo, hi, evidence, active=active
        )
    ]


def _std(values: Sequence[float]) -> float:
    middle = _mean(values)
    return math.sqrt(sum((value - middle) ** 2 for value in values) / len(values)) if values else math.nan


def _overconfidence(ctx: _Context) -> Optional[List[Finding]]:
    """From validation series (loss, accuracy, calibration error), or else from probe evaluations."""
    found: List[Finding] = []
    ran = False
    for branch in (_overconfident_series, _overconfident_probes):
        result = branch(ctx)
        if result is None:
            continue
        ran = True
        if not found:
            found = result
    return found if ran else None


def _calibration(probe: ProbeEval) -> Optional[Tuple[float, float, float, float]]:
    """``(mean loss of the true class, accuracy, expected calibration error over ten bins, mean confidence minus
    accuracy)`` of a classification probe evaluation, over its examples with finite probabilities; ``None`` with fewer
    than ten of them. The last is above zero when the model is overconfident."""
    loss = 0.0
    right = 0.0
    sure = 0.0
    used = 0
    bins = [[0.0, 0.0] for _ in range(10)]  # each bin: confidence summed, correct answers summed
    for row, label in zip(probe.predictions, probe.labels):
        if not isinstance(row, (list, tuple)) or not row or not all(_finite(p) for p in row):
            continue
        index = _label_index(label, len(row))
        pick = _argmax(row)
        if index is None or pick < 0:
            continue
        confidence = min(1.0, max(0.0, float(row[pick])))
        hit = 1.0 if pick == index else 0.0
        loss -= math.log(max(float(row[index]), 1e-12))
        right += hit
        sure += confidence
        used += 1
        place = min(9, int(confidence * 10))
        bins[place][0] += confidence
        bins[place][1] += hit
    if used < 10:
        return None
    error = sum(abs(conf - hits) for conf, hits in bins) / used
    return loss / used, right / used, error, (sure - right) / used


def _overconfident_probes(ctx: _Context) -> Optional[List[Finding]]:
    probes = [probe for probe in ctx.data.probes if _classified(probe) and probe.labels]
    if not probes:
        return None
    rows: List[Tuple[int, float, float, float, float]] = []
    for probe in probes:
        measured = _calibration(probe)
        if measured is not None:
            rows.append((int(probe.step), measured[0], measured[1], measured[2], measured[3]))
    if len(rows) < 4:
        return []
    steps = [row[0] for row in rows]
    loss = [row[1] for row in rows]
    accuracy = [row[2] for row in rows]
    error = [row[3] for row in rows]
    gap = [row[4] for row in rows]
    rising, hold, lows, _smooth = _rising_since_low(ctx, steps, loss, ctx.t("overconfidence", "rise"))
    # The loss of the true class rises while accuracy holds, and confidence runs further ahead of accuracy.
    flags = [
        rising[index]
        and accuracy[index] >= accuracy[lows[index]] - 0.005
        and gap[index] > max(0.02, gap[lows[index]] + 0.005)
        for index in range(len(rows))
    ]
    episodes = _episodes(flags, [a and b for a, b in zip(hold, flags)], 2, 2)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(rows) - 1 if active else episodes[-1][1]
    low = lows[at]
    summary = (
        f"On the probe examples, the mean loss of the true class rose from {_fmt(loss[low])} at step "
        f"{_steps(steps[low])} to {_fmt(loss[at])} at step {_steps(steps[at])} while accuracy held at "
        f"{_pct(accuracy[at])}; confidence now runs {_pct(gap[at])} ahead of it, and the calibration error grew from "
        f"{_pct(error[low])} to {_pct(error[at])}: the model grows more confident in its mistakes."
    )
    evidence = {
        "series": [],
        "values": {
            "probe_loss": _wire(loss[at]),
            "probe_accuracy": _wire(accuracy[at]),
            "probe_ece": _wire(error[at]),
            "probe_overconfidence": _wire(gap[at]),
        },
        "probe_step": steps[at],
    }
    return [
        _finding(ctx, "overconfidence", "The model is growing overconfident", summary, lo, hi, evidence, active=active)
    ]


def _overconfident_series(ctx: _Context) -> Optional[List[Finding]]:
    val = ctx.curve(ctx.val_key)
    accuracy_key = next(
        (key for key in ctx.keys if _is_val(key) and key.lower().split("/")[-1] in ("acc", "accuracy", "top1")), None
    )
    accuracy = ctx.curve(accuracy_key)
    if val is None or accuracy is None:
        return None
    steps, values = _evals(val)
    if len(values) < 4:
        return []
    calibration = ctx.curve(ctx.first_key(("val/ece", "val/calibration_error", "valid/ece", "eval/ece")))
    rising, hold, lows, smooth = _rising_since_low(ctx, steps, values, ctx.t("overconfidence", "rise"))
    width = max(1.0, ctx.span / 100.0)
    flags: List[bool] = []
    for index in range(len(values)):
        if not rising[index]:
            flags.append(False)
            continue
        now = accuracy.level(steps[index], 3 * width)
        then = accuracy.level(steps[lows[index]], 3 * width)
        holds = now is not None and then is not None and now >= then - 0.005
        calibrated = True
        if calibration is not None:
            c_now, c_then = calibration.at(steps[index]), calibration.at(steps[lows[index]])
            calibrated = c_now is not None and c_then is not None and c_now > c_then
        flags.append(holds and calibrated)
    episodes = _episodes(flags, [a and b for a, b in zip(hold, flags)], 2, 2)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(values) - 1 if active else episodes[-1][1]
    lowest = smooth[lows[at]]
    summary = (
        f"{val.key} rose to {_fmt(values[at])} by step {_steps(steps[at])} from {_fmt(lowest)}, while {accuracy.key} "
        f"held at {_fmt(accuracy.at(steps[at]))}: the model grows more confident in its mistakes."
    )
    series = [val.key, accuracy.key]
    if calibration is not None:
        series.append(calibration.key)
        summary += f" {calibration.key} grew to {_fmt(calibration.at(steps[at]))}."
    evidence = {"series": series, "values": {val.key: _wire(values[at]), accuracy.key: _wire(accuracy.at(steps[at]))}}
    return [
        _finding(ctx, "overconfidence", "The model is growing overconfident", summary, lo, hi, evidence, active=active)
    ]


def _possible_leakage(ctx: _Context) -> Optional[List[Finding]]:
    scores = [
        key
        for key in ctx.keys
        if _is_val(key)
        and goal_of(key, ctx.scalars[key].goal) == "max"
        and key.lower().split("/")[-1] in ("acc", "accuracy", "auc", "roc_auc", "f1", "top1", "precision", "recall")
    ]
    val = ctx.curve(ctx.val_key)
    train = ctx.curve(ctx.train_key)
    if not scores and (val is None or train is None):
        return None
    limit = ctx.t("possible_leakage", "score")
    early_until = ctx.first + 0.05 * ctx.span
    for key in scores:
        metric = ctx.curve(key)
        if metric is None or ctx.span < 100:
            continue
        for step, value in zip(metric.step, metric.mean):
            if step <= early_until and value >= limit and value <= 1.0 and step > ctx.first:
                summary = (
                    f"{key} was already {_fmt(value)} at step {_steps(step)}, within the first 5% of the run: near "
                    "perfect this early often means the validation data leaks into training."
                )
                evidence = {"series": [key], "values": {key: _wire(value)}, "step": step}
                return [
                    _finding(
                        ctx, "possible_leakage", f"{key} was near perfect almost at once", summary, step, step, evidence
                    )
                ]
    if val is None or train is None:
        return []
    ratio = ctx.t("possible_leakage", "ratio")
    width = max(1.0, ctx.span / 100.0)
    steps, values = _evals(val)
    flags: List[bool] = []
    ratios: List[Optional[float]] = []
    for step, value in zip(steps, values):
        level = train.level(step, width)
        if level is None or level <= 0 or value < 0 or not ctx.after_grace(step):
            flags.append(False)
            ratios.append(None)
            continue
        ratios.append(value / level)
        flags.append(value < ratio * level)
    episodes = _episodes(flags, flags, 3, 2)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(values) - 1 if active else episodes[-1][1]
    summary = (
        f"{val.key} is {_fmt(ratios[at])} times {train.key} at step {_steps(steps[at])}, lower than dropout or "
        "augmentation usually explains."
    )
    evidence = {"series": [val.key, train.key], "values": {"ratio": _wire(ratios[at]), val.key: _wire(values[at])}}
    return [
        _finding(
            ctx,
            "possible_leakage",
            "Validation loss is far below training loss",
            summary,
            lo,
            hi,
            evidence,
            active=active,
        )
    ]


def _mislabeled_examples(ctx: _Context) -> Optional[List[Finding]]:
    probes = [probe for probe in ctx.data.probes if _classified(probe) and probe.labels]
    if not probes:
        return None
    # Once the model overfits it learns its training set by heart, wrong labels included: an example is judged on
    # the evaluations up to where the validation loss was best (all of them while it hasn't overfitted).
    until = _memorising_from(ctx)
    judged = [probe for probe in probes if until is None or probe.step <= until]
    if len(judged) < 3:
        judged, until = probes, None
    if len(judged) < 3:
        return []
    after = [probe for probe in probes if until is not None and probe.step > until]
    confidence = ctx.t("mislabeled_examples", "confidence")
    count = min(len(probe.predictions) for probe in probes)
    late = judged[len(judged) // 2 :]
    suspects: List[Any] = []
    memorised = 0
    for example in range(count):
        width = len(probes[-1].predictions[example])
        label = _label_index(probes[-1].labels[example], width)
        if label is None:
            continue
        never = all(_argmax(probe.predictions[example]) != label for probe in judged)
        if not never:
            continue
        sure = _mean(
            [
                max((p for i, p in enumerate(probe.predictions[example]) if i != label and _finite(p)), default=0.0)
                for probe in late
            ]
        )
        if sure >= confidence:
            ids = probes[-1].ids
            suspects.append(ids[example] if ids and example < len(ids) else example)
            memorised += any(_argmax(probe.predictions[example]) == label for probe in after)
    if not suspects:
        return []
    one = len(suspects) == 1
    verb, their, them = ("was", "its", "it") if one else ("were", "their", "them")
    shown = ", ".join(str(s) for s in suspects[:10]) + (" and more" if len(suspects) > 10 else "")
    if until is None:
        summary = (
            f"{len(suspects)} example{'' if one else 's'} {verb} never predicted as {their} label, and the model is "
            f"confident in another class for {them}: {shown}."
        )
    else:
        summary = (
            f"{len(suspects)} example{'' if one else 's'} {verb} never predicted as {their} label until "
            f"{ctx.val_key} stopped improving (step {_steps(until)}), and the model was confident in another class "
            f"for {them}: {shown}."
        )
        if memorised:
            if one:
                lead = "It was"
            elif memorised == len(suspects):
                lead = "All of them were"
            else:
                lead = f"{memorised} of them {'was' if memorised == 1 else 'were'}"
            summary += f" {lead} learned only after that, as the model memorised its training set."
    values: Dict[str, Any] = {"examples": len(suspects)}
    if until is not None:
        values.update({"judged_until": until, "learned_after": memorised})
    evidence = {"series": [ctx.val_key] if until is not None else [], "values": values, "ids": suspects[:50]}
    return [
        _finding(
            ctx,
            "mislabeled_examples",
            "Some examples look mislabeled",
            summary,
            probes[0].step,
            probes[-1].step,
            evidence,
        )
    ]


def _forgetting(ctx: _Context) -> Optional[List[Finding]]:
    findings: List[Finding] = []
    ran = False
    probes = [probe for probe in ctx.data.probes if _classified(probe) and probe.labels]
    if probes:
        ran = True
        if len(probes) >= 5:
            count = min(len(probe.predictions) for probe in probes)
            share_limit = ctx.t("forgetting", "share")
            forgotten = 0
            for example in range(count):
                width = len(probes[-1].predictions[example])
                label = _label_index(probes[-1].labels[example], width)
                if label is None:
                    continue
                right = [_argmax(probe.predictions[example]) == label for probe in probes]
                events = sum(1 for a, b in zip(right, right[1:]) if a and not b)
                if events >= 2:
                    forgotten += 1
            share = forgotten / max(1, count)
            if share >= share_limit:
                summary = (
                    f"{_pct(share)} of the probe examples were learned and then forgotten at least twice over "
                    f"{len(probes)} evaluations."
                )
                evidence = {"series": [], "values": {"share": _wire(share), "examples": forgotten}}
                findings.append(
                    _finding(
                        ctx,
                        "forgetting",
                        "Examples are learned and forgotten",
                        summary,
                        probes[0].step,
                        probes[-1].step,
                        evidence,
                    )
                )
    drop = ctx.t("forgetting", "drop")
    for key in ctx.keys:
        if not key.lower().startswith("retain/") or findings:
            continue
        curve = ctx.curve(key)
        if curve is None or len(curve) < 4:
            continue
        ran = True
        steps, values = _evals(curve)
        start = values[0]
        margin = drop * max(abs(start), 1e-12)
        if curve.goal == "max":
            flags = [ctx.after_grace(step) and value < start - margin for step, value in zip(steps, values)]
        else:
            flags = [ctx.after_grace(step) and value > start + margin for step, value in zip(steps, values)]
        episodes = _episodes(flags, flags, 3, 2)
        if episodes:
            lo, hi, active = _ends(steps, episodes[-1])
            summary = (
                f"{key} fell from {_fmt(start)} at the start to {_fmt(values[-1])} at step {_steps(steps[-1])}: the "
                "model is losing a skill it had."
            )
            evidence = {"series": [key], "values": {key: _wire(values[-1]), "start": _wire(start)}}
            findings.append(_finding(ctx, "forgetting", f"{key} is dropping", summary, lo, hi, evidence, active=active))
    if not ran:
        return None
    return findings[:1]


# --- 24 to 30: mixed precision, the system, landscapes and the run itself --------------------------------------------


def _loss_scale_collapse(ctx: _Context) -> Optional[List[Finding]]:
    scale = ctx.curve("opt/loss_scale")
    skipped = ctx.curve("opt/skipped")
    if scale is None and skipped is None:
        return None
    if scale is not None:
        floor = ctx.t("loss_scale_collapse", "floor")
        steps, means, lows, _highs = _grid(scale)
        flags = [ctx.after_grace(step) and low <= floor for step, low in zip(steps, lows)]
        episodes = _episodes(flags, flags, 3, 3)
        if episodes:
            lo, hi, active = _ends(steps, episodes[-1])
            at = len(steps) - 1 if active else episodes[-1][1]
            summary = (
                f"The mixed-precision loss scale fell to {_fmt(lows[at])} at step {_steps(steps[at])} and stayed at "
                "its floor: nearly every step overflows."
            )
            evidence = {"series": ["opt/loss_scale"], "values": {"opt/loss_scale": _wire(lows[at])}}
            return [
                _finding(
                    ctx, "loss_scale_collapse", "The loss scale collapsed", summary, lo, hi, evidence, active=active
                )
            ]
    if skipped is not None:
        steps = _check_steps(ctx, skipped)
        if len(steps) < 3:
            return []
        limit = ctx.t("loss_scale_collapse", "skipped")
        width = max(50.0, 0.05 * ctx.span)
        shares = _window_share(skipped, steps, width)
        flags = [share == share and share > limit for share in shares]
        episodes = _episodes(flags, flags, 3, 3)
        if episodes:
            lo, hi, active = _ends(steps, episodes[-1])
            at = len(steps) - 1 if active else episodes[-1][1]
            summary = (
                f"{_pct(shares[at])} of the steps before step {_steps(steps[at])} were skipped because the gradients "
                "overflowed in mixed precision."
            )
            evidence = {"series": ["opt/skipped"], "values": {"share": _wire(shares[at])}}
            return [
                _finding(
                    ctx,
                    "loss_scale_collapse",
                    "Many steps are skipped for overflow",
                    summary,
                    lo,
                    hi,
                    evidence,
                    active=active,
                )
            ]
    return []


_GPU = re.compile(r"^system/(?:rank\d+/)?gpu\d+/(util|memory_percent)$")


def _gpu_keys(ctx: _Context, measure: str) -> List[str]:
    return [key for key in ctx.keys if _GPU.match(key) is not None and key.endswith("/" + measure)]


def _fraction(value: float) -> float:
    return value / 100.0 if value > 1.5 else value


def _dataloader_bottleneck(ctx: _Context) -> Optional[List[Finding]]:
    wait = ctx.curve("perf/data_wait_frac")
    if wait is None:
        return None
    steps = _check_steps(ctx, wait)
    if len(steps) < 3:
        return []
    width = max(50.0, 0.05 * ctx.span)
    waits = [_fraction(value) if value == value else value for value in _window_share(wait, steps, width)]
    gpus = [ctx.curve(key) for key in _gpu_keys(ctx, "util")]
    busy_limit = ctx.t("dataloader_bottleneck", "busy")
    wait_limit = ctx.t("dataloader_bottleneck", "wait")
    busy: List[Optional[float]] = []
    for step in steps:
        found = [
            value
            for curve in gpus
            if curve is not None
            for value in _window_share(curve, [step], width)
            if value == value
        ]
        busy.append(_mean(found) if found else None)
    flags = [
        w == w and w > wait_limit and (b is None or (b if b > 1.5 else 100 * b) < busy_limit)
        for w, b in zip(waits, busy)
    ]
    episodes = _episodes(flags, flags, 3, 3)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(steps) - 1 if active else episodes[-1][1]
    summary = f"Each step waited for data {_pct(waits[at])} of its time up to step {_steps(steps[at])}"
    if busy[at] is not None:
        shown = busy[at] if (busy[at] or 0) > 1.5 else 100 * (busy[at] or 0)
        summary += f", and the GPUs were busy {shown:.0f}% of the time"
    summary += "."
    evidence = {
        "series": ["perf/data_wait_frac"] + _gpu_keys(ctx, "util")[:4],
        "values": {"data_wait": _wire(waits[at]), "gpu_util": _wire(busy[at])},
    }
    return [_finding(ctx, "dataloader_bottleneck", "Training waits for data", summary, lo, hi, evidence, active=active)]


_OOM = re.compile(r"out of memory|outofmemory|\boom\b|resource exhausted|resourceexhausted", re.IGNORECASE)


def _memory_pressure(ctx: _Context) -> Optional[List[Finding]]:
    keys = _gpu_keys(ctx, "memory_percent")
    failures = [
        event
        for event in ctx.data.events
        if event.kind in ("exception", "custom", "note") and _OOM.search(str(event.payload)) is not None
    ]
    if not keys and not failures:
        return None
    retried = [event for event in failures if event.step is not None and event.step < ctx.last]
    if retried:
        event = retried[-1]
        summary = f"The run ran out of GPU memory at step {_steps(event.step)} and kept going" + (
            f" ({len(retried)} times)." if len(retried) > 1 else "."
        )
        evidence = {"series": keys[:4], "values": {"out_of_memory": len(retried)}, "step": event.step}
        return [
            _finding(
                ctx, "memory_pressure", "The run ran out of GPU memory", summary, retried[0].step, event.step, evidence
            )
        ]
    framework = (ctx.meta.framework or "").lower()
    if any(name in framework for name in ("tensorflow", "keras", "jax", "flax")):
        # These reserve most of the GPU's memory up front, so a full GPU says nothing about pressure.
        return []
    curves = [curve for curve in (ctx.curve(key) for key in keys) if curve is not None]
    if not curves:
        return []
    limit = ctx.t("memory_pressure", "percent")
    steps = sorted({step for curve in curves for step in _check_steps(ctx, curve)})
    if len(steps) > GRID:
        steps = steps[:: max(1, len(steps) // GRID)]
    if len(steps) < 3:
        return []
    width = max(50.0, 0.05 * ctx.span)
    highest = []
    for step in steps:
        values = [value for curve in curves for value in _window_share(curve, [step], width) if value == value]
        top = max(values) if values else math.nan
        highest.append(top if top > 1.5 else 100 * top)
    flags = [value == value and value > limit for value in highest]
    episodes = _episodes(flags, flags, 3, 3)
    if not episodes:
        return []
    lo, hi, active = _ends(steps, episodes[-1])
    at = len(steps) - 1 if active else episodes[-1][1]
    summary = f"GPU memory was {highest[at]:.1f}% full around step {_steps(steps[at])}."
    evidence = {"series": keys[:4], "values": {"memory_percent": _wire(highest[at])}}
    return [_finding(ctx, "memory_pressure", "GPU memory is nearly full", summary, lo, hi, evidence, active=active)]


_RANK = re.compile(r"^perf/rank(\d+)/(steps_per_sec|step_time)$")


def _throughput_drop(ctx: _Context) -> Optional[List[Finding]]:
    speed = ctx.curve("perf/steps_per_sec")
    inverse = False
    if speed is None:
        speed = ctx.curve("perf/step_time")
        inverse = True
    ranks = [key for key in ctx.keys if _RANK.match(key)]
    if speed is None and not ranks:
        return None
    findings: List[Finding] = []
    if speed is not None:
        steps = _check_steps(ctx, speed)
        if len(steps) >= 6:
            width = max(20.0, 0.05 * ctx.span)
            rates = _window_share(speed, steps, width)
            if inverse:
                rates = [1.0 / value if value == value and value > 0 else math.nan for value in rates]
            usable = [value for value in rates if value == value]
            typical = _median(usable) if usable else math.nan
            fall = ctx.t("throughput_drop", "fall")
            flags = [value == value and typical == typical and value < (1 - fall) * typical for value in rates]
            episodes = _episodes(flags, flags, 3, 3)
            if episodes:
                lo, hi, active = _ends(steps, episodes[-1])
                at = len(steps) - 1 if active else episodes[-1][1]
                summary = (
                    f"Training ran at {_fmt(rates[at])} steps a second around step {_steps(steps[at])}, "
                    f"{_pct(1 - rates[at] / typical)} below the run's median of {_fmt(typical)}."
                )
                evidence = {
                    "series": [speed.key],
                    "values": {"steps_per_sec": _wire(rates[at]), "median": _wire(typical)},
                }
                findings.append(
                    _finding(ctx, "throughput_drop", "Training slowed down", summary, lo, hi, evidence, active=active)
                )
    if not findings and len(ranks) >= 2:
        straggle = ctx.t("throughput_drop", "straggler")
        times: Dict[str, float] = {}
        for key in ranks:
            curve = ctx.curve(key)
            if curve is None or len(curve) < 5:
                continue
            recent = curve.mean[-max(5, len(curve) // 10) :]
            value = _median(recent)
            match = _RANK.match(key)
            if match is None or value <= 0:
                continue
            times[match.group(1)] = 1.0 / value if match.group(2) == "steps_per_sec" else value
        if len(times) >= 2:
            fastest = min(times.values())
            slowest_rank, slowest = max(times.items(), key=lambda item: item[1])
            if slowest > (1 + straggle) * fastest:
                summary = (
                    f"Rank {slowest_rank} takes {_pct(slowest / fastest - 1)} longer a step than the fastest rank: it "
                    "holds the others back."
                )
                evidence = {
                    "series": ranks[:8],
                    "values": {"slowest_rank": int(slowest_rank), "slower_by": _wire(slowest / fastest - 1)},
                }
                findings.append(
                    _finding(
                        ctx,
                        "throughput_drop",
                        f"Rank {slowest_rank} is a straggler",
                        summary,
                        None,
                        ctx.last,
                        evidence,
                        layer=f"rank{slowest_rank}",
                    )
                )
    return findings


def _edge_of_stability(ctx: _Context) -> Optional[List[Finding]]:
    sharpness = ctx.curve("landscape/sharpness")
    if sharpness is None:
        return None
    line = ctx.curve("landscape/stability_line")
    lr = ctx.curve(ctx.first_key(_LR_KEYS))
    config_lr = _number(ctx.meta.config.get("lr", ctx.meta.config.get("learning_rate")))
    margin = ctx.t("edge_of_stability", "margin")
    steps = [step for step in sharpness.step if ctx.after_grace(step)]
    flags: List[bool] = []
    lines: List[Optional[float]] = []
    for step in steps:
        bound: Optional[float] = None
        if line is not None:
            bound = line.at(step)
        elif lr is not None:
            rate = lr.at(step)
            bound = 2.0 / rate if rate else None
        elif config_lr is not None and config_lr > 0:
            bound = 2.0 / config_lr
        value = sharpness.at(step)
        lines.append(bound)
        flags.append(bound is not None and value is not None and value > margin * bound)
    if not any(line_value is not None for line_value in lines):
        return None
    episodes = _episodes(flags, flags, 3, 2)
    if not episodes:
        return []
    train = ctx.curve(ctx.train_key)
    lo, hi, active = _ends(steps, episodes[-1])
    wobble = 0.0
    if train is not None:
        inside = [value for step, value in zip(train.raw_steps, train.raw_values) if lo <= step <= hi]
        if len(inside) >= 10:
            wobble = _oscillation_score(inside)
            if wobble > -0.3:
                return []
    at = steps.index(hi)
    summary = (
        f"The sharpness ({_fmt(sharpness.at(hi))}) has stayed above the stability line 2/lr ({_fmt(lines[at])}) since "
        f"step {_steps(lo)} while the loss oscillates: training is at the edge of stability."
    )
    evidence = {
        "series": ["landscape/sharpness"],
        "values": {"sharpness": _wire(sharpness.at(hi)), "stability_line": _wire(lines[at])},
    }
    return [
        _finding(
            ctx, "edge_of_stability", "Training is at the edge of stability", summary, lo, hi, evidence, active=active
        )
    ]


def _stalled_run(ctx: _Context) -> Optional[List[Finding]]:
    meta = ctx.meta
    if meta.status == "crashed":
        summary = (
            f"Kaimei has heard nothing from this run since step {_steps(ctx.last)}: it missed five heartbeats in a "
            "row, so it was marked crashed."
        )
        evidence = {"series": [], "values": {"status": "crashed"}, "last_step": ctx.last}
        return [_finding(ctx, "stalled_run", "The run stopped reporting", summary, ctx.last, ctx.last, evidence)]
    if meta.status != "running" or meta.sync != "live" or meta.now_ms is None:
        return [] if meta.now_ms is not None else None
    if meta.last_seen_ms is None or meta.step_seen_ms is None:
        return None
    minutes = ctx.t("stalled_run", "minutes")
    alive = meta.now_ms - meta.last_seen_ms <= 150_000
    idle = (meta.now_ms - meta.step_seen_ms) / 60_000.0
    if alive and idle >= minutes and ctx.after_grace(ctx.last):
        summary = (
            f"The run still sends heartbeats, but its step has stayed at {_steps(ctx.last)} for {idle:.0f} minutes: it "
            "looks hung."
        )
        evidence = {"series": [], "values": {"minutes": _wire(idle)}, "last_step": ctx.last}
        return [_finding(ctx, "stalled_run", "The run looks hung", summary, ctx.last, ctx.last, evidence)]
    return []


def _best_stop(ctx: _Context) -> Optional[List[Finding]]:
    key = ctx.val_key
    if key is None:
        key = next((k for k in ctx.keys if _is_val(k) and goal_of(k, ctx.scalars[k].goal) in ("min", "max")), None)
    curve = ctx.curve(key)
    if curve is None or curve.goal not in ("min", "max"):
        return None
    pairs = [(step, value) for step, value in zip(curve.step, curve.mean) if ctx.after_grace(step)]
    if len(pairs) < 3:
        return []
    best_step, best = min(pairs, key=lambda pair: pair[1]) if curve.goal == "min" else max(pairs, key=lambda p: p[1])
    checkpoints = [event for event in ctx.data.events if event.kind == "checkpoint" and event.step is not None]
    nearest = None
    if checkpoints:
        nearest = min(checkpoints, key=lambda event: (abs(int(event.step or 0) - best_step), -int(event.step or 0)))
    summary = f"{curve.key} was best at step {_steps(best_step)} ({_fmt(best)})."
    evidence: Dict[str, Any] = {"series": [curve.key], "values": {curve.key: _wire(best)}, "best_step": best_step}
    title = f"Best {curve.key} at step {_steps(best_step)}"
    if nearest is not None:
        label = nearest.payload.get("label") or nearest.payload.get("id")
        summary += f" The nearest checkpoint is at step {_steps(nearest.step)}" + (f" ({label})." if label else ".")
        evidence["checkpoint_step"] = nearest.step
        if label:
            evidence["checkpoint"] = str(label)
        title += f"; nearest checkpoint at step {_steps(nearest.step)}"
    return [_finding(ctx, "best_stop", title, summary, best_step, best_step, evidence)]


_RUN: Dict[str, Callable[[_Context], Optional[List[Finding]]]] = {
    "non_finite": _non_finite,
    "divergence": _divergence,
    "loss_spike": _loss_spike,
    "overfitting": _overfitting,
    "generalization_gap": _generalization_gap,
    "not_learning": _not_learning,
    "plateau": _plateau,
    "oscillation": _oscillation,
    "lr_too_low": _lr_too_low,
    "exploding_gradients": _exploding_gradients,
    "vanishing_gradients": _vanishing_gradients,
    "clipping_saturated": _clipping_saturated,
    "update_ratio_band": _update_ratio_band,
    "frozen_parameters": _frozen_parameters,
    "dead_units": _dead_units,
    "saturated_activations": _saturated_activations,
    "weight_norm_runaway": _weight_norm_runaway,
    "attention_collapse": _attention_collapse,
    "prediction_collapse": _prediction_collapse,
    "overconfidence": _overconfidence,
    "possible_leakage": _possible_leakage,
    "mislabeled_examples": _mislabeled_examples,
    "forgetting": _forgetting,
    "loss_scale_collapse": _loss_scale_collapse,
    "dataloader_bottleneck": _dataloader_bottleneck,
    "memory_pressure": _memory_pressure,
    "throughput_drop": _throughput_drop,
    "edge_of_stability": _edge_of_stability,
    "stalled_run": _stalled_run,
    "best_stop": _best_stop,
}


def evaluate(
    data: RunData,
    sensitivity: str = "normal",
    *,
    detectors: Optional[Iterable[str]] = None,
    overrides: Optional[Mapping[str, str]] = None,
) -> Report:
    """Run the detectors (all, or those named) over what a run recorded.

    ``sensitivity`` is ``low``, ``normal`` or ``high`` for every detector; ``overrides`` sets another for any one.
    A detector that fails is reported in ``errors`` and never stops the others.
    """
    ctx = _Context(data, sensitivity, overrides or {})
    wanted: Set[str] = set(DETECTORS if detectors is None else detectors)
    report = Report()
    for name in DETECTORS:
        if name not in wanted:
            continue
        try:
            found = _RUN[name](ctx)
        except Exception as exc:  # noqa: BLE001 - one detector must never stop the others, or training
            report.errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        if found is None:
            continue
        report.checked.append(name)
        report.findings.extend(found)
    return report
