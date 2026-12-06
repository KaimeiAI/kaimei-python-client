"""Inside the network while it trains: what every capture engine shares.

An engine (PyTorch, Keras, JAX, trees and scikit-learn) measures each tensor on a capture step. This module decides
*when* (:class:`Schedule`: every 10 steps for the first 500, then every 50; the :class:`Governor` doubles both when
captures cost more than ``overhead`` of step time), *which tensors* (``layers=`` globs, at most ``max_tensors``), and
*how results reach the run*: an engine hands the run a function, and the run's journal thread calls it to read the
numbers off the device, so the training thread never waits for a transfer.

Measures by ``detail=`` level (contract §1 names; matrix columns are parameter names, or module names for
activations, ``<module>/head<h>`` for attention):

========== ===========================================================================================================
standard   ``layers/grad_norm``, ``weight_norm``, ``update_ratio`` (size of the step over size of the weights),
           ``grad_zero_frac`` and ``nonfinite`` (non-finite gradient and weight values); trees: ``tree/*`` and
           ``layers/tree_gain`` by feature; scikit-learn: ``layers/coef_norm``
full       adds ``dist/grad|weight|update/<tensor>`` (9 quantiles each capture from at most 65,536 sampled values,
           64-bin histograms every 10th capture), activations per module (``act_mean``, ``act_std``,
           ``act_zero_frac``, ``act_sat_frac`` for tanh and sigmoid, ``act_max``, ``dist/act/<module>``),
           ``attn_entropy``, optimizer state (``adam_m_norm``, ``adam_v_norm``, ``eff_lr``), AMP loss scale and
           skipped steps, and batch-norm drift (``bn_mean_drift``, ``bn_var_drift``)
max        adds per-example losses (``train/example_loss`` as a distribution, the hardest examples as a
           ``hardest_examples`` event) and the gradient noise scale (``landscape/noise_scale``); the governor is off
========== ===========================================================================================================
"""

from __future__ import annotations

import fnmatch
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .._util import log, warn_once

LEVELS = {"metrics": 0, "standard": 1, "full": 2, "max": 3}
#: The tensors one capture covers at most, unless ``max_tensors=`` raises it.
MAX_TENSORS = 2000
#: Values sampled per tensor for quantiles (the minimum and maximum stay exact).
SAMPLE = 65_536
#: A histogram every this many captures; quantiles every capture.
HIST_EVERY = 10
#: The overhead budget: share of step time captures may cost before the governor slows them.
OVERHEAD = 0.03
EARLY_EVERY = 10
EARLY_UNTIL = 500
EVERY = 50

#: Every matrix measure an engine may write (``layers/<measure>``).
MEASURES = (
    "grad_norm",
    "weight_norm",
    "update_ratio",
    "grad_zero_frac",
    "nonfinite",
    "act_mean",
    "act_std",
    "act_zero_frac",
    "act_sat_frac",
    "act_max",
    "attn_entropy",
    "adam_m_norm",
    "adam_v_norm",
    "eff_lr",
    "bn_mean_drift",
    "bn_var_drift",
    "coef_norm",
    "tree_gain",
)

Row = Tuple[str, List[str], int, int, List[float]]
Dist = Tuple[str, int, int, List[float], Optional[Tuple[List[float], List[int]]]]
Scalar = Tuple[str, int, int, float]


def level(detail: Optional[str]) -> int:
    """``detail=`` as a number: metrics 0, standard 1, full 2, max 3 (None reads as standard)."""
    if detail is None:
        return 1
    if detail not in LEVELS:
        raise ValueError(f"detail is one of {', '.join(LEVELS)}, not {detail!r}.")
    return LEVELS[detail]


class Schedule:
    """Which steps are captured: the first update, then every ``early_every`` steps up to ``early_until``, then every
    ``every`` steps. ``slow_down()`` doubles both intervals (the governor's lever). Steps are counted from 1: the
    update a step's optimizer call makes."""

    def __init__(
        self,
        every: Optional[int] = None,
        early_every: Optional[int] = None,
        early_until: int = EARLY_UNTIL,
        first: bool = True,
    ) -> None:
        self.every = max(1, int(every or EVERY))
        self.early_every = max(1, int(early_every or min(EARLY_EVERY, self.every)))
        self.early_until = max(0, int(early_until))
        self.first = first
        self.factor = 1

    def interval(self, n: int) -> int:
        """The spacing of captures around step ``n``."""
        base = self.early_every if n <= self.early_until else self.every
        return base * self.factor

    def due(self, n: int) -> bool:
        if n < 1:
            return False
        if n == 1 and self.first:
            return True
        return n % self.interval(n) == 0

    def slow_down(self) -> None:
        self.factor *= 2

    def speed_up(self) -> None:
        self.factor = max(1, self.factor // 2)


class Governor:
    """Keeps captures under ``budget`` of step time. It learns the step time from steps that captured nothing, and
    after each capture compares that capture's cost, spread over the steps until the next one, with it. Past the
    budget it doubles the schedule's intervals, and under a quarter of it halves them again (down to the schedule's
    own), saying so each time (a ``governor`` event). Off at ``detail="max"``."""

    def __init__(self, schedule: Schedule, budget: float = OVERHEAD, enabled: bool = True) -> None:
        self.schedule = schedule
        self.budget = float(budget)
        self.enabled = enabled and budget > 0
        self.step_time: Optional[float] = None
        self.samples = 0
        self.capture_time: Optional[float] = None
        self.total_capture = 0.0
        self.captures = 0
        self.last_share: Optional[float] = None
        #: What the last capture asked for when the ranks of sharded parameters decide together (see ``act``).
        self.vote: Optional[str] = None
        self._at = 0

    def step(self, seconds: float) -> None:
        """A step that captured nothing took ``seconds`` (from one optimizer step to the next)."""
        if seconds <= 0:
            return
        self.samples += 1
        self.step_time = seconds if self.step_time is None else 0.8 * self.step_time + 0.2 * seconds

    def captured(self, seconds: float, n: int, act: bool = True) -> Optional[Dict[str, Any]]:
        """A capture at step ``n`` cost ``seconds``. Returns the governor event's payload when it changed the
        schedule's pace. With ``act=False`` (the ranks of sharded parameters, whose schedules must stay one) it only
        notes what it would do, as :attr:`vote`, for the ranks to decide together (:meth:`decide`)."""
        self.captures += 1
        self.total_capture += seconds
        if self.captures == 1:
            # The first capture pays once for what every later one reuses (a GPU loads each kernel on its first use;
            # hooks and copies are set up), so it says nothing about the cost from then on. Counted, it made a CUDA
            # run's governor slow capture 640-fold for good: seconds once, against milliseconds after.
            return None
        self.capture_time = seconds if self.capture_time is None else 0.7 * self.capture_time + 0.3 * seconds
        if self.step_time is None or self.samples < 5:
            return None
        interval = self.schedule.interval(n)
        share = self.capture_time / (interval * self.step_time)
        self.last_share = share
        self._at = n
        if not self.enabled:
            return None
        if share > self.budget:
            wanted: Optional[str] = "slow"
        elif share < self.budget / 4 and self.schedule.factor > 1:
            # Far under the budget: the steps got slower, or the schedule's own interval grew (every 10 steps up to
            # step 500, every 50 after, so a factor set early leaves captures 5 times sparser than the budget
            # allows). Halving keeps the share under half the budget, so it never swings back.
            wanted = "fast"
        else:
            wanted = None
        if not act:
            self.vote = wanted
            return None
        return self.decide(wanted)

    def take_vote(self) -> Optional[str]:
        """The last capture's vote (``"slow"``, ``"fast"`` or None), handed over once."""
        vote, self.vote = self.vote, None
        return vote

    def decide(self, wanted: Optional[str]) -> Optional[Dict[str, Any]]:
        """Slow down (``"slow"``) or speed up (``"fast"``), with the governor event's payload; None for no change."""
        before = self.schedule.interval(self._at)
        if wanted == "slow":
            self.schedule.slow_down()
        elif wanted == "fast" and self.schedule.factor > 1:
            self.schedule.speed_up()
        else:
            return None
        share = self.last_share
        return {
            "overhead": None if share is None else round(share, 5),
            "budget": self.budget,
            "interval_before": before,
            "interval": self.schedule.interval(self._at),
            "every": self.schedule.every * self.schedule.factor,
            "capture_seconds": None if self.capture_time is None else round(self.capture_time, 6),
            "step_seconds": None if self.step_time is None else round(self.step_time, 6),
        }

    def share(self) -> Optional[float]:
        """Capture time as a share of training time so far (an estimate: captures over all steps)."""
        return self.last_share


def matches(name: str, patterns: Optional[Sequence[str]]) -> bool:
    """Whether a tensor or module name is selected by ``layers=`` globs: a pattern matches the name, or a module the
    name sits in (``encoder.*`` and ``encoder`` both select ``encoder.0.weight``)."""
    if not patterns:
        return True
    for pattern in patterns:
        if fnmatch.fnmatchcase(name, pattern) or name.startswith(pattern.rstrip(".") + "."):
            return True
        parts = name.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            if fnmatch.fnmatchcase(".".join(parts[:cut]), pattern):
                return True
    return False


def patterns_of(layers: Union[None, str, Sequence[str]]) -> Optional[List[str]]:
    if layers is None:
        return None
    if isinstance(layers, str):
        return [layers]
    return [str(item) for item in layers]


def select(names: Sequence[str], layers: Union[None, str, Sequence[str]] = None, limit: int = MAX_TENSORS) -> List[int]:
    """Indexes of the names ``layers=`` selects, at most ``limit`` of them, spread evenly over the model so every depth
    stays in view (and said once when some are left out)."""
    patterns = patterns_of(layers)
    chosen = [i for i, name in enumerate(names) if matches(name, patterns)]
    if limit and len(chosen) > limit:
        warn_once(
            f"max-tensors:{len(chosen)}:{limit}",
            "Kaimei: %d tensors match; captures cover %d of them, spread over the model (raise max_tensors= or narrow "
            "layers= to choose).",
            len(chosen),
            limit,
        )
        step = len(chosen) / float(limit)
        chosen = [chosen[int(i * step)] for i in range(limit)]
    return chosen


def summarise_quantiles(values: Sequence[float]) -> List[float]:
    """The contract's 9 quantiles of plain numbers (for engines with few values, such as tree leaves)."""
    from .._values import distribution

    quantiles, _hist = distribution(list(values), hist=False)
    return quantiles


class Engines:
    """The capture engines open in this process, by run (so an adapter can ask whether a model is watched)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_run: "weakref.WeakKeyDictionary[Any, List[Any]]" = weakref.WeakKeyDictionary()

    def add(self, run: Any, engine: Any) -> None:
        with self._lock:
            self._by_run.setdefault(run, []).append(engine)

    def of(self, run: Any) -> List[Any]:
        with self._lock:
            return list(self._by_run.get(run, []))

    def remove(self, run: Any, engine: Any) -> None:
        with self._lock:
            engines = self._by_run.get(run)
            if engines and engine in engines:
                engines.remove(engine)


ENGINES = Engines()


def start(
    run: Any,
    model: Any,
    optimizer: Any = None,
    *,
    detail: Optional[str] = None,
    layers: Union[None, str, Sequence[str]] = None,
    **options: Any,
) -> Optional[Any]:
    """Start the engine for ``model``'s framework on ``run`` (``run.watch`` calls this). None when the level is
    ``metrics``, the model's framework has no engine, or the model is already watched."""
    chosen = detail if detail is not None else getattr(run, "detail", None)
    if level(chosen) < 1:
        return None
    for existing in ENGINES.of(run):
        if getattr(existing, "model", None) is model and model is not None:
            if optimizer is not None and hasattr(existing, "add_optimizer"):
                existing.add_optimizer(optimizer)
            if hasattr(existing, "watched_again"):
                existing.watched_again()
            return existing
    kind = _framework(model)
    engine: Any = None
    try:
        if kind == "keras":
            from .internals_keras import instrument

            engine = instrument(model, run=run, detail=chosen, layers=layers, **options)
        elif kind == "torch":
            from .internals_torch import TorchEngine

            engine = TorchEngine(run, model, optimizer, detail=chosen, layers=layers, **options)
        elif kind == "sklearn":
            from .trees import SklearnEngine

            engine = SklearnEngine(run, model, detail=chosen, layers=layers, **options)
    except Exception as exc:  # noqa: BLE001 - internals are a nicety; training goes on without them
        warn_once(f"engine:{kind}", "Kaimei: per-layer capture couldn't start for this %s model: %s", kind, exc)
        log.debug("Kaimei: engine start failed", exc_info=True)
        return None
    if engine is not None and engine not in ENGINES.of(run):
        ENGINES.add(run, engine)
    return engine


def _framework(model: Any) -> Optional[str]:
    module = type(model).__module__.split(".", 1)[0]
    if module in ("keras", "tf_keras") or (module == "tensorflow" and hasattr(model, "train_step")):
        return "keras"
    try:
        import sys

        if "keras" in sys.modules:
            keras = sys.modules["keras"]
            base = getattr(keras, "Model", None)
            if base is not None and isinstance(model, base):
                return "keras"
    except Exception:  # noqa: BLE001
        pass
    if hasattr(model, "named_parameters") and hasattr(model, "register_forward_hook"):
        return "torch"
    if module == "sklearn" or hasattr(model, "coef_") or hasattr(model, "coefs_"):
        return "sklearn"
    return None


def stop_all(run: Any) -> None:
    """Close every engine of ``run`` (its hooks come off; called when the run finishes)."""
    for engine in ENGINES.of(run):
        try:
            engine.close()
        except Exception:  # noqa: BLE001
            log.debug("Kaimei: closing an engine failed", exc_info=True)
        ENGINES.remove(run, engine)


def emit(run: Any, resolve: Callable[[], Dict[str, list]]) -> None:
    """Hand the run one capture: ``resolve()`` runs on the journal thread and returns ``matrices`` (rows of ``(key,
    layers, step, time, values)``), ``dists`` (``(key, step, time, quantiles, hist)``), ``scalars`` (``(key, step,
    time, value)``) and ``events`` (contract event bodies)."""
    capture = getattr(run, "_capture", None)
    if capture is not None:
        capture(resolve)


def now_ms() -> int:
    return int(time.time() * 1000)


__all__ = [
    "ENGINES",
    "EVERY",
    "Governor",
    "HIST_EVERY",
    "LEVELS",
    "MAX_TENSORS",
    "MEASURES",
    "OVERHEAD",
    "SAMPLE",
    "Schedule",
    "emit",
    "level",
    "matches",
    "select",
    "start",
    "stop_all",
]
