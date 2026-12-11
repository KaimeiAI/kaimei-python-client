"""``run.landscape(...)``: landscapes computed now, on a schedule during training, or when the run ends.

Grids, lines and Hessian spectra become the run's landscapes (contract §7): they are written to the run's journal
like everything else, so a live run uploads them at once (with the uploader's retries), and an ``after`` or
``offline`` run sends them with the rest at the end or with ``kaimei sync``. Sharpness, the noise scale and step
probes become ``landscape/*`` series. Every computation also records a ``custom`` event named ``landscape`` with the
seconds it took.

Schedules: ``every=<steps>`` counts the updates of the model's optimizer (PyTorch); ``every="epoch"`` follows the
run's epoch events (any framework: ``run.log(..., epoch=)`` and every adapter record them); ``at="end"`` computes when
the run finishes. A trajectory plane collects its snapshots meanwhile: every ``every`` updates (or epochs), or by
default every 10 updates at first, the interval doubling each time the 40 kept snapshots are thinned. Snapshots are
written off the training thread (:mod:`.collector`). The default schedule also stays under the overhead budget
(:data:`~kaimei.train.capture.internals.OVERHEAD` of step time): it doubles its interval when copying the weights
costs the training thread more, and when the writer is still busy with the last snapshot, whose next one waits for
it at the following updates rather than holding training up. ``every=<steps>`` keeps its steps, waiting if it must.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .._util import log, warn_once
from ..capture.internals import OVERHEAD
from .collector import Collector
from .data import EvalSet, fixed_batches
from .methods import (
    STEP_MULTIPLES,
    compute,
    noise_scale,
    probe_key,
    step_probe,
    top_eigenvalues,
    zoom_levels,
)
from .models import Model, TorchModel, as_model
from .snapshots import Snapshots

UPLOADED = ("pca-plane", "random-plane", "line", "hessian")
SERIES = ("sharpness", "noise-scale", "step-probe")
KINDS = UPLOADED + SERIES
ALIASES = {"trajectory": "pca-plane", "pca": "pca-plane", "random": "random-plane", "plane": "random-plane", "noise": "noise-scale"}
#: The adaptive trajectory starts with a snapshot every this many updates.
SNAPSHOT_EVERY = 10


def _optimizer_lr(optimizer: Any) -> Optional[float]:
    try:
        lr = optimizer.param_groups[0]["lr"]
        return float(lr)
    except Exception:  # noqa: BLE001
        return None


class Job:
    """One ``run.landscape(...)`` request."""

    def __init__(self, scheduler: "Scheduler", kind: str, every: Union[None, int, str], at: Optional[str], options: Dict[str, Any]) -> None:
        self.scheduler = scheduler
        self.kind = kind
        self.every = every
        self.at = at
        self.options = dict(options)
        self.run = scheduler.run
        raw_model = self.options.pop("model", None)
        if raw_model is None:
            raw_model = scheduler.watched_model()
        if raw_model is None:
            raise ValueError("run.landscape needs model= (or a model given to run.watch first).")
        self.raw_model = raw_model
        self.model: Model = as_model(
            raw_model,
            loss=self.options.pop("loss", None),
            layers=self.options.pop("layers", None),
            jac=self.options.pop("jac", None),
            hessp=self.options.pop("hessp", None),
            batchnorm=self.options.pop("batchnorm", "batch"),
        )
        learn = getattr(self.model, "learn", None)
        if callable(learn):
            learn(job.model for job in scheduler.jobs)  # which batch-norm layers the run's other jobs saw frozen
        if kind in ("pca-plane", "random-plane"):
            zoom_levels(self.options.get("levels"), kind)  # a wrong levels= is heard of now, not when the run ends
        data = self.options.pop("data", None)
        self.seed = int(self.options.pop("seed", 0))
        batches = int(self.options.pop("batches", 4))
        batch_size = self.options.pop("batch_size", None)
        if data is None and type(self.model).__name__ == "VectorModel":
            self.data: Optional[EvalSet] = EvalSet([None], self.seed, "none")
        elif data is None:
            raise ValueError("run.landscape needs data=: the evaluation data its fixed batches are chosen from.")
        else:
            self.data = fixed_batches(data, batches=batches, batch_size=batch_size, seed=self.seed)
        self.optimizer = self.options.pop("optimizer", None) or scheduler.optimizer_for(self.model)
        self.lr = self.options.pop("lr", None)
        self.trace = bool(self.options.pop("trace", False))
        self.iterations = int(self.options.get("iterations", 20 if kind == "sharpness" else 30))
        self.count = 0
        self.before: Any = None
        self.snapshots: Optional[Snapshots] = None
        self.collector: Optional[Collector] = None
        self.snap_every: Optional[int] = None
        self.snap_count = 0
        #: The default schedule's snapshots are governed (see the module's docstring); ``every=`` ones are not.
        self.governed = False
        #: A snapshot fell due while the writer was busy: it is taken at the first update the writer is free at.
        self.due = False
        self.snap_cost: Optional[float] = None
        self._pace = threading.Lock()
        self.start_vector: Any = None
        self.start_step: Optional[int] = None
        if kind == "pca-plane":
            self._start_trajectory()
        if kind == "line":
            self._resolve_start()

    # --- trajectory snapshots ------------------------------------------------------------------------------------------

    def _start_trajectory(self) -> None:
        folder = Path(self.run.dir) / "landscape" / f"trajectory-{len(self.scheduler.jobs)}"
        dtype = str(self.options.pop("snapshot_dtype", "float16"))
        limit = int(self.options.pop("snapshots", 40))
        self.snapshots = Snapshots(folder, self.model.names, self.model.shapes(), limit=limit, dtype=dtype)
        self.collector = Collector(self.snapshots, self.model, self._slow_down)
        if isinstance(self.every, int):
            self.snap_every = self.every
        elif self.every is None and isinstance(self.model, TorchModel):
            self.snap_every = SNAPSHOT_EVERY
            self.governed = True
        self.snapshot(self.scheduler.step_now())

    def _slow_down(self) -> None:
        """Double the interval of the snapshots (after thinning, or to stay under the overhead budget)."""
        with self._pace:
            if self.snap_every is not None:
                self.snap_every *= 2

    def snapshot(self, step: int, wait: bool = True) -> bool:
        """Take a snapshot at ``step``; False when the writer is busy and ``wait`` is False (nothing was taken)."""
        if self.collector is None:
            return True
        began = time.perf_counter()
        if not self.collector.take(step, wait):
            return False
        self.snap_count += 1
        if self.snap_count > 1:  # the first pays once for what later ones reuse (pinned memory, kernels)
            seconds = time.perf_counter() - began
            self.snap_cost = seconds if self.snap_cost is None else 0.7 * self.snap_cost + 0.3 * seconds
        return True

    def snapshot_due(self, step: int, step_time: Optional[float]) -> None:
        """The optimizer made an update with a snapshot due (``self.due``): take it, or, for the default schedule,
        leave it due while the writer is busy, slowing down once; and slow down when copying costs over the budget."""
        if not self.governed:
            self.snapshot(step)
            self.due = False
            return
        assert self.collector is not None
        if self.collector.busy:
            if not self.due:
                self._slow_down()
            self.due = True
            return
        self.due = False
        self.snapshot(step, wait=False)
        every = self.snap_every
        if self.snap_cost is not None and step_time and every and self.snap_cost > OVERHEAD * every * step_time:
            self._slow_down()

    # --- lines ------------------------------------------------------------------------------------------------------------

    def _resolve_start(self) -> None:
        start = self.options.pop("start", "init")
        self.start_vector, self.start_step = self._point(start)
        self.end = self.options.pop("end", "current")

    def _point(self, which: Any) -> Any:
        """``"init"``/``"current"`` (the weights now), a list of arrays, a state dict, or a file (``torch.save``d state
        dict, or ``.npz``) as a vector, with its step when known."""
        model = self.model
        if which in ("init", "current", None):
            return model.get(), self.scheduler.step_now()
        if isinstance(which, (list, tuple)):
            return model.from_numpy([_as_numpy(a) for a in which]), None
        state = which
        if isinstance(which, (str, Path)):
            state = _load_state(Path(which))
        if isinstance(state, dict):
            names = list(model.names)
            missing = [n for n in names if n not in state]
            if missing:
                raise ValueError(f"the point has no values for {', '.join(missing[:3])}{'…' if len(missing) > 3 else ''}.")
            return model.from_numpy([_as_numpy(state[n]) for n in names]), None
        raise TypeError(f"a line's end is 'init', 'current', a state dict, a file or a list of arrays, not {type(which).__name__}.")

    # --- running ----------------------------------------------------------------------------------------------------

    def run_now(self, step: int) -> Any:
        """Compute this job at ``step``: upload a landscape body, or log ``landscape/*`` series."""
        began = time.perf_counter()
        kind = self.kind
        model, data = self.model, self.data
        assert data is not None
        lr = self.lr if self.lr is not None else (_optimizer_lr(self.optimizer) if self.optimizer is not None else None)
        result: Any
        if kind in UPLOADED:
            extra: Dict[str, Any] = {}
            if kind == "pca-plane":
                if self.collector is not None:
                    self.collector.flush()
                extra["snapshots"] = self.snapshots
            if kind == "line":
                end_vector, end_step = self._point(self.end)
                extra.update(start=self.start_vector, end=end_vector, from_step=self.start_step, to_step=end_step if end_step is not None else step)
                extra["other_run"] = self.options.get("other_run")
            options = {k: v for k, v in self.options.items() if k not in ("other_run",)}
            body = compute(kind, model, data, center_step=step, lr=lr, seed=self.seed, **extra, **options)
            self.run._append(("L", body))
            result = body
            value: Any = body["compute_seconds"]
        elif kind == "sharpness":
            with model.evaluating():
                top = top_eigenvalues(model, data, k=1, iterations=self.iterations, seed=self.seed + self.count)[0]
                values = {"landscape/sharpness": top}
                if lr:
                    values["landscape/stability_line"] = 2.0 / lr
                if self.trace:
                    from .methods import hutchinson

                    values["landscape/hessian_trace"] = hutchinson(model, data, samples=int(self.options.get("trace_samples", 10)), seed=self.seed)
            self.run._log_internal(values, step=step, gate=False)
            result = values
            value = top
        elif kind == "noise-scale":
            found = noise_scale(model, data)
            self.run._log_internal({"landscape/noise_scale": found["noise_scale"]}, step=step, gate=False)
            result = found
            value = found["noise_scale"]
        else:
            raise ValueError("a step probe runs from the optimizer's step (every=<steps>), not on its own.")
        self.count += 1
        self._said(step, began, value)
        return result

    def probe(self, step: int, before: Any) -> Dict[str, float]:
        began = time.perf_counter()
        model, data = self.model, self.data
        assert data is not None
        after = model.get()
        update = model.combine([(1.0, after), (-1.0, before)])
        multiples = tuple(self.options.get("multiples", STEP_MULTIPLES))
        losses = step_probe(model, before, update, data.batches[0], multiples)
        values = {probe_key(k): v for k, v in losses.items()}
        self.run._log_internal(values, step=step, gate=False)
        self.count += 1
        self._said(step, began, losses.get(1.0))
        return values

    def _said(self, step: int, began: float, value: Any) -> None:
        seconds = round(time.perf_counter() - began, 4)
        payload = {"name": "landscape", "landscape": self.kind, "compute_seconds": seconds}
        if isinstance(value, (int, float)):
            payload["value"] = value
        self.run.event("custom", step=step, **payload)


class Scheduler:
    """The landscape jobs of one run, and the hooks that run them."""

    def __init__(self, run: Any) -> None:
        self.run = run
        self.jobs: List[Job] = []
        self._handles: List[Any] = []
        self._lock = threading.RLock()
        self._counts: Dict[int, int] = {}
        self._pending_step: Optional[int] = None
        self._busy = False
        #: Seconds from one optimizer step's end (its hooks done) to the next's: the training time of an update.
        self._step_time: Optional[float] = None
        self._last_post: Optional[float] = None

    # --- what the run knows --------------------------------------------------------------------------------------------

    def watched_model(self) -> Any:
        models = getattr(self.run, "_models", None) or []
        return models[-1][0] if models else None

    def optimizer_for(self, model: Model) -> Any:
        from ..capture.internals import ENGINES

        for engine in ENGINES.of(self.run):
            primary = getattr(engine, "_primary", None)
            optimizer = primary() if callable(primary) else None
            if optimizer is not None:
                return optimizer
        for _model, optimizer in getattr(self.run, "_models", []) or []:
            if optimizer is not None:
                return optimizer
        return None

    def step_now(self) -> int:
        return int(self.run.step)

    # --- adding --------------------------------------------------------------------------------------------------------

    def add(self, kind: str, every: Union[None, int, str], at: Optional[str], options: Dict[str, Any]) -> Any:
        kind = ALIASES.get(kind, kind)
        if kind not in KINDS:
            raise ValueError(f"no landscape kind {kind!r}; the kinds are {', '.join(KINDS)} (and 'trajectory').")
        if at not in (None, "end"):
            raise ValueError('at is None or "end".')
        if every is not None and every != "epoch" and not (isinstance(every, int) and every > 0):
            raise ValueError('every is a number of steps, "epoch", or None.')
        if kind == "step-probe" and not isinstance(every, int):
            raise ValueError("a step probe needs every=<steps>: it measures the update the optimizer just made.")
        if kind == "pca-plane" and at is None and every is None:
            at = "end"
        job = Job(self, kind, every, at, options)
        with self._lock:
            self.jobs.append(job)
        if kind == "pca-plane" and job.snap_every is not None or isinstance(every, int):
            self._hook_steps(job)
        elif every is not None or at is not None:
            # A job computed later follows its optimizer's steps too, to know which batch-norm layers are frozen in
            # training when it is computed in another mode (see TorchModel.remember).
            try:
                self._hook_steps(job)
            except Exception:  # noqa: BLE001 - a PyTorch without optimizer hooks: the job goes by the model's mode
                log.debug("Kaimei: no optimizer hooks for a landscape job", exc_info=True)
        if every is None and at is None:
            return job.run_now(self.step_now())
        return job

    def _hook_steps(self, job: Job) -> None:
        if not isinstance(job.model, TorchModel) or self._handles:
            return
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )

        self._handles.append(register_optimizer_step_pre_hook(self._pre))
        self._handles.append(register_optimizer_step_post_hook(self._post))

    # --- the hooks ------------------------------------------------------------------------------------------------------

    def _owns(self, job: Job, optimizer: Any) -> bool:
        if job.optimizer is not None:
            return optimizer is job.optimizer
        params = getattr(job.model, "params", None) or []
        ids = {id(p) for p in params}
        if any(id(p) in ids for group in optimizer.param_groups for p in group["params"]):
            job.optimizer = optimizer
            return True
        return False

    def _pre(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        if self._busy:
            return
        try:
            run = self.run
            self._pending_step = int(run.step) + 1 if getattr(run, "_driver", None) is not None else int(run.step)
            for job in list(self.jobs):
                if job.kind == "step-probe" and isinstance(job.every, int) and self._owns(job, optimizer):
                    n = self._counts.get(id(job), 0) + 1
                    job.before = job.model.get() if n % job.every == 0 else None
        except Exception:  # noqa: BLE001
            log.debug("Kaimei: landscape pre-step hook failed", exc_info=True)

    def _post(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        if self._busy or getattr(self.run, "finished", False):
            return
        began = time.perf_counter()
        if self._last_post is not None:
            seconds = began - self._last_post
            self._step_time = seconds if self._step_time is None else 0.8 * self._step_time + 0.2 * seconds
        try:
            self._post_jobs(optimizer)
        finally:
            self._last_post = time.perf_counter()

    def _post_jobs(self, optimizer: Any) -> None:
        step = self._pending_step if self._pending_step is not None else self.step_now()
        for job in list(self.jobs):
            try:
                if not self._owns(job, optimizer):
                    continue
                remember = getattr(job.model, "remember", None)
                if callable(remember):
                    # At its optimizer's step the model is as it trains: which batch-norm layers are frozen is noted
                    # for a landscape computed when the model is in another mode (an epoch's end, the run's).
                    remember()
                n = self._counts.get(id(job), 0) + 1
                self._counts[id(job)] = n
                if job.kind == "pca-plane":
                    if job.due or (job.snap_every and n % job.snap_every == 0):
                        job.snapshot_due(step, self._step_time)
                    continue
                if not isinstance(job.every, int) or n % job.every != 0:
                    continue
                self._busy = True
                if job.kind == "step-probe":
                    if job.before is not None:
                        job.probe(step, job.before)
                        job.before = None
                else:
                    job.run_now(step)
            except Exception as exc:  # noqa: BLE001 - a landscape must never stop training
                warn_once(f"landscape:{job.kind}", "Kaimei: a %s landscape failed: %s", job.kind, exc)
                log.debug("Kaimei: landscape failed", exc_info=True)
            finally:
                self._busy = False

    def on_epoch(self, step: int) -> None:
        if self._busy:
            return
        for job in list(self.jobs):
            if job.every != "epoch" and not (job.kind == "pca-plane" and job.snap_every is None):
                continue
            try:
                self._busy = True
                if job.kind == "pca-plane":
                    job.snapshot(step)
                elif job.at != "end" and job.kind != "step-probe":
                    job.run_now(step)
            except Exception as exc:  # noqa: BLE001
                warn_once(f"landscape:{job.kind}", "Kaimei: a %s landscape failed: %s", job.kind, exc)
                log.debug("Kaimei: landscape failed", exc_info=True)
            finally:
                self._busy = False

    def at_end(self) -> None:
        """At ``finish()``: compute what was asked for ``at="end"``, then take the hooks off."""
        self.close()
        step = self.step_now()
        for job in list(self.jobs):
            if job.at != "end":
                continue
            try:
                job.run_now(step)
            except Exception as exc:  # noqa: BLE001
                log.warning("Kaimei: the %s landscape at the end of run %s failed: %s", job.kind, self.run.id, exc)
                log.debug("Kaimei: landscape failed", exc_info=True)

    def close(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        for job in list(self.jobs):
            if job.collector is not None:
                job.collector.close()


def landscape(run: Any, kind: str, *, every: Union[None, int, str] = None, at: Optional[str] = None, **options: Any) -> Any:
    """``run.landscape``: see :meth:`kaimei.train.Run.landscape`."""
    scheduler = getattr(run, "_landscapes", None)
    if scheduler is None:
        scheduler = run._landscapes = Scheduler(run)
    return scheduler.add(kind, every, at, options)


def _as_numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    import numpy as np

    return np.asarray(value)


def _load_state(path: Path) -> Dict[str, Any]:
    """A checkpoint file's parameters by name: ``torch.save``d state dicts (or dicts holding one under ``model``,
    ``state_dict`` or ``model_state_dict``), ``.npz`` and ``.safetensors``."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        import numpy as np

        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    if suffix == ".safetensors":
        from safetensors.numpy import load_file

        return dict(load_file(str(path)))
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("model", "state_dict", "model_state_dict", "params"):
            inner = state.get(key)
            if isinstance(inner, dict) and inner and all(hasattr(v, "shape") for v in inner.values()):
                return dict(inner)
    if not isinstance(state, dict):
        raise ValueError(f"{path} holds no state dict.")
    return dict(state)


__all__ = ["ALIASES", "KINDS", "Job", "Scheduler", "landscape"]
