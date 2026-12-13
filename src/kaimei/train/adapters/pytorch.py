"""PyTorch, plain loops: steps, loss, learning rate, gradient clipping and the AMP loss scale, with no code.

- A global optimizer step post-hook (``torch.optim.optimizer.register_optimizer_step_post_hook``) moves the run's
  step after each step of the first optimizer seen, so the step counts the updates done, and logs ``opt/lr``
  (``opt/lr/group<i>`` with several groups) when it changes and every 50 steps, ``opt/momentum``, and
  ``perf/steps_per_sec`` every 10 steps. What describes the update that made step ``k`` is logged at ``k``, as the
  Hugging Face trainer does, so it lines up with what the loop logs after ``optimizer.step()``.
- ``Tensor.backward`` is wrapped: a backward call on a one-value tensor keeps a detached reference to it (at most
  ``MAX_LOSSES`` between two optimizer steps), and at the step the mean of those losses is logged as ``train/loss``
  (``train/loss/opt<k>`` for a second optimizer). Nothing is read on the training thread; the journal thread reads the
  values. When your code logs ``train/loss`` itself, this stands down. From the first optimizer step on, the optimizer
  moves the step, not ``run.log`` (a loop that updates its weights itself, with no ``torch.optim`` step, keeps
  ``run.log``'s steps).
- ``torch.nn.utils.clip_grad_norm_`` logs ``opt/grad_norm`` and ``opt/clipped``; ``GradScaler`` logs
  ``opt/loss_scale`` and ``opt/skipped``. With a GradScaler, ``train/loss`` is the loss before scaling, and a
  non-finite norm of gradients it has just unscaled (its overflow, a skipped step) is left out of ``opt/grad_norm``.
- A global optimizer pre-step hook starts per-layer capture (``detail="standard"`` and up) for an optimizer no
  watched model covers, with the module that owns its parameters (see ``capture.internals_torch``).

A plain loop stops on request by checking ``run.stop_requested``. Inside Lightning, the Hugging Face trainer or
Keras, those adapters drive the step and this one stays quiet.
"""

from __future__ import annotations

import threading
import time
import weakref
from typing import Any, Dict, List, Optional

from .._values import Deferred
from ..task_hint import from_grad_fn
from . import Patches

_patches = Patches()
_handles: List[Any] = []
_local = threading.local()
_state: Dict[str, Any] = {"run": None, "optimizers": weakref.WeakKeyDictionary(), "next": 0, "lr": {}, "last": None, "since": 0}
DRIVER = "pytorch"
LR_EVERY = 50
PERF_EVERY = 10
#: Losses kept between two optimizer steps (gradient accumulation's micro-batches); later ones aren't averaged in.
MAX_LOSSES = 1024


def _run() -> Any:
    from ..run import current_run

    run = current_run()
    if run is None or run.finished:
        return None
    if run._driver not in (None, DRIVER):
        return None
    return run


def _for_run(run: Any) -> None:
    """Optimizer numbers, remembered learning rates and step timing belong to one run: a second run in the same
    process starts again at optimizer 0, even while the first run's optimizer is still alive."""
    owner = _state["run"]
    if owner is not None and owner() is run:
        return
    try:
        _state["run"] = weakref.ref(run)
    except TypeError:  # pragma: no cover - a run that can't be weakly referenced
        _state["run"] = lambda: run
    _clear()


def _clear() -> None:
    _state["optimizers"] = weakref.WeakKeyDictionary()
    _state["next"] = 0
    _state["lr"] = {}
    _state["last"] = None
    _state["since"] = 0


def _losses() -> List[Any]:
    losses = getattr(_local, "losses", None)
    if losses is None:
        losses = _local.losses = []
    return losses


def _post_step(optimizer: Any, args: Any, kwargs: Any) -> None:
    try:
        run = _run()
        losses = _losses()
        if run is None:
            losses.clear()
            return
        _for_run(run)
        known = _state["optimizers"]
        if optimizer not in known:
            known[optimizer] = _state["next"]
            _state["next"] += 1
        index = known[optimizer]
        primary = index == 0
        if primary:
            run._advance_step(driver=DRIVER)
        step = run.step
        values: Dict[str, Any] = {}
        if losses and "train/loss" not in run._user_keys:
            key = "train/loss" if primary else f"train/loss/opt{index}"
            values[key] = Deferred(list(losses), "mean")
        losses.clear()
        groups = getattr(optimizer, "param_groups", None) or []
        for number, group in enumerate(groups):
            lr = group.get("lr")
            name = "opt/lr" if len(groups) == 1 else f"opt/lr/group{number}"
            if not primary:
                name = f"{name}/opt{index}"
            if lr is None:
                continue
            if hasattr(lr, "detach"):
                values[name] = Deferred([lr.detach().clone()])
            else:
                remembered = _state["lr"].get((index, number))
                if remembered != lr or step % LR_EVERY == 0:
                    values[name] = float(lr)
                    _state["lr"][(index, number)] = lr
            if number == 0 and primary:
                momentum = group.get("momentum")
                if momentum is None and isinstance(group.get("betas"), (tuple, list)):
                    momentum = group["betas"][0]
                if isinstance(momentum, (int, float)):
                    if _state["lr"].get((index, "momentum")) != momentum or step % LR_EVERY == 0:
                        values["opt/momentum"] = float(momentum)
                        _state["lr"][(index, "momentum")] = momentum
        if primary:
            now = time.perf_counter()
            if _state["last"] is None:
                _state["last"] = now
                _state["since"] = 0
            _state["since"] += 1
            if _state["since"] >= PERF_EVERY:
                elapsed = now - _state["last"]
                if elapsed > 0:
                    values["perf/steps_per_sec"] = _state["since"] / elapsed
                    values["perf/step_time"] = elapsed / _state["since"]
                _state["last"] = now
                _state["since"] = 0
        if values:
            run._log_internal(values, step=step)
    except Exception:  # noqa: BLE001 - a hook must never break the optimizer step
        pass


def _pre_step(optimizer: Any, args: Any, kwargs: Any) -> None:
    """Per-layer internals for a plain loop: the first step of an optimizer no watched model covers starts capture
    (``detail="standard"`` and up), with the model that owns its parameters."""
    try:
        run = _run()
        if run is not None:
            if run._driver is None:
                _drive(run)
            from ..capture.internals_torch import autolog_pre_step

            autolog_pre_step(run, optimizer)
    except Exception:  # noqa: BLE001 - a hook must never break the optimizer step
        pass


def _drive(run: Any) -> None:
    """The run's first optimizer step: from here on each update moves the run's step, not ``run.log``."""
    mark = getattr(_local, "mark", None)
    _local.mark = None
    with run._lock:
        if run._driver is not None:
            return
        if mark is not None and mark[0]() is run and run._step > mark[1]:
            # The loop logged after this update's backward, which moved the step on: the update makes the step
            # that log left (the post-step hook moves it on by one).
            run._step -= 1
        run._driver = DRIVER


#: The attribute ``GradScaler.scale`` leaves on the tensor it returns: the loss as the loop computed it, before scaling.
UNSCALED = "_kaimei_unscaled"

#: The backward passes whose loss is searched for the loss function, until one names it.
LOSS_TASK_READS = 8


def _wrap_backward(original: Any) -> Any:
    def backward(self: Any, gradient: Any = None, retain_graph: Any = None, create_graph: bool = False, inputs: Any = None) -> Any:
        try:
            if gradient is None and self.dim() == 0 and self.is_floating_point():
                run = _run()
                if run is not None:
                    # The run's step is the optimizer's from its first step on (_post_step), not from here: a loop
                    # with no torch.optim step never clears this list, and its run.log calls keep moving the step.
                    if run._driver is None:
                        _local.mark = (weakref.ref(run), run.step)
                    if run._loss_task is None and run._loss_task_reads < LOSS_TASK_READS:
                        # The loss function says the model's task (task_hint), for reading its checkpoints.
                        run._loss_task_reads += 1
                        run._loss_task = from_grad_fn(self)
                    losses = _losses()
                    if len(losses) < MAX_LOSSES:
                        # With mixed precision the loop calls scaler.scale(loss).backward(): the loss is the one
                        # before scaling, not the scaled one (thousands of times larger, and changing with the scale).
                        unscaled = getattr(self, UNSCALED, None)
                        losses.append(unscaled if unscaled is not None else self.detach())
        except Exception:  # noqa: BLE001
            pass
        return original(self, gradient, retain_graph, create_graph, inputs)

    return backward


def _wrap_clip(original: Any) -> Any:
    def clip_grad_norm_(parameters: Any, max_norm: Any, *args: Any, **kwargs: Any) -> Any:
        total = original(parameters, max_norm, *args, **kwargs)
        # Gradients a GradScaler has just unscaled: an infinite or NaN norm is its overflow, which it answers by
        # skipping the step and lowering the scale (opt/skipped, opt/loss_scale). Healthy mixed precision does that
        # every couple of thousand steps, so such a norm is no point of opt/grad_norm, nor a non-finite finding.
        amp = getattr(_local, "unscaled", False)
        _local.unscaled = False
        try:
            run = _run()
            if run is not None and hasattr(total, "detach"):
                run._clip_seen = True  # the capture engine then leaves opt/grad_norm to this
                norm = total.detach().clone()
                # Clipping comes before optimizer.step(): this is the update that will make the next step.
                run._log_internal(
                    {
                        "opt/grad_norm": Deferred([norm], finite_only=amp),
                        "opt/clipped": Deferred([norm], "gt", float(max_norm), finite_only=amp),
                    },
                    step=run.step + 1,
                )
        except Exception:  # noqa: BLE001
            pass
        return total

    return clip_grad_norm_


def _wrap_scaler_unscale(original: Any) -> Any:
    def unscale_(self: Any, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, optimizer, *args, **kwargs)
        try:
            if getattr(self, "_enabled", False):
                _local.unscaled = True
        except Exception:  # noqa: BLE001
            pass
        return result

    return unscale_


def _wrap_scaler_scale(original: Any) -> Any:
    def scale(self: Any, outputs: Any, *args: Any, **kwargs: Any) -> Any:
        scaled = original(self, outputs, *args, **kwargs)
        try:
            if (
                scaled is not outputs
                and hasattr(scaled, "dim")
                and scaled.dim() == 0
                and hasattr(outputs, "detach")
                and _run() is not None
            ):
                setattr(scaled, UNSCALED, outputs.detach())
        except Exception:  # noqa: BLE001
            pass
        return scaled

    return scale


def _wrap_scaler_update(original: Any) -> Any:
    def update(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        try:
            run = _run()
            scale = getattr(self, "_scale", None)
            if run is not None and getattr(self, "_enabled", False) and scale is not None:
                run._log_internal({"opt/loss_scale": Deferred([scale.detach().clone()])}, step=run.step)
        except Exception:  # noqa: BLE001
            pass
        return result

    return update


def _wrap_scaler_step(original: Any) -> Any:
    def step(self: Any, optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, optimizer, *args, **kwargs)
        try:
            run = _run()
            if run is not None and getattr(self, "_enabled", False):
                state = self._per_optimizer_states[id(optimizer)]
                found = list((state.get("found_inf_per_device") or {}).values())
                if found:
                    refs = [f.detach().clone() for f in found]
                    run._log_internal({"opt/skipped": Deferred(refs, "any")}, step=run.step)
        except Exception:  # noqa: BLE001
            pass
        return result

    return step


def enable(module: str) -> None:
    import torch
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    if not _handles:
        _handles.append(register_optimizer_step_pre_hook(_pre_step))
        _handles.append(register_optimizer_step_post_hook(_post_step))
    _patches.wrap(torch.Tensor, "backward", _wrap_backward)
    _patches.wrap(torch.nn.utils, "clip_grad_norm_", _wrap_clip)
    for owner in _scalers(torch):
        _patches.wrap(owner, "scale", _wrap_scaler_scale)
        _patches.wrap(owner, "unscale_", _wrap_scaler_unscale)
        _patches.wrap(owner, "update", _wrap_scaler_update)
        _patches.wrap(owner, "step", _wrap_scaler_step)


def _scalers(torch: Any) -> List[Any]:
    found = []
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        found.append(amp.GradScaler)
    try:
        from torch.cuda.amp import GradScaler as CudaScaler

        if CudaScaler not in found and "update" in vars(CudaScaler):
            found.append(CudaScaler)
    except Exception:  # noqa: BLE001
        pass
    return found


def disable() -> None:
    while _handles:
        handle = _handles.pop()
        try:
            handle.remove()
        except Exception:  # noqa: BLE001
            pass
    _patches.restore()
    _state["run"] = None
    _clear()
    _losses().clear()


def reset_timing(optimizer: Optional[Any] = None) -> None:
    """Forget the step timing (a new run starts its own throughput window)."""
    _state["last"] = None
    _state["since"] = 0


__all__ = ["disable", "enable"]
