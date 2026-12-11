"""PyTorch internals: per-layer statistics on capture steps, from optimizer step hooks.

``run.watch(model, optimizer)`` starts a :class:`TorchEngine` (``kaimei.autolog()`` starts one for a plain loop's
optimizer, finding the model that owns its parameters). On a capture step:

- the optimizer **pre-step** hook keeps the weights' sums of squares. The update is derived from SGD, Adam or AdamW
  state after the step, with no copy of the weights; ``update="exact"`` asks for a copy of the updated weights before
  each capture step instead (memory the size of the weights, for a moment), the only way to get update ratios from
  other optimizers;
- the **post-step** hook reads the gradients (still in ``.grad``; read here so closures, as Lightning uses, have run),
  the update and the optimizer state; norms come from ``torch._foreach_norm``, one launch for every tensor;
- at ``detail="full"`` forward hooks are attached for that step only (attached after the step before, removed after
  it), for activations, attention entropy and batch-norm drift; at ``"max"`` the common loss functions also report
  per-example losses, and gradient hooks measure the gradient noise scale.

Everything is computed on the device, concatenated into one tensor and copied off asynchronously (to pinned memory
on CUDA); the run's journal thread reads the numbers, so the training thread never waits for a transfer.

Distributed training: with plain data parallelism the gradients are the same on every rank, so rank 0 alone
captures. With sharded parameters (FSDP, FSDP2 or tensor-parallel DTensors, DeepSpeed ZeRO-3) every rank sums its
shards and one ``all_reduce`` per capture (two more at ``full``: extremes, then histogram counts) makes whole-tensor
numbers; rank 0 records them. A shard that several ranks hold (HSDP's copies across groups, a tensor-parallel
model's data-parallel copies and its replicated parameters, FSDP's NO_SHARD, ZeRO's MiCS) would be counted once per
copy, so each rank weighs its part by 1 / copies (see ``_copies``). A collective is only ever issued when every rank
issues it:

- at the first capture the ranks agree, through the job's store, whether every rank watches the model (each says
  so, rank 0 waits up to ``JOIN_WAIT`` seconds for them and decides). If one doesn't (a script that watches on rank 0
  only), no rank issues a collective: rank 0 records its own shards' numbers and says so once;
- captures are decided by the step alone, on every rank alike;
- each capture's all-reduce also carries each rank's word: that its capture went well (an error, or a run that
  finished, says otherwise, and sends zeros of the same size), and its governor's vote. Every rank reads the same
  sums at its next capture, so all of them stop together, and slow down or speed up together;
- a rank whose run finishes keeps taking part until that next capture.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import math
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .._modes import in_own_pass
from .._util import log, warn_once
from . import torch_stats as S
from .internals import (
    ENGINES,
    HIST_EVERY,
    MAX_TENSORS,
    OVERHEAD,
    SAMPLE,
    Governor,
    Schedule,
    emit,
    level,
    matches,
    now_ms,
    patterns_of,
    select,
)

#: Loss functions in ``torch.nn.functional`` that report per-example losses at ``detail="max"``.
EXAMPLE_LOSSES = (
    "cross_entropy",
    "nll_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "kl_div",
)
#: Modules whose output is not worth a column of activations.
_QUIET_MODULES = {"Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "Identity", "Flatten", "Unflatten"}
_TANH = {"Tanh", "Hardtanh", "Tanhshrink", "Softsign"}
_SIGMOID = {"Sigmoid", "Hardsigmoid", "LogSigmoid"}
#: Hardest examples named per capture at ``detail="max"``.
HARDEST = 10
#: Sequences of a batch the attention side computation looks at.
ATTENTION_SEQUENCES = 8
#: Values sampled per tensor for quantiles at ``detail="full"`` (``"max"`` takes the whole ``SAMPLE``).
FULL_SAMPLE = 16_384
#: Activations up to this size get exact means, spreads and shares; larger ones take them from their sample.
ACT_EXACT = 1 << 18
#: Sharded parameters: how long rank 0 waits at the first capture for every rank to say it watches the model (the
#: ranks are in step, so this is a moment unless one doesn't), and how much longer the others wait for its answer.
JOIN_WAIT = 10.0
ANSWER_WAIT = 30.0


def _torch() -> Any:
    import torch

    return torch


def _sharded(param: Any) -> bool:
    return (
        type(param).__name__ in ("DTensor", "FlatParameter")
        or hasattr(param, "ds_tensor")
        or bool(getattr(param, "_is_flat_param", False))
    )


def _distributed_mode(model: Any, params: Sequence[Any]) -> str:
    """``local``; ``rank0``/``idle`` for replicated data parallelism (rank 0 captures, the others don't); or
    ``sharded`` (every rank sums its shards and one all-reduce combines them)."""
    torch = _torch()
    dist = getattr(torch, "distributed", None)
    try:
        if dist is None or not dist.is_available() or not dist.is_initialized() or dist.get_world_size() < 2:
            return "local"
        sharded = any(_sharded(p) for p in params)
        if not sharded and model is not None:
            sharded = any(type(m).__name__ in ("FullyShardedDataParallel", "FSDPModule") for m in model.modules())
            sharded = sharded or any(type(m).__name__.startswith("FSDP") for m in model.modules())
        if sharded:
            return "sharded"
        return "rank0" if dist.get_rank() == 0 else "idle"
    except Exception:  # noqa: BLE001
        return "local"


def _copies(model: Any, params: Sequence[Any]) -> List[int]:
    """How many ranks hold the same part of each parameter. 1 when every rank holds a part of its own (FSDP's full
    sharding, FSDP2 on a one-dimensional mesh, ZeRO-3); more when parts repeat: HSDP shards within a group and copies
    across groups, tensor parallelism with data parallelism copies each shard across the data-parallel ranks (and a
    tensor-parallel layer's replicated parameters across all of them), FSDP's NO_SHARD copies whole tensors, ZeRO's
    MiCS shards within a group. A sum over every rank counts each part that many times."""
    world = _world()
    if world < 2:
        return [1] * len(params)
    fsdp = _fsdp1_parts(model)
    out = []
    for p in params:
        try:
            parts = _parts(p, fsdp)
        except Exception:  # noqa: BLE001 - counted once, as before
            parts = None
        out.append(world // parts if parts and parts <= world and world % parts == 0 else 1)
    return out


def _parts(param: Any, fsdp: Dict[Any, int]) -> Optional[int]:
    """Into how many different parts the ranks split ``param`` (``None``: unknown)."""
    if type(param).__name__ == "DTensor":
        # FSDP2 and tensor parallelism: the mesh's dimensions where the tensor is sharded split it; a Replicate
        # dimension copies it. (A Partial one holds pieces that add up, so it counts as split, as before.)
        mesh, parts = param.device_mesh, 1
        for dim, placement in enumerate(param.placements):
            if placement.is_shard() or placement.is_partial():
                parts *= int(mesh.size(dim))
        return parts
    if hasattr(param, "ds_tensor"):
        # DeepSpeed ZeRO-3 partitions over its process group: every rank by default, a smaller group with MiCS.
        return _group_size(getattr(param, "ds_process_group", None))
    return fsdp.get(id(param), fsdp.get(None))


def _fsdp1_parts(model: Any) -> Dict[Any, int]:
    """FSDP (``FullyShardedDataParallel``): into how many parts each flat parameter is split (its sharding group's
    size, the node's ranks under HYBRID_SHARD; 1 under NO_SHARD), keyed by the flat parameter and, with
    ``use_orig_params``, by the parameters in it. The key ``None`` holds the first one found, for parameters that
    can't be traced to their flat parameter."""
    out: Dict[Any, int] = {}
    if model is None or not hasattr(model, "modules"):
        return out
    for module in model.modules():
        if type(module).__name__ != "FullyShardedDataParallel":
            continue
        handle = getattr(module, "_handle", None)
        flat = getattr(handle, "flat_param", None)
        if flat is None:
            continue
        group = getattr(handle, "process_group", None) or getattr(module, "process_group", None)
        parts = _group_size(group) if getattr(handle, "uses_sharded_strategy", True) else 1
        out.setdefault(None, parts)
        out[id(flat)] = parts
        for p in getattr(flat, "_params", None) or []:
            out[id(p)] = parts
    return out


def _group_size(group: Any) -> int:
    import torch.distributed as dist

    return int(dist.get_world_size(group) if group is not None else dist.get_world_size())


class _OptState:
    __slots__ = (
        "count",
        "capturing",
        "plist",
        "step",
        "when",
        "before",
        "owned_index",
        "w_sums",
        "pre_seconds",
        "last",
        "primary",
        "noise_prev",
        "noise_step",
    )

    def __init__(self, count: int, primary: bool) -> None:
        self.count = count
        self.capturing = False
        self.plist: List[int] = []
        self.step = 0
        self.when = 0
        self.before: Optional[List[Any]] = None
        self.owned_index: List[int] = []
        self.w_sums: Any = None
        self.pre_seconds = 0.0
        self.last: Optional[float] = None
        self.primary = primary
        self.noise_prev: Optional[List[Any]] = None
        self.noise_step = 0


class _Pieces:
    """Device tensors of one capture and how to read them back: one concatenation, one host transfer."""

    def __init__(self) -> None:
        self.layout: List[Tuple[Any, ...]] = []
        self.tensors: List[Any] = []

    def matrix(self, key: str, names: Sequence[str], values: Any) -> None:
        if len(names):
            self.layout.append(("m", key, list(names)))
            self.tensors.append(values)

    def scalar(self, key: str, value: Any) -> None:
        self.layout.append(("s", key))
        self.tensors.append(value)

    def dist(self, key: str, values: Any, hist: bool) -> None:
        self.layout.append(("d", key, hist))
        self.tensors.append(values)

    def sharded_dist(self, key: str, values: Any, hist: bool) -> None:
        self.layout.append(("h", key, hist))
        self.tensors.append(values)

    def raw(self, tag: Tuple[Any, ...], values: Any) -> None:
        self.layout.append(tag)
        self.tensors.append(values)


class TorchEngine:
    """Per-layer capture for one PyTorch model (see the module docstring). Made by ``run.watch``; never raises into
    training (a failing capture is skipped and said once)."""

    def __init__(
        self,
        run: Any,
        model: Any = None,
        optimizer: Any = None,
        *,
        detail: Optional[str] = None,
        layers: Any = None,
        max_tensors: int = MAX_TENSORS,
        every: Optional[int] = None,
        early_every: Optional[int] = None,
        overhead: float = OVERHEAD,
        update: Optional[str] = None,
        scaler: Any = None,
        sample: Optional[int] = None,
        histogram_every: int = HIST_EVERY,
        named: Optional[Sequence[Tuple[str, Any]]] = None,
        start_count: int = 0,
        example_losses: bool = True,
        hooks: bool = True,
    ) -> None:
        torch = _torch()
        if update not in (None, "exact", "estimate"):
            raise ValueError('update is "exact" or "estimate".')
        self.run = run
        self.model = model
        self.detail = detail if detail is not None else (getattr(run, "detail", None) or "standard")
        self.level = level(self.detail)
        self.schedule = Schedule(every, early_every)
        self.governor = Governor(self.schedule, overhead, enabled=self.level < 3)
        # None: estimated from SGD, Adam and AdamW state; nothing copied, whatever the optimizer.
        self.update = update
        self.scaler = scaler
        # Values sampled per tensor for quantiles: at most SAMPLE (65,536); 16,384 at "full", where the governor's
        # budget matters, the whole 65,536 at "max".
        self.sample_size = int(sample) if sample else (SAMPLE if self.level >= 3 else FULL_SAMPLE)
        self.histogram_every = max(1, int(histogram_every))
        self.patterns = patterns_of(layers)
        pairs = list(named) if named is not None else list(model.named_parameters())
        trainable = [(name, p) for name, p in pairs if getattr(p, "requires_grad", True)]
        chosen = select([name for name, _p in trainable], layers, max_tensors)
        self.names = [trainable[i][0] for i in chosen]
        self.params = [trainable[i][1] for i in chosen]
        self._index = {id(p): i for i, p in enumerate(self.params)}
        self._all_ids = {id(p) for _n, p in pairs}
        self.mode = _distributed_mode(model, self.params)
        self.emits = self.mode in ("local", "rank0") or (self.mode == "sharded" and _rank() == 0)
        # Sharded parameters: True once every rank agreed to all-reduce each capture, False for shard-local numbers
        # (no collective), None until the first capture asks (see _agree).
        self._collective: Optional[bool] = None if self.mode == "sharded" else False
        self._fault: Optional[BaseException] = None
        self._closing = False
        self._verdict: Optional[Tuple[Any, Any]] = None
        self._slot, self._signature = _slot(self.names, self.level) if self.mode == "sharded" else ("", "")
        self._states: "weakref.WeakKeyDictionary[Any, _OptState]" = weakref.WeakKeyDictionary()
        self._owned: "weakref.WeakKeyDictionary[Any, set]" = weakref.WeakKeyDictionary()
        self._mine: "weakref.WeakKeyDictionary[Any, bool]" = weakref.WeakKeyDictionary()
        self._handles: List[Any] = []
        self._hooks: List[Any] = []
        self._armed = False
        self._acts: Dict[str, Tuple[Any, ...]] = {}
        self._attn: Dict[str, Any] = {}
        self._bn: Dict[str, Tuple[Any, Any]] = {}
        self._hook_seconds = 0.0
        self._example: Optional[Tuple[Any, int, Any]] = None
        self._example_losses = example_losses
        self._loss_patches: List[Tuple[Any, str, Any]] = []
        self._micro: Dict[int, Any] = {}
        # The same sums with each part weighed by 1 / copies, for a capture together (see _shares).
        self._micro_shared: Dict[int, Any] = {}
        self._micro_calls: Dict[int, int] = {}
        # Sharded parameters held by several ranks: each one's weight in a sum over ranks (see _shares).
        self._share: Optional[List[float]] = None
        self._share_known = False
        self._noise = [0.0, 0.0, 0]
        self._noise_unit_said = False
        self._captures = 0
        self._failed = False
        self._closed = False
        self._generators: Dict[Any, Any] = {}
        self._primary: Optional[weakref.ReferenceType] = None
        self._lock = threading.Lock()
        self._modules = self._activation_modules() if self.level >= 2 and model is not None else []
        if self.mode == "idle" or not self.params or not hooks:
            return
        if optimizer is not None:
            self.add_optimizer(optimizer, start_count=start_count)
        else:
            from torch.optim.optimizer import (
                register_optimizer_step_post_hook,
                register_optimizer_step_pre_hook,
            )

            self._handles.append(register_optimizer_step_pre_hook(self._global_pre))
            self._handles.append(register_optimizer_step_post_hook(self._global_post))
        if self.schedule.due(start_count + 1):
            self._arm()
        del torch

    # --- optimizers ---------------------------------------------------------------------------------------------

    def add_optimizer(self, optimizer: Any, start_count: int = 0) -> None:
        if optimizer in self._states or self.mode == "idle":
            return
        self._state(optimizer, start_count or _steps_done(optimizer))
        self._mine[optimizer] = True
        self._handles.append(optimizer.register_step_pre_hook(self._pre))
        self._handles.append(optimizer.register_step_post_hook(self._post))

    def handles(self, optimizer: Any) -> bool:
        """Whether this engine captures for ``optimizer`` (its parameters are the model's)."""
        if optimizer in self._states:
            return True
        return self._is_mine(optimizer)

    def _is_mine(self, optimizer: Any) -> bool:
        known = self._mine.get(optimizer)
        if known is None:
            ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
            known = bool(ids & self._all_ids)
            self._mine[optimizer] = known
        return known

    def _state(self, optimizer: Any, start_count: int = 0) -> _OptState:
        state = self._states.get(optimizer)
        if state is None:
            primary = self._primary is None or self._primary() is None
            if primary:
                self._primary = weakref.ref(optimizer)
            state = _OptState(start_count, primary)
            self._states[optimizer] = state
            self._owned[optimizer] = {id(p) for group in optimizer.param_groups for p in group["params"]}
        return state

    def _global_pre(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        if not self._closed and self._is_mine(optimizer):
            self._pre(optimizer, args, kwargs)

    def _global_post(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        if not self._closed and self._is_mine(optimizer):
            self._post(optimizer, args, kwargs)

    def _plist(self, optimizer: Any, state: _OptState) -> Tuple[List[int], List[int]]:
        """The tensors this optimizer's capture covers (its own, and for the first optimizer those no optimizer
        updates, whose update is then zero), and which of them it updates."""
        owned = self._owned.get(optimizer) or set()
        others = set()
        for other, ids in self._owned.items():
            if other is not optimizer:
                others |= ids
        plist, updated = [], []
        for i, p in enumerate(self.params):
            if id(p) in owned:
                plist.append(i)
                updated.append(i)
            elif state.primary and id(p) not in others:
                plist.append(i)
        return plist, updated

    # --- the hooks ----------------------------------------------------------------------------------------------

    def _run_step(self) -> int:
        """The run step this update is recorded at: the update's own number when an adapter (or the plain-loop
        hook) moves the step after it, the current step when the loop logs it."""
        run = self.run
        return int(run.step) + 1 if getattr(run, "_driver", None) is not None else int(run.step)

    def _pre(self, optimizer: Any, args: Any = None, kwargs: Any = None) -> None:
        if self._closed or self._failed:
            return
        try:
            state = self._state(optimizer)
            n = state.count + 1
            # With sharded parameters every rank captures at the same steps, decided by the step alone: a rank whose
            # run finished says so in the capture's all-reduce instead of leaving the others waiting in it.
            lockstep = self.mode == "sharded" and self._collective is not False
            state.capturing = self.schedule.due(n) and (lockstep or not getattr(self.run, "finished", False))
            if not state.capturing:
                return
            state.w_sums = None
            state.before = None
            began = time.perf_counter()
            torch = _torch()
            with torch.no_grad():
                plist, updated = self._plist(optimizer, state)
                state.plist = plist
                state.step = self._run_step()
                state.when = now_ms()
                weights = [S.local(self.params[i]) for i in plist]
                state.w_sums = S.sums(weights)
                state.before = None
                if self.update == "exact":
                    position = {i: k for k, i in enumerate(plist)}
                    state.owned_index = [position[i] for i in updated]
                    state.before = [weights[position[i]].detach().clone() for i in updated]
            state.pre_seconds = time.perf_counter() - began
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _post(self, optimizer: Any, args: Any = None, kwargs: Any = None) -> None:
        if self._closed or self._failed:
            return
        try:
            state = self._state(optimizer)
            state.count += 1
            n = state.count
            now = time.perf_counter()
            if state.noise_prev is not None and state.primary and not state.capturing:
                self._noise_second_step(optimizer, state)
            if state.capturing:
                if self._collective is None:
                    self._agree()
                if state.primary:
                    self._disarm()
                began = time.perf_counter()
                try:
                    if self._collective:
                        self._capture_together(optimizer, state, n)
                    else:
                        self._capture(optimizer, state, n)
                finally:
                    state.before = None
                    state.capturing = False
                spent = state.pre_seconds + (time.perf_counter() - began) + (self._hook_seconds if state.primary else 0.0)
                self._hook_seconds = 0.0
                if state.primary and not self._failed:
                    # Together, a capture's cost is a vote, sent with the next capture's all-reduce.
                    slowed = self.governor.captured(spent, n, act=not self._collective)
                    if slowed is not None and self.emits:
                        self.run.event("governor", step=state.step, **slowed)
                state.last = time.perf_counter()
            else:
                if state.last is not None and state.primary:
                    self.governor.step(now - state.last)
                state.last = now
            if state.primary and self.schedule.due(n + 1) and not self._closing:
                self._arm()
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _fail(self, exc: BaseException) -> None:
        if self._collective and not self._failed:
            # The other ranks all-reduce with this one at its next capture: it stays to send zeros and say it can't,
            # and every rank stops there.
            if self._fault is None:
                self._fault = exc
                warn_once(f"torch-capture:{id(self)}", "Kaimei: per-layer capture stops on every rank after an error: %s", exc)
                log.debug("Kaimei: capture failed", exc_info=True)
            return
        self._failed = True
        self._disarm()
        warn_once(f"torch-capture:{id(self)}", "Kaimei: per-layer capture stopped after an error: %s", exc)
        log.debug("Kaimei: capture failed", exc_info=True)

    # --- sharded parameters: every rank, or none --------------------------------------------------------------------

    def _agree(self) -> None:
        """At the first capture of sharded parameters: does every rank watch this model? Each rank says so in the
        job's store, rank 0 waits for all of them (``JOIN_WAIT``) and decides with a compare-and-set, and a rank
        that hears nothing in time sets the answer to no, the same way, so every rank ends with one answer. No:
        captures stay on this rank's shards, with no collective."""
        self._collective = False
        rank = _rank()
        try:
            import datetime

            import torch.distributed as dist

            world = dist.get_world_size()
            attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
            store = dist.PrefixStore(f"kaimei/engine/{attempt}/{self._slot}/", dist.distributed_c10d._get_default_store())
            store.set(f"here/{rank}", self._signature)
            if rank == 0:
                everyone = [f"here/{r}" for r in range(world)]
                try:
                    store.wait(everyone, datetime.timedelta(seconds=JOIN_WAIT))
                    alike = all(store.get(key).decode("utf-8") == self._signature for key in everyone)
                except Exception:  # noqa: BLE001 - a rank that doesn't watch never says so
                    alike = False
                answer = store.compare_set("decision", "", "1" if alike else "0")
                store.set("decided", "1")  # what the others wait on: a compare-and-set wakes no waiting rank
            else:
                try:
                    store.wait(["decided"], datetime.timedelta(seconds=JOIN_WAIT + ANSWER_WAIT))
                    answer = store.get("decision")
                except Exception:  # noqa: BLE001 - rank 0 doesn't watch: the answer is no, for rank 0 too
                    answer = store.compare_set("decision", "", "0")
            self._collective = bytes(answer).decode("utf-8") == "1"
        except Exception:  # noqa: BLE001
            log.debug("Kaimei: the ranks couldn't agree on capturing together.", exc_info=True)
            self._collective = False
        if not self._collective:
            warn_once(
                f"shard-local:{self._slot}",
                "Kaimei: not every rank watches this sharded model (or they watch it differently), so rank %d's "
                "per-layer capture covers its own shards only, with no all-reduce. Call run.watch on every rank "
                "(the Hugging Face and Lightning adapters do) for whole-tensor numbers.",
                rank,
            )

    def _settle(self) -> bool:
        """The last capture's verdict, read now (its values crossed to the host while training went on): every
        rank reads the same sums, so every rank stops, slows down or speeds up here alike. False when capture
        stops."""
        verdict, self._verdict = self._verdict, None
        if verdict is None:
            return True
        host, event = verdict
        if event is not None:
            event.synchronize()
        ok, slow, fast, faults, world = host.tolist()
        if ok < world or faults > 0:
            self._stop_together(int(world - ok))
            return False
        if self.governor.enabled:
            changed = self.governor.decide("slow" if slow > 0 else "fast" if fast >= world else None)
            if changed is not None and self.emits:
                self.run.event("governor", step=self._run_step(), **changed)
        return True

    def _stop_together(self, ranks: int) -> None:
        if self._fault is None and not self._closing:
            warn_once(
                f"torch-capture-stop:{id(self)}",
                "Kaimei: per-layer capture stopped on every rank: %d rank(s) couldn't go on (an error, or a finished "
                "run).",
                ranks,
            )
        self._failed = True
        self._disarm()
        if self._closing:
            self._close_now()

    # --- one capture ------------------------------------------------------------------------------------------------

    def _generator(self, device: Any) -> Any:
        torch = _torch()
        key = str(device)
        gen = self._generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(0x5EED + self._captures)
            self._generators[key] = gen
        return gen

    def _capture(self, optimizer: Any, state: _OptState, n: int) -> None:
        """A capture of this rank's own tensors, with no collective (collectives happen only in
        :meth:`_capture_together`, which every rank runs alike)."""
        torch = _torch()
        plist = state.plist
        if not plist:
            return
        names = [self.names[i] for i in plist]
        hist = self._captures % self.histogram_every == 0
        self._captures += 1
        pieces = _Pieces()
        with torch.no_grad():
            params = [self.params[i] for i in plist]
            weights = [S.local(p) for p in params]
            sizes = [int(w.numel()) for w in weights]
            grads = [S.local(p.grad) if p.grad is not None else None for p in params]
            deltas = self._deltas(optimizer, state, plist, weights, grads)
            g_sums = S.sums(grads, sizes)
            u_sums = S.sums(deltas, sizes)
            w_sums = state.w_sums
            extra_sums: List[Tuple[str, List[str], Any]] = []
            if self.level >= 2:
                extra_sums = self._optimizer_state(optimizer, plist)
            totals = [g_sums, u_sums, w_sums] + [values for _k, _n, values in extra_sums]
            g_norm, g_zero, g_bad = S.finish(g_sums)
            u_norm, _u_zero, _u_bad = S.finish(u_sums)
            w_norm, _w_zero, w_bad = S.finish(w_sums)
            ratio = torch.where(w_norm > 0, u_norm / w_norm.clamp_min(1e-300), torch.full_like(u_norm, float("nan")))
            pieces.matrix("layers/grad_norm", names, g_norm)
            pieces.matrix("layers/weight_norm", names, w_norm)
            pieces.matrix("layers/update_ratio", names, ratio)
            pieces.matrix("layers/grad_zero_frac", names, g_zero)
            pieces.matrix("layers/nonfinite", names, g_bad + w_bad)
            if self._should_log_grad_norm():
                pieces.scalar("opt/grad_norm", torch.sqrt((g_norm**2).sum()))
            for (key, columns, _values), total in zip(extra_sums, totals[3:]):
                if key == "layers/eff_lr":
                    pieces.matrix(key, columns, total[:, 0] / total[:, 1].clamp_min(1.0))
                else:
                    pieces.matrix(key, columns, torch.sqrt(total[:, 0]))
            dists = S.Distributions(self.sample_size, self._generator)
            if self.level >= 2:
                self._distributions(dists, names, weights, grads, deltas, hist)
                if self.scaler is not None and getattr(self.scaler, "_scale", None) is not None:
                    pieces.scalar("opt/loss_scale", self.scaler._scale.reshape(()).to(torch.float64))
            if state.primary and self.level >= 2:
                self._activations(pieces, dists)
            if state.primary and self.level >= 3:
                self._examples(pieces, dists, hist)
                self._noise_scale(optimizer, state, grads, g_sums)
            for key, values, with_hist in dists.finish():
                pieces.dist(key, values, with_hist)
        if self.emits:
            self._send(pieces, state.step, state.when)

    def _capture_together(self, optimizer: Any, state: _OptState, n: int) -> None:
        """A capture of sharded parameters on every rank alike. One sum-reduction holds every rank's shard sums
        (gradients, updates, weights, optimizer state and, at ``max``, micro-batch gradients) and its word on the
        capture: that it went well, and its governor's vote. At ``full`` a max-reduction (extremes) and a
        sum-reduction (histogram counts) follow, each with a fault flag. Each is issued whatever happened on this
        rank (a failure sends zeros of the same size and says so), and what the flags say is acted on at the next
        capture, when their values are on the host: the training thread never waits for a transfer."""
        if not self._settle() or not state.plist:
            return  # (the same on every rank: the verdict is the same, and so are the tensors)
        torch = _torch()
        plist = state.plist
        count = len(plist)
        names = [self.names[i] for i in plist]
        hist = self._captures % self.histogram_every == 0
        self._captures += 1
        world = _world()
        rows = 3 + (3 if self.level >= 2 else 0)
        noise = state.primary and self.level >= 3
        device = _device_of(self.params[plist[0]] if plist else None)
        pieces = _Pieces()
        dists = S.Distributions(self.sample_size, self._generator)
        share = self._shares()
        weight = (
            torch.tensor([share[i] for i in plist], dtype=torch.float64, device=device).reshape(-1, 1) if share is not None else None
        )
        with torch.no_grad():
            ok = self._fault is None and not self._closing and state.w_sums is not None
            local: List[Any] = []
            present: Dict[str, List[int]] = {}
            weights: List[Any] = []
            grads: List[Any] = []
            deltas: List[Any] = []
            micro = len(self._micro) if noise else 0
            if ok:
                try:
                    params = [self.params[i] for i in plist]
                    weights = [S.local(p) for p in params]
                    sizes = [int(w.numel()) for w in weights]
                    grads = [S.local(p.grad) if p.grad is not None else None for p in params]
                    deltas = self._deltas(optimizer, state, plist, weights, grads)
                    local = [S.sums(grads, sizes), S.sums(deltas, sizes), state.w_sums]
                    if self.level >= 2:
                        extra, present = self._optimizer_rows(optimizer, plist, device)
                        local.extend(extra)
                    if noise:
                        local.append(self._micro_small(micro, device))
                    local = [t.to(device=device, dtype=torch.float64) for t in local]
                    if weight is not None:
                        # A part several ranks hold adds up to itself once (the noise term is weighed as it's summed).
                        local = [t * weight for t in local[:rows]] + local[rows:]
                except Exception as exc:  # noqa: BLE001 - said in the flags; the reduction still happens
                    self._fault, ok = exc, False
                    warn_once(f"torch-capture:{id(self)}", "Kaimei: per-layer capture stops on every rank after an error: %s", exc)
            if not ok:
                local = [torch.zeros((count, 4), dtype=torch.float64, device=device) for _ in range(rows)]
                if noise:
                    local.append(torch.zeros(1, dtype=torch.float64, device=device))
                micro = 0
            wanted = self.governor.take_vote() if ok else None
            flags = torch.tensor(
                [1.0 if ok else 0.0, 1.0 if wanted == "slow" else 0.0, 1.0 if wanted == "fast" else 0.0, micro, micro * micro],
                dtype=torch.float64,
                device=device,
            )
            totals = _all_reduce_sum(local + [flags])
            agreed = totals[-1]
            if ok:
                try:
                    self._read_totals(pieces, names, totals, present, rows, noise, micro, state)
                except Exception as exc:  # noqa: BLE001 - the distributions' reductions still happen, flagged
                    self._fault, ok = exc, False
            faults = torch.zeros(1, dtype=torch.float64, device=device)
            if self.level >= 2:
                faults = self._distributions_together(pieces, names, weights, grads, deltas, hist, ok, device, weight)
            verdict = torch.cat([agreed[:3], faults.reshape(1), torch.full((1,), float(world), dtype=torch.float64, device=device)])
            self._keep_verdict(verdict)
            # No collective from here on: what this rank adds of its own.
            if ok:
                try:
                    if state.primary and self.level >= 2:
                        self._activations(pieces, dists)
                    if state.primary and self.level >= 3:
                        self._examples(pieces, dists, hist)
                    for key, values, with_hist in dists.finish():
                        pieces.dist(key, values, with_hist)
                except Exception as exc:  # noqa: BLE001
                    self._fault, ok = exc, False
            if self.emits and ok:
                # Read first on the journal thread: a capture any rank failed is recorded nowhere.
                pieces.layout.insert(0, ("verdict", micro))
                pieces.tensors.insert(0, torch.cat([verdict, agreed[3:5]]))
        if self.emits and ok:
            self._send(pieces, state.step, state.when)

    def _read_totals(
        self, pieces: _Pieces, names: List[str], totals: List[Any], present: Dict[str, List[int]], rows: int, noise: bool, micro: int, state: _OptState
    ) -> None:
        """The whole-tensor numbers from a capture's sums over every rank, as pieces."""
        torch = _torch()
        g_norm, g_zero, g_bad = S.finish(totals[0])
        u_norm, _u_zero, _u_bad = S.finish(totals[1])
        w_norm, _w_zero, w_bad = S.finish(totals[2])
        ratio = torch.where(w_norm > 0, u_norm / w_norm.clamp_min(1e-300), torch.full_like(u_norm, float("nan")))
        pieces.matrix("layers/grad_norm", names, g_norm)
        pieces.matrix("layers/weight_norm", names, w_norm)
        pieces.matrix("layers/update_ratio", names, ratio)
        pieces.matrix("layers/grad_zero_frac", names, g_zero)
        pieces.matrix("layers/nonfinite", names, g_bad + w_bad)
        if self._should_log_grad_norm():
            pieces.scalar("opt/grad_norm", torch.sqrt((g_norm**2).sum()))
        if self.level >= 2:
            first, second, effective = totals[3], totals[4], totals[5]
            for key, total, measure in (("layers/adam_m_norm", first, "m"), ("layers/adam_v_norm", second, "v")):
                if present.get(measure):
                    keep = present[measure]
                    pieces.matrix(key, [names[k] for k in keep], torch.sqrt(total[keep, 0]))
            if present.get("lr"):
                keep = present["lr"]
                pieces.matrix("layers/eff_lr", [names[k] for k in keep], effective[keep, 0] / effective[keep, 1].clamp_min(1.0))
            if self.scaler is not None and getattr(self.scaler, "_scale", None) is not None:
                pieces.scalar("opt/loss_scale", self.scaler._scale.reshape(()).to(torch.float64))
        if noise and micro >= 2:
            # Rank 0 records it when every rank counted the same micro-batches (checked from the flags).
            found = self._noise_update(micro, totals[rows][0], totals[0][:, 0].sum(), state.step, state.when, checked=True)
            if found is not None:
                pieces.layout.extend(found.layout)
                pieces.tensors.extend(found.tensors)

    def _keep_verdict(self, verdict: Any) -> None:
        """Start copying the capture's verdict to the host; the next capture reads it (see _settle)."""
        torch = _torch()
        if verdict.is_cuda:
            host = torch.empty(verdict.shape, dtype=torch.float64, pin_memory=True)
            host.copy_(verdict, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            self._verdict = (host, event)
        else:
            self._verdict = (verdict.clone(), None)

    def _distributions_together(
        self,
        pieces: _Pieces,
        names: List[str],
        weights: List[Any],
        grads: List[Any],
        deltas: List[Any],
        hist: bool,
        ok: bool,
        device: Any,
        share: Any = None,
    ) -> Any:
        """Sharded distributions: extremes agreed by one max-reduction, then fine histograms over the agreed edges
        added up by one sum-reduction (each tensor's counts weighed by ``share``, 1 / copies, when parts repeat).
        Both are issued on every rank whatever happened on it (a failure sends values that change nothing and raises
        the fault flag). Returns the faults, summed over ranks."""
        torch = _torch()
        width = 3 * len(names)
        failed = 0.0 if ok else 1.0
        flat = [t for tensors in (grads, weights, deltas) for t in tensors] if ok else []
        extreme = torch.full((width, 2), float("-inf"), dtype=torch.float64, device=device)
        if ok:
            try:
                extreme = S.extremes(flat).to(device)
            except Exception as exc:  # noqa: BLE001
                failed = 1.0
                self._fault = self._fault or exc
        reduced = torch.cat([extreme.reshape(-1), torch.full((1,), failed, dtype=torch.float64, device=device)])
        _all_reduce_max([reduced])  # in place
        extreme = reduced[:-1].reshape(width, 2)
        counts = torch.zeros((width, S.FINE_BINS), dtype=torch.float64, device=device)
        if ok and not failed:
            try:
                lo, hi = S.edges_from(extreme)
                counts = torch.stack([S.histogram(t, lo[i], hi[i], S.FINE_BINS) for i, t in enumerate(flat)]).to(device)
                if share is not None:
                    counts = counts.to(torch.float64) * share.reshape(-1).repeat(3).reshape(-1, 1)
            except Exception as exc:  # noqa: BLE001
                failed = 1.0
                self._fault = self._fault or exc
        (summed,) = _all_reduce_sum([torch.cat([counts.reshape(-1), torch.full((1,), failed, dtype=torch.float64, device=device)])])
        faults = reduced[-1:] + summed[-1:]
        counts = summed[:-1].reshape(width, S.FINE_BINS)
        if ok:
            position = 0
            for kind, tensors in (("grad", grads), ("weight", weights), ("update", deltas)):
                for name, tensor in zip(names, tensors):
                    if tensor is not None:
                        pieces.sharded_dist(f"dist/{kind}/{name}", torch.cat([extreme[position], counts[position]]), hist)
                    position += 1
        return faults

    def _optimizer_rows(self, optimizer: Any, plist: List[int], device: Any) -> Tuple[List[Any], Dict[str, List[int]]]:
        """:meth:`_optimizer_state` as three ``(T, 4)`` blocks with a row for every captured tensor, whatever this
        rank's optimizer state holds (a missing one is zeros): the same layout on every rank. With them, which rows
        this rank has each measure for (``m``, ``v``, ``lr``), for rank 0's records."""
        torch = _torch()
        group_of = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        count = len(plist)
        first: List[Any] = [None] * count
        second: List[Any] = [None] * count
        effective = torch.zeros((count, 4), dtype=torch.float64, device=device)
        present: Dict[str, List[int]] = {"m": [], "v": [], "lr": []}
        totals: List[Any] = []
        for k, i in enumerate(plist):
            p = self.params[i]
            group = group_of.get(id(p))
            if group is None:
                continue
            st = (optimizer.state.get(p) if hasattr(optimizer, "state") else None) or {}
            m = st.get("exp_avg", st.get("momentum_buffer"))
            v = st.get("exp_avg_sq", st.get("square_avg"))
            if hasattr(m, "detach"):
                first[k] = S.local(m)
                present["m"].append(k)
            if hasattr(v, "detach"):
                second[k] = S.local(v)
                present["v"].append(k)
            lr = group.get("lr")
            if lr is None:
                continue
            if "exp_avg_sq" in st and "betas" in group:
                v_local = S.local(st.get("max_exp_avg_sq") if group.get("amsgrad") else st["exp_avg_sq"])
                beta1, beta2 = group["betas"]
                step = _number(st.get("step", 1))
                values = (lr / (1 - beta1**step)) / (v_local.sqrt() / ((1 - beta2**step) ** 0.5) + group.get("eps", 1e-8))
                total, elements = values.sum(), float(values.numel())
            elif "square_avg" in st:
                values = lr / (S.local(st["square_avg"]).sqrt() + group.get("eps", 1e-8))
                total, elements = values.sum(), float(values.numel())
            else:
                elements = float(S.local(p).numel())
                total = torch.as_tensor(float(lr) * elements, dtype=torch.float64)
            totals.append((k, total, elements))
            present["lr"].append(k)
        if totals:
            index = torch.tensor([k for k, _t, _e in totals], device=device)
            effective[index, 0] = torch.stack([torch.as_tensor(t, device=device).to(torch.float64) for _k, t, _e in totals])
            effective[index, 1] = torch.tensor([e for _k, _t, e in totals], dtype=torch.float64, device=device)

        def block(tensors: List[Any]) -> Any:
            if any(t is not None for t in tensors):
                return S.sums(tensors).to(device)
            return torch.zeros((count, 4), dtype=torch.float64, device=device)

        return [block(first), block(second), effective], present

    def _micro_small(self, micro: int, device: Any) -> Any:
        """This rank's share of the noise scale's micro-batch term (``n² · mean |g_i|²`` over its shards), which adds
        up over ranks; zero without gradient accumulation (the two-step estimate would need a collective between
        captures, which sharded parameters never get)."""
        torch = _torch()
        if micro < 2:
            if self.emits and not self._noise_unit_said:
                warn_once(
                    f"noise-sharded:{id(self)}",
                    "Kaimei: with sharded parameters the gradient noise scale needs gradient accumulation (several "
                    "backward passes per step); without it, it is left out.",
                )
            return torch.zeros(1, dtype=torch.float64, device=device)
        sums = self._micro_shared if self._shares() is not None else self._micro
        values = [sums[i] for i in sorted(sums)]
        return ((micro * micro) * torch.stack(values).mean()).reshape(1).to(device=device, dtype=torch.float64)

    def _shares(self) -> Optional[List[float]]:
        """Each watched tensor's weight in a sum over ranks, 1 / the ranks holding the same part of it (see
        ``_copies``); ``None`` when every part is held once (the sums need no weights). Worked out once, at the
        first capture or gradient that asks: the process groups exist by then."""
        if not self._share_known:
            self._share_known = True
            try:
                copies = _copies(self.model, self.params)
            except Exception:  # noqa: BLE001 - counted once, as before
                copies = [1] * len(self.params)
            self._share = [1.0 / c for c in copies] if any(c > 1 for c in copies) else None
        return self._share

    def _should_log_grad_norm(self) -> bool:
        run = self.run
        if "opt/grad_norm" in getattr(run, "_user_keys", ()):
            return False
        if getattr(run, "_clip_seen", False) or getattr(run, "_driver", None) == "transformers":
            return False
        # A global norm from a subset of the tensors would be misread as the model's.
        return len(self.params) == len([1 for p in self._all_params() if getattr(p, "requires_grad", False)])

    def _all_params(self) -> List[Any]:
        if self.model is None:
            return list(self.params)
        return list(self.model.parameters())

    def _deltas(self, optimizer: Any, state: _OptState, plist: List[int], weights: List[Any], grads: List[Any]) -> List[Any]:
        """Each captured tensor's update (``None`` for one no optimizer updated: its update is zero)."""
        torch = _torch()
        deltas: List[Any] = [None] * len(plist)
        if state.before is not None:
            after = [weights[k] for k in state.owned_index]
            before = state.before
            if before:
                torch._foreach_sub_(before, after)
                torch._foreach_neg_(before)
            for k, delta in zip(state.owned_index, before):
                deltas[k] = delta
            return deltas
        owned = self._owned.get(optimizer) or set()
        group_of = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        # By default only the optimizers whose update is known exactly from their state (NAdam or RAdam keep Adam's
        # moments, but step differently).
        known = self.update == "estimate" or _estimable(optimizer)
        for k, i in enumerate(plist):
            p = self.params[i]
            if id(p) not in owned:
                continue
            estimate = None
            if known:
                estimate = _estimated_update(optimizer, group_of.get(id(p)), optimizer.state.get(p), weights[k], grads[k])
            if estimate is None:
                if self.update == "estimate":
                    message = "Kaimei: update=\"estimate\" knows SGD, Adam and AdamW, not %s; its update ratios are left out."
                else:
                    message = (
                        "Kaimei: update ratios are read from SGD, Adam and AdamW state; for %s they are left out "
                        "(watch(..., update=\"exact\") copies the weights before each capture step to get them)."
                    )
                warn_once(f"estimate:{type(optimizer).__name__}", message, type(optimizer).__name__)
                deltas[k] = torch.full_like(weights[k], float("nan"))
            else:
                deltas[k] = estimate
        return deltas

    def _optimizer_state(self, optimizer: Any, plist: List[int]) -> List[Tuple[str, List[str], Any]]:
        """First and second moment norms and the effective step size, as summable ``(sum, count)`` rows."""
        torch = _torch()
        group_of = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        first: List[Tuple[str, Any]] = []
        second: List[Tuple[str, Any]] = []
        effective: List[Tuple[str, Any, Any]] = []
        for i in plist:
            p = self.params[i]
            group = group_of.get(id(p))
            if group is None:
                continue
            st = (optimizer.state.get(p) if hasattr(optimizer, "state") else None) or {}
            name = self.names[i]
            m = st.get("exp_avg", st.get("momentum_buffer"))
            v = st.get("exp_avg_sq", st.get("square_avg"))
            if hasattr(m, "detach"):
                first.append((name, S.local(m)))
            if hasattr(v, "detach"):
                second.append((name, S.local(v)))
            lr = group.get("lr")
            if lr is None:
                continue
            if "exp_avg_sq" in st and "betas" in group:
                v_local = S.local(st.get("max_exp_avg_sq") if group.get("amsgrad") else st["exp_avg_sq"])
                beta1, beta2 = group["betas"]
                step = _number(st.get("step", 1))
                bc1 = 1 - beta1**step
                bc2 = 1 - beta2**step
                values = (lr / bc1) / (v_local.sqrt() / (bc2**0.5) + group.get("eps", 1e-8))
                effective.append((name, values.sum(), float(values.numel())))
            elif "square_avg" in st:
                values = lr / (S.local(st["square_avg"]).sqrt() + group.get("eps", 1e-8))
                effective.append((name, values.sum(), float(values.numel())))
            else:
                count = float(S.local(p).numel())
                effective.append((name, torch.as_tensor(float(lr) * count, dtype=torch.float64), count))
        out: List[Tuple[str, List[str], Any]] = []
        if first:
            out.append(("layers/adam_m_norm", [n for n, _t in first], S.sums([t for _n, t in first])))
        if second:
            out.append(("layers/adam_v_norm", [n for n, _t in second], S.sums([t for _n, t in second])))
        if effective:
            device = self.params[plist[0]].device
            rows = torch.zeros((len(effective), 4), dtype=torch.float64, device=device)
            rows[:, 0] = torch.stack([torch.as_tensor(total, device=device).to(torch.float64) for _n, total, _c in effective])
            rows[:, 1] = torch.tensor([c for _n, _t, c in effective], dtype=torch.float64, device=device)
            out.append(("layers/eff_lr", [n for n, _t, _c in effective], rows))
        return out

    def _distributions(
        self,
        dists: Any,
        names: List[str],
        weights: List[Any],
        grads: List[Any],
        deltas: List[Any],
        hist: bool,
    ) -> None:
        """This rank's tensors' distributions, from samples (sharded ones captured together: see
        :meth:`_distributions_together`)."""
        for kind, tensors in (("grad", grads), ("weight", weights), ("update", deltas)):
            for name, tensor in zip(names, tensors):
                if tensor is not None:
                    dists.add(f"dist/{kind}/{name}", tensor, hist)

    # --- activations, attention, batch norm (detail="full") ---------------------------------------------------------

    def _activation_modules(self) -> List[Tuple[str, Any]]:
        torch = _torch()
        found = []
        for name, module in self.model.named_modules():
            if not name:
                continue
            kind = type(module).__name__
            if kind in _QUIET_MODULES:
                continue
            leaf = not any(True for _ in module.children())
            attention = isinstance(module, torch.nn.MultiheadAttention) or "Attention" in kind
            if not (leaf or attention):
                continue
            if self.patterns and not matches(name, self.patterns):
                continue
            found.append((name, module))
        chosen = select([name for name, _m in found], None, MAX_TENSORS)
        return [found[i] for i in chosen]

    def _arm(self) -> None:
        if self._armed or self._closed or self._closing or self._failed:
            return
        self._armed = True
        self._acts.clear()
        self._attn.clear()
        self._bn.clear()
        self._example = None
        self._micro.clear()
        self._micro_shared.clear()
        self._micro_calls.clear()
        if self.level < 2:
            return
        torch = _torch()
        # Activations, attention and batch norm are rank 0's own records: a rank that records nothing skips them.
        for name, module in self._modules if self.emits else []:
            try:
                if isinstance(module, torch.nn.MultiheadAttention):
                    self._hooks.append(module.register_forward_pre_hook(self._mha_hook(name), with_kwargs=True))
                elif "Attention" in type(module).__name__:
                    self._hooks.append(module.register_forward_hook(self._attention_output_hook(name)))
                else:
                    self._hooks.append(module.register_forward_hook(self._activation_hook(name, module)))
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    self._hooks.append(module.register_forward_pre_hook(self._bn_hook(name)))
            except Exception:  # noqa: BLE001
                continue
        if self.level >= 3:
            if self._example_losses and self.emits:
                self._patch_losses()
            # Micro-batch gradient norms: every rank's, for the noise scale (sharded, they go into the all-reduce).
            for i, p in enumerate(self.params):
                if p.requires_grad:
                    self._hooks.append(p.register_hook(self._grad_hook(i)))

    def _disarm(self) -> None:
        if not self._armed:
            return
        self._armed = False
        while self._hooks:
            handle = self._hooks.pop()
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._unpatch_losses()

    def _activation_hook(self, name: str, module: Any) -> Callable[..., None]:
        kind = type(module).__name__
        saturating = "tanh" if kind in _TANH else "sigmoid" if kind in _SIGMOID else None

        def hook(mod: Any, inputs: Any, output: Any) -> None:
            if name in self._acts or not mod.training or in_own_pass():
                return
            began = time.perf_counter()
            try:
                y = _first_tensor(output)
                if y is None or not y.is_floating_point() or y.numel() == 0:
                    return
                torch = _torch()
                with torch.no_grad():
                    x = y.detach()
                    xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
                    low, high = torch.aminmax(xf)
                    top = torch.maximum(low.abs(), high.abs())
                    # The activation itself is not kept past the hook: a sample and the extremes are. A large one's
                    # mean, spread and shares come from the sample too (the largest value stays exact).
                    sampled = S.sample(xf, self.sample_size, self._generator(x.device))
                    values = xf.reshape(-1) if xf.numel() <= ACT_EXACT else sampled
                    std, mean = torch.std_mean(values, unbiased=False)
                    count = values.numel()
                    zero = (values == 0).sum().to(torch.float64) / count
                    sat = None
                    if saturating == "tanh":
                        sat = (values.abs() >= 0.99).sum().to(torch.float64) / count
                    elif saturating == "sigmoid":
                        sat = ((values <= 0.01) | (values >= 0.99)).sum().to(torch.float64) / count
                    extreme = torch.stack([high, -low]).to(torch.float64)
                self._acts[name] = (mean, std, zero, top, sat, sampled, extreme)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._hook_seconds += time.perf_counter() - began

        return hook

    def _attention_output_hook(self, name: str) -> Callable[..., None]:
        def hook(mod: Any, inputs: Any, output: Any) -> None:
            if name in self._attn or not mod.training or in_own_pass():
                return
            began = time.perf_counter()
            try:
                weights = None
                for item in output if isinstance(output, (tuple, list)) else []:
                    if hasattr(item, "dim") and item.dim() == 4 and item.is_floating_point():
                        weights = item
                if weights is not None:
                    torch = _torch()
                    with torch.no_grad():
                        p = weights.detach().float().clamp_min(1e-30)
                        entropy = -(p * p.log()).sum(-1)
                        self._attn[name] = entropy.mean(dim=(0, 2)).to(torch.float64)
                y = _first_tensor(output)
                if y is not None and name not in self._acts and y.is_floating_point():
                    self._activation_hook(name, mod)(mod, inputs, y)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._hook_seconds += time.perf_counter() - began

        return hook

    def _mha_hook(self, name: str) -> Callable[..., None]:
        def hook(mod: Any, args: Any, kwargs: Any) -> None:
            if name in self._attn or not mod.training or in_own_pass():
                return
            began = time.perf_counter()
            try:
                entropy = _mha_entropy(mod, args, kwargs)
                if entropy is not None:
                    self._attn[name] = entropy
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._hook_seconds += time.perf_counter() - began

        return hook

    def _bn_hook(self, name: str) -> Callable[..., None]:
        def hook(mod: Any, inputs: Any) -> None:
            if name in self._bn or not mod.training or in_own_pass() or getattr(mod, "running_mean", None) is None:
                return
            began = time.perf_counter()
            try:
                x = inputs[0]
                torch = _torch()
                with torch.no_grad():
                    xf = x.detach().float()
                    dims = [d for d in range(xf.dim()) if d != 1]
                    batch_var, batch_mean = torch.var_mean(xf, dim=dims, unbiased=False)
                    running_var = mod.running_var.float() + mod.eps
                    mean_drift = ((batch_mean - mod.running_mean.float()).abs() / running_var.sqrt()).mean()
                    var_drift = ((batch_var + mod.eps) / running_var - 1).abs().mean()
                self._bn[name] = (mean_drift.to(torch.float64), var_drift.to(torch.float64))
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._hook_seconds += time.perf_counter() - began

        return hook

    def _activations(self, pieces: _Pieces, dists: Any) -> None:
        torch = _torch()
        acts = dict(self._acts)
        if acts:
            names = list(acts)
            by_column = list(zip(*[acts[n] for n in names]))
            for key, column in zip(("act_mean", "act_std", "act_zero_frac", "act_max"), (0, 1, 2, 3)):
                pieces.matrix(f"layers/{key}", names, torch.stack([v.to(torch.float64) for v in by_column[column]]))
            saturated = [(n, acts[n][4]) for n in names if acts[n][4] is not None]
            if saturated:
                pieces.matrix("layers/act_sat_frac", [n for n, _v in saturated], torch.stack([v for _n, v in saturated]))
            for name in names:
                dists.add_sample(f"dist/act/{name}", acts[name][5], acts[name][6])
        if self._attn:
            columns: List[str] = []
            values: List[Any] = []
            for name, entropy in self._attn.items():
                columns.extend(f"{name}/head{h}" for h in range(int(entropy.numel())))
                values.append(entropy.reshape(-1))
            pieces.matrix("layers/attn_entropy", columns, torch.cat(values))
        if self._bn:
            names = list(self._bn)
            pieces.matrix("layers/bn_mean_drift", names, torch.stack([self._bn[n][0] for n in names]))
            pieces.matrix("layers/bn_var_drift", names, torch.stack([self._bn[n][1] for n in names]))

    # --- per-example losses and the noise scale (detail="max") -------------------------------------------------------

    def _patch_losses(self) -> None:
        torch = _torch()
        functional = torch.nn.functional
        for name in EXAMPLE_LOSSES:
            original = getattr(functional, name, None)
            if original is None or getattr(original, "__kaimei__", False):
                continue
            wrapper = self._loss_wrapper(original)
            self._loss_patches.append((functional, name, original))
            setattr(functional, name, wrapper)

    def _unpatch_losses(self) -> None:
        while self._loss_patches:
            owner, name, original = self._loss_patches.pop()
            setattr(owner, name, original)

    def _loss_wrapper(self, original: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(original)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if self._example is None and not in_own_pass():
                torch = _torch()
                if torch.is_grad_enabled():
                    began = time.perf_counter()
                    try:
                        self._record_example_loss(original, signature, args, kwargs)
                    except Exception:  # noqa: BLE001
                        pass
                    finally:
                        self._hook_seconds += time.perf_counter() - began
            return result

        wrapper.__kaimei__ = True  # type: ignore[attr-defined]
        wrapper.__wrapped__ = original  # type: ignore[attr-defined]
        return wrapper

    def _record_example_loss(self, original: Callable[..., Any], signature: Any, args: Any, kwargs: Any) -> None:
        torch = _torch()
        bound = signature.bind(*args, **kwargs)
        if bound.arguments.get("reduction", "mean") == "none":
            return
        first = next(iter(bound.arguments))
        value = bound.arguments[first]
        if not hasattr(value, "detach") or value.dim() == 0:
            return
        bound.arguments[first] = value.detach()
        bound.arguments["reduction"] = "none"
        for legacy in ("size_average", "reduce"):
            if legacy in bound.arguments:
                bound.arguments[legacy] = None
        with torch.no_grad():
            per = original(*bound.args, **bound.kwargs)
        if not hasattr(per, "dim") or per.dim() == 0 or per.shape[0] < 2:
            return
        per = per.reshape(per.shape[0], -1).float().mean(dim=1)
        ids = getattr(self.run, "_batch_ids", None)
        self._example = (per, int(per.shape[0]), ids)

    def _examples(self, pieces: _Pieces, dists: Any, hist: bool) -> None:
        torch = _torch()
        found = self._example
        if found is None:
            return
        per, size, ids = found
        dists.add("train/example_loss", per, hist)
        k = min(HARDEST, size)
        top = torch.topk(per, k)
        pieces.raw(("hard", k, ids), torch.cat([top.values.to(torch.float64), top.indices.to(torch.float64)]))

    def _grad_hook(self, index: int) -> Callable[[Any], None]:
        def hook(grad: Any) -> None:
            if in_own_pass():
                return  # a landscape's gradient, not a micro-batch of the training's
            began = time.perf_counter()
            try:
                torch = _torch()
                with torch.no_grad():
                    calls = self._micro_calls.get(index, 0)
                    self._micro_calls[index] = calls + 1
                    square = S.local(grad).detach().float().pow(2).sum().to(torch.float64)
                    self._micro[calls] = self._micro[calls] + square if calls in self._micro else square
                    share = self._shares() if self.mode == "sharded" else None
                    if share is not None:
                        part = square * share[index]
                        self._micro_shared[calls] = self._micro_shared[calls] + part if calls in self._micro_shared else part
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._hook_seconds += time.perf_counter() - began

        return hook

    def _noise_scale(self, optimizer: Any, state: _OptState, grads: List[Any], g_sums: Any) -> None:
        """McCandlish et al. (2018): from micro-batch and whole-batch gradient norms. With gradient accumulation the
        micro-batches of this step are used; otherwise this step's and the next one's gradients. This rank's own
        numbers (sharded parameters captured together take the micro-batch terms in their all-reduce instead)."""
        torch = _torch()
        micro = [self._micro[i] for i in sorted(self._micro)]
        if len(micro) >= 2:
            n = len(micro)
            small = (n * n) * torch.stack(micro).mean()
            big = g_sums[:, 0].sum()
            self._noise_update(n, small, big, state.step, state.when)
            return
        state.noise_prev = [g.detach().clone() if g is not None else None for g in grads]
        state.noise_step = state.step

    def _noise_second_step(self, optimizer: Any, state: _OptState) -> None:
        torch = _torch()
        first = state.noise_prev or []
        state.noise_prev = None
        with torch.no_grad():
            second = [S.local(self.params[i].grad) if self.params[i].grad is not None else None for i in state.plist]
            if len(second) != len(first):
                return
            s1 = sum(g.float().pow(2).sum() for g in first if g is not None)
            s2 = sum(g.float().pow(2).sum() for g in second if g is not None)
            both = sum(((a.float() + b.float()) / 2).pow(2).sum() for a, b in zip(first, second) if a is not None and b is not None)
            if not hasattr(s1, "to"):
                return
            small = (s1 + s2) / 2
        self._noise_update(2, small, both, state.noise_step + 1, now_ms())

    def _noise_update(self, n: int, small: Any, big: Any, step: int, when: int, checked: bool = False) -> Optional[_Pieces]:
        """Keep running averages of the noise and of the squared true gradient, and record their ratio. ``small``
        and ``big`` are whole-model numbers (already summed over shards)."""
        size = self._example[1] if self._example is not None else None
        if size is None:
            configured = getattr(self.run, "config", {}).get("batch_size") if hasattr(self.run, "config") else None
            size = int(configured) if isinstance(configured, (int, float)) and configured > 0 else None
        if size is None and not self._noise_unit_said and self.emits:
            self._noise_unit_said = True
            self.run.define("landscape/noise_scale", goal="none", unit="batches")
        b = float(size or 1)
        pieces = _Pieces()
        pieces.raw(("noise", n, b), _torch().stack([small.reshape(()).to(_torch().float64), big.reshape(()).to(_torch().float64)]))
        if checked:
            # Inside a capture together: it goes with the capture's pieces, after its verdict.
            return pieces
        if self.emits:
            self._send(pieces, step, when)
        return None

    # --- reaching the run ------------------------------------------------------------------------------------------

    def _send(self, pieces: _Pieces, step: int, when: int) -> None:
        if not pieces.tensors:
            return
        torch = _torch()
        flat = torch.cat([t.reshape(-1).to(torch.float64) for t in pieces.tensors])
        event = None
        if flat.is_cuda:
            host = torch.empty(flat.shape, dtype=torch.float64, pin_memory=True)
            host.copy_(flat, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host = flat
        layout = list(pieces.layout)
        engine = self

        def resolve() -> Dict[str, list]:
            if event is not None:
                event.synchronize()
            return engine._read(host.tolist(), layout, step, when)

        emit(self.run, resolve)

    def _read(self, values: List[float], layout: List[Tuple[Any, ...]], step: int, when: int) -> Dict[str, list]:
        out: Dict[str, list] = {"matrices": [], "dists": [], "scalars": [], "events": []}
        at = 0
        same_micro = True
        for entry in layout:
            tag = entry[0]
            if tag == "verdict":
                # A capture of sharded parameters: kept only when every rank's went well.
                ok, _slow, _fast, faults, world, micro_sum, micro_squares = values[at : at + 7]
                at += 7
                if ok < world or faults > 0:
                    return {"matrices": [], "dists": [], "scalars": [], "events": []}
                micro = entry[1]
                same_micro = micro_sum == world * micro and micro_squares == world * micro * micro
                continue
            if tag == "m":
                width = len(entry[2])
                out["matrices"].append((entry[1], entry[2], step, when, values[at : at + width]))
                at += width
            elif tag == "s":
                out["scalars"].append((entry[1], step, when, values[at]))
                at += 1
            elif tag == "d":
                width = 11 + (S.BINS if entry[2] else 0)
                quantiles, hist = S.read_description(values[at : at + width], entry[2])
                out["dists"].append((entry[1], step, when, quantiles, hist))
                at += width
            elif tag == "h":
                width = 2 + S.FINE_BINS
                hi, neg_lo = values[at], values[at + 1]
                counts = values[at + 2 : at + width]
                at += width
                lo = -neg_lo
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    out["dists"].append((entry[1], step, when, [math.nan] * 9, None))
                    continue
                a, b = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
                quantiles = S.quantiles_from_histogram(counts, a, b, lo, hi)
                hist = None
                if entry[2]:
                    width64 = (b - a) / S.BINS
                    hist = ([a + width64 * i for i in range(S.BINS)] + [b], S.coarsen(counts, S.BINS))
                out["dists"].append((entry[1], step, when, quantiles, hist))
            elif tag == "hard":
                k, ids = entry[1], entry[2]
                losses = values[at : at + k]
                positions = [int(v) for v in values[at + k : at + 2 * k]]
                at += 2 * k
                named: List[Any] = list(positions)
                if ids is not None:
                    try:
                        named = [ids[p] if not hasattr(ids, "tolist") else ids.tolist()[p] for p in positions]
                    except Exception:  # noqa: BLE001
                        named = list(positions)
                payload = {
                    "name": "hardest_examples",
                    "ids": [_plain_id(v) for v in named],
                    "losses": losses,
                    "positions": positions,
                    "ids_are_positions": ids is None,
                }
                out["events"].append({"kind": "custom", "step": step, "time": when, "payload": payload})
            elif tag == "noise":
                n, b = entry[1], entry[2]
                small, big = values[at], values[at + 1]
                at += 2
                if not same_micro:
                    continue  # the ranks counted different micro-batches: their terms don't add up
                noise = b * n * (small - big) / (n - 1)
                true = (n * big - small) / (n - 1)
                with self._lock:
                    self._noise[0] = 0.8 * self._noise[0] + 0.2 * noise if self._noise[2] else noise
                    self._noise[1] = 0.8 * self._noise[1] + 0.2 * true if self._noise[2] else true
                    self._noise[2] += 1
                    ratio = self._noise[0] / self._noise[1] if self._noise[1] > 0 else None
                if ratio is not None and math.isfinite(ratio) and ratio > 0:
                    out["scalars"].append(("landscape/noise_scale", step, when, ratio))
        return out

    # --- the end ----------------------------------------------------------------------------------------------------

    def close(self) -> None:
        if self._closed or self._closing:
            return
        if self._collective and not self._failed:
            # The other ranks' next capture all-reduces with this one: it stays for that one, sending zeros and
            # saying it stops, and every rank stops there (see _settle).
            self._closing = True
            self._disarm()
            self._summarise()
            self.emits = False
            return
        self._summarise()
        self._close_now()

    def _close_now(self) -> None:
        self._closed = True
        self._disarm()
        while self._handles:
            handle = self._handles.pop()
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass

    def _summarise(self) -> None:
        if self.emits and self.governor.captures:
            try:
                self.run.summary.update(
                    {
                        "internals": {
                            "detail": self.detail,
                            "tensors": len(self.params),
                            "captures": self.governor.captures,
                            "capture_seconds": round(self.governor.total_capture, 4),
                            "overhead": None if self.governor.last_share is None else round(self.governor.last_share, 5),
                            "every": self.schedule.every * self.schedule.factor,
                        }
                    }
                )
            except Exception:  # noqa: BLE001
                pass


# --- helpers ------------------------------------------------------------------------------------------------------------


def _rank() -> int:
    try:
        import torch.distributed as dist

        return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0
    except Exception:  # noqa: BLE001
        return 0


def _world() -> int:
    try:
        import torch.distributed as dist

        return int(dist.get_world_size()) if dist.is_available() and dist.is_initialized() else 1
    except Exception:  # noqa: BLE001
        return 1


def _device_of(param: Any) -> Any:
    torch = _torch()
    try:
        return S.local(param).device if param is not None else torch.device("cpu")
    except Exception:  # noqa: BLE001
        return torch.device("cpu")


_slots: Dict[Tuple[int, str], int] = {}
_slots_lock = threading.Lock()


def _slot(names: Sequence[str], depth: int) -> Tuple[str, str]:
    """Where in the job's store the ranks' engines for one model agree (each rank's k-th engine for these tensor
    names: the ranks make theirs in the same order), and what each rank says there: the level and the tensors,
    which fix the size of every collective."""
    digest = hashlib.sha1("\n".join(names).encode("utf-8")).hexdigest()[:16]
    with _slots_lock:
        key = (_rank(), digest)
        seen = _slots.get(key, 0)
        _slots[key] = seen + 1
    return f"{digest}/{seen}", f"{depth}:{len(names)}:{digest}"


def _on_backend(flat: Any) -> Any:
    """``flat`` where the default process group's backend reduces it (NCCL only takes CUDA tensors: CPU-offloaded
    parameters' sums go to the current GPU for the collective)."""
    torch = _torch()
    import torch.distributed as dist

    if not flat.is_cuda and torch.cuda.is_available() and str(dist.get_backend()) == "nccl":
        return flat.to(torch.device("cuda", torch.cuda.current_device()))
    return flat


def _all_reduce_sum(tensors: List[Any]) -> List[Any]:
    """Sum each tensor over every rank, in one collective (the tensors are packed together and unpacked)."""
    torch = _torch()
    import torch.distributed as dist

    shapes = [t.shape for t in tensors]
    device = tensors[0].device
    flat = _on_backend(torch.cat([t.reshape(-1).to(torch.float64) for t in tensors]))
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat = flat.to(device)
    out, at = [], 0
    for shape, tensor in zip(shapes, tensors):
        count = int(tensor.numel())
        out.append(flat[at : at + count].reshape(shape))
        at += count
    return out


def _all_reduce_max(tensors: List[Any]) -> List[Any]:
    """Each tensor's elementwise maximum over every rank, in one collective; also written back into ``tensors``."""
    torch = _torch()
    import torch.distributed as dist

    device = tensors[0].device
    flat = _on_backend(torch.cat([t.reshape(-1) for t in tensors]))
    dist.all_reduce(flat, op=dist.ReduceOp.MAX)
    flat = flat.to(device)
    out, at = [], 0
    for tensor in tensors:
        count = int(tensor.numel())
        part = flat[at : at + count].reshape(tensor.shape)
        tensor.copy_(part)
        out.append(part)
        at += count
    return out


def _number(value: Any) -> Any:
    if hasattr(value, "detach"):
        return float(value) if value.device.type == "cpu" else value
    return float(value)


def _steps_done(optimizer: Any) -> int:
    """Updates an optimizer has made already (Adam-like state counts them; 0 when it doesn't say), so watching a
    model halfway through training keeps the schedule's place."""
    try:
        for state in getattr(optimizer, "state", {}).values():
            step = state.get("step") if isinstance(state, dict) else None
            if step is not None:
                value = _number(step)
                return int(value) if isinstance(value, float) else 0
    except Exception:  # noqa: BLE001
        return 0
    return 0


def _first_tensor(output: Any) -> Any:
    if hasattr(output, "is_floating_point"):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if hasattr(item, "is_floating_point"):
                return item
    if isinstance(output, dict) or hasattr(output, "values"):
        try:
            for item in output.values():
                if hasattr(item, "is_floating_point"):
                    return item
        except Exception:  # noqa: BLE001
            return None
    return None


def _plain_id(value: Any) -> Any:
    if isinstance(value, (str, int)):
        return value
    try:
        return value.item()
    except Exception:  # noqa: BLE001
        return str(value)


def _estimable(optimizer: Any) -> bool:
    """Whether the update is read from this optimizer's state by default: ``torch.optim`` SGD, Adam and AdamW."""
    try:
        import torch.optim as optim

        return isinstance(optimizer, (optim.SGD, optim.Adam, optim.AdamW))
    except Exception:  # noqa: BLE001
        return False


def _estimated_update(optimizer: Any, group: Any, state: Any, weight: Any, grad: Any) -> Any:
    """This step's update from the optimizer's state after the step, without a copy of the weights: SGD (with
    momentum, Nesterov and weight decay), Adam and AdamW (with AMSGrad). None for other optimizers."""
    if group is None:
        return None
    torch = _torch()
    lr = group.get("lr")
    if lr is None:
        return None
    lr = float(lr) if not hasattr(lr, "detach") or lr.device.type == "cpu" else lr
    decay = float(group.get("weight_decay") or 0.0)
    sign = 1.0 if group.get("maximize") else -1.0
    kind = type(optimizer).__name__
    state = state or {}
    if "exp_avg" in state and "exp_avg_sq" in state and "betas" in group:
        beta1, beta2 = group["betas"]
        step = _number(state.get("step", 1))
        bc1 = 1 - beta1**step
        bc2 = 1 - beta2**step
        second = state.get("max_exp_avg_sq") if group.get("amsgrad") else state["exp_avg_sq"]
        denom = S.local(second).sqrt() / (math.sqrt(bc2) if isinstance(bc2, float) else bc2.sqrt()) + group.get("eps", 1e-8)
        adam = -(lr / bc1) * S.local(state["exp_avg"]) / denom
        decoupled = kind == "AdamW" or bool(group.get("decoupled_weight_decay"))
        if decoupled and decay:
            # w_after = w_before * (1 - lr * decay) + adam, so the whole update w_after - w_before is this (written
            # without subtracting the weights, which loses the update's digits):
            return (adam - lr * decay * weight) / (1 - lr * decay)
        return adam
    if kind == "SGD" or "momentum" in group:
        # torch.optim.SGD: d = ±grad + decay * w_before; with momentum buf = momentum * buf + (1 - dampening) * d and
        # d = buf (or d + momentum * buf, Nesterov); w_after = w_before - lr * d.
        momentum = float(group.get("momentum") or 0.0)
        buffer = S.local(state.get("momentum_buffer")) if momentum else None
        if buffer is not None and not group.get("nesterov"):
            return -lr * buffer
        if grad is None:
            return torch.zeros_like(weight)
        known = -sign * grad + (momentum * buffer if buffer is not None else 0.0)
        if not decay:
            return -lr * known
        # The decay term holds w_before: w_after = w_before * (1 - lr * decay) - lr * known, so the update
        # w_after - w_before is this (written without subtracting the weights, which loses the update's digits).
        return -lr * (known + decay * weight) / (1 - lr * decay)
    return None


def _mha_entropy(module: Any, args: Any, kwargs: Any) -> Any:
    """Attention entropy per head of an ``nn.MultiheadAttention`` call, computed on the side (fused kernels never
    materialise the weights): the call's queries and keys through the module's own projections, masks applied, on at
    most 8 sequences."""
    torch = _torch()
    names = ("query", "key", "value", "key_padding_mask", "need_weights", "attn_mask", "average_attn_weights", "is_causal")
    given = dict(zip(names, args))
    given.update(kwargs or {})
    query, key = given.get("query"), given.get("key")
    if query is None or key is None or getattr(module, "bias_k", None) is not None or module.add_zero_attn:
        return None
    with torch.no_grad():
        q, k = query.detach(), key.detach()
        if q.dim() == 2:
            q, k = q.unsqueeze(1 if not module.batch_first else 0), k.unsqueeze(1 if not module.batch_first else 0)
        if not module.batch_first:
            q, k = q.transpose(0, 1), k.transpose(0, 1)
        q, k = q[:ATTENTION_SEQUENCES].float(), k[:ATTENTION_SEQUENCES].float()
        e, heads = module.embed_dim, module.num_heads
        d = e // heads
        if module._qkv_same_embed_dim:
            wq, wk = module.in_proj_weight[:e], module.in_proj_weight[e : 2 * e]
        else:
            wq, wk = module.q_proj_weight, module.k_proj_weight
        bias = module.in_proj_bias
        bq = bias[:e] if bias is not None else None
        bk = bias[e : 2 * e] if bias is not None else None
        n, length, source = q.shape[0], q.shape[1], k.shape[1]
        qp = torch.nn.functional.linear(q, wq.float(), None if bq is None else bq.float())
        kp = torch.nn.functional.linear(k, wk.float(), None if bk is None else bk.float())
        qh = qp.view(n, length, heads, d).transpose(1, 2)
        kh = kp.view(n, source, heads, d).transpose(1, 2)
        scores = qh @ kh.transpose(-1, -2) / math.sqrt(d)
        mask = given.get("attn_mask")
        if mask is None and given.get("is_causal"):
            mask = torch.ones(length, source, dtype=torch.bool, device=q.device).triu(1)
        if mask is not None:
            mask = mask.detach()
            if mask.dim() == 3:
                mask = mask.view(-1, heads, length, source)[:n]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(mask, float("-inf"))
            else:
                scores = scores + mask.float()
        padding = given.get("key_padding_mask")
        if padding is not None:
            padding = padding.detach()[:n]
            if padding.dtype == torch.bool:
                scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
            else:
                scores = scores + padding.float()[:, None, None, :]
        probs = torch.softmax(scores, dim=-1).clamp_min(1e-30)
        entropy = -(probs * probs.log()).sum(-1)
        return torch.nanmean(entropy.transpose(0, 1).reshape(heads, -1), dim=1).to(torch.float64)


# --- ranks that record nothing ---------------------------------------------------------------------------------------------


class _Quiet:
    """The run of an engine on a rank that records nothing: it only takes part in a sharded model's collectives."""

    def __init__(self, detail: Optional[str]) -> None:
        self.detail = detail
        self.step = 0
        self._driver: Optional[str] = None
        self.finished = False
        self._user_keys: set = set()
        self._clip_seen = False
        self._batch_ids: Any = None
        self.config: Dict[str, Any] = {}
        self.summary: Dict[str, Any] = {}

    def event(self, *args: Any, **kwargs: Any) -> None:
        pass

    def define(self, *args: Any, **kwargs: Any) -> None:
        pass

    def _capture(self, resolve: Any) -> None:
        pass


def participant(model: Any, detail: Optional[str] = None, **options: Any) -> Optional["TorchEngine"]:
    """For a rank that keeps no run while rank 0 records (the Hugging Face and Lightning adapters): an engine for a
    model with sharded parameters that records nothing and only takes part in each capture's collectives, so rank
    0's capture never waits alone. None for any other model (plain data parallelism needs nothing from the other
    ranks), or at ``detail="metrics"``. Its ``close()`` ends it."""
    if model is None or not hasattr(model, "named_parameters") or level(detail) < 1:
        return None
    try:
        engine = TorchEngine(_Quiet(detail), model, None, detail=detail, **options)
    except Exception:  # noqa: BLE001
        log.debug("Kaimei: a rank's part in the capture couldn't start.", exc_info=True)
        return None
    if engine.mode != "sharded":
        engine.close()
        return None
    engine.emits = False
    return engine


# --- plain loops under autolog ---------------------------------------------------------------------------------------------

_decided: "weakref.WeakKeyDictionary[Any, weakref.WeakSet]" = weakref.WeakKeyDictionary()
_decide_lock = threading.Lock()


def autolog_pre_step(run: Any, optimizer: Any) -> None:
    """For ``kaimei.autolog()``: the first step of an optimizer no watched model covers starts capture for it, with
    the model that owns its parameters (so a plain loop gets per-layer internals and a module tree with no code)."""
    with _decide_lock:
        seen = _decided.get(run)
        if seen is None:
            seen = _decided[run] = weakref.WeakSet()
        if optimizer in seen:
            return
        seen.add(optimizer)
    if level(getattr(run, "detail", None)) < 1:
        return
    for engine in ENGINES.of(run):
        if hasattr(engine, "handles") and engine.handles(optimizer):
            return
    model = find_model(optimizer)
    if model is not None:
        run.watch(model, optimizer)
        return
    named = _named_from_optimizer(optimizer)
    engine = TorchEngine(run, None, optimizer, named=named)
    ENGINES.add(run, engine)


def _is_module(obj: Any, module_type: Any) -> bool:
    try:
        return isinstance(obj, module_type)
    except Exception:  # noqa: BLE001
        return False


def _named_from_optimizer(optimizer: Any) -> List[Tuple[str, Any]]:
    out = []
    for g, group in enumerate(optimizer.param_groups):
        names = group.get("param_names")
        for i, p in enumerate(group["params"]):
            name = names[i] if names and i < len(names) else f"group{g}.param{i}"
            out.append((str(name), p))
    return out


def find_model(optimizer: Any) -> Any:
    """The ``nn.Module`` whose parameters an optimizer updates: of the live modules holding the most of them, the
    smallest, preferring the model over a wrapper (DDP, compiled). Looked up once per optimizer."""
    torch = _torch()
    wanted = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if not wanted:
        return None
    import warnings

    best: Any = None
    best_key: Optional[Tuple[int, int, int]] = None
    try:
        objects = gc.get_objects()
    except Exception:  # noqa: BLE001
        return None
    module_type = torch.nn.Module
    with warnings.catch_warnings():
        # Some objects warn when merely looked at (deprecated aliases); this scan only asks what type they are.
        warnings.simplefilter("ignore")
        modules = [obj for obj in objects if _is_module(obj, module_type)]
    del objects
    for obj in modules:
        try:
            ids = [id(p) for p in obj.parameters()]
        except Exception:  # noqa: BLE001
            continue
        overlap = sum(1 for i in ids if i in wanted)
        if overlap == 0:
            continue
        wrapper = 1 if type(obj).__name__ in ("DistributedDataParallel", "DataParallel", "OptimizedModule") else 0
        key = (overlap, -wrapper, -len(ids))
        if best_key is None or key > best_key:
            best, best_key = obj, key
    return best


__all__ = ["EXAMPLE_LOSSES", "TorchEngine", "autolog_pre_step", "find_model", "participant"]
