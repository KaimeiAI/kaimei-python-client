"""A trajectory's snapshots, taken off the training thread.

Taking a snapshot whole on the training thread (copying the weights to the host, comparing them with the first
snapshot, writing the difference to disk) cost ResNet-50 about 0.2 s every 10 updates: a quarter of its training
time while the trajectory was young. Now the training thread only starts the copy, and one writer thread does the
rest. A PyTorch model's weights go to pinned host memory asynchronously: the GPU copies them in its stream's order,
before the next update changes them, and the training thread waits for nothing. Other models are copied as before.
One snapshot is in flight at a time: :meth:`Collector.take` says when the writer still holds the last one.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, List, Optional, Tuple

from .._util import log, warn_once
from .models import Model, TorchModel
from .snapshots import Snapshots

#: Host memory pinned for a PyTorch model's snapshots at most. A larger model is copied to ordinary host memory, the
#: training thread waiting for that copy (and the default schedule slowing to stay under the overhead budget).
PIN_LIMIT = 1 << 30


class Collector:
    """Hands a trajectory's snapshots to one writer thread, which stores them in ``store``; ``on_thinned`` runs (on
    the writer thread) when storing one thinned the store."""

    def __init__(self, store: Snapshots, model: Model, on_thinned: Callable[[], None]) -> None:
        self.store = store
        self.model = model
        self.on_thinned = on_thinned
        self._cond = threading.Condition()
        self._pending: Optional[Tuple[int, Callable[[], List[Any]]]] = None
        self._working = False
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self._buffers: Optional[List[Any]] = None
        self._fast: Optional[bool] = None

    @property
    def busy(self) -> bool:
        """The writer still holds a snapshot (and, for a PyTorch model, the host memory it was copied into)."""
        return self._pending is not None or self._working

    def take(self, step: int, wait: bool) -> bool:
        """Copy the weights at ``step`` for the writer. When it still holds the last snapshot this waits for it
        (``wait``), or takes nothing and returns False."""
        with self._cond:
            if self.busy and not wait:
                return False
            self._wait_idle()
            if self._closed:
                return False
        ready = self._capture()
        with self._cond:
            self._pending = (int(step), ready)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name="kaimei-landscape-snapshots", daemon=True)
                self._thread.start()
            self._cond.notify_all()
        return True

    def flush(self) -> None:
        """Wait until every snapshot taken is stored."""
        with self._cond:
            self._wait_idle()

    def close(self) -> None:
        """Store what was taken, then stop the writer."""
        with self._cond:
            self._wait_idle()
            self._closed = True
            self._cond.notify_all()

    def _wait_idle(self) -> None:
        while self.busy and self._thread is not None and self._thread.is_alive():
            self._cond.wait(1.0)

    # --- the training thread's part ---------------------------------------------------------------------------------

    def _capture(self) -> Callable[[], List[Any]]:
        """Copy the weights now; the function returned gives them as arrays (on the writer thread)."""
        model = self.model
        if isinstance(model, TorchModel) and self._torch_fast(model):
            return self._torch_capture(model)
        arrays = model.numpy(model.get())
        return lambda: arrays

    def _torch_fast(self, model: TorchModel) -> bool:
        """Plain tensors on the CPU or a CUDA GPU (not sharded or subclassed ones, which are copied as before)."""
        if self._fast is None:
            import torch

            self._fast = all(type(p) in (torch.Tensor, torch.nn.Parameter) and p.device.type in ("cpu", "cuda") for p in model.params)
        return self._fast

    def _torch_capture(self, model: TorchModel) -> Callable[[], List[Any]]:
        import torch

        params = model.params
        if self._buffers is None:
            size = sum(p.numel() * p.element_size() for p in params)
            pin = size <= PIN_LIMIT and any(p.is_cuda for p in params)
            try:
                self._buffers = [torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=pin and p.is_cuda) for p in params]
            except RuntimeError:  # pinned memory refused (a locked-memory limit): ordinary host memory
                self._buffers = [torch.empty(p.shape, dtype=p.dtype, device="cpu") for p in params]
        buffers = self._buffers
        with torch.no_grad():
            for buffer, p in zip(buffers, params):
                buffer.copy_(p.detach(), non_blocking=p.is_cuda and buffer.is_pinned())
        events = []
        for device in {p.device for p in params if p.is_cuda}:
            with torch.cuda.device(device):
                event = torch.cuda.Event()
                event.record()
                events.append(event)

        def ready() -> List[Any]:
            for event in events:
                event.synchronize()
            return [b.numpy() if b.dtype == torch.float32 else b.float().numpy() for b in buffers]

        return ready

    # --- the writer -------------------------------------------------------------------------------------------------

    def _work(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait()
                if self._pending is None:
                    return
                step, ready = self._pending
                self._pending = None
                self._working = True
            try:
                if self.store.add(step, ready()):
                    self.on_thinned()
            except Exception as exc:  # noqa: BLE001 - a landscape must never stop training
                warn_once("landscape:pca-plane", "Kaimei: a %s landscape failed: %s", "pca-plane", exc)
                log.debug("Kaimei: a trajectory snapshot failed", exc_info=True)
            finally:
                with self._cond:
                    self._working = False
                    self._cond.notify_all()


__all__ = ["PIN_LIMIT", "Collector"]
