"""A PyTorch model's modes around a pass Kaimei makes of it itself (a probe set's evaluation, a landscape's): the pass
is told apart from the training's own, and every module is put back in the mode it was found in."""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, List, Tuple

from ._util import log

_lock = threading.Lock()
_depth = 0


@contextlib.contextmanager
def own_pass() -> Iterator[None]:
    """While Kaimei runs the model itself. The hooks ``run.watch`` arms for a training step leave these passes alone
    whatever mode their layers are in: a landscape puts batch norms in training mode, and takes gradients, between
    two steps of the training.

    The mark is the process's, not the calling thread's: PyTorch runs a backward pass, and the hooks on its tensors,
    on a worker thread of its own for a model on a GPU, and data-parallel replicas run on theirs. The training
    thread is the one inside this, so nothing of the training is passing through the hooks meanwhile."""
    global _depth
    with _lock:
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1


def in_own_pass() -> bool:
    """Whether Kaimei is running a model itself (see :func:`own_pass`), on whichever thread."""
    return _depth > 0


def modes_of(model: Any) -> List[Tuple[Any, bool]]:
    """Every module of ``model`` with the mode it is in, parents before their children."""
    return [(module, bool(module.training)) for module in model.modules()]


def put_back(modes: List[Tuple[Any, bool]]) -> None:
    """Each module back in the mode :func:`modes_of` found it in.

    A module in another mode is asked through its own ``train()``, parents first, as a training loop asks: one that
    does more there than keep a flag does it (a LoRA layer that merges its weights for ``eval()`` takes them apart
    again; a layer that cached something for evaluation drops it). Then every flag is made exactly what it was: a
    layer in eval mode inside a training model (frozen) stays so, and so does one whose ``train()`` answers
    otherwise. Never raises."""
    for module, mode in modes:
        if bool(module.training) != mode:
            try:
                module.train(mode)
            except Exception:  # noqa: BLE001 - the flags are put back all the same
                log.debug("Kaimei: a module's train() failed while its mode was put back", exc_info=True)
    for module, mode in modes:
        if bool(module.training) != mode:
            module.training = mode


__all__ = ["in_own_pass", "modes_of", "own_pass", "put_back"]
