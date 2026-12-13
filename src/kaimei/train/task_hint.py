"""What a run knows about its model's task, so that a classifier's checkpoint is read as one.

:func:`kaimei.extract_structure` reads a network it isn't told the task of as a regression. One with several outputs
is then a regression Kaimei can't run, and one with a single logit reports raw scores instead of probabilities. A
training run usually knows better, from what it saw:

- the loss of a backward pass (``kaimei.autolog()``'s PyTorch hook). Cross-entropy or negative log-likelihood means a
  multiclass classifier, binary cross-entropy (with or without logits) a binary one, and mean squared, smooth L1 or
  Huber error a regression. The loss is found by walking back from the value ``backward`` was called on, so a
  regulariser added to it, a division for gradient accumulation and a mixed-precision scale don't hide it;
- a loss module given to ``run.landscape(loss=...)``, or kept by the model as ``loss``, ``loss_fn`` or ``criterion``
  (as a Lightning module often does);
- a Keras model's compiled ``loss``;
- a probe set given its classes (``run.probe(..., classes=...)``): a classifier, binary or multiclass.

:func:`candidates` lists the tasks to try, the most certain first. ``checkpoints.take`` tries them only when a
checkpoint's reading came out a regression, and keeps one only when Kaimei can run it. So a wrong hint leaves the
reading as it was.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

MULTICLASS = "multiclass_classification"
BINARY = "binary_classification"
REGRESSION = "regression"

#: A loss function as autograd names its backward step (the class name, without its version digit).
_GRAD_FNS = (
    ("NllLoss", MULTICLASS),
    ("LogSoftmax", MULTICLASS),
    ("BinaryCrossEntropy", BINARY),
    ("MseLoss", REGRESSION),
    ("SmoothL1Loss", REGRESSION),
    ("HuberLoss", REGRESSION),
)

#: PyTorch's loss modules.
_CRITERIA = {
    "CrossEntropyLoss": MULTICLASS,
    "NLLLoss": MULTICLASS,
    "BCEWithLogitsLoss": BINARY,
    "BCELoss": BINARY,
    "MSELoss": REGRESSION,
    "L1Loss": REGRESSION,
    "SmoothL1Loss": REGRESSION,
    "HuberLoss": REGRESSION,
}

#: Keras losses, by name with the underscores taken out and in lower case (a string, a function or a Loss object).
_KERAS = {
    "sparsecategoricalcrossentropy": MULTICLASS,
    "categoricalcrossentropy": MULTICLASS,
    "categoricalfocalcrossentropy": MULTICLASS,
    "binarycrossentropy": BINARY,
    "binaryfocalcrossentropy": BINARY,
    "meansquarederror": REGRESSION,
    "mse": REGRESSION,
    "meanabsoluteerror": REGRESSION,
    "mae": REGRESSION,
    "huber": REGRESSION,
    "logcosh": REGRESSION,
}

#: How far back from a loss its graph is searched, in steps of autograd.
LIMIT = 16


def from_grad_fn(loss: Any, limit: int = LIMIT) -> Optional[str]:
    """The task a scalar loss's autograd graph says: the first loss function met walking back from it, breadth first."""
    try:
        queue: List[Any] = [loss.grad_fn]
        # Each node met is kept, not only its id: PyTorch makes a node's Python object afresh once the last one
        # is gone, and the memory of a dropped one goes to the next, so a bare id can come back as another node.
        seen: Dict[int, Any] = {}
        while queue and len(seen) < limit:
            node = queue.pop(0)
            if node is None or id(node) in seen:
                continue
            seen[id(node)] = node
            name = type(node).__name__
            for prefix, task in _GRAD_FNS:
                if name.startswith(prefix):
                    return task
            queue.extend(child for child, _index in getattr(node, "next_functions", ()) or ())
    except Exception:  # noqa: BLE001 - a hint is never worth an error in a training loop
        return None
    return None


def from_criterion(loss: Any) -> Optional[str]:
    """The task a PyTorch loss module stands for (``None`` for anything else, a function included)."""
    return _CRITERIA.get(type(loss).__name__) if loss is not None else None


def _keras_name(loss: Any) -> str:
    if isinstance(loss, str):
        return loss
    name = getattr(loss, "name", None) or getattr(loss, "__name__", None)
    return str(name) if name else type(loss).__name__


def from_model(model: Any) -> Optional[str]:
    """The task the model itself says: a Keras model's compiled loss, or a loss module it keeps."""
    if model is None:
        return None
    for attribute in ("loss", "loss_fn", "criterion"):
        try:
            loss = getattr(model, attribute, None)
        except Exception:  # noqa: BLE001 - a property that raises
            continue
        if loss is None or isinstance(loss, (dict, list, tuple)):
            continue
        task = from_criterion(loss)
        if task is None:
            names = {_keras_name(loss), type(loss).__name__}
            task = next((_KERAS[key] for key in (n.replace("_", "").lower() for n in names) if key in _KERAS), None)
        if task is not None:
            return task
    return None


def candidates(run: Any, model: Any) -> List[str]:
    """The tasks to read ``model`` with, the most certain first: what the model says, the loss training used, then
    the probe sets given classes. A regression among them means the model isn't a classifier."""
    found: List[str] = []

    def add(task: Optional[str]) -> None:
        if task and task not in found:
            found.append(task)

    add(from_model(model))
    add(getattr(run, "_loss_task", None))
    for probe in list(getattr(run, "_probes", None) or []):
        classes = getattr(probe, "classes", None)
        if getattr(probe, "task", None) == "classification" and classes:
            # Two classes may be two logits (cross-entropy) or one (binary cross-entropy): try both.
            add(MULTICLASS)
            if len(classes) == 2:
                add(BINARY)
    return found


__all__ = ["BINARY", "MULTICLASS", "REGRESSION", "candidates", "from_criterion", "from_grad_fn", "from_model"]
