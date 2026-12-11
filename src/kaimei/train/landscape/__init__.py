"""Loss landscapes and the optimizer's trajectory, computed in your process (Kaimei has no GPU workers).

During a run::

    run.landscape("step-probe", every=1000, loss=loss_fn, data=val_set)    # landscape/step_probe/x0.25 … x4
    run.landscape("sharpness", every="epoch", loss=loss_fn, data=val_set)  # landscape/sharpness, stability_line
    run.landscape("trajectory", at="end", loss=loss_fn, data=val_set)      # snapshots now, the plane at finish()
    run.landscape("random-plane", loss=loss_fn, data=val_set)              # now, around the current weights

On its own (nothing is sent)::

    from kaimei.train.landscape import calculate
    body = calculate("random-plane", model, val_set, loss=loss_fn, resolution=21)

and afterwards from saved checkpoints: ``kaimei landscape --run <id> --checkpoints <dir> --loss pkg.mod:loss_fn
--data pkg.mod:eval_batches --kind pca-plane``.

``loss`` is ``loss(model, batch)`` (a PyTorch loss module is called as ``loss(model(x), y)``); ``data`` is evaluation
data the fixed batches are chosen from by ``seed`` (``batches=4``), and their fingerprint is stored with every
result. Every landscape is a slice through two of millions of directions: an illustration, not a proof. NumPy is
needed (``pip install "kaimei[train]"``).

A PyTorch model's batch-norm layers are evaluated on each evaluation batch's own statistics, as they were trained
(``batchnorm="batch"``; ``"running"`` for their running statistics: see :mod:`kaimei.train.landscape.models`). A
trajectory plane comes at two zoom levels, the whole path and a finer grid around its end (``levels=``).
"""

from __future__ import annotations

from typing import Any

from .data import EvalSet, fingerprint, fixed_batches
from .methods import (
    compute,
    density,
    evaluate,
    grid,
    hutchinson,
    lanczos,
    line,
    noise_scale,
    path_zooms,
    pca_plane,
    random_directions,
    range_zooms,
    step_probe,
    top_eigenvalues,
    zoom_levels,
)
from .models import (
    FunctionalModel,
    JaxModel,
    KerasModel,
    Model,
    ProtocolModel,
    SklearnModel,
    TorchModel,
    VectorModel,
    as_model,
)
from .snapshots import Snapshots


def calculate(
    kind: str,
    model: Any,
    data: Any = None,
    *,
    loss: Any = None,
    layers: Any = None,
    batches: int = 4,
    batch_size: Any = None,
    seed: int = 0,
    batchnorm: str = "batch",
    **options: Any,
) -> Any:
    """One landscape of ``model`` without a run: the body ``POST /v1/runs/{id}/landscapes`` takes for
    ``random-plane``, ``line`` (``start=``, ``end=`` as lists of arrays) and ``hessian``, or ``pca-plane`` with
    ``snapshots=`` (a :class:`Snapshots`); ``noise-scale`` returns its numbers. The model is left exactly as it was.
    ``batchnorm`` says how a PyTorch model's batch-norm layers are evaluated: on each evaluation batch's own
    statistics (``"batch"``) or on their running statistics (``"running"``); ``levels=`` how many zoom levels a plane
    gets."""
    adapter = as_model(model, loss=loss, layers=layers, batchnorm=batchnorm)
    evalset = EvalSet([None], seed, "none") if data is None else fixed_batches(data, batches=batches, batch_size=batch_size, seed=seed)
    if kind == "noise-scale":
        return noise_scale(adapter, evalset)
    if kind == "line":
        for end in ("start", "end"):
            if end in options and isinstance(options[end], (list, tuple)):
                options[end] = adapter.from_numpy(list(options[end]))
    return compute(kind, adapter, evalset, seed=seed, **options)


__all__ = [
    "EvalSet",
    "FunctionalModel",
    "JaxModel",
    "KerasModel",
    "Model",
    "ProtocolModel",
    "Snapshots",
    "SklearnModel",
    "TorchModel",
    "VectorModel",
    "as_model",
    "calculate",
    "compute",
    "density",
    "evaluate",
    "fingerprint",
    "fixed_batches",
    "grid",
    "hutchinson",
    "lanczos",
    "line",
    "noise_scale",
    "path_zooms",
    "pca_plane",
    "random_directions",
    "range_zooms",
    "step_probe",
    "top_eigenvalues",
    "zoom_levels",
]
