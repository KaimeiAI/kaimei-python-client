"""What a landscape needs of a model: read and set its parameters, and evaluate its loss on a batch.

Any object with three methods takes part (the protocol)::

    class MyModel:
        def params(self): ...            # a list of arrays
        def set_params(self, arrays): ...
        def loss(self, batch): ...       # a number
        # optional, for Hessians, sharpness and the noise scale:
        def grad(self, batch): ...       # a list of arrays (or (loss, arrays))
        def hvp(self, batch, vector): ...

:func:`as_model` wraps that, and also takes a PyTorch module (with ``loss=``), a Keras model, a JAX pytree (with
``loss=``), a scikit-learn estimator with ``coef_`` (or an MLP's ``coefs_``), a parameter dict with a functional
``loss(params, batch)`` (what ``kaimei landscape`` uses), or a plain vector with a scipy-style ``fun``. Each adapter
keeps the model's parameters as they were: :meth:`Model.keep` and :meth:`Model.restore` put them back bit for bit.

PyTorch runs everything on the model's device (vectors are lists of tensors); the others work in NumPy float64.

**Batch norm.** A layer that keeps running statistics was trained on each batch's own: its running statistics
describe the activations of the weights it has now, not of the weights a landscape moves it to. So a PyTorch model
is evaluated with those layers on the evaluation batch's statistics (``batchnorm="batch"``, the default) and
everything else in evaluation mode; ``batchnorm="running"`` evaluates them on the running statistics, as every
version up to 0.25.0 did. A layer you froze (in eval mode while the model trains) stays on its running statistics, as
it trains. Keras models are evaluated on their moving statistics either way (Keras takes ``training=`` for the whole
call, so batch statistics would turn dropout on with them).
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .._modes import modes_of, own_pass, put_back
from .._util import warn_once
from ..capture.internals import select
from .data import batch_size

Vector = List[Any]
#: How layers that keep running statistics are evaluated (``batchnorm=``).
BATCHNORM = ("batch", "running")


def _batchnorm(value: Any) -> str:
    if value not in BATCHNORM:
        raise ValueError(
            'batchnorm is "batch" (layers with running statistics use the evaluation batch\'s own) or "running".'
        )
    return str(value)


class Model:
    """The interface the landscape methods use. Vectors are lists of arrays shaped like the parameters."""

    names: List[str]
    framework = "array"
    exact_hvp = False

    # --- the protocol ---------------------------------------------------------------------------------------------

    def get(self) -> Vector:
        """A copy of the (selected) parameters."""
        raise NotImplementedError

    def set(self, vector: Vector) -> None:
        raise NotImplementedError

    def loss(self, batch: Any) -> float:
        raise NotImplementedError

    def metrics(self, batch: Any, fns: Dict[str, Callable[..., Any]]) -> Dict[str, float]:
        return {name: float(fn(self.target(), batch)) for name, fn in fns.items()}

    def target(self) -> Any:
        """What a metric function receives as its first argument (the model object)."""
        return self

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        """The loss and its gradient; by central differences unless the model offers better."""
        return self._fd_grad(batch)

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        """A Hessian-vector product; by central differences of the gradient unless the model offers better."""
        return self._fd_hvp(batch, vector)

    # --- keeping and restoring ----------------------------------------------------------------------------------------

    def keep(self) -> Any:
        return self.get()

    def restore(self, kept: Any) -> None:
        self.set(kept)

    @contextlib.contextmanager
    def evaluating(self) -> Iterator[None]:
        """Evaluation mode for the block (dropout off; batch norm as ``batchnorm=`` says, see the module), and the
        parameters put back exactly afterwards."""
        kept = self.keep()
        try:
            yield
        finally:
            self.restore(kept)

    def batchnorm_used(self) -> Optional[str]:
        """How layers that keep running statistics were evaluated since this was last asked: ``"batch"`` (on each
        evaluation batch's own), ``"running"``, or None for a model without such layers."""
        return None

    # --- vectors (NumPy) ---------------------------------------------------------------------------------------------

    def combine(self, terms: Sequence[Tuple[float, Vector]]) -> Vector:
        """Σ coefficient × vector."""
        import numpy as np

        out = [np.zeros_like(np.asarray(a, dtype=np.float64)) for a in terms[0][1]]
        for coefficient, vector in terms:
            if coefficient == 0:
                continue
            for o, a in zip(out, vector):
                o += coefficient * np.asarray(a, dtype=np.float64)
        return out

    def set_combination(self, terms: Sequence[Tuple[float, Vector]]) -> None:
        self.set(self.combine(terms))

    def dot(self, a: Vector, b: Vector) -> float:
        import numpy as np

        return float(sum(float(np.vdot(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))) for x, y in zip(a, b)))

    def norm(self, a: Vector) -> float:
        return math.sqrt(max(self.dot(a, a), 0.0))

    def random(self, seed: int, kind: str = "normal") -> Vector:
        import numpy as np

        rng = np.random.default_rng(seed)
        shapes = [np.shape(p) for p in self.get()]
        if kind == "rademacher":
            return [rng.integers(0, 2, size=s).astype(np.float64) * 2 - 1 for s in shapes]
        return [rng.standard_normal(size=s) for s in shapes]

    def zeros(self) -> Vector:
        import numpy as np

        return [np.zeros(np.shape(p)) for p in self.get()]

    def numpy(self, vector: Vector) -> List[Any]:
        import numpy as np

        return [np.asarray(a, dtype=np.float32) for a in vector]

    def from_numpy(self, arrays: Sequence[Any]) -> Vector:
        import numpy as np

        return [np.asarray(a, dtype=np.float64) for a in arrays]

    def shapes(self) -> List[Tuple[int, ...]]:
        import numpy as np

        return [tuple(np.shape(p)) for p in self.get()]

    def count(self) -> int:
        import numpy as np

        return int(sum(int(np.prod(s)) if s else 1 for s in self.shapes()))

    # --- central differences, for models without gradients -----------------------------------------------------

    def _fd_grad(self, batch: Any) -> Tuple[float, Vector]:
        import numpy as np

        if self.count() > 20_000:
            raise NotImplementedError(
                "this model offers no gradient, and central differences over more than 20,000 parameters would take "
                "too long; give the model a grad(batch) method."
            )
        center = [np.array(a, dtype=np.float64) for a in self.get()]
        base = self.loss(batch)
        grads = [np.zeros_like(a) for a in center]
        try:
            for t, array in enumerate(center):
                flat = array.reshape(-1)
                out = grads[t].reshape(-1)
                for i in range(flat.size):
                    h = 1e-5 * max(1.0, abs(float(flat[i])))
                    old = flat[i]
                    flat[i] = old + h
                    self.set(center)
                    up = self.loss(batch)
                    flat[i] = old - h
                    self.set(center)
                    down = self.loss(batch)
                    flat[i] = old
                    out[i] = (up - down) / (2 * h)
        finally:
            self.set(center)
        return base, grads

    def _fd_hvp(self, batch: Any, vector: Vector) -> Vector:
        center = self.get()
        size = self.norm(vector)
        if size == 0:
            return self.zeros()
        eps = 1e-4 * max(1.0, self.norm(center)) / size
        try:
            self.set_combination([(1.0, center), (eps, vector)])
            _l, up = self.grad(batch)
            self.set_combination([(1.0, center), (-eps, vector)])
            _l, down = self.grad(batch)
        finally:
            self.set(center)
        return self.combine([(0.5 / eps, up), (-0.5 / eps, down)])


# --- the protocol, as given --------------------------------------------------------------------------------------------


class ProtocolModel(Model):
    """Any object with ``params()``, ``set_params(arrays)`` and ``loss(batch)`` (``grad`` and ``hvp`` optional)."""

    def __init__(self, obj: Any, names: Optional[Sequence[str]] = None) -> None:
        self.obj = obj
        count = len(list(obj.params()))
        self.names = list(names) if names is not None else [f"param{i}" for i in range(count)]
        self.exact_hvp = hasattr(obj, "hvp")

    def target(self) -> Any:
        return self.obj

    def get(self) -> Vector:
        import numpy as np

        return [np.array(a, dtype=np.float64, copy=True) for a in self.obj.params()]

    def set(self, vector: Vector) -> None:
        self.obj.set_params([a.copy() if hasattr(a, "copy") else a for a in vector])

    def loss(self, batch: Any) -> float:
        return float(self.obj.loss(batch))

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        if not hasattr(self.obj, "grad"):
            return self._fd_grad(batch)
        got = self.obj.grad(batch)
        if isinstance(got, tuple) and len(got) == 2 and not hasattr(got[0], "shape"):
            return float(got[0]), self.from_numpy(got[1])
        return self.loss(batch), self.from_numpy(got)

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        if hasattr(self.obj, "hvp"):
            return self.from_numpy(self.obj.hvp(batch, vector))
        return self._fd_hvp(batch, vector)


class VectorModel(Model):
    """A plain parameter vector and a scipy-style objective ``fun(x, *args)`` (``jac`` and ``hessp`` optional). The
    batch is ignored: the objective is the same everywhere."""

    def __init__(
        self,
        x0: Any,
        fun: Callable[..., Any],
        jac: Optional[Callable[..., Any]] = None,
        hessp: Optional[Callable[..., Any]] = None,
        args: Sequence[Any] = (),
    ) -> None:
        import numpy as np

        self.x = np.array(x0, dtype=np.float64).reshape(-1)
        self.fun, self.jac, self.hessp, self.args = fun, jac, hessp, tuple(args)
        self.names = ["x"]
        self.exact_hvp = hessp is not None

    def get(self) -> Vector:
        return [self.x.copy()]

    def set(self, vector: Vector) -> None:
        import numpy as np

        self.x = np.array(vector[0], dtype=np.float64).reshape(-1)

    def loss(self, batch: Any) -> float:
        return float(self.fun(self.x, *self.args))

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        import numpy as np

        if self.jac is None:
            return self._fd_grad(batch)
        return self.loss(batch), [np.asarray(self.jac(self.x, *self.args), dtype=np.float64).reshape(-1)]

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        import numpy as np

        if self.hessp is not None:
            return [np.asarray(self.hessp(self.x, np.asarray(vector[0]), *self.args), dtype=np.float64).reshape(-1)]
        return self._fd_hvp(batch, vector)


class SklearnModel(Model):
    """A scikit-learn estimator's coefficients (``coef_``/``intercept_``, or an MLP's ``coefs_``/``intercepts_``).
    The loss is ``loss(estimator, (X, y))`` when given; otherwise the log loss of a classifier with
    ``predict_proba``, or the mean squared error of ``predict``."""

    def __init__(self, estimator: Any, loss: Optional[Callable[..., Any]] = None, layers: Any = None) -> None:
        from ..capture.trees import coefficient_tensors

        self.estimator = estimator
        self.loss_fn = loss
        tensors = coefficient_tensors(estimator)
        if not tensors:
            raise ValueError(f"{type(estimator).__name__} has no coefficients (coef_ or coefs_) to move.")
        self.all_names = [name for name, _a in tensors]
        self.chosen = select(self.all_names, layers, 0)
        self.names = [self.all_names[i] for i in self.chosen]
        self.mlp = hasattr(estimator, "coefs_")

    def target(self) -> Any:
        return self.estimator

    def _arrays(self) -> List[Any]:
        from ..capture.trees import coefficient_tensors

        return [a for _n, a in coefficient_tensors(self.estimator)]

    def get(self) -> Vector:
        arrays = self._arrays()
        return [arrays[i].copy() for i in self.chosen]

    def set(self, vector: Vector) -> None:
        import numpy as np

        arrays = self._arrays()
        for i, value in zip(self.chosen, vector):
            arrays[i] = np.asarray(value, dtype=np.float64).reshape(arrays[i].shape)
        est = self.estimator
        if self.mlp:
            est.coefs_ = [arrays[2 * k] for k in range(len(arrays) // 2)]
            est.intercepts_ = [arrays[2 * k + 1] for k in range(len(arrays) // 2)]
            return
        old = np.asarray(est.coef_)
        est.coef_ = arrays[0].reshape(old.shape).astype(old.dtype, copy=False)
        if len(arrays) > 1 and getattr(est, "intercept_", None) is not None:
            shape = np.shape(est.intercept_)
            est.intercept_ = arrays[1].reshape(shape) if shape else float(arrays[1].reshape(-1)[0])

    def loss(self, batch: Any) -> float:
        import numpy as np

        if self.loss_fn is not None:
            return float(self.loss_fn(self.estimator, batch))
        x, y = batch[0], batch[1]
        est = self.estimator
        if hasattr(est, "predict_proba") and hasattr(est, "classes_"):
            proba = np.clip(np.asarray(est.predict_proba(x), dtype=np.float64), 1e-15, 1.0)
            index = np.searchsorted(est.classes_, np.asarray(y))
            return float(-np.mean(np.log(proba[np.arange(len(index)), index])))
        prediction = np.asarray(est.predict(x), dtype=np.float64)
        return float(np.mean((prediction.reshape(len(prediction), -1) - np.asarray(y, dtype=np.float64).reshape(len(prediction), -1)) ** 2))


class JaxModel(Model):
    """A JAX pytree of parameters and ``loss(params, batch)``; gradients and Hessian-vector products are exact
    (``jax.grad`` and forward-over-reverse)."""

    framework = "jax"
    exact_hvp = True

    def __init__(self, params: Any, loss: Callable[[Any, Any], Any], layers: Any = None) -> None:
        import jax

        self.loss_fn = loss
        leaves, self.treedef = jax.tree_util.tree_flatten(params)
        paths = [jax.tree_util.keystr(path) for path, _leaf in jax.tree_util.tree_flatten_with_path(params)[0]]
        self.all_names = [_dotted(p) for p in paths]
        self.leaves = list(leaves)
        self.chosen = select(self.all_names, layers, 0)
        self.names = [self.all_names[i] for i in self.chosen]
        self._grad = jax.jit(jax.value_and_grad(self._loss_of))

    @property
    def params(self) -> Any:
        """The pytree as it is now (the original is never changed; ``set`` makes a new one)."""
        import jax

        return jax.tree_util.tree_unflatten(self.treedef, self.leaves)

    def _tree(self, chosen_leaves: Sequence[Any]) -> Any:
        import jax

        leaves = list(self.leaves)
        for i, leaf in zip(self.chosen, chosen_leaves):
            leaves[i] = leaf
        return jax.tree_util.tree_unflatten(self.treedef, leaves)

    def _loss_of(self, chosen_leaves: Sequence[Any], batch: Any) -> Any:
        return self.loss_fn(self._tree(chosen_leaves), batch)

    def get(self) -> Vector:
        import numpy as np

        return [np.array(self.leaves[i], dtype=np.float64) for i in self.chosen]

    def set(self, vector: Vector) -> None:
        import jax.numpy as jnp

        for i, value in zip(self.chosen, vector):
            self.leaves[i] = jnp.asarray(value, dtype=self.leaves[i].dtype).reshape(self.leaves[i].shape)

    def keep(self) -> Any:
        return list(self.leaves)

    def restore(self, kept: Any) -> None:
        self.leaves = list(kept)

    def loss(self, batch: Any) -> float:
        return float(self.loss_fn(self.params, batch))

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        import numpy as np

        value, grads = self._grad([self.leaves[i] for i in self.chosen], batch)
        return float(value), [np.asarray(g, dtype=np.float64) for g in grads]

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        import jax
        import jax.numpy as jnp
        import numpy as np

        primals = [self.leaves[i] for i in self.chosen]
        tangents = [jnp.asarray(v, dtype=p.dtype).reshape(p.shape) for p, v in zip(primals, vector)]

        def gradient(leaves: Any) -> Any:
            return jax.grad(self._loss_of)(leaves, batch)

        _g, product = jax.jvp(gradient, (primals,), (tangents,))
        return [np.asarray(p, dtype=np.float64) for p in product]


class KerasModel(Model):
    """A Keras 3 model's trainable weights. The loss is ``loss(model, (x, y))`` when given, else the model's compiled
    loss. Gradients through the backend (PyTorch, TensorFlow or JAX); Hessian-vector products by central
    differences of them. Batch-norm layers are evaluated on their moving statistics (see the module)."""

    framework = "keras"

    def __init__(
        self, model: Any, loss: Optional[Callable[..., Any]] = None, layers: Any = None, batchnorm: str = "batch"
    ) -> None:
        self.model = model
        self.loss_fn = loss
        self.variables = list(model.trainable_weights)
        self.all_names = [str(getattr(v, "path", None) or getattr(v, "name", f"w{i}")).replace("/", ".") for i, v in enumerate(self.variables)]
        self.chosen = select(self.all_names, layers, 0)
        self.names = [self.all_names[i] for i in self.chosen]
        self.batchnorm = _batchnorm(batchnorm)
        if self.batchnorm == "batch" and self._has_batchnorm():
            warn_once(
                "landscape-keras-batchnorm",
                "Kaimei: a landscape evaluates a Keras model's batch-norm layers on their moving statistics (each "
                "batch's own only for PyTorch models), so points far from the final weights may read higher than the "
                'run was there. Pass batchnorm="running" to say so yourself and not see this again.',
            )

    def target(self) -> Any:
        return self.model

    def _has_batchnorm(self) -> bool:
        try:
            flatten = getattr(self.model, "_flatten_layers", None)
            layers = list(flatten()) if callable(flatten) else list(getattr(self.model, "layers", None) or [])
        except Exception:  # noqa: BLE001 - a model whose layers can't be listed is taken to have none
            return False
        return any("BatchNorm" in type(layer).__name__ for layer in layers)

    def batchnorm_used(self) -> Optional[str]:
        return "running" if self._has_batchnorm() else None

    def get(self) -> Vector:
        import numpy as np

        return [np.array(self.variables[i].numpy(), dtype=np.float64) for i in self.chosen]

    def set(self, vector: Vector) -> None:
        import numpy as np

        for i, value in zip(self.chosen, vector):
            variable = self.variables[i]
            variable.assign(np.asarray(value).astype(variable.dtype).reshape(tuple(variable.shape)))

    def keep(self) -> Any:
        return [v.numpy().copy() for v in self.variables]

    def restore(self, kept: Any) -> None:
        for variable, value in zip(self.variables, kept):
            variable.assign(value)

    def _loss_value(self, batch: Any) -> Any:
        if self.loss_fn is not None:
            return self.loss_fn(self.model, batch)
        import keras

        x, y = batch[0], batch[1]
        prediction = self.model(x, training=False)
        compiled = getattr(self.model, "loss", None)
        fn = keras.losses.get(compiled) if isinstance(compiled, str) else compiled
        if fn is None:
            raise ValueError("this Keras model has no compiled loss; pass loss=(model, batch) -> loss.")
        return keras.ops.mean(fn(y, prediction))

    def loss(self, batch: Any) -> float:
        import keras

        return float(keras.ops.convert_to_numpy(self._loss_value(batch)))

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        import keras
        import numpy as np

        backend = keras.backend.backend()
        chosen = [self.variables[i] for i in self.chosen]
        if backend == "torch":
            import torch

            values = [v.value for v in chosen]
            with torch.enable_grad():
                loss = self._loss_value(batch)
                grads = torch.autograd.grad(loss, values, allow_unused=True)
            return float(loss), [
                np.zeros(tuple(v.shape)) if g is None else g.detach().cpu().double().numpy() for v, g in zip(chosen, grads)
            ]
        if backend == "tensorflow":
            import tensorflow as tf

            with tf.GradientTape() as tape:
                loss = self._loss_value(batch)
            grads = tape.gradient(loss, chosen)
            return float(loss), [
                np.zeros(tuple(v.shape)) if g is None else np.asarray(g, dtype=np.float64) for v, g in zip(chosen, grads)
            ]
        return self._fd_grad(batch)


class TorchModel(Model):
    """A PyTorch module with ``loss(model, batch)`` (or a loss module, called as ``loss(model(x), y)``). Vectors are
    tensors on the model's device; gradients and Hessian-vector products (double backward) are exact. Evaluation
    runs in ``eval()`` mode under ``torch.no_grad`` where it can, with the random number generators forked, and the
    parameters, the buffers and every module's mode are restored bit for bit.

    ``batchnorm="batch"`` (the default) evaluates the layers that keep running statistics (batch norm, and instance
    norm made to track them) on the evaluation batch's own, by putting those layers alone in training mode: what
    they did while the weights were trained. ``"running"`` leaves them on the running statistics. A layer in eval
    mode inside a training model is frozen and stays on its running statistics either way, and so does a batch of
    one example, which has no statistics of its own. With the whole model in eval mode, the frozen layers are the
    ones seen in eval mode at the optimizer's last step (a run's jobs note them, see ``remember``); with no step
    seen, none is taken as frozen. A loss function that calls ``model.eval()`` itself decides for
    itself: its landscape is on the running statistics, and says so once."""

    framework = "pytorch"
    exact_hvp = True

    def __init__(
        self, module: Any, loss: Any = None, layers: Any = None, train_mode: bool = False, batchnorm: str = "batch"
    ) -> None:
        import torch

        if loss is None:
            raise ValueError("a PyTorch landscape needs loss=: a function loss(model, batch) or a loss module.")
        self.module = module
        self.loss_fn = loss
        self.criterion = isinstance(loss, torch.nn.Module)
        pairs = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        chosen = select([n for n, _p in pairs], layers, 0)
        self.names = [pairs[i][0] for i in chosen]
        self.params = [pairs[i][1] for i in chosen]
        self.train_mode = train_mode
        self.batchnorm = _batchnorm(batchnorm)
        #: The layers on their batch's statistics for the evaluation going on, and their buffers as it found them
        #: (and whether a forward pass has moved those buffers since).
        self._live: List[Any] = []
        self._pristine: List[Tuple[Any, Any]] = []
        self._stale = False
        #: The layers seen frozen at the optimizer's last step (see remember), or None when no step was seen; and
        #: the layers looked at there, found once for the steps between two evaluations.
        self._frozen: Optional[set] = None
        self._tracked: Optional[List[Any]] = None
        self._on_batch = False
        #: Whether the loss function was found to put the model in eval mode itself (None until its first evaluation).
        self._loss_evals: Optional[bool] = None
        try:
            self.device = self.params[0].device
        except IndexError:
            raise ValueError("the module has no trainable parameters (or layers= matched none).") from None

    def target(self) -> Any:
        return self.module

    def get(self) -> Vector:
        return [p.detach().clone() for p in self.params]

    def set(self, vector: Vector) -> None:
        import torch

        with torch.no_grad():
            for p, value in zip(self.params, vector):
                p.copy_(value)

    def set_combination(self, terms: Sequence[Tuple[float, Vector]]) -> None:
        import torch

        with torch.no_grad():
            first, rest = terms[0], terms[1:]
            for k, p in enumerate(self.params):
                p.copy_(first[1][k])
                if first[0] != 1.0:
                    p.mul_(first[0])
                for coefficient, vector in rest:
                    if coefficient != 0:
                        p.add_(vector[k], alpha=coefficient)

    def keep(self) -> Any:
        import torch

        with torch.no_grad():
            params = [p.detach().clone() for p in self.module.parameters()]
            buffers = [b.detach().clone() for b in self.module.buffers()]
        # Each module's own mode: a model training with some layers frozen (in eval mode) gets exactly that back.
        return params, buffers, modes_of(self.module)

    def restore(self, kept: Any) -> None:
        import torch

        params, buffers, modes = kept
        try:
            # The modes first, each through its module's own train(): a module that moves its weights there (a LoRA
            # layer taking apart the weights it merged for eval()) moves the ones about to be overwritten, and what
            # is copied back below is then exactly what was kept, in the mode it was kept in.
            put_back(modes)
        finally:
            with torch.no_grad():
                for p, value in zip(self.module.parameters(), params):
                    p.copy_(value)
                for b, value in zip(self.module.buffers(), buffers):
                    b.copy_(value)

    # --- layers that keep running statistics ---------------------------------------------------------------------------

    def _statistics(self) -> List[Any]:
        """The layers whose answer depends on their mode: batch and instance norms that hold running statistics."""
        from torch.nn.modules.batchnorm import _BatchNorm
        from torch.nn.modules.instancenorm import _InstanceNorm

        return [
            m
            for m in self.module.modules()
            if isinstance(m, (_BatchNorm, _InstanceNorm))
            and getattr(m, "running_mean", None) is not None
            and getattr(m, "running_var", None) is not None
        ]

    def remember(self) -> None:
        """Note which of those layers are frozen: in eval mode at an optimizer's step, so on their running
        statistics while the weights are trained. Called at the optimizer's steps only (where the model is as it
        trains), for an evaluation made in another mode: at the run's end or an epoch's, after a validation left
        the whole model in eval mode. A model trained wholly in eval mode has every one of them frozen."""
        if self.batchnorm != "batch":
            return
        layers = self._tracked
        if layers is None:
            layers = self._tracked = self._statistics()
        self._frozen = {id(m) for m in layers if not m.training}

    def learn(self, others: Any) -> None:
        """Take what another job's model on the same module noted at the optimizer's steps: a landscape asked for
        now, in the middle of a run, has seen no step of its own."""
        for other in others:
            if other is not self and getattr(other, "module", None) is self.module and getattr(other, "_frozen", None) is not None:
                self._frozen = set(other._frozen)

    def _modes(self, kept: Any) -> None:
        """Evaluation mode for the module (dropout off), and with ``batchnorm="batch"`` its layers that keep running
        statistics on the batch's own: training mode for those alone."""
        module = self.module
        found = self._statistics() if self.batchnorm == "batch" or self.train_mode else []
        self._tracked = None  # looked for again at the next step: a model may gain and lose layers
        # As the model trains now; in another mode, as it was at its optimizer's last step. Before any step was
        # seen, no layer is known to be frozen.
        frozen = {id(m) for m in found if not m.training} if module.training else (self._frozen or set())
        module.train(self.train_mode)
        if self.train_mode:
            live = found
        elif self._loss_evals:
            live = []  # the loss function sets eval mode itself (see _evaluated): nothing to switch
        else:
            live = [m for m in found if id(m) not in frozen and not _reaches_other_ranks(m)]
            for m in live:
                m.training = True
        saved = {id(b): value for b, value in zip(module.buffers(), kept[1])}
        self._live = live
        self._pristine = [(b, saved[id(b)]) for m in live for b in m.buffers(recurse=False) if id(b) in saved]
        self._stale = False

    def _counts(self) -> Optional[Callable[[], bool]]:
        """A check to make after one evaluation: whether a batch norm on its batch's statistics counted the batch
        (``num_batches_tracked``), which it does in training mode only. When none does, the loss function put the
        model in eval mode before its forward pass. None when no layer here keeps such a count."""
        from torch.nn.modules.batchnorm import _BatchNorm

        counters = [
            m.num_batches_tracked
            for m in self._live
            if isinstance(m, _BatchNorm) and m.track_running_stats and m.num_batches_tracked is not None
        ]
        if not counters:
            return None
        before = [int(c) for c in counters]
        return lambda: any(int(c) != b for c, b in zip(counters, before))

    def batchnorm_used(self) -> Optional[str]:
        on_batch, self._on_batch = self._on_batch, False
        if on_batch:
            return "batch"
        return "running" if self._statistics() else None

    @contextlib.contextmanager
    def evaluating(self) -> Iterator[None]:
        import torch

        kept = self.keep()
        before = self._live, self._pristine, self._stale
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        try:
            # Kaimei's own passes: the hooks run.watch arms for a training step leave them alone.
            with torch.random.fork_rng(devices=devices), own_pass():
                self._modes(kept)
                yield
        finally:
            self._live, self._pristine, self._stale = before
            self.restore(kept)

    def _to_device(self, batch: Any) -> Any:
        if hasattr(batch, "to") and hasattr(batch, "device"):
            return batch.to(self.device)
        if isinstance(batch, (list, tuple)):
            return type(batch)(self._to_device(b) for b in batch) if isinstance(batch, tuple) else [self._to_device(b) for b in batch]
        if isinstance(batch, dict):
            return {k: self._to_device(v) for k, v in batch.items()}
        return batch

    def _clean(self) -> None:
        """The running statistics as the evaluation found them, when a forward pass on batch statistics has moved
        them since: for whatever reads them next (a batch of one example, a metric that sets eval mode itself)."""
        if self._stale:
            import torch

            with torch.no_grad():
                for buffer, value in self._pristine:
                    buffer.copy_(value)
            self._stale = False

    def _evaluated(self, batch: Any, call: Callable[[Any], Any], loss: bool = False) -> Any:
        """``call(batch on the device)``, with the layers that keep running statistics on this batch's own when it
        has any: a batch of one example has none (PyTorch refuses it: "Expected more than 1 value per channel"),
        so those layers answer for it from the running statistics, as they were when the evaluation began.

        A loss function (``loss``) that calls ``model.eval()`` before its forward pass decides the statistics itself.
        Its first evaluation shows it (no batch norm counts the batch); it is said once, and from then on nothing
        is switched for it, so nothing moves the running statistics it reads either."""
        moved = self._to_device(batch)
        live = self._live
        if not live:
            return call(moved)
        if batch_size(batch) > 1:
            for m in live:
                m.training = True  # again: a function may leave the model in another mode than it found
            counted = self._counts() if loss and self._loss_evals is None else None
            self._stale = True
            try:
                found = call(moved)
            except ValueError as exc:
                # A batch that reaches a layer as one value a channel all the same: as a batch of one example.
                if "Expected more than 1" not in str(exc):
                    raise
            else:
                if loss and self._loss_evals is None:
                    self._loss_evals = counted is not None and not counted()
                if loss and self._loss_evals:
                    warn_once(
                        "landscape-loss-eval",
                        "Kaimei: the loss function given to a landscape puts the model in eval mode itself "
                        "(model.eval()), so its batch-norm layers are evaluated on their running statistics, and "
                        "points far from the final weights may read higher than the run was there. Leave the mode to "
                        "Kaimei, which turns dropout off and puts every mode back, to have them on each batch's own.",
                    )
                    for m in live:
                        m.training = False
                    self._live, self._pristine = [], []
                else:
                    self._on_batch = True
                return found
        self._clean()
        try:
            for m in live:
                m.training = False
            return call(moved)
        finally:
            for m in live:
                m.training = True

    def _loss_of(self, batch: Any) -> Any:
        if self.criterion:
            x, y = batch[0], batch[1]
            return self.loss_fn(self.module(x), y)
        return self.loss_fn(self.module, batch)

    def _loss_tensor(self, batch: Any) -> Any:
        return self._evaluated(batch, self._loss_of, loss=True)

    def loss(self, batch: Any) -> float:
        import torch

        with torch.no_grad():
            return float(self._loss_tensor(batch))

    def metrics(self, batch: Any, fns: Dict[str, Callable[..., Any]]) -> Dict[str, float]:
        import torch

        with torch.no_grad():
            self._clean()
            return self._evaluated(batch, lambda moved: {name: float(fn(self.module, moved)) for name, fn in fns.items()})

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        import torch

        with torch.enable_grad():
            loss = self._loss_tensor(batch)
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        return float(loss.detach()), [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(self.params, grads)]

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        import torch

        with torch.enable_grad():
            loss = self._loss_tensor(batch)
            grads = torch.autograd.grad(loss, self.params, create_graph=True, allow_unused=True)
            pairs = [(g, v) for g, v in zip(grads, vector) if g is not None]
            product = torch.autograd.grad([g for g, _v in pairs], [p for p, g in zip(self.params, grads) if g is not None], grad_outputs=[v for _g, v in pairs], allow_unused=True)
        out, it = [], iter(product)
        for p, g in zip(self.params, grads):
            if g is None:
                out.append(torch.zeros_like(p))
            else:
                h = next(it)
                out.append(torch.zeros_like(p) if h is None else h.detach())
        return out

    # --- vectors on the device -----------------------------------------------------------------------------------------

    def combine(self, terms: Sequence[Tuple[float, Vector]]) -> Vector:
        out = [t.detach().clone() * terms[0][0] if terms[0][0] != 1.0 else t.detach().clone() for t in terms[0][1]]
        for coefficient, vector in terms[1:]:
            if coefficient != 0:
                for o, t in zip(out, vector):
                    o.add_(t, alpha=coefficient)
        return out

    def dot(self, a: Vector, b: Vector) -> float:
        import torch

        total = torch.zeros((), dtype=torch.float64, device=self.device)
        for x, y in zip(a, b):
            total += (x.to(torch.float64) * y.to(torch.float64)).sum()
        return float(total)

    def random(self, seed: int, kind: str = "normal") -> Vector:
        import torch

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        out = []
        for p in self.params:
            if kind == "rademacher":
                out.append(torch.randint(0, 2, p.shape, generator=generator, device=self.device).to(p.dtype) * 2 - 1)
            else:
                out.append(torch.randn(p.shape, generator=generator, device=self.device, dtype=p.dtype))
        return out

    def zeros(self) -> Vector:
        import torch

        return [torch.zeros_like(p) for p in self.params]

    def numpy(self, vector: Vector) -> List[Any]:
        return [t.detach().float().cpu().numpy() for t in vector]

    def from_numpy(self, arrays: Sequence[Any]) -> Vector:
        import torch

        return [torch.as_tensor(a, device=self.device).to(p.dtype).reshape(p.shape) for p, a in zip(self.params, arrays)]

    def shapes(self) -> List[Tuple[int, ...]]:
        return [tuple(p.shape) for p in self.params]

    def count(self) -> int:
        return int(sum(p.numel() for p in self.params))


class FunctionalModel(Model):
    """A parameter dict (a checkpoint's state dict, or NumPy arrays) and a functional ``loss(params, batch)``, as
    ``kaimei landscape`` uses. With PyTorch tensors the gradient and Hessian-vector products are exact (the loss is
    differentiated through the dict's values); otherwise central differences."""

    def __init__(self, params: Dict[str, Any], loss: Callable[[Dict[str, Any], Any], Any], layers: Any = None) -> None:
        self.state = dict(params)
        self.loss_fn = loss
        keys = [k for k, v in self.state.items() if hasattr(v, "shape") and _is_float(v)]
        chosen = select(keys, layers, 0)
        self.names = [keys[i] for i in chosen]
        first = self.state[self.names[0]] if self.names else None
        self.torch = type(first).__module__.split(".", 1)[0] == "torch"
        self.framework = "pytorch" if self.torch else "array"
        self.exact_hvp = self.torch

    def target(self) -> Any:
        return self.state

    def get(self) -> Vector:
        import numpy as np

        if self.torch:
            return [self.state[k].detach().clone().double() for k in self.names]
        return [np.array(self.state[k], dtype=np.float64) for k in self.names]

    def set(self, vector: Vector) -> None:
        for k, value in zip(self.names, vector):
            old = self.state[k]
            if self.torch:
                self.state[k] = value.detach().to(old.dtype).reshape(old.shape)
            else:
                import numpy as np

                self.state[k] = np.asarray(value).astype(np.asarray(old).dtype).reshape(np.shape(old))

    def keep(self) -> Any:
        return dict(self.state)

    def restore(self, kept: Any) -> None:
        self.state = dict(kept)

    def load(self, params: Dict[str, Any]) -> None:
        """Another checkpoint's values (same keys)."""
        for k in self.names:
            if k in params:
                self.state[k] = params[k]

    def loss(self, batch: Any) -> float:
        if self.torch:
            import torch

            with torch.no_grad():
                return float(self.loss_fn(self.state, batch))
        return float(self.loss_fn(self.state, batch))

    def grad(self, batch: Any) -> Tuple[float, Vector]:
        if not self.torch:
            return self._fd_grad(batch)
        import torch

        leaves = [self.state[k].detach().clone().requires_grad_(True) for k in self.names]
        state = dict(self.state)
        state.update(zip(self.names, leaves))
        with torch.enable_grad():
            loss = self.loss_fn(state, batch)
            grads = torch.autograd.grad(loss, leaves, allow_unused=True)
        return float(loss.detach()), [torch.zeros_like(x).double() if g is None else g.detach().double() for x, g in zip(leaves, grads)]

    def hvp(self, batch: Any, vector: Vector) -> Vector:
        if not self.torch:
            return self._fd_hvp(batch, vector)
        import torch

        leaves = [self.state[k].detach().clone().requires_grad_(True) for k in self.names]
        state = dict(self.state)
        state.update(zip(self.names, leaves))
        with torch.enable_grad():
            loss = self.loss_fn(state, batch)
            grads = torch.autograd.grad(loss, leaves, create_graph=True)
            product = torch.autograd.grad(grads, leaves, grad_outputs=[v.to(g.dtype) for g, v in zip(grads, vector)], allow_unused=True)
        return [torch.zeros_like(x).double() if h is None else h.detach().double() for x, h in zip(leaves, product)]

    # PyTorch vectors (float64 on the dict's device) when the dict holds tensors.

    def combine(self, terms: Sequence[Tuple[float, Vector]]) -> Vector:
        if not self.torch:
            return super().combine(terms)
        out = [t.detach().double() * terms[0][0] for t in terms[0][1]]
        for coefficient, vector in terms[1:]:
            for o, t in zip(out, vector):
                o.add_(t.double(), alpha=coefficient)
        return out

    def dot(self, a: Vector, b: Vector) -> float:
        if not self.torch:
            return super().dot(a, b)
        return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))

    def random(self, seed: int, kind: str = "normal") -> Vector:
        if not self.torch:
            return super().random(seed, kind)
        import torch

        generator = torch.Generator()
        generator.manual_seed(int(seed))
        out = []
        for k in self.names:
            shape = self.state[k].shape
            if kind == "rademacher":
                out.append((torch.randint(0, 2, shape, generator=generator) * 2 - 1).double().to(self.state[k].device))
            else:
                out.append(torch.randn(shape, generator=generator, dtype=torch.float64).to(self.state[k].device))
        return out

    def zeros(self) -> Vector:
        if not self.torch:
            return super().zeros()
        import torch

        return [torch.zeros(self.state[k].shape, dtype=torch.float64, device=self.state[k].device) for k in self.names]

    def numpy(self, vector: Vector) -> List[Any]:
        if not self.torch:
            return super().numpy(vector)
        return [t.detach().float().cpu().numpy() for t in vector]

    def from_numpy(self, arrays: Sequence[Any]) -> Vector:
        if not self.torch:
            return super().from_numpy(arrays)
        import torch

        return [torch.as_tensor(a, dtype=torch.float64).reshape(self.state[k].shape).to(self.state[k].device) for k, a in zip(self.names, arrays)]

    def shapes(self) -> List[Tuple[int, ...]]:
        return [tuple(self.state[k].shape) for k in self.names]


def _is_float(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return False
    if hasattr(value, "is_floating_point"):
        return bool(value.is_floating_point())
    return getattr(dtype, "kind", "") == "f"


def _reaches_other_ranks(module: Any) -> bool:
    """Whether ``module`` is a ``SyncBatchNorm`` of a distributed job: in training mode it gathers its statistics
    from every rank, and the other ranks are not evaluating a landscape with this one. It stays on its running
    statistics."""
    import torch

    if not isinstance(module, torch.nn.SyncBatchNorm):
        return False
    try:
        distributed = torch.distributed
        if not (distributed.is_available() and distributed.is_initialized()):
            return False
        return int(distributed.get_world_size(module.process_group or distributed.group.WORLD)) > 1
    except Exception:  # noqa: BLE001 - a process group that can't be asked is taken to be there
        return True


def _dotted(path: str) -> str:
    """``['params']['Dense_0']['kernel']`` → ``params.Dense_0.kernel``."""
    out = path.replace("']['", ".").replace("'][", ".").replace("][", ".")
    for ch in "[]'\"":
        out = out.replace(ch, "")
    return out.strip(".")


def as_model(model: Any, loss: Any = None, layers: Any = None, **options: Any) -> Model:
    """The landscape adapter for ``model`` (see the module docstring). ``batchnorm="batch"`` (the default) or
    ``"running"`` says how a PyTorch model's layers that keep running statistics are evaluated."""
    batchnorm = _batchnorm(options.get("batchnorm", "batch"))
    if isinstance(model, Model):
        return model
    module = type(model).__module__.split(".", 1)[0]
    if module in ("keras", "tf_keras") or (hasattr(model, "trainable_weights") and hasattr(model, "compile")):
        return KerasModel(model, loss=loss, layers=layers, batchnorm=batchnorm)
    if hasattr(model, "named_parameters") and hasattr(model, "register_forward_hook"):
        return TorchModel(
            model, loss=loss, layers=layers, train_mode=bool(options.get("train_mode", False)), batchnorm=batchnorm
        )
    if all(hasattr(model, name) for name in ("params", "set_params", "loss")) and callable(getattr(model, "params")):
        return ProtocolModel(model)
    if module == "sklearn" or hasattr(model, "coef_") or hasattr(model, "coefs_"):
        return SklearnModel(model, loss=loss, layers=layers)
    if isinstance(model, dict) and loss is not None and any(type(v).__module__.split(".", 1)[0] in ("torch", "numpy") for v in model.values()):
        return FunctionalModel(model, loss, layers=layers)
    if loss is not None and _is_pytree(model):
        return JaxModel(model, loss, layers=layers)
    if loss is not None and hasattr(model, "__len__"):
        return VectorModel(model, loss, jac=options.get("jac"), hessp=options.get("hessp"), args=options.get("args", ()))
    raise TypeError(
        f"can't draw a landscape of a {type(model).__name__}: give a PyTorch module, a Keras model, a JAX pytree with "
        "loss=, a scikit-learn estimator with coefficients, a vector with loss=, or an object with params(), "
        "set_params() and loss()."
    )


def _is_pytree(value: Any) -> bool:
    import sys

    if "jax" not in sys.modules:
        return False
    import jax

    leaves = jax.tree_util.tree_leaves(value)
    return bool(leaves) and all(type(leaf).__module__.split(".", 1)[0] in ("jax", "jaxlib") for leaf in leaves)


__all__ = [
    "BATCHNORM",
    "FunctionalModel",
    "JaxModel",
    "KerasModel",
    "Model",
    "ProtocolModel",
    "SklearnModel",
    "TorchModel",
    "VectorModel",
    "as_model",
]
