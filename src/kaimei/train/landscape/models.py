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
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..capture.internals import select

Vector = List[Any]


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
        """Evaluation mode for the block (dropout off, batch norm on running statistics), and the parameters put
        back exactly afterwards."""
        kept = self.keep()
        try:
            yield
        finally:
            self.restore(kept)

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
    differences of them."""

    framework = "keras"

    def __init__(self, model: Any, loss: Optional[Callable[..., Any]] = None, layers: Any = None) -> None:
        self.model = model
        self.loss_fn = loss
        self.variables = list(model.trainable_weights)
        self.all_names = [str(getattr(v, "path", None) or getattr(v, "name", f"w{i}")).replace("/", ".") for i, v in enumerate(self.variables)]
        self.chosen = select(self.all_names, layers, 0)
        self.names = [self.all_names[i] for i in self.chosen]

    def target(self) -> Any:
        return self.model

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
    parameters and buffers are restored bit for bit."""

    framework = "pytorch"
    exact_hvp = True

    def __init__(self, module: Any, loss: Any = None, layers: Any = None, train_mode: bool = False) -> None:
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
        return params, buffers, self.module.training

    def restore(self, kept: Any) -> None:
        import torch

        params, buffers, training = kept
        with torch.no_grad():
            for p, value in zip(self.module.parameters(), params):
                p.copy_(value)
            for b, value in zip(self.module.buffers(), buffers):
                b.copy_(value)
        self.module.train(training)

    @contextlib.contextmanager
    def evaluating(self) -> Iterator[None]:
        import torch

        kept = self.keep()
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                self.module.train(self.train_mode)
                yield
        finally:
            self.restore(kept)

    def _to_device(self, batch: Any) -> Any:
        if hasattr(batch, "to") and hasattr(batch, "device"):
            return batch.to(self.device)
        if isinstance(batch, (list, tuple)):
            return type(batch)(self._to_device(b) for b in batch) if isinstance(batch, tuple) else [self._to_device(b) for b in batch]
        if isinstance(batch, dict):
            return {k: self._to_device(v) for k, v in batch.items()}
        return batch

    def _loss_tensor(self, batch: Any) -> Any:
        batch = self._to_device(batch)
        if self.criterion:
            x, y = batch[0], batch[1]
            return self.loss_fn(self.module(x), y)
        return self.loss_fn(self.module, batch)

    def loss(self, batch: Any) -> float:
        import torch

        with torch.no_grad():
            return float(self._loss_tensor(batch))

    def metrics(self, batch: Any, fns: Dict[str, Callable[..., Any]]) -> Dict[str, float]:
        import torch

        with torch.no_grad():
            batch = self._to_device(batch)
            return {name: float(fn(self.module, batch)) for name, fn in fns.items()}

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


def _dotted(path: str) -> str:
    """``['params']['Dense_0']['kernel']`` → ``params.Dense_0.kernel``."""
    out = path.replace("']['", ".").replace("'][", ".").replace("][", ".")
    for ch in "[]'\"":
        out = out.replace(ch, "")
    return out.strip(".")


def as_model(model: Any, loss: Any = None, layers: Any = None, **options: Any) -> Model:
    """The landscape adapter for ``model`` (see the module docstring)."""
    if isinstance(model, Model):
        return model
    module = type(model).__module__.split(".", 1)[0]
    if module in ("keras", "tf_keras") or (hasattr(model, "trainable_weights") and hasattr(model, "compile")):
        return KerasModel(model, loss=loss, layers=layers)
    if hasattr(model, "named_parameters") and hasattr(model, "register_forward_hook"):
        return TorchModel(model, loss=loss, layers=layers, train_mode=bool(options.get("train_mode", False)))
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
