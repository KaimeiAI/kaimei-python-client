"""Keras internals: ``kaimei.keras.instrument(model)`` (and ``run.watch(model)``, which the Keras adapter calls).

- **PyTorch backend**: the model's variables are PyTorch parameters, so the PyTorch engine measures them; the hook is
  the Keras optimizer's ``apply`` (the weights are kept before it, the update read after it).
- **JAX backend**: ``optimizer.stateless_apply`` is wrapped where the train step is traced: the statistics of the
  gradients, the weights before and the weights after (so the update) are computed inside ``jit`` under a step
  condition (``lax.cond``), and a host callback (``jax.debug.callback``) hands them out on capture steps only.
- **TensorFlow backend**: ``optimizer.apply`` is wrapped where ``train_step`` is traced; on capture steps
  (``tf.cond`` on the optimizer's iteration count) the gradient and weight statistics are written to a small variable,
  read on the host after that call of the train function. No update ratio there (it would need a copy of the weights
  on every step of the graph).

Neither graph backend changes the logs ``train_step`` returns, so Keras's epoch figures, progress bar and history stay
as they were. Rows are recorded at the run's step for that batch, as the Keras adapter logs the batch's metrics.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .._util import log, warn_once
from .internals import ENGINES, MAX_TENSORS, OVERHEAD, SAMPLE, Schedule, emit, level, now_ms, select


def _backend() -> str:
    try:
        import keras

        return str(keras.backend.backend())
    except Exception:  # noqa: BLE001
        return "tensorflow"


def variable_names(model: Any) -> Dict[int, str]:
    """``id(variable) → name``, as the module tree names a Keras model's weights (``dense.kernel``)."""
    names: Dict[int, str] = {}
    seen = set()

    def walk(layer: Any, prefix: str) -> None:
        for child in getattr(layer, "layers", None) or []:
            if id(child) in seen:
                continue
            seen.add(id(child))
            name = f"{prefix}{child.name}"
            if not getattr(child, "layers", None):
                for weight in getattr(child, "weights", []):
                    raw = getattr(weight, "path", None) or getattr(weight, "name", "weight")
                    names.setdefault(id(weight), f"{name}.{str(raw).split('/')[-1]}")
            walk(child, name + ".")

    walk(model, "")
    for i, weight in enumerate(getattr(model, "weights", [])):
        raw = getattr(weight, "path", None) or getattr(weight, "name", f"weight{i}")
        names.setdefault(id(weight), str(raw).replace("/", "."))
    return names


def instrument(
    model: Any,
    run: Any = None,
    *,
    detail: Optional[str] = None,
    layers: Any = None,
    every: Optional[int] = None,
    early_every: Optional[int] = None,
    overhead: float = OVERHEAD,
    max_tensors: int = MAX_TENSORS,
    sample: int = SAMPLE,
    **_options: Any,
) -> Any:
    """Per-layer internals of a Keras model while it trains (see the module docstring). Uses the current run
    (``kaimei.init`` first). Returns the engine, or None at ``detail="metrics"``."""
    if run is None:
        from ..run import current_run

        run = current_run()
    if run is None:
        raise ValueError("kaimei.keras.instrument needs a run: call kaimei.init() first.")
    for existing in ENGINES.of(run):
        if getattr(existing, "model", None) is model:
            return existing
    chosen = detail if detail is not None else getattr(run, "detail", None)
    if level(chosen) < 1:
        return None
    backend = _backend()
    options = dict(detail=chosen, layers=layers, every=every, early_every=early_every, max_tensors=max_tensors)
    engine: Any
    if backend == "torch":
        engine = KerasTorchEngine(run, model, overhead=overhead, sample=sample, **options)
    elif backend in ("jax", "tensorflow"):
        engine = KerasGraphEngine(run, model, backend, **options)
    else:
        warn_once(f"keras-backend:{backend}", "Kaimei: per-layer capture doesn't know Keras's %s backend.", backend)
        return None
    ENGINES.add(run, engine)
    return engine


# --- the PyTorch backend --------------------------------------------------------------------------------------------------


def _torch_engine_class() -> Any:
    from .internals_torch import TorchEngine, _OptState

    class KerasTorchEngine(TorchEngine):
        """The PyTorch engine over a Keras model's variables, driven by its optimizer's ``apply``."""

        _done = 0
        _offset: Optional[int] = None

        def __init__(self, run: Any, model: Any, **options: Any) -> None:
            self.keras_model = model
            self._layers_option = options.get("layers")
            self._max = options.get("max_tensors", MAX_TENSORS)
            options = dict(options)
            options.pop("update", None)
            super().__init__(run, None, None, named=[], hooks=False, update="exact", **options)
            self.model = model
            self._patched: Any = None
            self._wrap()

        # The variables (and their names) once the model is built.
        def _adopt(self, variables: Sequence[Any]) -> None:
            names = variable_names(self.keras_model)
            pairs = [(names.get(id(v), str(getattr(v, "path", f"w{i}")).replace("/", ".")), v) for i, v in enumerate(variables)]
            chosen = select([n for n, _v in pairs], self._layers_option, self._max)
            self._variables = [pairs[i][1] for i in chosen]
            self.names = [pairs[i][0] for i in chosen]
            self.params = [v.value for v in self._variables]
            self._index = {id(p): i for i, p in enumerate(self.params)}
            self._all_ids = {id(v.value) for v in variables}
            self._all_count = len(variables)

        def _wrap(self) -> None:
            model = self.keras_model
            optimizer = getattr(model, "optimizer", None)
            if optimizer is not None and optimizer is not self._patched:
                original = optimizer.apply
                engine = self

                def apply(grads: Any, trainable_variables: Any = None) -> Any:
                    variables = trainable_variables if trainable_variables is not None else optimizer._trainable_variables
                    if not engine.params or len(engine._all_ids) != len(variables):
                        engine._adopt(variables)
                    engine._done = engine._state(optimizer).count
                    engine._pre(optimizer)
                    try:
                        return original(grads, trainable_variables)
                    finally:
                        engine._post(optimizer)

                optimizer.apply = apply
                self._patched = optimizer
            if "train_step" not in vars(model):
                step = model.train_step
                engine = self

                def train_step(*args: Any, **kwargs: Any) -> Any:
                    engine._wrap()
                    return step(*args, **kwargs)

                model.train_step = train_step

        def _state(self, optimizer: Any, start_count: int = 0) -> Any:
            state = self._states.get(optimizer)
            if state is None:
                try:
                    done = int(optimizer.iterations.numpy())
                except Exception:  # noqa: BLE001
                    done = 0
                state = _OptState(done, True)
                self._states[optimizer] = state
                self._primary = weakref.ref(optimizer)
                self._owned[optimizer] = {id(p) for p in self.params}
            return state

        def _plist(self, optimizer: Any, state: Any) -> Tuple[List[int], List[int]]:
            everything = list(range(len(self.params)))
            return everything, everything

        def _run_step(self) -> int:
            """The batch's step, as the Keras adapter logs its metrics; without the adapter (nothing moves the run's
            step during ``fit``), the batches counted from the run's step when capture began."""
            run = self.run
            if getattr(run, "_driver", None) == "keras":
                return int(run.step)
            done = int(self._done)
            if self._offset is None:
                self._offset = int(run.step) - done
            return self._offset + done

        def _all_params(self) -> List[Any]:
            return list(self.params)

        def _should_log_grad_norm(self) -> bool:
            return "opt/grad_norm" not in getattr(self.run, "_user_keys", ()) and len(self.params) == getattr(self, "_all_count", -1)

        def _optimizer_state(self, optimizer: Any, plist: List[int]) -> List[Tuple[str, List[str], Any]]:
            """Adam's moments (and SGD's momentum) as norms, and Adam's effective step size."""
            import torch

            from . import torch_stats as S

            firsts = getattr(optimizer, "_momentums", None) or getattr(optimizer, "momentums", None)
            seconds = getattr(optimizer, "_velocities", None)
            if not firsts:
                return []
            first, second, effective = [], [], []
            try:
                lr = float(optimizer.learning_rate.numpy()) if hasattr(optimizer.learning_rate, "numpy") else float(optimizer.learning_rate)
                step = float(optimizer.iterations.numpy())
            except Exception:  # noqa: BLE001
                lr, step = None, 0.0
            for i in plist:
                variable = self._variables[i]
                try:
                    index = optimizer._get_variable_index(variable)
                except Exception:  # noqa: BLE001
                    continue
                first.append((self.names[i], firsts[index].value))
                if seconds:
                    v = seconds[index].value
                    second.append((self.names[i], v))
                    beta1, beta2 = float(getattr(optimizer, "beta_1", 0.9)), float(getattr(optimizer, "beta_2", 0.999))
                    if lr is not None and step > 0:
                        alpha = lr * math.sqrt(1 - beta2**step) / (1 - beta1**step)
                        values = alpha / (v.sqrt() + float(getattr(optimizer, "epsilon", 1e-7)))
                        effective.append((self.names[i], values.sum(), float(values.numel())))
            out: List[Tuple[str, List[str], Any]] = []
            if first:
                out.append(("layers/adam_m_norm", [n for n, _t in first], S.sums([t for _n, t in first])))
            if second:
                out.append(("layers/adam_v_norm", [n for n, _t in second], S.sums([t for _n, t in second])))
            if effective:
                device = self.params[0].device
                rows = torch.zeros((len(effective), 4), dtype=torch.float64, device=device)
                rows[:, 0] = torch.stack([t.to(torch.float64) for _n, t, _c in effective])
                rows[:, 1] = torch.tensor([c for _n, _t, c in effective], dtype=torch.float64, device=device)
                out.append(("layers/eff_lr", [n for n, _t, _c in effective], rows))
            return out

        def close(self) -> None:
            super().close()
            optimizer = self._patched
            if optimizer is not None and "apply" in vars(optimizer):
                try:
                    del optimizer.apply
                except Exception:  # noqa: BLE001
                    pass
            if "train_step" in vars(self.keras_model):
                try:
                    del self.keras_model.train_step
                except Exception:  # noqa: BLE001
                    pass

    return KerasTorchEngine


def KerasTorchEngine(run: Any, model: Any, **options: Any) -> Any:  # noqa: N802 - a class made on first use
    return _torch_engine_class()(run, model, **options)


# --- the JAX and TensorFlow backends --------------------------------------------------------------------------------------


class KerasGraphEngine:
    """Statistics computed inside the compiled train step on capture steps (see the module docstring)."""

    #: Per tensor: gradient sum of squares, non-zeros, non-finite; weight sum of squares, non-finite; update sum
    #: of squares (JAX only; NaN on TensorFlow).
    WIDTH = 6

    def __init__(
        self,
        run: Any,
        model: Any,
        backend: str,
        *,
        detail: Optional[str] = None,
        layers: Any = None,
        every: Optional[int] = None,
        early_every: Optional[int] = None,
        max_tensors: int = MAX_TENSORS,
        **_ignored: Any,
    ) -> None:
        self.run = run
        self.model = model
        self.backend = backend
        self.level = level(detail if detail is not None else getattr(run, "detail", None))
        self.schedule = Schedule(every, early_every)
        self.layers = layers
        self.max_tensors = max_tensors
        self.names: List[str] = []
        self.chosen: List[int] = []
        self.sizes: List[int] = []
        self.offset: Optional[int] = None
        self._optimizer: Any = None
        self._stats: Any = None
        self._original: Any = None
        self._closed = False
        self.captures = 0
        self._wrap()

    def _due(self, ops: Any, n: Any) -> Any:
        """The schedule as a traced condition on the update number ``n`` (counted from 1)."""
        s = self.schedule
        early = (n <= s.early_until) & (n % s.early_every == 0)
        late = (n > s.early_until) & (n % s.every == 0)
        return (n == 1) | early | late

    def _adopt(self, variables: Sequence[Any]) -> None:
        names = variable_names(self.model)
        all_names = [names.get(id(v), str(getattr(v, "path", f"w{i}")).replace("/", ".")) for i, v in enumerate(variables)]
        self.chosen = select(all_names, self.layers, self.max_tensors)
        self.names = [all_names[i] for i in self.chosen]
        self.sizes = [int(math.prod(tuple(variables[i].shape))) for i in self.chosen]

    def _rows(self, ops: Any, grads: Sequence[Any], before: Sequence[Any], after: Optional[Sequence[Any]]) -> Any:
        rows = []
        for i in self.chosen:
            g = ops.cast(grads[i], "float32")
            w = ops.cast(before[i], "float32")
            parts = [
                ops.sum(ops.square(g)),
                ops.sum(ops.cast(ops.not_equal(g, 0), "float32")),
                ops.sum(ops.cast(ops.logical_not(ops.isfinite(g)), "float32")),
                ops.sum(ops.square(w)),
                ops.sum(ops.cast(ops.logical_not(ops.isfinite(w)), "float32")),
                ops.sum(ops.square(ops.cast(after[i], "float32") - w)) if after is not None else ops.convert_to_tensor(float("nan")),
            ]
            rows.append(ops.stack(parts))
        return ops.stack(rows)

    def _wrap(self) -> None:
        optimizer = getattr(self.model, "optimizer", None)
        if optimizer is None or optimizer is self._optimizer:
            return
        self._optimizer = optimizer
        if self.backend == "jax":
            self._wrap_jax(optimizer)
        else:
            self._wrap_tensorflow(optimizer)
            self._wrap_make_train_function()
        # The train step is traced again, with the wrapper in it (fit uses the new one from its next step on).
        self.model.train_function = None
        try:
            self.model.make_train_function(force=True)
        except Exception:  # noqa: BLE001
            pass

    def _wrap_jax(self, optimizer: Any) -> None:
        import jax
        from keras import ops

        original = optimizer.stateless_apply
        engine = self
        index = [id(v) for v in optimizer.variables].index(id(optimizer.iterations))

        def stateless_apply(optimizer_variables: Any, grads: Any, trainable_variables: Any) -> Any:
            new_trainable, new_optimizer = original(optimizer_variables, grads, trainable_variables)
            try:
                if not engine.names:
                    engine._adopt(optimizer._trainable_variables)
                n = optimizer_variables[index] + 1

                def capture(operands: Any) -> None:
                    g, old, new, count = operands
                    jax.debug.callback(engine._host, engine._rows(ops, g, old, new), count)

                jax.lax.cond(engine._due(ops, n), capture, lambda operands: None, (list(grads), list(trainable_variables), list(new_trainable), n))
            except Exception as exc:  # noqa: BLE001 - never break the user's train step
                warn_once("keras-jax-capture", "Kaimei: per-layer capture couldn't join the JAX train step: %s", exc)
            return new_trainable, new_optimizer

        self._original = ("stateless_apply", original)
        optimizer.stateless_apply = stateless_apply

    def _wrap_tensorflow(self, optimizer: Any) -> None:
        import tensorflow as tf
        from keras import ops

        original = optimizer.apply
        engine = self

        def apply(grads: Any, trainable_variables: Any = None) -> Any:
            variables = trainable_variables if trainable_variables is not None else optimizer._trainable_variables
            try:
                if not engine.names:
                    engine._adopt(variables)
                if engine._stats is None:
                    engine._stats = tf.Variable(tf.zeros((len(engine.chosen), engine.WIDTH)), trainable=False)
                n = tf.cast(optimizer.iterations, "int64") + 1
                values = [v.value if hasattr(v, "value") else v for v in variables]

                def write() -> Any:
                    engine._stats.assign(engine._rows(ops, list(grads), values, None))
                    return tf.constant(True)

                tf.cond(engine._due(ops, n), write, lambda: tf.constant(False))
            except Exception as exc:  # noqa: BLE001
                warn_once("keras-tf-capture", "Kaimei: per-layer capture couldn't join the TensorFlow train step: %s", exc)
            return original(grads, trainable_variables)

        self._original = ("apply", original)
        optimizer.apply = apply

    def _wrap_make_train_function(self) -> None:
        """TensorFlow: every train function Keras builds is wrapped so that, after a call that was a capture step,
        the statistics the graph wrote are read (whether ``instrument`` ran before ``fit`` or inside it)."""
        model = self.model
        if "make_train_function" in vars(model):
            return
        make = model.make_train_function
        engine = self

        def make_train_function(*args: Any, **kwargs: Any) -> Any:
            built = make(*args, **kwargs)
            current = getattr(model, "train_function", None) or built
            if current is not None and not getattr(current, "__kaimei__", False):

                def train_function(*call_args: Any, **call_kwargs: Any) -> Any:
                    logs = current(*call_args, **call_kwargs)
                    try:
                        engine._read_variable()
                    except Exception:  # noqa: BLE001
                        pass
                    return logs

                train_function.__kaimei__ = True  # type: ignore[attr-defined]
                model.train_function = train_function
                return train_function
            return current

        model.make_train_function = make_train_function

    def _read_variable(self) -> None:
        if self._stats is None or self._optimizer is None:
            return
        n = int(self._optimizer.iterations.numpy())
        if not self.schedule.due(n):
            return
        import numpy as np

        self._host(np.asarray(self._stats.numpy()), n)

    def _host(self, rows: Any, count: Any) -> None:
        """On the host: one capture's per-tensor sums, as matrix rows."""
        if self._closed:
            return
        import numpy as np

        rows = np.asarray(rows, dtype=np.float64)
        n = int(np.asarray(count))
        if self.offset is None:
            self.offset = int(self.run.step) - (n - 1)
        step = self.offset + n - 1
        when = now_ms()
        names = list(self.names)
        sizes = np.maximum(np.asarray(self.sizes, dtype=np.float64), 1.0)
        grad_norm = np.sqrt(rows[:, 0])
        weight_norm = np.sqrt(rows[:, 3])
        update_norm = np.sqrt(rows[:, 5])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(weight_norm > 0, update_norm / weight_norm, np.nan)
        matrices = [
            ("layers/grad_norm", names, step, when, grad_norm.tolist()),
            ("layers/weight_norm", names, step, when, weight_norm.tolist()),
            ("layers/grad_zero_frac", names, step, when, ((sizes - rows[:, 1]) / sizes).tolist()),
            ("layers/nonfinite", names, step, when, (rows[:, 2] + rows[:, 4]).tolist()),
        ]
        if not np.all(np.isnan(rows[:, 5])):
            matrices.insert(2, ("layers/update_ratio", names, step, when, ratio.tolist()))
        self.captures += 1
        emit(self.run, lambda: {"matrices": matrices})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        optimizer, original = self._optimizer, self._original
        if optimizer is not None and original is not None and original[0] in vars(optimizer):
            try:
                delattr(optimizer, original[0])
            except Exception:  # noqa: BLE001
                log.debug("Kaimei: unwrapping the Keras optimizer failed", exc_info=True)
        if "make_train_function" in vars(self.model):
            try:
                del self.model.make_train_function
                self.model.train_function = None  # rebuilt without the wrappers by the next fit
            except Exception:  # noqa: BLE001
                pass


__all__ = ["KerasGraphEngine", "KerasTorchEngine", "instrument", "variable_names"]
