"""Framework adapters, and ``kaimei.autolog()`` that hooks them.

Each adapter module imports its framework only when that framework is already imported, so ``kaimei.autolog()``
never loads a framework you don't use. Frameworks imported after ``autolog()`` are hooked as their import finishes.

| Adapter | Hook |
|---|---|
| ``pytorch`` | global optimizer step hooks; ``Tensor.backward`` reads a scalar loss; ``clip_grad_norm_``; ``GradScaler`` |
| ``lightning`` | ``KaimeiLogger`` and ``KaimeiCallback``, added to every ``Trainer`` |
| ``transformers`` | ``KaimeiCallback`` (a ``TrainerCallback``), added to every ``Trainer`` |
| ``accelerate`` | ``KaimeiTracker`` (a ``GeneralTracker``) for ``log_with=``; ``Accelerator.log`` mirrored |
| ``keras`` | ``KaimeiCallback``, added to every ``fit`` |
| ``xgboost``, ``lightgbm``, ``catboost`` | their callbacks, added to every ``train``/``fit`` |
| ``sklearn`` | wrapped ``fit``/``partial_fit``; ``*SearchCV`` gives one run per candidate |
| ``optuna`` | one run per trial, grouped by study |
| ``stable_baselines3`` | ``KaimeiCallback``, added to every ``learn`` |
| ``tensorboard`` | ``SummaryWriter`` (PyTorch, tensorboardX) and ``tf.summary`` calls mirrored |
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.util
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from .._util import log

#: adapter name → (modules whose import turns it on, implementation module)
ADAPTERS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "pytorch": (("torch",), "pytorch"),
    "lightning": (("lightning.pytorch", "pytorch_lightning"), "lightning"),
    "transformers": (("transformers.trainer",), "transformers"),
    "accelerate": (("accelerate.accelerator",), "accelerate"),
    "keras": (("keras", "tf_keras"), "keras"),
    "xgboost": (("xgboost",), "xgboost"),
    "lightgbm": (("lightgbm",), "lightgbm"),
    "catboost": (("catboost",), "catboost"),
    "sklearn": (("sklearn",), "sklearn"),
    "optuna": (("optuna",), "optuna"),
    "stable_baselines3": (("stable_baselines3",), "sb3"),
    "tensorboard": (("torch.utils.tensorboard", "tensorboardX", "tensorflow"), "tensorboard"),
}

_lock = threading.RLock()
_wanted: Set[str] = set()
_enabled: Set[Tuple[str, str]] = set()
#: Keyword arguments for the runs autolog starts itself (when a framework trains and no run is open).
DEFAULTS: Dict[str, Any] = {}


def autolog(
    frameworks: Union[None, str, Sequence[str]] = None,
    *,
    disable: bool = False,
    project: Optional[str] = None,
    sync: Optional[str] = None,
    dir: Optional[str] = None,
    client: Any = None,
    **run_options: Any,
) -> None:
    """Hook every supported framework (or the ones named) so training logs itself.

    Already-imported frameworks are hooked now; the rest as they are imported. While a run is open (``kaimei.init``)
    everything goes to it. A framework with a clear start and end (``Trainer.fit``, ``xgboost.train``, a
    scikit-learn ``fit``, an Optuna trial) that trains with no run open gets a run of its own, made with
    ``project``, ``sync``, ``dir``, ``client`` and ``run_options``, and finished when it ends. Plain PyTorch loops
    need ``kaimei.init`` first. ``disable=True`` undoes the hooks."""
    names = list(ADAPTERS) if frameworks is None else [frameworks] if isinstance(frameworks, str) else list(frameworks)
    unknown = sorted(set(names) - set(ADAPTERS))
    if unknown:
        raise ValueError(f"Unknown framework {', '.join(unknown)}; autolog knows {', '.join(ADAPTERS)}.")
    with _lock:
        if disable:
            for name in names:
                _wanted.discard(name)
                _disable(name)
            if not _wanted:
                # With every framework unhooked, the options autolog was given go too: a later autolog() or Optuna
                # trial starts from none (an earlier sync="offline" kept trials from ever uploading).
                DEFAULTS.clear()
            return
        options = dict(project=project, sync=sync, dir=dir, client=client, **run_options)
        DEFAULTS.update({key: value for key, value in options.items() if value is not None})
        for name in names:
            _wanted.add(name)
            modules, _impl = ADAPTERS[name]
            for module in modules:
                if module in sys.modules:
                    _enable(name, module)
            if name == "sklearn" and "sklearn" in sys.modules:
                for module in [m for m in list(sys.modules) if m.startswith("sklearn.")]:
                    _enable(name, module)
        _install_finder()


def enabled() -> List[str]:
    with _lock:
        return sorted({name for name, _module in _enabled})


def _implementation(name: str) -> Any:
    return importlib.import_module(f"{__name__}.{ADAPTERS[name][1]}")


def _enable(name: str, module: str) -> None:
    with _lock:
        if (name, module) in _enabled or name not in _wanted:
            return
        _enabled.add((name, module))
    try:
        _implementation(name).enable(module)
    except Exception as exc:  # noqa: BLE001 - autolog must never break an import
        log.warning("Kaimei: autolog for %s couldn't hook %s: %s", name, module, exc)
        log.debug("Kaimei: autolog failure", exc_info=True)


def _disable(name: str) -> None:
    with _lock:
        was = {item for item in _enabled if item[0] == name}
        _enabled.difference_update(was)
    if was:
        try:
            _implementation(name).disable()
        except Exception:  # noqa: BLE001
            log.debug("Kaimei: undoing autolog for %s failed.", name, exc_info=True)


def _watching(fullname: str) -> Optional[str]:
    for name in _wanted:
        modules, _impl = ADAPTERS[name]
        if fullname in modules or (name == "sklearn" and fullname.startswith("sklearn.")):
            if (name, fullname) not in _enabled:
                return name
    return None


class _Loader(importlib.abc.Loader):
    """Runs the real loader, then turns the adapter on."""

    def __init__(self, loader: Any, fullname: str, adapter: str) -> None:
        self._loader = loader
        self._fullname = fullname
        self._adapter = adapter

    def create_module(self, spec: Any) -> Any:
        return self._loader.create_module(spec)

    def exec_module(self, module: Any) -> None:
        module.__loader__ = self._loader
        if getattr(module, "__spec__", None) is not None:
            module.__spec__.loader = self._loader
        self._loader.exec_module(module)
        _enable(self._adapter, self._fullname)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._busy: Set[str] = set()

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        adapter = _watching(fullname)
        if adapter is None or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:  # noqa: BLE001
            return None
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        spec.loader = _Loader(spec.loader, fullname, adapter)
        return spec


_finder: Optional[_Finder] = None


def _install_finder() -> None:
    global _finder
    if _finder is None:
        _finder = _Finder()
        sys.meta_path.insert(0, _finder)


# --- helpers the adapters share ---------------------------------------------------------------------------------------


class Patches:
    """Attribute patches an adapter made, so ``disable`` can put the originals back."""

    def __init__(self) -> None:
        self._saved: List[Tuple[Any, str, Any, bool]] = []

    def wrap(self, owner: Any, name: str, make: Callable[[Callable[..., Any]], Callable[..., Any]]) -> None:
        original = getattr(owner, name, None)
        if original is None or getattr(original, "__kaimei__", False):
            return
        wrapper = make(original)
        functools.update_wrapper(wrapper, original)
        wrapper.__kaimei__ = True  # type: ignore[attr-defined]
        had = name in vars(owner)
        setattr(owner, name, wrapper)
        self._saved.append((owner, name, original, had))

    def restore(self) -> None:
        while self._saved:
            owner, name, original, had = self._saved.pop()
            try:
                if had:
                    setattr(owner, name, original)
                else:
                    delattr(owner, name)
            except Exception:  # noqa: BLE001
                pass


def ensure_run(framework: str, **options: Any) -> Tuple[Any, bool]:
    """The open run, or a new one for this framework's training (``owned``: finish it when training ends).
    ``(None, False)`` when no run can be made; never raises."""
    from ..run import Run, current_run

    run = current_run()
    if run is not None and not run.finished:
        return run, False
    kwargs = dict(DEFAULTS)
    kwargs.update(options)
    kwargs.setdefault("source", "autolog")
    kwargs.setdefault("framework", framework)
    project = kwargs.pop("project", None)
    try:
        return Run(project, **kwargs), True
    except Exception as exc:  # noqa: BLE001
        log.warning("Kaimei: couldn't start a run for %s training: %s", framework, exc)
        return None, False


def participate(model: Any, options: Optional[Dict[str, Any]] = None) -> Any:
    """On a rank whose adapter keeps no run while rank 0 records (Hugging Face, Lightning): an engine that takes part
    in a sharded model's per-capture collectives (FSDP, ZeRO-3), at the level rank 0's run captures at, so rank 0's
    all-reduce never waits alone; None when the model needs none. Never raises."""
    try:
        from ..run import current_run

        run = current_run()
        detail = run.detail if run is not None and not run.finished else None
        detail = detail or (options or {}).get("detail") or DEFAULTS.get("detail") or "standard"
        from ..capture.internals_torch import participant

        return participant(model, detail=detail)
    except Exception:  # noqa: BLE001
        log.debug("Kaimei: this rank's part in the capture couldn't start.", exc_info=True)
        return None


def end_run(run: Any, owned: bool, error: Optional[BaseException] = None) -> None:
    """Finish a run an adapter started (in the background, so training code never waits for the upload)."""
    if run is None or not owned:
        return
    try:
        if error is None:
            run.finish(wait=False)
        else:
            from ..run import exit_info

            status = "stopped" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, wait=False, _exit=exit_info(type(error), error, error.__traceback__))
    except Exception:  # noqa: BLE001
        log.debug("Kaimei: finishing an adapter's run failed.", exc_info=True)


def with_argument(
    function: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], name: str, change: Callable[[Any], Any]
) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
    """The call's arguments with ``name`` replaced by ``change(its value or None)``, wherever it was passed
    (by position or by keyword), so adding a callback never passes it twice."""
    import inspect

    try:
        bound = inspect.signature(function).bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        changed = dict(kwargs)
        changed[name] = change(changed.get(name))
        return args, changed
    if name in bound.arguments:
        bound.arguments[name] = change(bound.arguments[name])
        return tuple(bound.args), dict(bound.kwargs)
    changed = dict(kwargs)
    changed[name] = change(None)
    return args, changed


def argument(function: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], name: str) -> Any:
    """The value a call gives ``name``: passed by position or keyword, else the function's default; None when it
    can't be told."""
    import inspect

    try:
        bound = inspect.signature(function).bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return bound.arguments.get(name)
    except (TypeError, ValueError):
        return kwargs.get(name)


_TRAIN_NAMES = {"train", "training", "dtrain", "learn"}


def eval_prefixes(names: Sequence[str]) -> Dict[str, str]:
    """Key prefixes for a booster's evaluation sets: the training set is ``train``; a single other set is ``valid``
    (read as validation); several keep their own names (``validation_0``, ``valid_1``, …)."""
    others = [name for name in names if name not in _TRAIN_NAMES]
    out = {}
    for name in names:
        if name in _TRAIN_NAMES:
            out[name] = "train"
        elif len(others) == 1 and name.split("_")[0] in ("valid", "validation", "eval", "val", "test", "dvalid", "dval"):
            out[name] = "test" if name.startswith("test") else "valid"
        else:
            out[name] = name
    return out


def as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def numeric(value: Any) -> bool:
    """Whether a logged value is something ``log`` records as a number or a tensor."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return True
    kind = type(value).__module__.split(".", 1)[0]
    return kind in ("numpy", "torch", "jax", "jaxlib", "tensorflow") and hasattr(value, "shape")


__all__ = ["ADAPTERS", "DEFAULTS", "Patches", "autolog", "end_run", "enabled", "ensure_run", "numeric", "participate"]
