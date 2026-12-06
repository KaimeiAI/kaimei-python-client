"""TensorBoard, mirrored in-process: ``SummaryWriter`` calls (PyTorch's and tensorboardX's) and ``tf.summary`` calls
also reach Kaimei, so code that writes TensorBoard logs needs no change beyond ``kaimei.autolog()``.

Scalars (``add_scalar``, ``add_scalars`` as ``main/tag``), histograms (as distributions), text, images and
hyperparameters (``add_hparams``: the config, and the metrics in the summary) carry over at their own step and wall
time. TensorBoard's files are still written as before. With no run open, each ``SummaryWriter`` gets a run of its
own, named after its log directory and finished when the writer closes.
"""

from __future__ import annotations

import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Dict, Optional

from .._util import json_safe
from . import Patches, end_run, ensure_run, numeric

_patches = Patches()
_local = threading.local()
_runs: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def _writer_dir(writer: Any) -> Optional[str]:
    for name in ("log_dir", "logdir"):
        value = getattr(writer, name, None)
        if isinstance(value, str):
            return value
    getter = getattr(writer, "get_logdir", None)
    try:
        return str(getter()) if callable(getter) else None
    except Exception:  # noqa: BLE001
        return None


def _run_for(writer: Any) -> Any:
    if getattr(_local, "quiet", False):
        return None
    from ..run import current_run

    run = current_run()
    if run is not None and not run.finished:
        return run
    owned = _runs.get(writer)
    if owned is not None and not owned.finished:
        return owned
    folder = _writer_dir(writer)
    made, is_owned = ensure_run("tensorboard", name=Path(folder).name if folder else None, source="tensorboard")
    if made is not None and is_owned:
        _runs[writer] = made
    return made


def _ms(walltime: Any) -> Optional[int]:
    try:
        return int(float(walltime) * 1000) if walltime is not None else None
    except (TypeError, ValueError):
        return None


def _step(run: Any, step: Any) -> int:
    try:
        return int(step) if step is not None else run.step
    except (TypeError, ValueError):
        return run.step


def _mirror(name: str, handle: Any) -> Any:
    def make(original: Any) -> Any:
        def method(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(self, *args, **kwargs)
            try:
                run = _run_for(self)
                if run is not None:
                    handle(run, *args, **kwargs)
            except Exception:  # noqa: BLE001 - TensorBoard logging must never fail because of Kaimei
                pass
            return result

        return method

    return make


def _scalar(run: Any, tag: str, scalar_value: Any, global_step: Any = None, walltime: Any = None, *rest: Any, **kw: Any) -> None:
    if numeric(scalar_value):
        run._log_internal({tag: scalar_value}, step=_step(run, global_step), when=_ms(walltime), move=True)


def _scalars(run: Any, main_tag: str, tag_scalar_dict: Dict[str, Any], global_step: Any = None, walltime: Any = None, *rest: Any, **kw: Any) -> None:
    values = {f"{main_tag}/{tag}": value for tag, value in tag_scalar_dict.items() if numeric(value)}
    if values:
        run._log_internal(values, step=_step(run, global_step), when=_ms(walltime), move=True)


def _histogram(run: Any, tag: str, values: Any, global_step: Any = None, *rest: Any, walltime: Any = None, **kw: Any) -> None:
    run._log_internal({tag: values}, step=_step(run, global_step), when=_ms(walltime), move=True)


def _text(run: Any, tag: str, text_string: Any, global_step: Any = None, walltime: Any = None, *rest: Any, **kw: Any) -> None:
    from ..media import Text

    run._append(("m", tag, _step(run, global_step), _ms(walltime) or _now(), Text(text_string)))


def _image(run: Any, tag: str, img_tensor: Any, global_step: Any = None, walltime: Any = None, dataformats: str = "CHW", *rest: Any, **kw: Any) -> None:
    from ..media import Image

    run._append(("m", tag, _step(run, global_step), _ms(walltime) or _now(), Image(img_tensor, dataformats=dataformats)))


def _images(run: Any, tag: str, img_tensor: Any, global_step: Any = None, walltime: Any = None, dataformats: str = "NCHW", *rest: Any, **kw: Any) -> None:
    _image(run, tag, img_tensor, global_step, walltime, dataformats)


def _now() -> int:
    from .._util import now_ms

    return now_ms()


def _make_hparams(original: Any) -> Any:
    def add_hparams(self: Any, hparam_dict: Any, metric_dict: Any, *args: Any, **kwargs: Any) -> Any:
        run = None
        try:
            run = _run_for(self)
        except Exception:  # noqa: BLE001
            pass
        _local.quiet = True
        try:
            result = original(self, hparam_dict, metric_dict, *args, **kwargs)
        finally:
            _local.quiet = False
        try:
            if run is not None:
                run.config.update(json_safe(dict(hparam_dict or {})))
                metrics = {k: v for k, v in dict(metric_dict or {}).items() if numeric(v)}
                if metrics:
                    run.summary.update(json_safe({k: float(v) for k, v in metrics.items()}))
        except Exception:  # noqa: BLE001
            pass
        return result

    return add_hparams


def _make_close(original: Any) -> Any:
    def close(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        owned = _runs.pop(self, None)
        if owned is not None:
            end_run(owned, True)
        return result

    return close


def _patch_writer(writer_class: Any) -> None:
    _patches.wrap(writer_class, "add_scalar", _mirror("add_scalar", _scalar))
    _patches.wrap(writer_class, "add_scalars", _mirror("add_scalars", _scalars))
    _patches.wrap(writer_class, "add_histogram", _mirror("add_histogram", _histogram))
    _patches.wrap(writer_class, "add_text", _mirror("add_text", _text))
    _patches.wrap(writer_class, "add_image", _mirror("add_image", _image))
    _patches.wrap(writer_class, "add_images", _mirror("add_images", _images))
    _patches.wrap(writer_class, "add_hparams", _make_hparams)
    _patches.wrap(writer_class, "close", _make_close)


def _patch_tf(tf: Any) -> None:
    summary = getattr(tf, "summary", None)
    if summary is None:
        return

    def default_step(step: Any) -> Any:
        if step is not None:
            return step
        try:
            got = summary.experimental.get_step()
            return int(got.numpy()) if got is not None and hasattr(got, "numpy") else got
        except Exception:  # noqa: BLE001
            return None

    def make(kind: str) -> Any:
        def factory(original: Any) -> Any:
            def function(name: str, data: Any, step: Any = None, *args: Any, **kwargs: Any) -> Any:
                result = original(name, data, step, *args, **kwargs)
                try:
                    if tf.executing_eagerly() and not getattr(_local, "quiet", False):
                        from ..media import Image, Text
                        from ..run import current_run

                        run = current_run()
                        if run is not None and not run.finished:
                            at = _step(run, default_step(step))
                            if kind in ("scalar", "histogram"):
                                run._log_internal({name: data}, step=at)
                            elif kind == "text":
                                text = data.numpy() if hasattr(data, "numpy") else data
                                text = text.decode("utf-8", "replace") if isinstance(text, bytes) else str(text)
                                run._append(("m", name, at, _now(), Text(text)))
                            elif kind == "image":
                                run._append(("m", name, at, _now(), Image(data, dataformats="NHWC")))
                except Exception:  # noqa: BLE001
                    pass
                return result

            return function

        return factory

    for kind in ("scalar", "histogram", "text", "image"):
        _patches.wrap(summary, kind, make(kind))


def enable(module: str) -> None:
    if module == "torch.utils.tensorboard":
        from torch.utils.tensorboard import writer

        _patch_writer(writer.SummaryWriter)
    elif module == "tensorboardX":
        import tensorboardX

        _patch_writer(tensorboardX.SummaryWriter)
    elif module == "tensorflow":
        tf = sys.modules.get("tensorflow")
        if tf is not None:
            _patch_tf(tf)


def disable() -> None:
    _patches.restore()
    for run in list(_runs.values()):
        end_run(run, True)
    _runs.clear()


__all__ = ["disable", "enable"]
