"""``kaimei landscape``: a landscape from saved checkpoints, on any machine, attached to a run.

::

    kaimei landscape --run run_… --checkpoints ./ckpt --loss train:loss_fn --data train:eval_batches --kind pca-plane

``--loss pkg.mod:fn`` is ``fn(params, batch)`` over a checkpoint's parameter dict (``torch.func.functional_call``
makes that one line for a PyTorch model), or with ``--model pkg.mod:make_model`` (a function returning the module the
checkpoints load into) ``fn(model, batch)``. ``--data pkg.mod:name`` is evaluation data, or a function returning it.
Checkpoints are ``torch.save``d state dicts (or dicts holding one under ``state_dict``/``model``, as Lightning
writes), ``.npz`` or ``.safetensors`` files, or Hugging Face ``checkpoint-<step>`` folders; their step is the last
number in the name. The last checkpoint is the centre; the others make the trajectory (at most 40, evenly spread).

With ``--model`` the module's batch-norm layers are evaluated on each evaluation batch's own statistics
(``--batchnorm running``: on the last checkpoint's running statistics, as before). ``--levels N`` asks for a plane at
``N`` zoom levels (by default 2 for a trajectory plane, 1 for a random one).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUFFIXES = (".pt", ".pth", ".bin", ".ckpt", ".npz", ".safetensors")
HF_FILES = ("model.safetensors", "pytorch_model.bin")


def import_object(spec: str) -> Any:
    """``pkg.mod:name`` (or ``path/to/file.py:name``; dotted names reach attributes)."""
    if ":" not in spec:
        raise ValueError(f"{spec!r} is module:name, such as train:loss_fn.")
    module_name, _, attribute = spec.rpartition(":")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    if module_name.endswith(".py") or os.sep in module_name or "/" in module_name:
        path = Path(module_name).resolve()
        loaded = importlib.util.spec_from_file_location(path.stem, path)
        if loaded is None or loaded.loader is None:
            raise ValueError(f"can't load {path}")
        module = importlib.util.module_from_spec(loaded)
        sys.modules[path.stem] = module
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    value: Any = module
    for part in attribute.split("."):
        value = getattr(value, part)
    return value


def find_checkpoints(folder: Path) -> List[Tuple[int, Path]]:
    """``(step, path)`` of every checkpoint in ``folder``, by step."""
    found: List[Tuple[Optional[int], float, Path]] = []
    for entry in sorted(folder.iterdir()):
        target: Optional[Path] = None
        if entry.is_file() and entry.suffix.lower() in SUFFIXES:
            target = entry
        elif entry.is_dir():
            for name in HF_FILES:
                if (entry / name).is_file():
                    target = entry / name
                    break
        if target is None:
            continue
        numbers = re.findall(r"\d+", entry.stem if entry.is_file() else entry.name)
        found.append((int(numbers[-1]) if numbers else None, entry.stat().st_mtime, target))
    if not found:
        raise FileNotFoundError(f"no checkpoints in {folder} (looked for {', '.join(SUFFIXES)} and checkpoint folders).")
    if all(step is not None for step, _m, _p in found):
        ordered = sorted(found, key=lambda item: (item[0], item[1]))
        return [(int(step), path) for step, _m, path in ordered]  # type: ignore[arg-type]
    ordered = sorted(found, key=lambda item: item[1])
    return [(index, path) for index, (_s, _m, path) in enumerate(ordered)]


def load_checkpoint(path: Path, unsafe: bool = False) -> Dict[str, Any]:
    from .schedule import _load_state

    try:
        return _load_state(path)
    except Exception as exc:  # noqa: BLE001
        if not unsafe or path.suffix.lower() in (".npz", ".safetensors"):
            raise RuntimeError(
                f"couldn't read {path} as plain weights ({exc}); if you trust the file, --unsafe-load reads it with "
                "torch.load(weights_only=False)."
            ) from exc
        import torch

        state = torch.load(str(path), map_location="cpu", weights_only=False)
        for key in ("state_dict", "model", "model_state_dict"):
            if isinstance(state, dict) and isinstance(state.get(key), dict):
                return dict(state[key])
        return dict(state)


def _evenly(items: List[Any], count: int) -> List[Any]:
    if len(items) <= count:
        return items
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def run_cli(args: Any) -> int:
    from .data import fixed_batches
    from .methods import compute
    from .models import FunctionalModel, TorchModel
    from .snapshots import Snapshots

    began = time.perf_counter()
    loss = import_object(args.loss)
    data = import_object(args.data)
    if callable(data) and not hasattr(data, "__len__") and not hasattr(data, "__iter__"):
        data = data()
    checkpoints = find_checkpoints(Path(args.checkpoints))
    layers = args.layers
    evalset = fixed_batches(data, batches=args.batches, batch_size=args.batch_size, seed=args.seed)
    final_step, final_path = checkpoints[-1]
    final_state = load_checkpoint(final_path, args.unsafe_load)
    if args.model:
        module = import_object(args.model)()
        module.load_state_dict(final_state)
        # The checkpoints set the module's parameters; its batch-norm layers keep the last checkpoint's running
        # statistics, so they are evaluated on each batch's own (--batchnorm running for the old way).
        model: Any = TorchModel(module, loss=loss, layers=layers, batchnorm=getattr(args, "batchnorm", None) or "batch")
    else:
        # A loss over the parameter dict does its own forward pass: how it normalises is its to say.
        model = FunctionalModel(final_state, loss, layers=layers)

    def vector_of(path: Path) -> Any:
        state = load_checkpoint(path, args.unsafe_load)
        missing = [n for n in model.names if n not in state]
        if missing:
            raise ValueError(f"{path} has no {missing[0]}")
        return model.from_numpy([_numpy(state[n]) for n in model.names])

    options: Dict[str, Any] = {"resolution": args.resolution, "seed": args.seed, "center_step": final_step}
    if getattr(args, "levels", None) is not None:
        options["levels"] = args.levels
    temp: Optional[tempfile.TemporaryDirectory] = None
    try:
        if args.kind == "pca-plane":
            if len(checkpoints) < 3:
                raise ValueError("a trajectory plane needs at least 3 checkpoints (2 besides the last).")
            temp = tempfile.TemporaryDirectory(prefix="kaimei-landscape-")
            store = Snapshots(Path(temp.name), model.names, model.shapes(), limit=10_000, dtype="float32")
            for step, path in _evenly(checkpoints[:-1], 40):
                store.add(step, model.numpy(vector_of(path)))
            options["snapshots"] = store
        elif args.kind == "random-plane":
            options["ranges"] = [[-args.range, args.range], [-args.range, args.range]]
        elif args.kind == "line":
            first_step, first_path = checkpoints[0]
            options.update(start=vector_of(first_path), end=model.get(), from_step=first_step, to_step=final_step)
        body = compute(args.kind, model, evalset, **options)
    finally:
        if temp is not None:
            temp.cleanup()
    body["stats"]["source"] = "kaimei landscape"
    body["stats"]["checkpoints"] = len(checkpoints)
    if args.out:
        Path(args.out).write_text(json.dumps(_safe(body)), encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    if args.no_upload:
        print(f"{args.kind}: computed in {time.perf_counter() - began:.1f} s (not uploaded).", flush=True)
        return 0
    from ...client import Kaimei

    client = Kaimei(api_key=args.api_key, base_url=args.base_url, max_retries=3)
    if not client._transport.api_key:
        print("No API key: set KAIMEI_API_KEY or run `kaimei login` (or use --out with --no-upload).", flush=True)
        return 1
    created = client.runs.create_landscape(args.run, _safe(body))
    print(f"{args.kind} {created.get('id')} attached to {args.run} ({time.perf_counter() - began:.1f} s).", flush=True)
    return 0


def _numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().float().numpy()
    import numpy as np

    return np.asarray(value, dtype=np.float32)


def _safe(body: Dict[str, Any]) -> Any:
    from .._util import json_safe

    return json_safe(body)


__all__ = ["find_checkpoints", "import_object", "load_checkpoint", "run_cli"]
