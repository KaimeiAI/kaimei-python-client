"""The module tree of a model: names, types and parameter shapes, never values (contract §1, at most 2 MB).

Reads PyTorch modules, Keras layers and scikit-learn MLPs. Anything else has no tree (``None``).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

MAX_BYTES = 2 * 1024 * 1024


def module_tree(model: Any) -> Optional[Dict[str, Any]]:
    try:
        kind = type(model).__module__.split(".", 1)[0]
        if kind in ("keras", "tf_keras", "tensorflow") or (hasattr(model, "layers") and hasattr(model, "weights")):
            # Before the PyTorch check: on Keras's torch backend a layer is also a torch module.
            tree = _keras(model)
        elif hasattr(model, "named_modules") and hasattr(model, "named_parameters"):
            tree = _torch(model)
        elif hasattr(model, "coefs_") and hasattr(model, "intercepts_"):
            tree = _sklearn_mlp(model)
        else:
            return None
    except Exception:  # noqa: BLE001 - the tree is a nicety, never a reason to fail
        return None
    return _fit(tree)


def _torch(model: Any) -> Dict[str, Any]:
    modules: List[Dict[str, Any]] = []
    total = 0
    for name, module in model.named_modules():
        parent: Optional[str] = None if name == "" else (name.rsplit(".", 1)[0] if "." in name else "")
        entry: Dict[str, Any] = {"name": name, "type": type(module).__name__, "parent": parent}
        params = []
        for pname, param in module.named_parameters(recurse=False):
            full = f"{name}.{pname}" if name else pname
            params.append({"name": full, "shape": list(param.shape), "trainable": bool(param.requires_grad)})
            total += int(param.numel())
        if params:
            entry["params"] = params
        modules.append(entry)
    return {"version": 1, "framework": "pytorch", "param_count": total, "modules": modules}


def _keras(model: Any) -> Dict[str, Any]:
    modules: List[Dict[str, Any]] = [{"name": "", "type": type(model).__name__, "parent": None}]
    total = 0
    seen = set()

    def walk(layer: Any, prefix: str, parent: str) -> None:
        nonlocal total
        for child in getattr(layer, "layers", None) or []:
            if id(child) in seen:
                continue
            seen.add(id(child))
            name = f"{prefix}{child.name}"
            entry: Dict[str, Any] = {"name": name, "type": type(child).__name__, "parent": parent}
            params = []
            trainable_ids = {id(w) for w in getattr(child, "trainable_weights", [])}
            own = getattr(child, "weights", []) if not getattr(child, "layers", None) else []
            for weight in own:
                shape = [int(d) if d is not None else -1 for d in tuple(weight.shape)]
                wname = getattr(weight, "path", None) or getattr(weight, "name", "weight")
                params.append({"name": f"{name}.{str(wname).split('/')[-1]}", "shape": shape, "trainable": id(weight) in trainable_ids})
                count = 1
                for d in shape:
                    count *= max(d, 0)
                total += count
            if params:
                entry["params"] = params
            modules.append(entry)
            walk(child, name + ".", name)

    walk(model, "", "")
    return {"version": 1, "framework": "keras", "param_count": total, "modules": modules}


def _sklearn_mlp(model: Any) -> Dict[str, Any]:
    modules: List[Dict[str, Any]] = [{"name": "", "type": type(model).__name__, "parent": None}]
    total = 0
    for index, (coef, intercept) in enumerate(zip(model.coefs_, model.intercepts_)):
        name = f"layers.{index}"
        modules.append(
            {
                "name": name,
                "type": "Dense",
                "parent": "",
                "params": [
                    {"name": f"{name}.coef", "shape": list(coef.shape), "trainable": True},
                    {"name": f"{name}.intercept", "shape": list(intercept.shape), "trainable": True},
                ],
            }
        )
        total += int(coef.size) + int(intercept.size)
    return {"version": 1, "framework": "sklearn", "param_count": total, "modules": modules}


def _fit(tree: Dict[str, Any]) -> Dict[str, Any]:
    """Within 2 MB: parameter lists go first, then modules from the end."""
    if len(json.dumps(tree)) <= MAX_BYTES:
        return tree
    modules = [{k: v for k, v in m.items() if k != "params"} for m in tree["modules"]]
    tree = {**tree, "modules": modules}
    while modules and len(json.dumps(tree)) > MAX_BYTES:
        del modules[len(modules) // 2 :]
    return tree


__all__ = ["module_tree"]
