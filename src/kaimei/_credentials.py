"""The API key ``kaimei login`` keeps, for when ``KAIMEI_API_KEY`` is not set.

Stored as JSON in ``~/.kaimei/credentials.json`` (``KAIMEI_CONFIG_DIR`` moves the folder), readable by its owner
only on systems with file modes. An explicit ``api_key=`` and the environment variables always come first.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

FILENAME = "credentials.json"


def config_dir() -> Path:
    return Path(os.environ.get("KAIMEI_CONFIG_DIR") or Path.home() / ".kaimei").expanduser()


def path() -> Path:
    return config_dir() / FILENAME


def stored() -> Dict[str, Any]:
    """What ``kaimei login`` saved: ``{"api_key": ..., "base_url": ...}``, or ``{}``."""
    try:
        with open(path(), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def store(api_key: str, base_url: Optional[str] = None) -> Path:
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    body: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        body["base_url"] = base_url.rstrip("/")
    tmp = target.with_name(target.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    os.replace(tmp, target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


def forget() -> bool:
    try:
        os.remove(path())
        return True
    except OSError:
        return False


__all__ = ["config_dir", "forget", "path", "store", "stored"]
