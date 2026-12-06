"""What a run records about where it ran: Python, OS, CPU and GPU models, packages, git and the command line.

Environment variables are never read into it. The git remote loses any user or token before ``@``; the diff is
taken only with ``code="diff"``; the command line has secret-looking values masked.
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional

from .._mask import mask_argv, strip_url_credentials

#: Frameworks whose version is worth knowing when they are already imported (nothing is imported to find out).
FRAMEWORKS = (
    "torch",
    "lightning",
    "pytorch_lightning",
    "transformers",
    "accelerate",
    "keras",
    "tensorflow",
    "jax",
    "xgboost",
    "lightgbm",
    "catboost",
    "sklearn",
    "scipy",
    "optuna",
    "stable_baselines3",
    "numpy",
)
MAX_DIFF_BYTES = 1024 * 1024

_cache_lock = threading.Lock()
_cached: Optional[Dict[str, Any]] = None
#: git facts by working directory, read once per process (each read is four git commands).
_git_lock = threading.Lock()
_git_cache: Dict[str, Optional[Dict[str, Any]]] = {}


def basic(argv: bool = True, rank: int = 0, world_size: int = 1) -> Dict[str, Any]:
    """The cheap part, read at ``init``."""
    from ...client import __version__

    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "kaimei": __version__,
        "rank": rank,
        "world_size": world_size,
        "frameworks": frameworks(),
    }
    if argv:
        args = list(sys.argv)
        env["argv"] = mask_argv(args)
        if args and args[0]:
            env["program"] = os.path.basename(args[0])
    return env


def frameworks() -> Dict[str, str]:
    found = {}
    for name in FRAMEWORKS:
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module is not None else None
        if isinstance(version, str):
            found[name] = version
    return found


def full(code: Any = True, packages: bool = True) -> Dict[str, Any]:
    """The slower part (packages, git, CPU model, memory, GPUs), read once per process (git once per working
    directory) on a background thread; later runs of the process get it at once (see :func:`warm`)."""
    global _cached
    with _cache_lock:
        if _cached is None:
            found: Dict[str, Any] = {"cpu": cpu_model(), "memory_bytes": memory_total(), "gpus": gpus()}
            if packages:
                found["packages"] = installed_packages()
            _cached = found
        env = dict(_cached)
    if code:
        repo = _git_once()
        if repo:
            env["git"] = repo
    return env


def warm(code: Any = True) -> bool:
    """Whether :func:`full` answers from what this process has read already (no command to run, nothing to wait
    for). Takes no lock: it is asked on the training thread while another thread may be reading."""
    if _cached is None:
        return False
    if not code:
        return True
    try:
        return os.getcwd() in _git_cache
    except OSError:
        return False


def _git_once() -> Optional[Dict[str, Any]]:
    try:
        cwd = os.getcwd()
    except OSError:
        return None
    with _git_lock:  # runs started meanwhile wait for this read instead of running git themselves
        if cwd not in _git_cache:
            _git_cache[cwd] = git()
        known = _git_cache[cwd]
    return dict(known) if known else None


def installed_packages() -> Dict[str, str]:
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover
        return {}
    out: Dict[str, str] = {}
    try:
        for dist in metadata.distributions():
            try:
                name = dist.metadata["Name"]
            except Exception:  # noqa: BLE001
                continue
            if name:
                out[str(name)] = str(dist.version)
    except Exception:  # noqa: BLE001
        pass
    return dict(sorted(out.items(), key=lambda item: item[0].lower()))


def _run(args: List[str], cwd: Optional[str] = None, limit: int = 64 * 1024) -> Optional[str]:
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        done = subprocess.run(
            args,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=5,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout[:limit].decode("utf-8", "replace").strip()


def git(cwd: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Commit, branch, remote (without credentials) and whether the tree has uncommitted changes."""
    root = _run(["git", "rev-parse", "--show-toplevel"], cwd)
    if not root:
        return None
    info: Dict[str, Any] = {"commit": _run(["git", "rev-parse", "HEAD"], cwd)}
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd)
    if branch:
        info["branch"] = branch
    remote = _run(["git", "config", "--get", "remote.origin.url"], cwd)
    if remote:
        info["remote"] = strip_url_credentials(remote)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd)
    info["dirty"] = bool(status)
    return info


def git_diff(cwd: Optional[str] = None) -> Optional[bytes]:
    """``git diff HEAD`` up to 1 MB, only asked for with ``code="diff"``."""
    try:
        flags = 0x08000000 if os.name == "nt" else 0
        done = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=10,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if done.returncode != 0 or not done.stdout:
        return None
    return done.stdout[:MAX_DIFF_BYTES]


def cpu_model() -> Optional[str]:
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "win32":  # what mypy reads as Windows-only, so a check on Linux leaves winreg alone
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        elif system == "Darwin":
            return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or None


def memory_total() -> Optional[int]:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def gpus() -> List[Dict[str, Any]]:
    """GPU models and memory through NVML when ``pynvml`` (``nvidia-ml-py``) is installed, else through PyTorch
    when it has already started CUDA (asking it otherwise would start CUDA just to look)."""
    found: List[Dict[str, Any]] = []
    try:
        import pynvml

        pynvml.nvmlInit()
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            found.append(
                {
                    "index": index,
                    "name": name.decode() if isinstance(name, bytes) else str(name),
                    "memory_bytes": int(memory.total),
                }
            )
        return found
    except Exception:  # noqa: BLE001
        pass
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                found.append({"index": index, "name": props.name, "memory_bytes": int(props.total_memory)})
    except Exception:  # noqa: BLE001
        pass
    return found


__all__ = ["basic", "frameworks", "full", "git", "git_diff", "installed_packages", "warm"]
