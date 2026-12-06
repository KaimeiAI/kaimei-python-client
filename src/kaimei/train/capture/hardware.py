"""Hardware load every 10 seconds: CPU and memory through ``psutil`` (or ``/proc`` on Linux without it), and each
GPU's use, memory, temperature and power through NVML when ``pynvml`` (``nvidia-ml-py``) is installed.

Keys follow the contract: ``cpu_percent``, ``memory_percent``, ``gpu<i>/util``, ``gpu<i>/memory_percent``,
``gpu<i>/temp_c``, ``gpu<i>/power_w``; the run puts them under ``system/`` (``system/rank<r>/`` on other ranks).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

INTERVAL = 10.0


class Sampler:
    def __init__(self) -> None:
        self._psutil: Any = None
        self._nvml: Any = None
        self._gpus: List[Any] = []
        self._proc_cpu: Optional[Tuple[int, int]] = None
        try:
            import psutil

            psutil.cpu_percent(interval=None)
            self._psutil = psutil
        except Exception:  # noqa: BLE001
            self._psutil = None
            self._proc_cpu = _proc_stat()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._gpus = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            self._nvml = pynvml
        except Exception:  # noqa: BLE001
            self._nvml = None

    def sample(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self._psutil is not None:
            try:
                out["cpu_percent"] = float(self._psutil.cpu_percent(interval=None))
                out["memory_percent"] = float(self._psutil.virtual_memory().percent)
            except Exception:  # noqa: BLE001
                pass
        else:
            now = _proc_stat()
            if now is not None and self._proc_cpu is not None:
                busy = now[0] - self._proc_cpu[0]
                total = now[1] - self._proc_cpu[1]
                if total > 0:
                    out["cpu_percent"] = 100.0 * busy / total
            self._proc_cpu = now
            memory = _proc_memory_percent()
            if memory is not None:
                out["memory_percent"] = memory
        nvml = self._nvml
        for index, handle in enumerate(self._gpus):
            prefix = f"gpu{index}/"
            try:
                out[prefix + "util"] = float(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:  # noqa: BLE001
                pass
            try:
                memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                out[prefix + "memory_percent"] = 100.0 * float(memory.used) / float(memory.total or 1)
            except Exception:  # noqa: BLE001
                pass
            try:
                out[prefix + "temp_c"] = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))
            except Exception:  # noqa: BLE001
                pass
            try:
                out[prefix + "power_w"] = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:  # noqa: BLE001
                pass
        return out


def _proc_stat() -> Optional[Tuple[int, int]]:
    if not os.path.exists("/proc/stat"):
        return None
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            fields = [int(v) for v in handle.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
    total = sum(fields)
    return total - idle, total


def _proc_memory_percent() -> Optional[float]:
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                name, _, rest = line.partition(":")
                info[name] = int(rest.split()[0])
        total = info["MemTotal"]
        available = info.get("MemAvailable", info.get("MemFree", 0))
        return 100.0 * (total - available) / total
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        return None


__all__ = ["INTERVAL", "Sampler"]
