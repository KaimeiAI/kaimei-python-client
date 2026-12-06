"""Parameter snapshots for the trajectory plane, kept on local disk.

The first snapshot is stored as float32 (the reference); every later one as the 16-bit difference from it, so the
rounding is relative to how far training moved, not to the size of the weights (a tensor whose difference would
overflow float16 is kept in float32). At most ``limit`` (40) are kept: past that every other one is dropped, the
first and last stay, and the collector doubles its interval, so the snapshots stay evenly spread over any length of
training.

The Gram matrix of the differences from the final point is computed in chunks of at most a million values, reading
every snapshot's chunk from disk (memory-mapped), so a trajectory never holds more than one chunk of each snapshot in
memory: full-model trajectories work up to about a billion parameters.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CHUNK = 1 << 20
FLOAT16_MAX = 65000.0


class Snapshots:
    def __init__(
        self,
        folder: Path,
        names: Sequence[str],
        shapes: Sequence[Tuple[int, ...]],
        limit: int = 40,
        dtype: str = "float16",
    ) -> None:
        if dtype not in ("float16", "float32"):
            raise ValueError('snapshots are stored as "float16" or "float32".')
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.names = list(names)
        self.shapes = [tuple(int(d) for d in s) for s in shapes]
        self.sizes = [int(_prod(s)) for s in self.shapes]
        self.offsets = [0]
        for size in self.sizes:
            self.offsets.append(self.offsets[-1] + size)
        self.total = self.offsets[-1]
        self.limit = max(2, int(limit))
        self.dtype = dtype
        self.items: List[Dict[str, Any]] = []
        self.ref: Optional[Path] = None

    # --- writing ------------------------------------------------------------------------------------------------------

    def add(self, step: int, arrays: Sequence[Any]) -> bool:
        """Store a snapshot of the parameters at ``step`` (arrays shaped like ``shapes``). Returns True when the store
        was thinned (the collector then doubles its interval)."""
        import numpy as np

        flat = np.concatenate([np.asarray(a, dtype=np.float32).reshape(-1) for a in arrays]) if arrays else np.zeros(0, np.float32)
        if flat.size != self.total:
            raise ValueError(f"a snapshot has {flat.size} values; the trajectory's tensors hold {self.total}.")
        if self.ref is None:
            self.ref = self.folder / "ref.f32"
            flat.tofile(self.ref)
        reference = np.fromfile(self.ref, dtype=np.float32)
        diff = flat - reference
        dtype = self.dtype
        if dtype == "float16" and np.any(np.abs(diff[np.isfinite(diff)]) > FLOAT16_MAX):
            dtype = "float32"
        path = self.folder / f"snap-{int(step):012d}-{len(self.items):03d}.bin"
        diff.astype(dtype).tofile(path)
        self.items.append({"step": int(step), "file": path.name, "dtype": dtype})
        self._save()
        if len(self.items) > self.limit:
            self.thin()
            return True
        return False

    def thin(self) -> None:
        """Drop every other snapshot, keeping the first and the last."""
        keep = self.items[::2]
        if self.items[-1] not in keep:
            keep.append(self.items[-1])
        for item in self.items:
            if item not in keep:
                try:
                    os.remove(self.folder / item["file"])
                except OSError:
                    pass
        self.items = keep
        self._save()

    def _save(self) -> None:
        index = {"names": self.names, "shapes": self.shapes, "dtype": self.dtype, "items": self.items}
        (self.folder / "index.json").write_text(json.dumps(index), encoding="utf-8")

    @classmethod
    def open(cls, folder: Path) -> "Snapshots":
        """A store written earlier (by this process or another)."""
        index = json.loads((Path(folder) / "index.json").read_text(encoding="utf-8"))
        store = cls(Path(folder), index["names"], [tuple(s) for s in index["shapes"]], dtype=index["dtype"])
        store.items = list(index["items"])
        ref = Path(folder) / "ref.f32"
        store.ref = ref if ref.exists() else None
        return store

    # --- reading ------------------------------------------------------------------------------------------------------

    @property
    def steps(self) -> List[int]:
        return [int(item["step"]) for item in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def _maps(self) -> Tuple[Any, List[Any]]:
        import numpy as np

        if self.ref is None:
            raise ValueError("no snapshots yet")
        reference = np.memmap(self.ref, dtype=np.float32, mode="r", shape=(self.total,))
        diffs = [np.memmap(self.folder / item["file"], dtype=item["dtype"], mode="r", shape=(self.total,)) for item in self.items]
        return reference, diffs

    def read(self, index: int) -> List[Any]:
        """Snapshot ``index`` as float32 arrays, one per tensor."""
        import numpy as np

        reference, diffs = self._maps()
        flat = np.asarray(reference, dtype=np.float32) + np.asarray(diffs[index], dtype=np.float32)
        return [flat[self.offsets[t] : self.offsets[t + 1]].reshape(self.shapes[t]) for t in range(len(self.shapes))]

    def gram(self, final: Sequence[Any], chunk: int = CHUNK) -> Any:
        """``G[i, j] = (θ_i − θ_final) · (θ_j − θ_final)`` over the snapshots, in float64, streamed in chunks."""
        import numpy as np

        reference, diffs = self._maps()
        final_flat = _Flat(final)
        m = len(diffs)
        gram = np.zeros((m, m), dtype=np.float64)
        for start in range(0, self.total, chunk):
            stop = min(self.total, start + chunk)
            base = np.asarray(reference[start:stop], dtype=np.float64) - final_flat.slice(start, stop)
            block = np.empty((m, stop - start), dtype=np.float64)
            for i, diff in enumerate(diffs):
                block[i] = base + np.asarray(diff[start:stop], dtype=np.float64)
            gram += block @ block.T
        return gram

    def combine(self, final: Sequence[Any], coefficients: Any, chunk: int = CHUNK) -> List[List[Any]]:
        """For each column ``c`` of ``coefficients`` (snapshots × k), ``Σ_i c_i (θ_i − θ_final)`` as float32 arrays per
        tensor, streamed the same way."""
        import numpy as np

        reference, diffs = self._maps()
        final_flat = _Flat(final)
        coefficients = np.asarray(coefficients, dtype=np.float64)
        k = coefficients.shape[1]
        outs = [np.zeros(self.total, dtype=np.float64) for _ in range(k)]
        for start in range(0, self.total, chunk):
            stop = min(self.total, start + chunk)
            base = np.asarray(reference[start:stop], dtype=np.float64) - final_flat.slice(start, stop)
            for i, diff in enumerate(diffs):
                d = base + np.asarray(diff[start:stop], dtype=np.float64)
                for j in range(k):
                    if coefficients[i, j] != 0:
                        outs[j][start:stop] += coefficients[i, j] * d
        return [
            [out[self.offsets[t] : self.offsets[t + 1]].astype(np.float32).reshape(self.shapes[t]) for t in range(len(self.shapes))]
            for out in outs
        ]

    def remove(self) -> None:
        """Delete the store's files."""
        for path in self.folder.glob("*"):
            try:
                path.unlink()
            except OSError:
                pass
        try:
            self.folder.rmdir()
        except OSError:
            pass


class _Flat:
    """Slices of a list of arrays as if they were one flat float64 vector."""

    def __init__(self, arrays: Sequence[Any]) -> None:
        import numpy as np

        self.parts = [np.asarray(a).reshape(-1) for a in arrays]
        self.offsets = [0]
        for part in self.parts:
            self.offsets.append(self.offsets[-1] + part.size)

    def slice(self, start: int, stop: int) -> Any:
        import numpy as np

        out = np.empty(stop - start, dtype=np.float64)
        for t, part in enumerate(self.parts):
            lo, hi = self.offsets[t], self.offsets[t + 1]
            if hi <= start or lo >= stop:
                continue
            a, b = max(lo, start), min(hi, stop)
            out[a - start : b - start] = part[a - lo : b - lo]
        return out


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for d in shape:
        out *= int(d)
    return out


__all__ = ["CHUNK", "Snapshots"]
