"""Images, text and tables logged with a run. Each becomes a run file (``POST /v1/runs/{id}/files``) under the key
it was logged as, at its step. Encoding happens on the journal thread, not in ``log``.

A file over 16 MB (up to 5 GB), or any file whose ``upload`` is ``"object"``, goes straight to the API's object
storage instead (``POST /v1/runs/{id}/files/uploads``); an API without it keeps the 16 MB rule."""

from __future__ import annotations

import io
import json
import struct
import zlib
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from ._util import json_safe, log

#: The API takes run files up to 16 MB in one request.
MAX_FILE_BYTES = 16 * 1024 * 1024
#: With object storage, a file goes there in one PUT, up to 5 GB.
MAX_OBJECT_BYTES = 5_000_000_000
#: ``auto``: over 16 MB to object storage, the rest to the API; ``object``: to object storage whatever its size.
UPLOADS = ("auto", "object")


class Media:
    """Something logged as a file: ``kind`` is the run-file kind (``media``, ``text``, ``table``, ``code``,
    ``artifact``, ``other``)."""

    kind = "other"
    #: Where the file goes: ``"auto"`` (object storage over 16 MB) or ``"object"`` (object storage always).
    upload = "auto"

    def encode(self) -> Tuple[bytes, str, str]:
        """``(content, file extension, content type)``."""
        raise NotImplementedError


class Text(Media):
    """Text logged at a step, such as generated samples: ``run.log({"samples/text": kaimei.Text(output)})``."""

    kind = "text"

    def __init__(self, text: Any) -> None:
        self.text = str(text)

    def encode(self) -> Tuple[bytes, str, str]:
        return self.text.encode("utf-8"), ".txt", "text/plain; charset=utf-8"


class Table(Media):
    """A table logged at a step: ``kaimei.Table(columns=["input", "label"], data=[["a", 1], ["b", 0]])`` or
    ``kaimei.Table(dataframe=df)``. Sent as JSON ``{"columns": [...], "data": [[...], ...]}``."""

    kind = "table"

    def __init__(
        self,
        columns: Optional[Sequence[Any]] = None,
        data: Optional[Sequence[Sequence[Any]]] = None,
        dataframe: Any = None,
    ) -> None:
        if dataframe is not None:
            columns = [str(c) for c in dataframe.columns]
            data = dataframe.itertuples(index=False, name=None)
        rows = [list(row) for row in (data or [])]
        if columns is None:
            width = max((len(row) for row in rows), default=0)
            columns = [f"col{i}" for i in range(width)]
        self.columns: List[str] = [str(c) for c in columns]
        self.data: List[List[Any]] = rows

    def encode(self) -> Tuple[bytes, str, str]:
        body = {"columns": self.columns, "data": json_safe(self.data)}
        return json.dumps(body, ensure_ascii=False).encode("utf-8"), ".json", "application/json"


class Image(Media):
    """An image logged at a step: a PIL image, an array or tensor (``HW``, ``HWC`` or ``CHW``; floats in 0–1 or
    0–255 integers), PNG or JPEG bytes, or a path. ``dataformats`` says the layout when it is ambiguous."""

    kind = "media"

    def __init__(self, data: Any, caption: Optional[str] = None, dataformats: Optional[str] = None) -> None:
        self.caption = caption
        self.dataformats = dataformats
        kind = type(data).__module__.split(".", 1)[0]
        if kind == "torch" and hasattr(data, "detach"):
            data = data.detach().clone()
        elif kind == "numpy":
            import numpy as np

            data = np.array(data, copy=True)
        self._data = data

    def encode(self) -> Tuple[bytes, str, str]:
        data = self._data
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
            return raw, _extension(raw), _content_type(raw)
        if isinstance(data, (str, Path)):
            raw = Path(data).read_bytes()
            return raw, _extension(raw), _content_type(raw)
        if hasattr(data, "save") and hasattr(data, "mode"):
            buffer = io.BytesIO()
            data.save(buffer, format="PNG")
            return buffer.getvalue(), ".png", "image/png"
        return png(_pixels(data, self.dataformats)), ".png", "image/png"


def _extension(raw: bytes) -> str:
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if raw[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    return ".bin"


def _content_type(raw: bytes) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".gif": "image/gif"}.get(
        _extension(raw), "application/octet-stream"
    )


def _pixels(data: Any, dataformats: Optional[str]) -> Any:
    """An ``H×W×C`` uint8 NumPy array (C in 1, 3, 4) from an array or tensor."""
    import numpy as np

    kind = type(data).__module__.split(".", 1)[0]
    if kind == "torch":
        data = data.detach().to("cpu").float().numpy()
    elif kind == "tensorflow" and hasattr(data, "numpy"):
        data = data.numpy()
    arr = np.asarray(data)
    fmt = (dataformats or "").upper()
    if arr.ndim == 4:
        arr = arr[0]
        fmt = fmt[1:] if len(fmt) == 4 else fmt
    if arr.ndim == 3:
        chw = fmt == "CHW" or (not fmt and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4))
        if chw:
            arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 2:
        arr = arr[:, :, None]
    else:
        raise ValueError(f"An image needs 2 or 3 dimensions, not {arr.ndim}.")
    if arr.dtype.kind == "f":
        finite = arr[np.isfinite(arr)]
        scale = 255.0 if finite.size == 0 or float(finite.max()) <= 1.0 else 1.0
        arr = np.clip(np.nan_to_num(arr) * scale, 0, 255)
    elif arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    return np.ascontiguousarray(arr.astype(np.uint8))


def png(pixels: Any) -> bytes:
    """A PNG of an ``H×W×C`` uint8 array (C = 1 grey, 3 RGB, 4 RGBA), with the standard library only."""
    height, width, channels = pixels.shape
    color = {1: 0, 2: 4, 3: 2, 4: 6}[int(channels)]
    rows = pixels.reshape(height, width * channels)
    raw = b"".join(b"\x00" + rows[y].tobytes() for y in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


class RawFile(Media):
    """Bytes attached as a run file of any kind (a code diff, a package list, model weights):
    ``run.log({"weights/final": RawFile(data, kind="artifact", extension=".pt", upload="object")})``.

    ``upload="object"`` sends it to the API's object storage whatever its size; the default, ``"auto"``, does so only
    over 16 MB. Up to 5 GB either way."""

    def __init__(
        self,
        content: bytes,
        kind: str = "other",
        extension: str = ".bin",
        content_type: str = "",
        upload: str = "auto",
    ) -> None:
        self.content = content
        self.kind = kind
        self.extension = extension
        self.content_type = content_type or "application/octet-stream"
        if upload not in UPLOADS:
            log.warning("Kaimei: RawFile(upload=%r) is not one of %s; sending it as \"auto\".", upload, UPLOADS)
            upload = "auto"
        self.upload = upload

    def encode(self) -> Tuple[bytes, str, str]:
        return self.content, self.extension, self.content_type


__all__ = ["Image", "MAX_FILE_BYTES", "MAX_OBJECT_BYTES", "Media", "RawFile", "Table", "Text", "png"]
