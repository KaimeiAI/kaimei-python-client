"""Attribute-accessible wrappers around JSON objects returned by the API."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional


def wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return APIObject(value)
    if isinstance(value, list):
        return [wrap(item) for item in value]
    return value


class APIObject(Mapping[str, Any]):
    """A JSON object you can read as ``obj.top_features`` or ``obj["top_features"]``.

    In a notebook, a record (an object with an ``object`` type) displays as a Kaimei card; see
    :mod:`kaimei.display` for the raw alternatives (``to_dict``, ``to_json``, ``to_frame`` and
    ``kaimei.set_display("raw")``).
    """

    _data: Dict[str, Any]

    def __init__(self, data: Dict[str, Any]) -> None:
        object.__setattr__(self, "_data", dict(data))
        for key, value in data.items():
            object.__setattr__(self, key, wrap(value))

    def to_dict(self) -> Dict[str, Any]:
        """The JSON the API returned, as a plain dict (nested values are plain dicts and lists)."""
        return dict(self._data)

    def to_json(self, indent: Optional[int] = 2, **kwargs: Any) -> str:
        """The JSON the API returned, as a string (``json.dumps`` keyword arguments pass through)."""
        import json

        kwargs.setdefault("default", str)
        kwargs.setdefault("ensure_ascii", False)
        return json.dumps(self._data, indent=indent, **kwargs)

    def to_frame(self) -> Any:
        """This record's main table as a pandas DataFrame.

        An explanation gives one row per feature (``rank``, ``feature``, ``value``,
        ``attribution``, ``share``, ``direction``: the dashboard's numbers), an insight the table of
        its payload, a model its features, a page one row per item; anything else is one flattened
        row. See :func:`kaimei.display.rows` for the exact shapes. Needs pandas.
        """
        from .display import frame

        return frame(self)

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> Any:
        """What a notebook shows: the themed card, or the JSON when ``kaimei.set_display("raw")``."""
        from .display import mimebundle

        return mimebundle(self)

    def __getitem__(self, key: str) -> Any:
        return wrap(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._data:
            return wrap(self._data[key])
        return default

    def __repr__(self) -> str:
        kind = self._data.get("object")
        if not kind:
            # A nested value such as ``explanation.output``: show the data itself.
            return repr(self._data)
        ident = self._data.get("id") or self._data.get("slug") or self._data.get("name")
        if ident:
            return f"<Kaimei {kind} {ident}>"
        return f"<Kaimei {kind}>"


class Page(APIObject):
    """A paginated list: ``page.data``, ``page.total``, ``page.has_more``.

    ``page.total_capped`` is true when ``total`` is a lower bound: for a filter the API keeps no counts for (a
    prediction's source, an explanation's method, a decision search), it counts up to 10,000 matches (API 1.12.0).
    """

    def __init__(self, data: Dict[str, Any], *, _next: Optional[Callable[[], "Page"]] = None) -> None:
        super().__init__(data)
        object.__setattr__(self, "_next", _next)

    @property
    def items(self) -> List[Any]:  # type: ignore[override]
        payload = self._data.get("data") or []
        if not isinstance(payload, list):
            return []
        return [wrap(item) for item in payload]

    def auto_paging_iter(self) -> Iterator[Any]:
        """Yield every item on this page, then follow ``has_more`` until exhausted."""
        page: Page = self
        while True:
            yield from page.items
            more = bool(getattr(page, "has_more", False))
            nxt = object.__getattribute__(page, "_next")
            if not more or nxt is None:
                return
            page = nxt()
