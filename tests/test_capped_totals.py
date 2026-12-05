"""A list whose total the API counted only so far (API 1.12.0) says so in a notebook."""

from __future__ import annotations

from kaimei._html import render
from kaimei._objects import wrap


def _page(total: int, capped: bool) -> dict:
    rows = [{"object": "prediction", "id": f"p{i}", "model_id": "m", "created_at": "2026-12-06T00:00:00Z"} for i in range(3)]
    return {"object": "list", "data": rows, "total": total, "limit": 3, "offset": 0, "has_more": True,
            "total_capped": capped}


def test_a_capped_total_reads_as_a_lower_bound() -> None:
    page = wrap(_page(10_000, True))
    assert page.total_capped is True
    assert "10,000+ predictions" in render(page._data)


def test_an_exact_total_reads_as_it_is() -> None:
    assert "10,000 predictions" in render(_page(10_000, False)) and "10,000+" not in render(_page(10_000, False))
