from __future__ import annotations

from typing import Any, Mapping, Optional

from .._objects import APIObject, wrap
from ._base import Page, Resource, compact


class Sweeps(Resource):
    """Hyperparameter sweeps (Kaimei Training): ``kaimei.sweep`` and ``kaimei.agent`` use these calls."""

    def create(self, config: Mapping[str, Any], *, project: Optional[str] = None) -> APIObject:
        """A sweep from W&B's sweep configuration: ``method`` (``grid``, ``random`` or ``bayes``), ``parameters``,
        ``metric`` (``{"name", "goal"}``), ``run_cap``, ``name``. Keys Kaimei doesn't use (``program``, ...) are
        ignored."""
        body = dict(config)
        if project is not None:
            body["project"] = project
        return self._post("/v1/sweeps", body)

    def list(
        self, *, project: Optional[str] = None, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> Page:
        return self._page("/v1/sweeps", compact({"project": project, "status": status, "limit": limit, "offset": offset}))

    def retrieve(self, sweep_id: str) -> APIObject:
        """The sweep, each trial's values, run and metric, and the best finished trial."""
        return self._get(f"/v1/sweeps/{sweep_id}")

    get = retrieve

    def next(self, sweep_id: str) -> Optional[APIObject]:
        """The next trial, ``{"trial", "params"}``, or None when the sweep is done."""
        found = self._client._request("POST", f"/v1/sweeps/{sweep_id}/next")
        return wrap(found) if found else None

    def stop(self, sweep_id: str) -> APIObject:
        """No more trials are handed out; runs already going carry on."""
        return self._post(f"/v1/sweeps/{sweep_id}/stop")
