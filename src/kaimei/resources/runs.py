from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

from .._objects import APIObject
from ._base import Page, Resource, compact


def _csv(value: Union[None, str, Sequence[str]]) -> Optional[str]:
    if value is None or isinstance(value, str):
        return value
    return ",".join(str(v) for v in value)


class Runs(Resource):
    """Training runs (Kaimei Training). Runs are made by ``kaimei.init``; these calls read and manage them."""

    def list(
        self,
        *,
        project: Optional[str] = None,
        model: Optional[str] = None,
        status: Optional[str] = None,
        group: Optional[str] = None,
        tag: Optional[str] = None,
        source: Optional[str] = None,
        live: Optional[bool] = None,
        q: Optional[str] = None,
        columns: Union[None, str, Sequence[str]] = None,
        include: Optional[str] = None,
        sort: Optional[str] = None,
        limit: int = 50,
        cursor: Optional[str] = None,
    ) -> Page:
        """Runs in the workspace, newest first. ``columns=["val/loss"]`` adds those series to each run's summary;
        ``include="config"`` adds config, environment and module tree."""
        params = {
            "project": project,
            "model": model,
            "status": status,
            "group": group,
            "tag": tag,
            "source": source,
            "live": live,
            "q": q,
            "columns": _csv(columns),
            "include": include,
            "sort": sort,
            "limit": limit,
            "cursor": cursor,
        }
        return self._page("/v1/runs", compact(params))

    def iterate(self, **params: Any) -> Iterator[Any]:
        params.pop("cursor", None)
        if "columns" in params:
            params["columns"] = _csv(params["columns"])
        return self._iter("/v1/runs", compact(params))

    def retrieve(self, run_id: str) -> APIObject:
        """One run, with its config, environment, module tree and series summary."""
        return self._get(f"/v1/runs/{run_id}")

    get = retrieve

    def update(self, run_id: str, **fields: Any) -> APIObject:
        """Change ``name``, ``tags``, ``notes``, ``group``, ``job_type``, ``project``, ``model`` (``None`` unlinks),
        ``config`` or ``environment`` (both merged at the top level)."""
        return self._patch(f"/v1/runs/{run_id}", fields)

    def stop(self, run_id: str, *, reason: Optional[str] = None) -> APIObject:
        """Ask a live run to stop: its next batch or heartbeat answers ``stop_requested``, and the client's adapters
        stop the training loop cleanly."""
        return self._post(f"/v1/runs/{run_id}/stop", {"reason": reason})

    def delete(self, run_id: str) -> APIObject:
        """Delete a run and everything under it."""
        return self._delete(f"/v1/runs/{run_id}")

    def export(self, run_id: str, path: Union[None, str, Path] = None) -> Union[bytes, Path]:
        """The run as a zip (``run.json``, ``series/<key>.csv``, events, findings, logs, …). With ``path`` it is
        written there and the path returned. ``kaimei export`` turns it into JSON Lines, CSV or Parquet."""
        content = self._client._request("GET", f"/v1/runs/{run_id}/export", raw=True)
        if path is None:
            return content
        target = Path(path)
        target.write_bytes(content)
        return target

    def series(self, run_id: str, *, prefix: Optional[str] = None, kind: Optional[str] = None) -> Any:
        """Each series of the run with its statistics (count, last, best, …)."""
        return self._get(f"/v1/runs/{run_id}/series", compact({"prefix": prefix, "kind": kind}))

    def points(
        self,
        run_id: str,
        keys: Union[str, Sequence[str]],
        *,
        start: Optional[int] = None,
        end: Optional[int] = None,
        points: Optional[int] = None,
    ) -> APIObject:
        """Scalar points between steps ``start`` and ``end``: raw when few, else min/max/mean envelopes."""
        params = {"keys": _csv(keys), "from": start, "to": end, "points": points}
        return self._get(f"/v1/runs/{run_id}/series/points", compact(params))

    def events(self, run_id: str, *, kind: Optional[str] = None, limit: Optional[int] = None) -> Any:
        return self._get(f"/v1/runs/{run_id}/events", compact({"kind": kind, "limit": limit}))

    def logs(self, run_id: str, *, q: Optional[str] = None, stream: Optional[str] = None, limit: Optional[int] = None) -> Any:
        return self._get(f"/v1/runs/{run_id}/logs", compact({"q": q, "stream": stream, "limit": limit}))

    def findings(self, run_id: str, *, state: Optional[str] = None, severity: Optional[str] = None) -> Any:
        return self._get(f"/v1/runs/{run_id}/findings", compact({"state": state, "severity": severity}))

    def compare(self, runs: Sequence[str], keys: Union[str, Sequence[str]], *, points: Optional[int] = None) -> APIObject:
        """One or more series across up to 100 runs, on one step axis."""
        params: Mapping[str, Any] = compact({"runs": _csv(runs), "keys": _csv(keys), "points": points}) or {}
        return self._get("/v1/runs/compare/points", params)

    def layers(
        self,
        run_id: str,
        key: str = "layers/grad_norm",
        *,
        start: Optional[int] = None,
        end: Optional[int] = None,
        rows: Optional[int] = None,
        agg: Optional[str] = None,
    ) -> APIObject:
        """A per-layer matrix (captures × layers), downsampled to at most ``rows`` captures by ``agg``
        (``mean``, ``max`` or ``last``)."""
        params = {"key": key, "from": start, "to": end, "rows": rows, "agg": agg}
        return self._get(f"/v1/runs/{run_id}/layers", compact(params))

    def distributions(
        self, run_id: str, key: str, *, start: Optional[int] = None, end: Optional[int] = None, points: Optional[int] = None
    ) -> APIObject:
        """A distribution series: its 9 quantiles per step, and its histograms."""
        params = {"key": key, "from": start, "to": end, "points": points}
        return self._get(f"/v1/runs/{run_id}/distributions", compact(params))

    def landscapes(self, run_id: str) -> Any:
        """The run's landscapes (metadata; ``landscape(run_id, id)`` has the grid)."""
        return self._get(f"/v1/runs/{run_id}/landscapes")

    def landscape(self, run_id: str, landscape_id: str) -> APIObject:
        return self._get(f"/v1/runs/{run_id}/landscapes/{landscape_id}")

    def create_landscape(self, run_id: str, body: Mapping[str, Any]) -> APIObject:
        """Attach a landscape computed elsewhere (``kaimei.train.landscape.calculate`` makes the body)."""
        return self._post(f"/v1/runs/{run_id}/landscapes", dict(body))

    def delete_landscape(self, run_id: str, landscape_id: str) -> APIObject:
        """Remove a landscape from a run; what it took is given back. A run of a plan that keeps
        one landscape can then record another in its place (one computed again by this release,
        whose landscapes of models with batch norm are right: ``kaimei landscape``)."""
        return self._delete(f"/v1/runs/{run_id}/landscapes/{landscape_id}")

    def checkpoints(self, run_id: str) -> Any:
        """The run's checkpoints, oldest step first; each one's ``model`` is ``{id, slug, name, registered}`` or None."""
        return self._get(f"/v1/runs/{run_id}/checkpoints")

    def register_checkpoint(
        self,
        run_id: str,
        checkpoint_id: str,
        *,
        name: Optional[str] = None,
        slug: Optional[str] = None,
        project: Optional[str] = None,
        description: Optional[str] = None,
        link: bool = True,
    ) -> APIObject:
        """Make a checkpoint's model (``ckp_…``) a registered model of the workspace and return it: listed, counted in
        the plan's models and kept when the run is deleted. Left out, ``name`` is the run's, ``slug`` is made from the
        name, ``project`` is the run's and ``description`` names the run and step; with ``link`` the run is linked to
        the new model. Kaimei must be able to run the checkpoint (recorded with ``upload="structure"``); it answers
        ``409 checkpoint_not_runnable`` for one whose weights were summarised, ``checkpoint_structure_missing`` before
        its structure arrived, ``checkpoint_without_model`` and ``checkpoint_already_registered``. Needs API 1.18.0
        or later (an older one answers 404)."""
        body = compact({"name": name, "slug": slug, "project": project, "description": description}) or {}
        body["link"] = bool(link)
        return self._post(f"/v1/runs/{run_id}/checkpoints/{checkpoint_id}/register", body)

    def story(self, run_id: str) -> APIObject:
        """The story of a run, worked out by Kaimei from the run's own series, events, checkpoints
        and findings (no model writes it): ``headline``, ``verdict`` (``healthy``, ``watch``,
        ``trouble`` or ``unknown``), up to 8 ``phases`` that tile its steps (warm-up, fast, steady,
        plateau, rising, unstable, diverged), each with a sentence and its numbers, and the
        ``moments`` worth a look."""
        return self._get(f"/v1/runs/{run_id}/story")

    def probe_dynamics(
        self, run_id: str, *, probe_set: Optional[str] = None, examples: Optional[int] = None
    ) -> APIObject:
        """A probe set's predictions over the run's evaluations: accuracy, confidence, loss, how
        many answers changed (``flips``), accuracy per class, the confusion matrix and calibration
        at each evaluation, and every shown example's prediction at every evaluation, packed
        (``predictions``: base64 bytes of ``round(p * 255)`` as ``[evaluation][example][class]``;
        32-bit floats and ``targets`` for a regression set). ``probe_set`` left out is the run's
        latest evaluated set; a set larger than ``examples`` (2,000 unless given) shows a sample
        that keeps its mislabeled, forgotten and hard examples."""
        params = {"probe_set": probe_set, "examples": examples}
        return self._get(f"/v1/runs/{run_id}/probe-dynamics", compact(params))

    def probe_embeddings(
        self, run_id: str, *, probe_set: Optional[str] = None, examples: Optional[int] = None
    ) -> APIObject:
        """A layer's representation of the probe examples at each evaluation (recorded with
        ``run.probe(..., embed=True)``), projected on the three leading principal directions of
        the last one: ``points`` (base64 16-bit integers times ``scale``, as
        ``[evaluation][example][axis]``), the share of variance the axes hold, and for a
        classification set how far apart the classes are at each evaluation (``separation``)."""
        params = {"probe_set": probe_set, "examples": examples}
        return self._get(f"/v1/runs/{run_id}/probe-embeddings", compact(params))
