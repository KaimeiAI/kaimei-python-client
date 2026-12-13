from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union
from urllib.parse import quote

from .._http import new_idempotency_key
from .._objects import APIObject, wrap
from ._base import Page, Resource, compact

#: Outcomes the API takes in one request.
ACTUALS_PER_REQUEST = 1000


class Predictions(Resource):
    def create(
        self,
        *,
        model: str,
        input: Mapping[str, Any],
        output: Any = None,
        prediction_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        actual: Any = None,
        idempotency_key: Optional[str] = None,
        subject: Optional[str] = None,
        **extra: Any,
    ):
        """Log one prediction. Sent with an Idempotency-Key (``idempotency_key``, or one made for the call), so a
        retry after a timeout logs it once.

        ``subject`` is who the decision was about: a customer, applicant or account id of yours, up to 200
        characters (Kaimei API 1.14.0). Only a keyed hash of it is stored, and it is never returned;
        ``client.subjects.lookup`` and ``client.subjects.erase`` find and delete what was logged about them.
        """
        body = {
            "model": model,
            "input": dict(input),
            "output": output,
            "prediction_id": prediction_id,
            "latency_ms": latency_ms,
            "metadata": {"sdk": "python", **(dict(metadata) if metadata else {})},
            "actual": actual,
            "subject": subject,
        }
        body.update(extra)
        return self._post("/v1/predictions", compact(body), idempotency_key=idempotency_key or new_idempotency_key())

    def create_batch(
        self,
        *,
        model: str,
        items: Sequence[Mapping[str, Any]],
        on_conflict: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        echo: Optional[bool] = None,
    ):
        """Log up to 1,000 predictions in one request.

        ``on_conflict="skip"`` leaves out the items whose ``prediction_id`` is already logged, listed in ``skipped``,
        instead of refusing the batch: a batch sent again logs only what the first one did not.

        An item can carry ``subject`` (Kaimei API 1.14.0): who that decision was about, as in :meth:`create`, stored
        only as a keyed hash and never returned.

        ``echo=False`` (Kaimei API 1.15.0) answers with each logged prediction's ``id``, ``model_id`` and
        ``created_at`` only, not its input and output back: quicker for large batches. An older API ignores it.
        """
        body = compact(
            {"model": model, "items": [dict(i) for i in items], "on_conflict": on_conflict, "echo": echo}
        )
        return self._post("/v1/predictions/batch", body, idempotency_key=idempotency_key or new_idempotency_key())

    def log_actual(self, prediction_id: str, actual: Any, *, model: Optional[str] = None) -> APIObject:
        """Record what really happened for one logged prediction. ``None`` clears it."""
        return self.log_actuals([{"prediction_id": prediction_id, "actual": actual}], model=model)

    def log_actuals(
        self,
        actuals: Union[Mapping[str, Any], Sequence[Mapping[str, Any]], Any],
        *,
        model: Optional[str] = None,
        missing: Optional[str] = None,
    ) -> APIObject:
        """Record real outcomes (ground truth) for logged predictions, in requests of up to 1,000.

        ``missing="hold"`` keeps an outcome whose prediction isn't logged yet (one still in a background logger's
        queue, say) for a week, and applies it when the prediction arrives; those ids come back in ``held``.
        Otherwise, and against an API before 1.10.0, they come back in ``not_found``.

        ``actuals`` is ``{prediction_id: outcome}`` (a dict or a pandas Series indexed by id), a list of
        ``{"prediction_id": ..., "actual": ...}``, or a DataFrame with those two columns. An outcome is a class name or position, ``True`` / ``False``
        for a binary model, or a number for a regression; ``None`` clears one, and NaN (not known yet) is
        skipped. In a Series, ``None`` is missing as well and is skipped. With ``model``, ids of other
        models' predictions come back in ``not_found``. Each request is checked whole: an outcome that doesn't
        fit the model raises before that request writes anything.
        """
        items = _actual_items(actuals)
        if not items:
            raise ValueError("No outcomes to log.")
        total: Dict[str, Any] = {"object": "actuals", "updated": 0, "cleared": 0, "not_found": []}
        if missing is not None:
            total["held"] = []
        for start in range(0, len(items), ACTUALS_PER_REQUEST):
            body = compact({"model": model, "items": items[start : start + ACTUALS_PER_REQUEST], "missing": missing})
            done = self._client._request(
                "POST", "/v1/predictions/actuals", json_body=body, idempotency_key=new_idempotency_key()
            )
            total["updated"] += int(done.get("updated") or 0)
            total["cleared"] += int(done.get("cleared") or 0)
            total["not_found"].extend(done.get("not_found") or [])
            if missing is not None:
                total["held"].extend(done.get("held") or [])
        return wrap(total)

    def retrieve(self, prediction_id: str) -> APIObject:
        # An id can hold anything a path can't, such as ? or #.
        return self._get(f"/v1/predictions/{quote(prediction_id, safe='/')}")

    def delete(self, prediction_id: str, *, reason: Optional[str] = None) -> APIObject:
        """Delete a logged prediction with every explanation of it and what was recorded as decided (Kaimei API
        1.20.0), as ``decisions.delete`` does.

        This cannot be undone. The audit log keeps that it was deleted, by whom, and the ``reason`` you give. A
        prediction under a hold is not deleted: the call raises a conflict error.
        """
        path = f"/v1/predictions/{quote(prediction_id, safe='/')}"
        if reason:
            path += "?reason=" + quote(str(reason), safe="")
        return self._delete(path)

    def list(
        self,
        *,
        model: Optional[str] = None,
        source: Optional[str] = None,
        has_actual: Optional[bool] = None,
        limit: int = 50,
        offset: int = 0,
        cursor: Optional[str] = None,
        since: Optional[Union[str, datetime]] = None,
        until: Optional[Union[str, datetime]] = None,
        environment: Optional[str] = None,
    ) -> Page:
        """A page of predictions, newest first. ``since`` / ``until`` keep those logged in that window; ``cursor``
        (a page's ``next_cursor``) starts after that page. :meth:`iterate` follows cursors for you.

        ``environment`` is whose traffic: ``"live"`` (logged with live keys or by people signed in), ``"test"``
        (logged with test keys) or ``"all"`` (Kaimei API 1.20.0). Left out, the traffic of the caller's own kind
        of key."""
        params: Dict[str, Any] = {
            "model": model,
            "source": source,
            "limit": limit,
            "offset": None if cursor else offset,
            "cursor": cursor,
            "since": since,
            "until": until,
            "environment": environment,
        }
        if has_actual is not None:
            params["has_actual"] = "true" if has_actual else "false"
        return self._page("/v1/predictions", params)

    def iterate(self, **params: Any) -> Iterator[Any]:
        params.pop("offset", None)
        return self._iter("/v1/predictions", params)


def _actual_items(actuals: Any) -> List[Dict[str, Any]]:
    """Request items, leaving out NaN: pandas' "not known yet", which must not clear an outcome already recorded."""
    if hasattr(actuals, "columns") and hasattr(actuals, "isna"):
        # A DataFrame: one row per outcome.
        if "prediction_id" not in actuals.columns or "actual" not in actuals.columns:
            raise ValueError('A DataFrame of outcomes needs "prediction_id" and "actual" columns.')
        known = actuals[~actuals["actual"].isna()]
        return [
            {"prediction_id": str(_plain(pid)), "actual": _plain(value)}
            for pid, value in zip(known["prediction_id"], known["actual"])
        ]
    if hasattr(actuals, "isna") and hasattr(actuals, "items"):
        # A pandas Series: None is missing there too, not a request to clear.
        known = actuals[~actuals.isna()]
        return [{"prediction_id": str(key), "actual": _plain(value)} for key, value in known.items()]
    if hasattr(actuals, "items") and callable(actuals.items) and not isinstance(actuals, (list, tuple)):
        pairs = [(key, _plain(value)) for key, value in actuals.items()]
        return [{"prediction_id": str(key), "actual": value} for key, value in pairs if not _nan(value)]
    items = []
    for index, item in enumerate(actuals):
        if not isinstance(item, Mapping) or "prediction_id" not in item:
            raise ValueError(f'actuals[{index}] needs a "prediction_id" and an "actual".')
        value = _plain(item.get("actual"))
        if not _nan(value):
            items.append({"prediction_id": str(item["prediction_id"]), "actual": value})
    return items


def _plain(value: Any) -> Any:
    """NumPy scalars as Python ones, and NumPy arrays (a mask, a tensor, a set of boxes) as nested lists."""
    if hasattr(value, "item") and callable(value.item) and getattr(value, "ndim", 0) == 0:
        return value.item()
    if hasattr(value, "tolist") and callable(value.tolist) and getattr(value, "ndim", 0) > 0:
        return value.tolist()
    return value


def _nan(value: Any) -> bool:
    return isinstance(value, float) and value != value
