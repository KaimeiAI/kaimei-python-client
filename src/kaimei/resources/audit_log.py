from __future__ import annotations

import hashlib
import hmac
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

from ._base import APIObject, Page, Resource, compact

When = Union[str, datetime, date, None]


def _instant(value: When) -> Optional[str]:
    """A moment as the API reads it. A day means its first instant, and a time without a zone is UTC."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.isoformat()
    return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).isoformat()


class AuditLog(Resource):
    """``/v1/audit-log`` — who did what in the organization, and when.

    Signing in, creating and revoking keys, adding and removing people, changing models, approving reason
    tables, recording what was decided, placing and releasing holds, and every deletion, by a person or by the
    retention schedule. Entries are written with the change they describe and cannot be edited or deleted.
    Owners, admins and reviewers read the log; an API key reads it when the person who created it may.
    """

    def _params(
        self,
        action: Optional[str],
        actor: Optional[str],
        target_type: Optional[str],
        target_id: Optional[str],
        model: Optional[str],
        since: When,
        until: When,
    ) -> Dict[str, Any]:
        return {
            "action": action,
            "actor": actor,
            "target_type": target_type,
            "target_id": target_id,
            "model": model,
            "since": _instant(since),
            "until": _instant(until),
        }

    def list(
        self,
        *,
        action: Optional[str] = None,
        actor: Optional[str] = None,
        target_type: Optional[str] = None,
        target_id: Optional[str] = None,
        model: Optional[str] = None,
        since: When = None,
        until: When = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Page:
        """Entries, newest first.

        ``action`` is one action such as ``"model.updated"``, or a group such as ``"model"``, ``"decision"``,
        ``"hold"``, ``"retention"``, ``"api_key"``, ``"member"`` or ``"auth"``. ``actor`` is part of a name or an
        address. ``target_type`` and ``target_id`` find what was done to one thing:
        ``target_type="decision", target_id="APP-2026-00417"``. ``since`` and ``until`` take a time, a date or text.
        """
        params = self._params(action, actor, target_type, target_id, model, since, until)
        return self._page("/v1/audit-log", {**params, "limit": limit, "offset": offset})

    def iterate(self, **params: Any) -> Iterator[Any]:
        """Every matching entry, newest first, a page at a time. Takes what :meth:`list` takes."""
        params.pop("offset", None)
        for key in ("since", "until"):
            if key in params:
                params[key] = _instant(params[key])
        return self._iter("/v1/audit-log", params)

    def csv(
        self,
        *,
        action: Optional[str] = None,
        actor: Optional[str] = None,
        target_type: Optional[str] = None,
        target_id: Optional[str] = None,
        model: Optional[str] = None,
        since: When = None,
        until: When = None,
    ) -> bytes:
        """The matching entries as a CSV file, newest first, at most 10,000 of them. Opens in a spreadsheet."""
        params = compact(
            {
                **self._params(action, actor, target_type, target_id, model, since, until),
                "format": "csv",
            }
        )
        return bytes(self._client._request("GET", "/v1/audit-log", params=params, raw=True))

    def save_csv(self, path: Union[str, Path] = "audit-log.csv", **filters: Any) -> Path:
        """Save the matching entries as a CSV file and return where it was written."""
        target = Path(path)
        if target.is_dir():
            target = target / "audit-log.csv"
        target.write_bytes(self.csv(**filters))
        return target

    # --- the chain and the stream (Kaimei API 1.14.0) ---

    def verify(self) -> APIObject:
        """Check the log's chain. Seconds after it is written, each entry is sealed with a ``seq`` and a ``hash``
        that covers its own content and the hash of the entry before it, so changing, removing or inserting one
        breaks every hash after it. Returns ``intact``, how many ``entries`` were checked and how many are
        ``unsealed`` yet, or the ``first_broken`` entry and the ``problem``."""
        return self._get("/v1/audit-log/verify")

    def stream(self) -> APIObject:
        """Where the log is sent: its ``url``, ``delivered_through`` (the last ``seq`` delivered), how far
        ``behind`` it is, and any ``failures`` and ``last_error``. ``NotFoundError`` when it isn't sent anywhere."""
        return self._get("/v1/audit-log/stream")

    def set_stream(self, url: str) -> APIObject:
        """Send every entry from now on to ``url``, an HTTPS address on a public host, in chain order and in batches
        of up to 100, as a POST of ``{"object": "list", "data": [entries]}``. Owners and admins of an Enterprise
        organization, signed in.

        The answer holds ``secret``, shown this once: keep it, and check each delivery's ``X-Kaimei-Signature``
        with :func:`verify_stream_signature`. Setting the stream again makes a new secret. A delivery that fails
        is tried again, waiting longer each time, up to an hour."""
        return self._put("/v1/audit-log/stream", {"url": url})

    def test_stream(self) -> APIObject:
        """Send a signed test delivery (``{"object": "list", "data": [], "test": true}``) to the stream's address
        now. Returns ``delivered`` and, when it wasn't, the ``error``."""
        return self._post("/v1/audit-log/stream/test")

    def delete_stream(self) -> APIObject:
        """Stop sending the log anywhere. Entries are still written and sealed."""
        return self._delete("/v1/audit-log/stream")


def verify_stream_signature(
    secret: str, header: Optional[str], body: Union[bytes, str], tolerance_s: float = 300
) -> bool:
    """Whether a delivery of the audit log's stream came from Kaimei, for the receiving end.

    ``header`` is the delivery's ``X-Kaimei-Signature``, ``t=<unix time>,v1=<hex HMAC-SHA256 of "<t>.<body>">``,
    ``body`` the request body exactly as it arrived (bytes, before parsing it), and ``secret`` the one
    ``audit_log.set_stream`` returned. The signature is compared in constant time, and a delivery signed more than
    ``tolerance_s`` seconds from now is refused, so one recorded earlier can't be replayed. ::

        from kaimei import verify_stream_signature

        if not verify_stream_signature(SECRET, request.headers.get("X-Kaimei-Signature"), request.body):
            return 400
    """
    if not header or not secret:
        return False
    stamp: Optional[int] = None
    signatures = []
    for part in header.split(","):
        key, _, value = part.strip().partition("=")
        if key == "t":
            try:
                stamp = int(value)
            except ValueError:
                return False
        elif key == "v1" and value:
            signatures.append(value.strip())
    if stamp is None or not signatures or abs(time.time() - stamp) > tolerance_s:
        return False
    payload = body.encode("utf-8") if isinstance(body, str) else bytes(body)
    expected = hmac.new(secret.encode("utf-8"), f"{stamp}.".encode("ascii") + payload, hashlib.sha256).hexdigest()
    # Every signature is compared, so how long this takes doesn't say which one matched.
    matched = False
    for given in signatures:
        matched = hmac.compare_digest(expected, given) or matched
    return matched
