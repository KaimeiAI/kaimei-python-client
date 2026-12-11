from __future__ import annotations

from typing import Iterable, Optional

from ._base import Page, Resource, compact


class APIKeys(Resource):
    def list(self, *, limit: int = 50, offset: int = 0) -> Page:
        """The workspace's keys, newest first, as a page (``limit`` up to 200).

        From API version 2026-12-09 the API answers a page like every other list; an older API, or a workspace on
        an older version with ``Kaimei(api_version=None)``, answers every key at once, which comes back as one page.
        """
        return self._page("/v1/api-keys", {"limit": limit, "offset": offset})

    def create(
        self,
        *,
        name: str,
        environment: str = "live",
        scopes: Optional[Iterable[str]] = None,
        expires_in_days: Optional[int] = None,
        service: Optional[bool] = None,
    ):
        """Make an API key. ``service=True`` makes a key of the workspace (owner or admin only): it keeps working
        when the person who made it leaves or is disabled, for a production service."""
        return self._post(
            "/v1/api-keys",
            compact(
                {
                    "name": name,
                    "environment": environment,
                    "scopes": list(scopes) if scopes is not None else None,
                    "expires_in_days": expires_in_days,
                    "service": service,
                }
            ),
        )

    def update(self, key_id: str, *, name: Optional[str] = None, scopes: Optional[Iterable[str]] = None):
        """Rename a key or change its scopes; its secret stays the same (Kaimei API 1.10.0). ``scopes=[]`` lifts
        every limit."""
        body = compact({"name": name, "scopes": list(scopes) if scopes is not None else None})
        return self._patch(f"/v1/api-keys/{key_id}", body)

    def rotate(self, key_id: str, *, overlap_hours: Optional[int] = None, expires_in_days: Optional[int] = None):
        """Replace a key: a new one with its name, scopes and kind, and the old one stops after ``overlap_hours``
        (24 by default, 0 for at once, at most 168). The new ``secret`` is in the answer, once, and ``previous`` is
        the old key with the time it stops."""
        body = compact({"overlap_hours": overlap_hours, "expires_in_days": expires_in_days})
        return self._post(f"/v1/api-keys/{key_id}/rotate", body or None)

    def revoke(self, key_id: str):
        return self._delete(f"/v1/api-keys/{key_id}")
