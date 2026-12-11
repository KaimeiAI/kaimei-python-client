from __future__ import annotations

from typing import Any, Mapping, Optional
from urllib.parse import quote

from .._objects import APIObject
from ._base import Page, Resource, compact


class Organization(Resource):
    """The organization the client is working in: your personal workspace, or a team you switched to
    with ``auth.switch``. An API key always works in the organization it was created in."""

    def retrieve(self):
        return self._get("/v1/organization")

    def update(
        self, *, name: Optional[str] = None, slug: Optional[str] = None, settings: Optional[Mapping[str, Any]] = None
    ):
        """Rename the organization, give it a new ``slug`` (owners only; no other organization may have it), or
        change its settings. Sessions and keys keep working after a new slug; anything naming the old one must change."""
        body = {"name": name, "slug": slug, "settings": dict(settings) if settings else None}
        return self._patch("/v1/organization", compact(body))

    def overview(self, *, environment: Optional[str] = None):
        """The workspace's dashboard. ``environment`` is the traffic its counts and pulse read: ``"live"``,
        ``"test"`` or ``"all"`` (Kaimei API 1.20.0); left out, that of the caller's own key."""
        return self._get("/v1/organization/overview", compact({"environment": environment}) or None)

    def api_version(self) -> Optional[str]:
        """The dated API version the workspace is pinned to (Kaimei API 1.20.0): what answers a request that does
        not name one. This client names one with every request unless made with ``api_version=None``."""
        return self.retrieve().get("api_version")

    def set_api_version(self, version: str) -> APIObject:
        """Pin the workspace to a dated API version, such as ``"2026-12-09"`` (owners and admins; Kaimei API
        1.20.0). Requests that name no version are answered under it from then on. Returns the organization."""
        return self.update(settings={"api_version": version})

    def delete(
        self,
        *,
        confirm: str,
        password: Optional[str] = None,
        code: Optional[str] = None,
        recovery_code: Optional[str] = None,
    ):
        """Delete a team and everything in it. ``confirm`` is its slug. Owners only, signed in.

        From Kaimei API 1.14.0 the owner confirms with their ``password``, and a ``code`` from the authenticator
        app (or a ``recovery_code``) when two-factor sign-in is on; an account that signs in only through Google or
        GitHub must have signed in within the last few minutes instead. The team is gone at once for everyone, and
        ``organizations.restore`` brings it back for 30 days (``organizations.deleted()`` lists them); then its
        projects, models, records and keys are deleted. Before 1.14.0 it could not be undone.

        The client's session still names the deleted team afterwards: call ``auth.switch("personal")`` before
        anything else.
        """
        body = compact({"confirm": confirm, "password": password, "code": code, "recovery_code": recovery_code})
        return self._delete(f"/v1/organization?confirm={quote(confirm, safe='')}", body)

    # --- members ---

    def members(self, *, limit: int = 50, offset: int = 0) -> Page:
        """Who is in the organization, with their roles."""
        return self._page("/v1/organization/members", {"limit": limit, "offset": offset})

    def update_member(self, user_id: str, *, role: str) -> APIObject:
        """Change a member's role: ``owner``, ``admin``, ``member``, ``reviewer`` or ``viewer``.

        A reviewer reads everything, can have a logged decision explained (``client.decisions.explain``) and
        keeps the reason tables, and changes nothing else: the role for counsel, compliance and audit."""
        return self._patch(f"/v1/organization/members/{user_id}", {"role": role})

    def remove_member(self, user_id: str):
        """Remove a member. With your own user id, this leaves the organization."""
        return self._delete(f"/v1/organization/members/{user_id}")

    # --- joining by email domain ---

    def join_domain(self) -> APIObject:
        """Whether anyone with an address at this organization's email domain may join it, and as what.
        ``problem`` says why you could not turn it on right now. With Kaimei API 1.2.0 or newer, ``pending``
        describes a link asked for and not opened yet (where it went, when it expires, ``email_sent``)."""
        return self._get("/v1/organization/join-domain")

    def enable_join_domain(self, *, role: str = "member") -> APIObject:
        """Let anyone with an address at your own email domain join as ``member`` or ``viewer``, once they confirm
        that address by an emailed link. Owners and admins, on Team.

        With Kaimei API 1.2.0 or newer this emails a link to your own address and turns nothing on yet:
        ``enabled`` stays false and ``pending`` says where the link went. Open it, or pass its token to
        ``organizations.confirm_join_domain``, signed in as the same account. The link works once, for 24 hours
        (``pending.expires_at``); asking again replaces it. ``pending.email_sent`` is false when nothing could be
        mailed (an API with no mail server writes the link to its log instead). When it is on already, this changes
        the role at once."""
        return self._put("/v1/organization/join-domain", {"role": role})

    def disable_join_domain(self) -> APIObject:
        """Stop people joining by email domain, or stop it turning on. Links already mailed stop working; nobody
        is removed."""
        return self._delete("/v1/organization/join-domain")

    # --- invitations ---

    def invitations(self, *, status: Optional[str] = None, limit: int = 50, offset: int = 0) -> Page:
        """Invitations sent from this organization. Pending ones unless ``status`` says otherwise (``all`` for every one)."""
        return self._page(
            "/v1/organization/invitations", compact({"status": status, "limit": limit, "offset": offset})
        )

    def invite(self, *, email: str, role: str = "member") -> APIObject:
        """Invite an email address as ``admin``, ``member``, ``reviewer`` or ``viewer``. The result carries ``invite_url``,
        which is shown only here, and ``email_sent``, which is false when the link was not mailed."""
        return self._post("/v1/organization/invitations", {"email": email, "role": role})

    def resend_invitation(self, invitation_id: str) -> APIObject:
        """Send an invitation again with a new link. The old link stops working."""
        return self._post(f"/v1/organization/invitations/{invitation_id}/resend")

    def revoke_invitation(self, invitation_id: str):
        return self._delete(f"/v1/organization/invitations/{invitation_id}")
