from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union, overload

from .._objects import APIObject
from ._base import Resource, compact


class Auth(Resource):
    def providers(self) -> APIObject:
        return self._get("/v1/auth/providers")

    def signup(
        self,
        *,
        email: str,
        password: str,
        name: Optional[str] = None,
        organization_name: Optional[str] = None,
        turnstile_token: Optional[str] = None,
        accept_terms: Optional[bool] = None,
    ) -> APIObject:
        """Create an account. Production sign-up requires ``turnstile_token`` when Turnstile is on.

        Pass ``accept_terms=True`` once the person has agreed to the Terms of Use (https://kaimei.ai/terms) and
        acknowledged the Privacy Policy. Kaimei API 1.2.0 refuses an account without it (``400
        terms_not_accepted``) and records it with the Terms' version; 1.1.0 records it when given.
        """
        session = self._post(
            "/v1/auth/signup",
            compact(
                {
                    "email": email,
                    "password": password,
                    "name": name,
                    "organization_name": organization_name,
                    "turnstile_token": turnstile_token,
                    "accept_terms": accept_terms,
                }
            ),
        )
        token = getattr(session, "access_token", None)
        if token:
            self._client.use_token(token)
        return session

    def login(self, *, email: str, password: str) -> APIObject:
        """Sign in. The client then works as this session, which lasts a week unless it is signed out or revoked.

        For an account with two-factor sign-in on (Kaimei API 1.11.0), this returns ``mfa_challenge`` instead, with
        ``mfa_required`` true: pass its ``mfa_token`` and a code from the authenticator app to :meth:`verify_mfa`.
        """
        session = self._post("/v1/auth/login", {"email": email, "password": password})
        token = getattr(session, "access_token", None)
        if token:
            self._client.use_token(token)
        return session

    def verify_mfa(
        self, *, mfa_token: str, code: Optional[str] = None, recovery_code: Optional[str] = None
    ) -> APIObject:
        """Finish signing in with a second factor: six digits from the authenticator app, or one of the recovery
        codes (each works once). ``mfa_token`` comes from :meth:`login` and lasts five minutes."""
        session = self._post(
            "/v1/auth/mfa/verify", compact({"mfa_token": mfa_token, "code": code, "recovery_code": recovery_code})
        )
        token = getattr(session, "access_token", None)
        if token:
            self._client.use_token(token)
        return session

    def sessions(self) -> APIObject:
        """Your signed-in sessions (Kaimei API 1.11.0): the console's and every client's, with ``current`` marking
        this one."""
        return self._get("/v1/auth/sessions")

    def revoke_session(self, session_id: str) -> Any:
        """Sign out one of your sessions. Its tokens stop working at once."""
        return self._delete(f"/v1/auth/sessions/{session_id}")

    def revoke_other_sessions(self) -> APIObject:
        """Sign out every session but this one."""
        return self._post("/v1/auth/sessions/revoke-others", {})

    def mfa(self) -> APIObject:
        """Whether two-factor sign-in is on, how many recovery codes are left, and which organizations require it."""
        return self._get("/v1/auth/mfa")

    def verify_email(self, *, token: str) -> APIObject:
        session = self._post("/v1/auth/verify-email", {"token": token})
        access = getattr(session, "access_token", None)
        if access:
            self._client.use_token(access)
        return session

    def forgot_password(self, *, email: str, turnstile_token: Optional[str] = None) -> Any:
        """Ask for a reset link. The response is the same when the email is not an account."""
        return self._post(
            "/v1/auth/forgot-password",
            compact({"email": email, "turnstile_token": turnstile_token}),
        )

    def reset_password(self, *, token: str, password: str, accept_terms: Optional[bool] = None) -> APIObject:
        """Set a new password from a reset link and sign in with it.

        When the account was never confirmed, the link makes it yours, and Kaimei API 1.2.0 asks you to agree to the
        Terms of Use as at sign-up: it answers ``400 terms_not_accepted`` until you pass ``accept_terms=True``, and
        the same link works again then. Otherwise ``accept_terms`` is ignored."""
        session = self._post(
            "/v1/auth/reset-password",
            compact({"token": token, "password": password, "accept_terms": accept_terms}),
        )
        access = getattr(session, "access_token", None)
        if access:
            self._client.use_token(access)
        return session

    def resend_verification(self, *, email: str, turnstile_token: Optional[str] = None) -> Any:
        return self._post(
            "/v1/auth/resend-verification",
            compact({"email": email, "turnstile_token": turnstile_token}),
        )

    def switch(self, organization: str) -> APIObject:
        """Work in another organization you belong to, by id or slug. ``"personal"`` is your own workspace.

        Every later call reads and writes that organization. API keys do not switch: a key works in
        the organization it was created in.
        """
        session = self._post("/v1/auth/switch", {"organization": organization})
        access = getattr(session, "access_token", None)
        if access:
            self._client.use_token(access)
        return session

    def me(self) -> APIObject:
        return self._get("/v1/auth/me")

    def update_me(self, **fields: Any) -> APIObject:
        return self._patch("/v1/auth/me", compact(fields))

    @overload
    def export(self, path: None = None) -> Dict[str, Any]: ...

    @overload
    def export(self, path: Union[str, Path]) -> Path: ...

    def export(self, path: Union[str, Path, None] = None) -> Union[Dict[str, Any], Path]:
        """Your data as one JSON document (Kaimei API 1.14.0): your account, the workspaces you are in, your sessions,
        and everything in your personal workspace (projects, models without their reference rows, predictions,
        explanations, what was recorded as decided, its audit log). A signed-in session, three times an hour.

        Returns the document as a dict, or with ``path``, writes it there as the API sent it, unparsed, and returns
        where. A directory gets ``kaimei-account.json`` inside it."""
        if path is None:
            return dict(self._client._request("GET", "/v1/auth/me/export"))
        target = Path(path)
        if target.is_dir():
            target = target / "kaimei-account.json"
        target.write_bytes(bytes(self._client._request("GET", "/v1/auth/me/export", raw=True)))
        return target

    def delete_account(
        self, *, password: Optional[str] = None, code: Optional[str] = None, recovery_code: Optional[str] = None
    ) -> APIObject:
        """Delete your account (Kaimei API 1.14.0). Confirm with your password, and a code from the authenticator app
        (or a recovery code) when two-factor sign-in is on. An account that signs in only through Google or GitHub
        has no password: it must have signed in within the last few minutes instead.

        Refused (``409 owns_teams``) while you own a team that has other members and no other owner. Otherwise you
        leave every team, your sessions end (this client's too), keys you made stop working, and teams you own alone
        are deleted with you. :meth:`restore_account` brings the account and your personal workspace back for 30
        days; then they are deleted."""
        body = compact({"password": password, "code": code, "recovery_code": recovery_code})
        return self._delete("/v1/auth/me", body)

    def restore_account(
        self, *, email: str, password: str, code: Optional[str] = None, recovery_code: Optional[str] = None
    ) -> APIObject:
        """Bring back an account deleted in the last 30 days, with its personal workspace as it was (Kaimei API
        1.14.0). Teams it left and keys that stopped stay so. Then sign in with :meth:`login` as usual. An account
        that signs in only through Google or GitHub is restored by Kaimei's support."""
        return self._post(
            "/v1/auth/restore-account",
            compact({"email": email, "password": password, "code": code, "recovery_code": recovery_code}),
        )

    def logout(self) -> Any:
        """End this session. From Kaimei API 1.11.0 its token stops working at once."""
        return self._post("/v1/auth/logout", {})
