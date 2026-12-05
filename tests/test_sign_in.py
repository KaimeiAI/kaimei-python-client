"""0.20.0, for Kaimei API 1.11.0: two-factor sign-in and sessions that can be signed out."""

from __future__ import annotations

import json

import httpx

from kaimei import Kaimei


def _answering(handler) -> Kaimei:
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


def test_a_second_factor_finishes_signing_in() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        sent.append((request.method, request.url.path, body, request.headers.get("Authorization")))
        if request.url.path == "/v1/auth/login":
            return httpx.Response(200, json={"object": "mfa_challenge", "mfa_required": True, "mfa_token": "mt"})
        if request.url.path == "/v1/auth/mfa/verify":
            return httpx.Response(200, json={"access_token": "jwt-2", "expires_in": 600, "session_id": "sess_1"})
        if request.url.path == "/v1/auth/sessions/revoke-others":
            return httpx.Response(200, json={"object": "sessions_revoked", "revoked": 2})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "sess_1", "current": True}]})

    client = _answering(handler)
    challenge = client.auth.login(email="a@example.com", password="pw")
    assert challenge.mfa_required and challenge.mfa_token == "mt"
    client.auth.verify_mfa(mfa_token=challenge.mfa_token, code="123456")
    assert sent[1][2] == {"mfa_token": "mt", "code": "123456"}
    assert client.auth.sessions().data[0].current
    assert sent[2][3] == "Bearer jwt-2"
    assert client.auth.revoke_other_sessions().revoked == 2
    client.auth.revoke_session("sess_9")
    assert sent[-1][:2] == ("DELETE", "/v1/auth/sessions/sess_9")
    client.close()
