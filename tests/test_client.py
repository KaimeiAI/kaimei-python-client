import json

import httpx
import pytest

from kaimei import (
    APIConnectionError,
    Kaimei,
    NotFoundError,
    PermissionDeniedError,
    PermissionError,
    __version__,
)
from kaimei._http import Transport
from kaimei._objects import APIObject


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/v1/explanations" and request.method == "POST":
        return httpx.Response(
            201,
            json={
                "object": "explanation",
                "id": "exp_1",
                "model_id": "mdl_1",
                "output": {"label": "decline", "score": 0.81},
                "top_features": [{"feature": "credit_score", "attribution": -0.22}],
                "attributions": {"credit_score": -0.22, "income": 0.05},
            },
        )
    if path == "/v1/models" and request.method == "GET":
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "model", "id": "mdl_1", "slug": "credit-risk-v3", "name": "Credit risk"}],
                "total": 1,
                "limit": 50,
                "offset": 0,
                "has_more": False,
            },
        )
    if path == "/v1/models/missing":
        return httpx.Response(
            404,
            json={"error": {"type": "not_found_error", "code": "model_not_found", "message": "Model not found."}},
        )
    if path == "/health":
        return httpx.Response(200, json={"status": "ok", "service": "kaimei-api"})
    if path == "/v1/auth/signup":
        body = json.loads(request.content)
        assert "turnstile_token" in body
        assert body["accept_terms"] is True
        return httpx.Response(201, json={"object": "session", "access_token": "jwt", "user": {"email": body["email"]}})
    return httpx.Response(404, json={"error": {"type": "not_found_error", "message": path}})


@pytest.fixture
def client() -> Kaimei:
    c = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    c._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai",
        transport=httpx.MockTransport(_handler),
        headers={"Authorization": "Bearer km_test_x", "Accept": "application/json"},
    )
    return c


def test_explain_matches_website_snippet(client: Kaimei) -> None:
    explanation = client.explanations.create(
        model="credit-risk-v3",
        prediction_id="pred_8f2a19",
        input={"income": 72000, "credit_score": 681, "utilization": 0.41},
    )
    assert isinstance(explanation, APIObject)
    assert explanation.output.score == 0.81
    assert explanation.top_features[0].feature == "credit_score"


def test_list_models(client: Kaimei) -> None:
    page = client.models.list()
    assert page.total == 1
    assert page.data[0].slug == "credit-risk-v3"


def test_not_found(client: Kaimei) -> None:
    with pytest.raises(NotFoundError) as exc:
        client.models.retrieve("missing")
    assert exc.value.code == "model_not_found"


def test_transport_default() -> None:
    t = Transport(api_key="k", base_url="https://api.kaimei.ai", timeout=5, user_agent="t")
    assert t.base_url == "https://api.kaimei.ai"
    t.close()


def test_version() -> None:
    assert __version__ == "0.27.0"


def test_permission_denied_alias() -> None:
    assert PermissionError is PermissionDeniedError
    err = PermissionDeniedError("no", code="forbidden", status_code=403)
    assert "no" in str(err)


def test_health(client: Kaimei) -> None:
    assert client.health().status == "ok"


def test_signup_sends_turnstile(client: Kaimei) -> None:
    session = client.auth.signup(
        email="ada@example.com", password="correct-horse", turnstile_token="tok", accept_terms=True
    )
    assert session.access_token == "jwt"


def test_reset_password_sends_the_terms_only_when_given() -> None:
    sent: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"object": "session", "access_token": "jwt"})

    c = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    c._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    c.auth.reset_password(token="t" * 16, password="a-new-passphrase")
    c.auth.reset_password(token="t" * 16, password="a-new-passphrase", accept_terms=True)
    assert sent == [
        {"token": "t" * 16, "password": "a-new-passphrase"},
        {"token": "t" * 16, "password": "a-new-passphrase", "accept_terms": True},
    ]


def test_retries_on_429() -> None:
    hits = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if hits["n"] < 3:
            return httpx.Response(429, json={"error": {"type": "rate_limit_error", "message": "slow down"}}, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"object": "model", "id": "mdl_ok"})

    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", max_retries=3)
    client._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai",
        transport=httpx.MockTransport(flaky),
        headers={"Authorization": "Bearer km_test_x", "Accept": "application/json"},
    )
    model = client.models.retrieve("ok")
    assert model.id == "mdl_ok"
    assert hits["n"] == 3
    client.close()


def _flaky_client(error: Exception, hits: dict) -> Kaimei:
    def handler(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if hits["n"] == 1:
            raise error
        return httpx.Response(200, json={"object": "list", "data": [], "count": 0})

    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", max_retries=3)
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


def test_a_post_that_timed_out_is_not_sent_again() -> None:
    """Regression: a slow batch POST timed out client-side and was resent three times; all four
    copies were logged."""
    hits = {"n": 0}
    client = _flaky_client(httpx.ReadTimeout("slow"), hits)
    with pytest.raises(APIConnectionError, match="not retried"):
        client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert hits["n"] == 1
    client.close()


def test_requests_that_never_left_or_are_safe_to_repeat_are_retried() -> None:
    hits = {"n": 0}
    client = _flaky_client(httpx.ConnectError("refused"), hits)
    client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert hits["n"] == 2
    client.close()

    hits = {"n": 0}
    client = _flaky_client(httpx.ReadTimeout("slow"), hits)
    client.models.list()
    assert hits["n"] == 2
    client.close()


def test_auto_paging() -> None:
    def pages(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset") or 0)
        if offset == 0:
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "model", "id": "mdl_a"}],
                    "total": 2,
                    "limit": 1,
                    "offset": 0,
                    "has_more": True,
                },
            )
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "model", "id": "mdl_b"}],
                "total": 2,
                "limit": 1,
                "offset": 1,
                "has_more": False,
            },
        )

    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    client._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai",
        transport=httpx.MockTransport(pages),
        headers={"Authorization": "Bearer km_test_x", "Accept": "application/json"},
    )
    ids = [item.id for item in client.models.iterate(limit=1)]
    assert ids == ["mdl_a", "mdl_b"]
    client.close()


def _answering(handler, **options) -> Kaimei:
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", **options)
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


@pytest.fixture
def slept(monkeypatch):
    """The waits a call would make, recorded instead of slept."""
    from kaimei import _http

    waits = []
    monkeypatch.setattr(_http.time, "sleep", waits.append)
    return waits


def test_a_long_retry_after_raises_at_once_with_it(slept) -> None:
    """An hourly limit asks for up to an hour. The call used to sleep 30 s three times, holding its thread, and raise
    anyway; now it raises at once, saying how long to wait and quoting the request id."""
    from kaimei import RateLimitError

    def limited(request: httpx.Request) -> httpx.Response:
        body = {"error": {"type": "rate_limit_error", "code": "rate_limited", "message": "Too many requests."}}
        return httpx.Response(429, json=body, headers={"Retry-After": "3600", "X-Request-Id": "req_abc123"})

    client = _answering(limited)
    with pytest.raises(RateLimitError) as raised:
        client.models.retrieve("m")
    assert raised.value.retry_after == 3600.0 and raised.value.request_id == "req_abc123"
    assert slept == []
    client.close()


def test_a_short_retry_after_is_waited_a_little_past(slept) -> None:
    hits = {"n": 0}

    def busy(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        if hits["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "database busy"}}, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"object": "model", "id": "mdl_ok"})

    client = _answering(busy)
    assert client.models.retrieve("ok").id == "mdl_ok"
    assert len(slept) == 1 and 2.0 <= slept[0] <= 2.3
    client.close()


def test_one_call_waits_no_longer_than_its_budget(slept, monkeypatch) -> None:
    from kaimei import _http

    monkeypatch.setattr(_http.random, "uniform", lambda low, high: 0.0)
    hits = {"n": 0}

    def down(request: httpx.Request) -> httpx.Response:
        hits["n"] += 1
        return httpx.Response(503, json={"error": {"message": "unavailable"}}, headers={"Retry-After": "0.4"})

    client = _answering(down, max_retries=10, max_retry_wait=1.0)
    with pytest.raises(Exception):
        client.models.retrieve("m")
    assert slept == [0.4, 0.4] and hits["n"] == 3
    client.close()


def test_opening_a_connection_fails_fast_while_a_read_may_take_long() -> None:
    """One 120 s timeout covered connecting too: an unreachable host held each call for about 8 minutes."""
    t = Transport(api_key="k", base_url="https://api.kaimei.ai", timeout=120, user_agent="t")
    assert t._client.timeout.connect == 10.0 and t._client.timeout.read == 120.0
    t.close()
    short = Transport(api_key="k", base_url="https://api.kaimei.ai", timeout=5, user_agent="t")
    assert short._client.timeout.connect == 5.0
    short.close()
    exact = Transport(
        api_key="k", base_url="https://api.kaimei.ai", timeout=httpx.Timeout(30.0, connect=2.0), user_agent="t"
    )
    assert exact._client.timeout.connect == 2.0 and exact._client.timeout.read == 30.0
    exact.close()


def test_backoff_is_jittered_up_to_its_cap() -> None:
    from kaimei._http import _backoff

    waits = [_backoff(3) for _ in range(200)]
    assert all(0.0 <= wait <= 4.0 for wait in waits) and len(set(waits)) > 100
