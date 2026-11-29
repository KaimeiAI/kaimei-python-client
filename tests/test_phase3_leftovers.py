"""0.19.0, for Kaimei API 1.10.0: held outcomes, explanation batches, editing a key, idempotent analyses."""

from __future__ import annotations

import json

import httpx

from kaimei import Kaimei


def _answering(handler) -> Kaimei:
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


def test_outcomes_can_wait_for_their_predictions() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        ids = [item["prediction_id"] for item in body["items"]]
        return httpx.Response(
            200, json={"object": "actuals", "updated": 0, "cleared": 0, "not_found": [], "held": ids}
        )

    client = _answering(handler)
    done = client.predictions.log_actuals({"p1": 1.0, "p2": 0.0}, model="m", missing="hold")
    assert sent[0]["missing"] == "hold" and done.held == ["p1", "p2"]
    plain = client.predictions.log_actuals({"p3": 1.0})
    assert "missing" not in sent[1] and not hasattr(plain, "held")
    client.close()


def test_a_batch_of_explanations_and_a_key_edit_and_a_keyed_analysis() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.method, request.url.path, json.loads(request.content), request.headers.get("Idempotency-Key")))
        if request.url.path == "/v1/explanations/batch":
            return httpx.Response(201, json={"object": "list", "data": [{"id": "exp_1"}], "count": 1, "errors": []})
        if request.url.path == "/v1/analyses":
            return httpx.Response(202, json={"object": "analysis", "id": "ana_1", "status": "queued"})
        return httpx.Response(200, json={"object": "api_key", "id": "key_1", "name": "ci", "scopes": ["read"]})

    client = _answering(handler)
    batch = client.explanations.create_batch(model="m", items=[{"input": {"x": 1}, "attributions": {"x": 0.5}}])
    assert batch.count == 1
    edited = client.api_keys.update("key_1", name="ci", scopes=["read"])
    assert edited.scopes == ["read"]
    client.analyses.create(model="m", type="performance")
    (m1, p1, b1, k1), (m2, p2, b2, k2), (m3, p3, b3, k3) = sent
    assert (m1, p1) == ("POST", "/v1/explanations/batch") and b1["model"] == "m" and k1
    assert (m2, p2, b2, k2) == ("PATCH", "/v1/api-keys/key_1", {"name": "ci", "scopes": ["read"]}, None)
    assert (m3, p3) == ("POST", "/v1/analyses") and b3 == {"model": "m", "type": "performance"} and k3
    client.close()


def test_a_key_honoured_on_one_route_does_not_make_another_retried() -> None:
    """API 1.9.0 echoes keys on logging, not on analyses: a timed-out analysis must not be sent again."""
    import pytest

    from kaimei import APIConnectionError

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/analyses":
            raise httpx.ReadTimeout("slow")
        key = request.headers["Idempotency-Key"]
        return httpx.Response(200, json={"object": "list", "data": [], "count": 0}, headers={"Idempotency-Key": key})

    client = _answering(handler)
    client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert client._transport.keys_honoured_on == {"/v1/predictions/batch"}
    with pytest.raises(APIConnectionError, match="not retried"):
        client.analyses.create(model="m")
    assert calls == ["/v1/predictions/batch", "/v1/analyses"]
    client.close()
