"""0.30.0, for Kaimei API 1.24.0: requests on a large model that take a minute or more.

Found uploading a VGG16 image classifier: LIME through Cloudflare ended in a 524 that was not retried, a POST whose first
copy was still running gave up after a few seconds, ``compare_methods`` could not be retried without making every
explanation again, an analysis could not be cancelled, the behaviour chart of a multiclass model was labelled with
its first class's probability, and ``models.upload`` answered the model as it was before its weights went up.
"""

from __future__ import annotations

import json

import httpx
import pytest

from kaimei import Kaimei
from kaimei.errors import APIStatusError

VERSION = {"Kaimei-Version": "2026-12-09"}


def _answering(handler, **options) -> Kaimei:
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", **options)
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


@pytest.fixture
def slept(monkeypatch):
    from kaimei import _http

    waits = []
    monkeypatch.setattr(_http.time, "sleep", waits.append)
    return waits


def _explanation(request: httpx.Request, **extra) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        201,
        json={"object": "explanation", "id": f"exp_{body['method']}", "method": body["method"], **extra},
        headers={**VERSION, "Idempotency-Key": request.headers["Idempotency-Key"]},
    )


def _in_use(retry_after: str = "5") -> httpx.Response:
    return httpx.Response(
        409,
        json={"error": {"type": "conflict_error", "code": "idempotency_key_in_use", "message": "still running"}},
        headers={**VERSION, "Retry-After": retry_after},
    )


def _proxy_timeout() -> httpx.Response:
    # Cloudflare's answer after 100 seconds: no Kaimei headers, and a page, not JSON.
    return httpx.Response(524, text="<html>A timeout occurred</html>")


def test_a_keyed_explanation_waits_through_the_proxys_timeout_for_its_answer(slept) -> None:
    replies = iter([_proxy_timeout(), _in_use(), _in_use()])
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"object": "model", "id": "mdl_x"}, headers=VERSION)
        sent.append(request.headers["Idempotency-Key"])
        return next(replies, None) or _explanation(request)

    client = _answering(handler, max_retries=1)
    # Any answer that names a dated version says the server honours keys on the routes that take them.
    client.models.retrieve("x")
    explanation = client.explanations.create(model="x", input={"xray": [[0]]}, method="lime")
    assert explanation.id == "exp_lime"
    # Sent four times with one key, so it is made once; more tries than max_retries, as the server asked for them.
    assert len(sent) == 4 and len(set(sent)) == 1
    assert len(slept) == 3 and slept[0] < 2.0 and 5.0 <= slept[1] <= 5.5 and 5.0 <= slept[2] <= 5.5
    client.close()


def test_a_server_that_names_no_version_is_not_sent_a_post_twice_after_a_524(slept) -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return _proxy_timeout()

    client = _answering(handler)
    with pytest.raises(Exception) as raised:
        client.explanations.create(model="x", input={"a": 1.0}, method="lime")
    assert getattr(raised.value, "status_code", None) == 524 and sent == ["/v1/explanations"] and not slept
    client.close()


def test_waiting_for_an_answer_stops_at_the_clients_patience(slept) -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["Idempotency-Key"])
        return _in_use()

    client = _answering(handler, keyed_patience=12.0)
    client._transport.keys_honoured_on.add("/v1/explanations")
    with pytest.raises(APIStatusError) as raised:
        client.explanations.create(model="x", input={"a": 1.0})
    assert raised.value.code == "idempotency_key_in_use"
    # Two waits of five seconds fit in twelve; the third would not.
    assert len(slept) == 2 and len(sent) == 3
    client.close()


def test_cloudflares_other_errors_are_retried_for_reads(slept) -> None:
    replies = iter([httpx.Response(522, text="Connection timed out"), httpx.Response(520, text="Unknown error")])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(replies, None) or httpx.Response(200, json={"object": "model", "id": "mdl_x"})

    client = _answering(handler)
    assert client.models.retrieve("x").id == "mdl_x" and len(slept) == 2
    client.close()


def test_a_comparison_named_by_a_key_makes_only_the_explanations_it_lacks(slept) -> None:
    made = {}
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers["Idempotency-Key"]
        method = json.loads(request.content)["method"]
        calls.append((method, key))
        if key in made:
            return made[key]  # Replayed: the explanation already made, uncharged.
        if method == "lime" and len(calls) == 2:
            raise httpx.ReadTimeout("slow")
        answer = _explanation(request, attributions={"a": 1.0, "b": 0.5}, output={"value": 0.6})
        made[key] = answer
        return answer

    client = _answering(handler, max_retries=0)
    client._transport.keys_honoured_on.update({"/v1/explanations"})
    with pytest.raises(Exception):
        client.explanations.compare_methods("x", {"a": 1.0, "b": 2.0}, ["gradcam", "lime"], idempotency_key="cmp-1")
    compared = client.explanations.compare_methods(
        "x", {"a": 1.0, "b": 2.0}, ["gradcam", "lime"], idempotency_key="cmp-1"
    )
    assert compared.methods == ["gradcam", "lime"]
    assert calls == [("gradcam", "cmp-1-gradcam"), ("lime", "cmp-1-lime"), ("gradcam", "cmp-1-gradcam"), ("lime", "cmp-1-lime")]
    # Without a key, each method gets one of its own.
    client.explanations.compare_methods("x", {"a": 1.0, "b": 2.0}, ["gradcam", "lime"])
    assert calls[-1][1] != calls[-2][1] and not calls[-1][1].startswith("cmp-1")
    client.close()


def test_an_analysis_can_be_cancelled_and_waiting_stops_there(slept) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        status = "canceled" if ("POST", "/v1/analyses/ana_1/cancel") in seen else "running"
        return httpx.Response(200, json={"object": "analysis", "id": "ana_1", "status": status})

    client = _answering(handler)
    assert client.analyses.retrieve("ana_1").status == "running"
    assert client.analyses.cancel("ana_1").status == "canceled"
    assert client.analyses.wait("ana_1", interval=0.01).status == "canceled"
    assert ("POST", "/v1/analyses/ana_1/cancel") in seen
    client.close()


def test_a_finished_analysis_is_not_cancelled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        error = {"type": "conflict_error", "code": "analysis_finished", "message": "already completed"}
        return httpx.Response(409, json={"error": error})

    client = _answering(handler)
    with pytest.raises(APIStatusError) as raised:
        client.analyses.cancel("ana_1")
    assert raised.value.code == "analysis_finished"
    client.close()


def test_a_multiclass_behaviour_chart_is_labelled_as_confidence() -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from kaimei.tabular import plot_insight

    model = {"task": "multiclass_classification", "outputs": {"labels": ["BACTERIA", "VIRUS", "NORMAL"]}}
    insight = {
        "type": "behavior",
        "title": "Output behaviour",
        "summary": "On 90 reference rows the model predicts `BACTERIA` most often.",
        "payload": {
            "quantity": "confidence",
            "histogram": {"counts": [2, 5, 9], "edges": [0.4, 0.6, 0.8, 1.0]},
            "class_balance": {"BACTERIA": 0.5, "VIRUS": 0.3, "NORMAL": 0.2},
        },
    }
    figure = plot_insight(insight, model=model)
    label = figure.axes[-1].get_xlabel()
    assert label.startswith("confidence") and "BACTERIA" not in label
    # A binary model's histogram is still the probability it is about.
    binary = {"task": "binary_classification", "outputs": {"labels": ["no", "yes"], "positive_label": "yes"}}
    insight["payload"] = {
        "threshold": 0.5,
        "histogram": {"counts": [3, 4], "edges": [0.0, 0.5, 1.0]},
        "class_balance": {"yes": 0.6, "no": 0.4},
        "target_label": "no",
    }
    assert plot_insight(insight, model=binary).axes[-1].get_xlabel() == "P(no)"
    insight["payload"].pop("target_label")
    assert plot_insight(insight, model=binary).axes[-1].get_xlabel() == "P(yes)"


def test_upload_answers_the_model_once_its_weights_and_rows_are_up(monkeypatch) -> None:
    import numpy as np

    from kaimei.structure import Extraction

    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/models":
            # Registered from its summary: drawn, with no rows yet.
            return httpx.Response(201, json={"object": "model", "id": "mdl_big", "slug": "big", "runnable": False})
        if request.method == "GET" and request.url.path == "/v1/models/mdl_big":
            return httpx.Response(200, json={"object": "model", "id": "mdl_big", "slug": "big", "runnable": True})
        if request.method == "GET" and request.url.path.endswith("/structure"):
            return httpx.Response(200, json={"object": "structure", "runnable": True})
        return httpx.Response(200, json={"object": "ok"})

    client = _answering(handler)
    spec = {
        "format": "kaimei.structure.v1",
        "family": "network",
        "task": "binary_classification",
        "feature_names": ["a", "b"],
        "layers": [
            {"id": "input", "type": "input", "names": ["a", "b"]},
            {"id": "head", "type": "dense", "units": 1, "weight": {"$tensor": "head.weight", "shape": [1, 2]}},
        ],
    }
    extraction = Extraction(spec=spec, tensors={"head.weight": np.ones((1, 2), dtype=np.float32)})
    monkeypatch.setattr("kaimei.resources.models.extract_structure", lambda *args, **kwargs: extraction)
    monkeypatch.setattr(client.models, "_send_tensors", lambda *args, **kwargs: [])
    model = client.models.upload(object(), name="big", feature_names=["a", "b"])
    assert model.runnable is True and ("GET", "/v1/models/mdl_big") in paths
    client.close()
