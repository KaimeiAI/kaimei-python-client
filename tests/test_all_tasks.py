"""Kaimei API 1.22.0 from the client: readouts on analyses and explanations, and outcomes in a task's own form."""

from __future__ import annotations

import json

import httpx
import numpy as np

from kaimei import Kaimei


def _answering(handler) -> Kaimei:  # noqa: ANN001
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    client._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler)
    )
    return client


def test_a_readout_goes_in_the_options_of_an_analysis_and_an_explanation() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/v1/analyses":
            return httpx.Response(
                202, json={"object": "analysis", "id": "anl_1", "status": "queued"}
            )
        if request.url.path.endswith("/reference-data"):
            return httpx.Response(200, json={"rows": 0, "columns": []})
        return httpx.Response(201, json={"object": "explanation", "id": "exp_1"})

    client = _answering(handler)
    client.analyses.create(
        model="segments", readout={"kind": "closeness", "class": "Champions"}, options={"seed": 1}
    )
    client.explanations.create(
        model="pcb",
        input={"image": [[[0.0]]]},
        method="occlusion",
        readout={"kind": "slot", "slot": 17},
    )
    client.explanations.create(model="m", input={"x": 1.0}, options={"seed": 3})
    analysis = next(body for path, body in sent if path == "/v1/analyses")
    assert analysis["options"] == {
        "seed": 1,
        "readout": {"kind": "closeness", "class": "Champions"},
    }
    explained = [body for path, body in sent if path == "/v1/explanations"]
    assert explained[0]["options"] == {"readout": {"kind": "slot", "slot": 17}}
    assert explained[1]["options"] == {"seed": 3}
    client.close()


def test_an_outcome_that_is_an_array_is_sent_as_nested_lists() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"object": "actuals", "updated": 2, "cleared": 0, "not_found": []}
        )

    client = _answering(handler)
    mask = np.zeros((2, 3), dtype=np.uint8)
    mask[1, 2] = 2
    client.predictions.log_actuals(
        {"pred_1": mask, "pred_2": ["hepatotoxicity", "herg_cardiotoxicity"]}, model="m"
    )
    items = {item["prediction_id"]: item["actual"] for item in sent[0]["items"]}
    assert items == {
        "pred_1": [[0, 0, 0], [0, 0, 2]],
        "pred_2": ["hepatotoxicity", "herg_cardiotoxicity"],
    }
    client.close()


def _tensor_puts(version: str, monkeypatch) -> list:
    import zlib

    import kaimei.resources.models as models

    monkeypatch.setattr(models, "TENSOR_PART_BYTES", 2_000)
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "version": version})
        params = dict(request.url.params)
        sent.append((params, np.frombuffer(zlib.decompress(request.content), dtype="<f4")))
        return httpx.Response(200, json={"object": "model.structure.tensor", "key": "w"})

    client = _answering(handler)
    weights = np.arange(64 * 40, dtype=np.float32).reshape(64, 40) * 0.37
    client.models.upload_tensors("m", {"w": weights})
    client.close()
    return [sent, weights]


def test_a_large_tensor_goes_in_parts_to_an_api_that_takes_them(monkeypatch) -> None:
    sent, weights = _tensor_puts("1.22.0", monkeypatch)
    assert len(sent) > 1 and all(
        p["parts"] == str(len(sent)) and p["shape"] == "64,40" for p, _ in sent
    )
    assert [int(p["part"]) for p, _ in sent] == list(range(len(sent)))
    assert np.array_equal(np.concatenate([values for _, values in sent]), weights.reshape(-1))


def test_an_older_api_gets_a_large_tensor_whole(monkeypatch) -> None:
    sent, weights = _tensor_puts("1.21.1", monkeypatch)
    assert len(sent) == 1 and "part" not in sent[0][0]
    assert np.array_equal(sent[0][1], weights.reshape(-1))
