"""``client.runs`` reads behind the console's Studio: the story of a run, a probe set's predictions
over training and a layer's representations of its examples. Each is one GET; the options left out
are left out of the query. And deleting a landscape, so that a wrong one can be replaced."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import httpx

from kaimei import Kaimei

BASE = "https://api.kaimei.test"
RUN = "run_" + "ab" * 10


def _client(answers: Dict[str, Any]) -> Tuple[Kaimei, List[httpx.URL]]:
    """A client whose requests are answered from ``answers`` (by path), and the URLs it asked."""
    asked: List[httpx.URL] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(request.url)
        assert request.method == ("DELETE" if "/landscapes/" in request.url.path else "GET")
        return httpx.Response(200, content=json.dumps(answers[request.url.path]))

    client = Kaimei(api_key="km_test_fake", base_url=BASE, max_retries=0)
    headers = dict(client._transport._client.headers)
    client._transport._client = httpx.Client(
        base_url=BASE, headers=headers, transport=httpx.MockTransport(handle)
    )
    return client, asked


def test_the_story_of_a_run_is_read_as_it_is_told() -> None:
    told = {
        "object": "run_story",
        "run_id": RUN,
        "headline": "600 steps in 4m. train/loss fell from 2.3 to 0.4.",
        "verdict": {"status": "healthy", "text": "No open findings of medium severity or above."},
        "phases": [{"kind": "fast", "from": 0, "to": 199, "title": "Fast progress", "text": "…"}],
        "moments": [],
    }
    client, asked = _client({f"/v1/runs/{RUN}/story": told})
    story = client.runs.story(RUN)
    assert story.headline.startswith("600 steps") and story.verdict.status == "healthy"
    assert story.phases[0].kind == "fast"
    assert asked[0].path == f"/v1/runs/{RUN}/story" and not asked[0].query


def test_probe_dynamics_sends_only_the_options_given() -> None:
    answer = {"object": "probe_dynamics", "evaluations": 2, "steps": [10, 20], "accuracy": [0.5, 0.9]}
    client, asked = _client({f"/v1/runs/{RUN}/probe-dynamics": answer})
    assert client.runs.probe_dynamics(RUN).accuracy == [0.5, 0.9]
    assert not asked[0].query
    client.runs.probe_dynamics(RUN, probe_set="prb_1", examples=500)
    assert dict(asked[1].params) == {"probe_set": "prb_1", "examples": "500"}


def test_probe_embeddings_sends_only_the_options_given() -> None:
    answer = {"object": "probe_embeddings", "layer": "fc", "evaluations": 3, "steps": [1, 2, 3]}
    client, asked = _client({f"/v1/runs/{RUN}/probe-embeddings": answer})
    assert client.runs.probe_embeddings(RUN).layer == "fc"
    assert asked[0].path == f"/v1/runs/{RUN}/probe-embeddings" and not asked[0].query
    client.runs.probe_embeddings(RUN, probe_set="prb_1")
    assert dict(asked[1].params) == {"probe_set": "prb_1"}


def test_a_landscape_is_deleted_by_its_id() -> None:
    path = f"/v1/runs/{RUN}/landscapes/lsc_1"
    client, asked = _client({path: {"id": "lsc_1", "object": "landscape", "deleted": True}})
    assert client.runs.delete_landscape(RUN, "lsc_1").deleted is True
    assert asked[0].path == path
