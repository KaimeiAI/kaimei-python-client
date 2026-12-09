"""0.26.0, for Kaimei API 1.19.0 (the API contract): dated versions, request ids in error bodies, envelopes, deleting
a prediction, test traffic, model aliases, appended reference rows and sorting models."""

from __future__ import annotations

import json
from typing import Any, Callable, List, Optional, Tuple

import httpx
import pytest

import kaimei
from kaimei import APIStatusError, Kaimei, NotFoundError, Page

Seen = Tuple[str, str, Optional[str], Any]


def _answering(handler: Callable[[httpx.Request], httpx.Response], **options: Any) -> Kaimei:
    """A client whose requests go to ``handler``, keeping the headers the client was made with."""
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", **options)
    made = client._transport._client
    client._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler), headers=made.headers
    )
    made.close()
    return client


def _recording(answer: Any = None, status: int = 200) -> Tuple[Callable[[httpx.Request], httpx.Response], List[Seen]]:
    seen: List[Seen] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.raw_path.decode(), request.headers.get("Kaimei-Version"), body))
        return httpx.Response(status, json=answer if answer is not None else {"object": "thing"})

    return handler, seen


# --- dated versions (C5) ---


def test_every_request_names_the_version_the_client_is_written_for() -> None:
    assert kaimei.API_VERSION == "2026-12-09"
    handler, seen = _recording()
    client = _answering(handler)
    client.models.retrieve("credit")
    client.predictions.create(model="credit", input={"x": 1})
    assert [version for _, _, version, _ in seen] == ["2026-12-09", "2026-12-09"]
    assert client.api_version == "2026-12-09"
    client.close()


def test_a_version_can_be_asked_for_or_left_to_the_workspace() -> None:
    handler, seen = _recording()
    older = _answering(handler, api_version="2026-12-08")
    older.models.retrieve("credit")
    pinned = _answering(handler, api_version=None)
    pinned.models.retrieve("credit")
    assert [version for _, _, version, _ in seen] == ["2026-12-08", None]
    older.close()
    pinned.close()


def test_the_version_an_answer_came_under_is_kept() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/missing":
            return httpx.Response(
                404,
                json={"error": {"type": "not_found_error", "code": "model_not_found", "message": "Model not found."}},
                headers={"Kaimei-Version": "2026-12-08"},
            )
        return httpx.Response(200, json={"object": "model"}, headers={"Kaimei-Version": "2026-12-09"})

    client = _answering(handler, api_version=None)
    assert client.last_api_version is None
    client.models.retrieve("credit")
    assert client.last_api_version == "2026-12-09"
    with pytest.raises(NotFoundError) as caught:
        client.models.retrieve("missing")
    assert caught.value.api_version == "2026-12-08" and client.last_api_version == "2026-12-08"
    client.close()


def test_an_unknown_version_is_an_error_like_any_other() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_api_version",
                    "message": "Kaimei-Version is one of 2026-12-08, 2026-12-09.",
                }
            },
        )

    client = _answering(handler, api_version="2020-01-01")
    with pytest.raises(APIStatusError) as caught:
        client.models.retrieve("credit")
    assert caught.value.code == "invalid_api_version" and caught.value.status_code == 400
    client.close()


def test_the_workspace_version_is_read_and_set() -> None:
    handler, seen = _recording({"object": "organization", "id": "org_1", "api_version": "2026-12-08"})
    client = _answering(handler)
    assert client.organization.api_version() == "2026-12-08"
    client.organization.set_api_version("2026-12-09")
    assert seen[0][:2] == ("GET", "/v1/organization")
    assert seen[1][0:2] == ("PATCH", "/v1/organization") and seen[1][3] == {"settings": {"api_version": "2026-12-09"}}
    client.close()


# --- the request id in an error's body (C6) ---


def test_an_error_without_the_header_takes_its_request_id_from_the_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        error = {"type": "not_found_error", "code": "model_not_found", "message": "Model not found."}
        if request.url.path == "/v1/models/both":
            return httpx.Response(404, json={"error": {**error, "request_id": "req_body"}}, headers={"X-Request-Id": "req_header"})
        return httpx.Response(404, json={"error": {**error, "request_id": "req_body"}})

    client = _answering(handler)
    with pytest.raises(NotFoundError) as caught:
        client.models.retrieve("body-only")
    assert caught.value.request_id == "req_body"
    with pytest.raises(NotFoundError) as caught:
        client.models.retrieve("both")
    assert caught.value.request_id == "req_header"
    client.close()


# --- envelopes (C13) ---


def test_keys_come_back_as_a_page_whether_the_api_pages_them_or_not() -> None:
    page = {
        "object": "list",
        "data": [{"object": "api_key", "id": "key_1"}, {"object": "api_key", "id": "key_2"}],
        "total": 3,
        "limit": 2,
        "offset": 0,
        "has_more": True,
    }
    rest = {**page, "data": [{"object": "api_key", "id": "key_3"}], "offset": 2, "has_more": False}
    asked: List[str] = []

    def paged(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url.query, "ascii"))
        return httpx.Response(200, json=rest if request.url.params.get("offset") == "2" else page)

    client = _answering(paged)
    keys = client.api_keys.list(limit=2)
    assert isinstance(keys, Page) and keys.total == 3 and keys.has_more
    assert [key.id for key in keys.auto_paging_iter()] == ["key_1", "key_2", "key_3"]
    assert asked == ["limit=2&offset=0", "limit=2&offset=2"]
    client.close()

    bare = _answering(lambda request: httpx.Response(200, json=[{"object": "api_key", "id": "key_1"}]), api_version=None)
    keys = bare.api_keys.list()
    assert isinstance(keys, Page) and keys.total == 1 and not keys.has_more and keys.items[0].id == "key_1"
    bare.close()


def test_a_batch_answered_201_is_read() -> None:
    answer = {"object": "list", "data": [{"id": "p1"}], "count": 1, "skipped": []}
    handler, seen = _recording(answer, status=201)
    client = _answering(handler)
    done = client.predictions.create_batch(model="credit", items=[{"input": {"x": 1}}])
    assert done.count == 1 and seen[0][:2] == ("POST", "/v1/predictions/batch")
    client.close()


def test_a_prediction_is_deleted_with_an_optional_reason() -> None:
    handler, seen = _recording({"object": "prediction", "id": "p 1/a", "deleted": True})
    client = _answering(handler)
    gone = client.predictions.delete("p 1/a", reason="erasure #12")
    client.predictions.delete("p2")
    assert gone.deleted is True
    assert [(method, path) for method, path, _, _ in seen] == [
        ("DELETE", "/v1/predictions/p%201/a?reason=erasure%20%2312"),
        ("DELETE", "/v1/predictions/p2"),
    ]
    client.close()


# --- test traffic (C7) ---


def test_reads_of_logged_traffic_send_environment_only_when_given() -> None:
    page = {"object": "list", "data": [], "total": 0, "limit": 50, "offset": 0, "has_more": False}
    handler, seen = _recording(page)
    client = _answering(handler)
    client.predictions.list(model="credit", environment="test")
    client.decisions.list(environment="all")
    client.models.stats("credit", environment="live")
    client.models.performance("credit", environment="test")
    client.models.pr_curve("credit", environment="test")
    client.models.monitoring("credit", environment="all")
    client.models.population("credit", environment="test")
    client.models.alpha("credit", environment="live")
    client.models.compare("credit", "credit-v2", source="predictions", environment="test")
    client.models.similar("credit", prediction_id="p1", environment="test")
    client.organization.overview(environment="all")
    client.projects.list(include="summary", environment="test")
    client.projects.retrieve("risk", include="summary", environment="test")
    client.projects.overview("risk", environment="live")
    sent = [httpx.URL(path).params.get("environment") for _, path, _, _ in seen]
    assert sent == ["test", "all", "live", "test", "test", "all", "test", "live", "test", "test", "all", "test", "test", "live"]
    assert seen[9][0] == "POST" and seen[9][3] == {"prediction_id": "p1", "k": 10, "source": "reference"}

    seen.clear()
    client.predictions.list()
    client.decisions.list()
    client.models.stats("credit")
    client.models.performance("credit")
    client.models.monitoring("credit")
    client.models.population("credit")
    client.models.alpha("credit")
    client.models.compare("credit", "credit-v2")
    client.models.similar("credit", input={"x": 1})
    client.organization.overview()
    client.projects.list()
    client.projects.retrieve("risk")
    client.projects.overview("risk")
    assert all("environment" not in path for _, path, _, _ in seen)
    assert seen[8][1] == "/v1/models/credit/similar"
    client.close()


# --- aliases (C8) ---


def test_aliases_are_listed_set_rolled_back_and_removed() -> None:
    handler, seen = _recording({"object": "model_alias", "name": "prod", "model": "mdl_4"})
    client = _answering(handler)
    client.models.aliases("credit")
    moved = client.models.set_alias("credit", "prod", "credit-v4")
    client.models.rollback_alias("credit", "prod")
    client.models.delete_alias("credit", "pre prod")
    assert moved.model == "mdl_4"
    assert [(method, path, body) for method, path, _, body in seen] == [
        ("GET", "/v1/models/credit/aliases", None),
        ("PUT", "/v1/models/credit/aliases/prod", {"model": "credit-v4"}),
        ("POST", "/v1/models/credit/aliases/prod/rollback", None),
        ("DELETE", "/v1/models/credit/aliases/pre%20prod", None),
    ]
    with pytest.raises(ValueError):
        client.models.delete_alias("credit", " ")
    client.close()


def test_a_ref_naming_an_alias_keeps_its_at_sign() -> None:
    handler, seen = _recording()
    client = _answering(handler)
    client.models.retrieve("credit@prod")
    client.models.stats("credit@prod", days=7)
    client.models.set_alias("credit@prod", "staging", "credit@prod")
    assert [path for _, path, _, _ in seen] == [
        "/v1/models/credit@prod",
        "/v1/models/credit@prod/stats?days=7",
        "/v1/models/credit@prod/aliases/staging",
    ]
    assert seen[2][3] == {"model": "credit@prod"}
    client.close()


# --- reference rows (C9) ---


def test_appended_reference_rows_go_to_their_own_route() -> None:
    handler, seen = _recording({"object": "reference_data", "rows": 3})
    client = _answering(handler)
    client.models.upload_reference_data("credit", rows=[{"x": 1}], labels=[0], mode="append")
    client.models.upload_reference_data("credit", rows=[{"x": 2}])
    assert [(method, path, body) for method, path, _, body in seen] == [
        ("POST", "/v1/models/credit/reference-data/rows", {"rows": [{"x": 1}], "labels": [0]}),
        ("PUT", "/v1/models/credit/reference-data", {"rows": [{"x": 2}], "mode": "replace"}),
    ]
    client.close()


def test_an_api_without_the_rows_route_is_sent_the_old_append() -> None:
    seen: List[Tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        if request.method == "POST":
            return httpx.Response(405, json={"detail": "Method Not Allowed"})
        return httpx.Response(200, json={"object": "reference_data", "rows": 2})

    client = _answering(handler)
    stored = client.models.upload_reference_data("credit", rows=[{"x": 1}], mode="append")
    assert stored.rows == 2
    client.models.upload_reference_data("credit", rows=[{"x": 2}], mode="append")
    assert seen == [
        ("POST", "/v1/models/credit/reference-data/rows", {"rows": [{"x": 1}]}),
        ("PUT", "/v1/models/credit/reference-data", {"rows": [{"x": 1}], "mode": "append"}),
        # The route is known to be missing now: the next piece goes straight to the PUT.
        ("PUT", "/v1/models/credit/reference-data", {"rows": [{"x": 2}], "mode": "append"}),
    ]
    client.close()


def test_a_missing_model_is_not_sent_the_append_twice() -> None:
    calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(
            404, json={"error": {"type": "not_found_error", "code": "model_not_found", "message": "Model not found."}}
        )

    client = _answering(handler)
    with pytest.raises(NotFoundError):
        client.models.upload_reference_data("gone", rows=[{"x": 1}], mode="append")
    assert calls == ["POST"]
    client.close()


# --- sorting models (C12) ---


def test_models_can_be_sorted() -> None:
    page = {"object": "list", "data": [], "total": 0, "limit": 50, "offset": 0, "has_more": False}
    handler, seen = _recording(page)
    client = _answering(handler)
    client.models.list(sort="-created_at")
    client.models.list()
    assert httpx.URL(seen[0][1]).params.get("sort") == "-created_at"
    assert "sort" not in seen[1][1]
    client.close()
