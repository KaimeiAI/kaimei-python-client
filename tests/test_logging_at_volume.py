"""0.18.0, for Kaimei API 1.9.0: POSTs retried safely with an Idempotency-Key, cursor paging, workspace keys and
rotation, and the background logger."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from kaimei import APIConnectionError, Kaimei
from kaimei import logger as logger_module


def _answering(handler, **options) -> Kaimei:
    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai", **options)
    client._transport._client = httpx.Client(
        base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler)
    )
    return client


@pytest.fixture
def slept(monkeypatch):
    from kaimei import _http

    waits = []
    monkeypatch.setattr(_http.time, "sleep", waits.append)
    return waits


def _batch_answer(request: httpx.Request, **extra) -> httpx.Response:
    body = json.loads(request.content)
    data = [
        {"object": "prediction", "id": item.get("prediction_id") or f"p{i}"}
        for i, item in enumerate(body["items"])
    ]
    headers = (
        {"Idempotency-Key": request.headers["Idempotency-Key"]} if extra.pop("echo", True) else {}
    )
    return httpx.Response(
        200, json={"object": "list", "data": data, "count": len(data), **extra}, headers=headers
    )


# --- K3: retries that log once ------------------------------------------------------------------------------------


def test_a_keyed_post_is_retried_once_the_server_honours_keys(slept) -> None:
    sent = []
    state = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("Idempotency-Key"))
        if state["fail"]:
            state["fail"] = False
            raise httpx.ReadTimeout("slow")
        return _batch_answer(request)

    client = _answering(handler, max_retries=3)
    # The first answer echoes the key: this server honours keys.
    client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert client._transport.keys_honoured and sent[0]

    state["fail"] = True
    done = client.predictions.create_batch(model="m", items=[{"input": {"x": 2}}])
    assert done.count == 1
    # Sent twice with one key, so the server logs it once.
    assert len(sent) == 3 and sent[1] == sent[2] and sent[1] != sent[0]
    client.close()


def test_a_server_that_ignores_keys_is_not_sent_a_post_twice() -> None:
    sent = []
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("Idempotency-Key"))
        state["n"] += 1
        if state["n"] == 2:
            raise httpx.ReadTimeout("slow")
        return _batch_answer(request, echo=False)

    client = _answering(handler, max_retries=3)
    client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert not client._transport.keys_honoured
    with pytest.raises(APIConnectionError, match="not retried"):
        client.predictions.create_batch(model="m", items=[{"input": {"x": 1}}])
    assert len(sent) == 2
    client.close()


def test_a_keyed_post_waits_for_its_first_copy_and_through_a_gateway_error(slept) -> None:
    replies = iter(
        [
            httpx.Response(503, json={"error": {"type": "api_error", "message": "busy"}}),
            httpx.Response(
                409, json={"error": {"type": "conflict_error", "code": "idempotency_key_in_use"}}
            ),
        ]
    )
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers["Idempotency-Key"])
        reply = next(replies, None)
        if reply is None:
            return httpx.Response(
                201,
                json={"object": "explanation", "id": "exp_1"},
                headers={"Idempotency-Key": sent[-1]},
            )
        reply.headers["Idempotency-Key"] = sent[-1]
        return reply

    client = _answering(handler, max_retries=3)
    client._transport.keys_honoured_on.add("/v1/explanations")
    explanation = client.explanations.create(model="m", input={"x": 1}, idempotency_key="mine-1")
    assert explanation.id == "exp_1" and sent == ["mine-1"] * 3 and len(slept) == 2
    client.close()


def test_outcomes_send_a_key_per_request() -> None:
    keys = []

    def handler(request: httpx.Request) -> httpx.Response:
        keys.append(request.headers["Idempotency-Key"])
        return httpx.Response(
            200, json={"object": "actuals", "updated": 1000, "cleared": 0, "not_found": []}
        )

    client = _answering(handler)
    client.predictions.log_actuals({f"p{i}": 1.0 for i in range(1500)})
    assert len(keys) == 2 and keys[0] != keys[1]
    client.close()


# --- C2: cursors ------------------------------------------------------------------------------------------------------


def test_iterate_follows_the_cursor_and_sends_times_as_utc() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        if "cursor" not in params:
            page = {"data": [{"id": "a"}, {"id": "b"}], "has_more": True, "next_cursor": "c1"}
        else:
            assert "offset" not in params
            page = {"data": [{"id": "c"}], "has_more": False, "next_cursor": None}
        return httpx.Response(
            200, json={"object": "list", "total": 3, "limit": 2, "offset": 0, **page}
        )

    client = _answering(handler)
    since = datetime(2026, 11, 1, 9, 30)
    ids = [row.id for row in client.predictions.iterate(model="m", limit=2, since=since)]
    assert ids == ["a", "b", "c"]
    assert seen[0]["since"] == "2026-11-01T09:30:00+00:00" and seen[1]["cursor"] == "c1"
    assert seen[1]["since"] == seen[0]["since"]
    listed = client.predictions.list(cursor="c1", until=datetime(2026, 11, 2, tzinfo=timezone.utc))
    assert listed.next_cursor is None and "offset" not in seen[-1]
    client.close()


# --- C3: workspace keys and rotation --------------------------------------------------------------------------------


def test_service_keys_and_rotation() -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(
            (
                request.method,
                request.url.path,
                json.loads(request.content) if request.content else None,
            )
        )
        return httpx.Response(
            201, json={"object": "api_key", "id": "key_2", "secret": "km_live_new"}
        )

    client = _answering(handler)
    client.api_keys.create(name="prod logger", service=True)
    client.api_keys.rotate("key_1", overlap_hours=0)
    client.api_keys.rotate("key_1")
    assert sent == [
        ("POST", "/v1/api-keys", {"name": "prod logger", "environment": "live", "service": True}),
        ("POST", "/v1/api-keys/key_1/rotate", {"overlap_hours": 0}),
        ("POST", "/v1/api-keys/key_1/rotate", None),
    ]
    client.close()


# --- K1: the background logger --------------------------------------------------------------------------------------


@pytest.fixture
def no_pauses(monkeypatch):
    monkeypatch.setattr(
        logger_module.BackgroundLogger, "_pause", lambda self, seconds: not self._past_stop()
    )


def test_the_logger_sends_in_batches_with_its_own_ids() -> None:
    batches = []
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with lock:
            batches.append(body)
        return _batch_answer(request)

    client = _answering(handler)
    log = client.logger("credit", batch_size=4, flush_interval=0.1)
    ids = [log.log({"x": i}, i * 2.0, latency_ms=3.0) for i in range(10)]
    assert all(ids) and len(set(ids)) == 10
    assert log.flush(timeout=10)
    stats = log.stats
    assert stats["sent"] == 10 and stats["pending"] == 0 and stats["failed"] == 0
    assert all(len(batch["items"]) <= 4 and batch["on_conflict"] == "skip" for batch in batches)
    # Ids only in the answer (API 1.15.0).
    assert all(batch["echo"] is False for batch in batches)
    items = [item for batch in batches for item in batch["items"]]
    assert [item["prediction_id"] for item in items] == ids
    assert all(
        item["timestamp"].endswith("+00:00") and item["metadata"]["sdk"] == "python"
        for item in items
    )
    assert log.close(timeout=5)
    assert log.log({"x": 1}) is None and log.stats["dropped"] == 1
    client.close()


def test_the_logger_drops_rather_than_waits_and_samples() -> None:
    gate = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        gate.wait(timeout=10)
        return _batch_answer(request)

    client = _answering(handler)
    log = client.logger("credit", batch_size=1, flush_interval=0.05, max_queue=3)
    results = [log.log({"x": i}) for i in range(10)]
    # One in flight, three queued, the rest dropped, and log() never waited on the server.
    assert results.count(None) >= 5 and log.stats["dropped"] >= 5
    gate.set()
    assert log.flush(timeout=10)
    log.close()

    sampled = client.logger("credit", sample_rate=0.0)
    assert sampled.log({"x": 1}) is None and sampled.stats["sampled_out"] == 1
    sampled.close()
    with pytest.raises(ValueError):
        client.logger("credit", sample_rate=1.5)
    client.close()


def test_the_logger_leaves_out_a_refused_row_and_skips_what_was_logged(no_pauses) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"type": "api_error", "message": "busy"}})
        bad = [i for i, item in enumerate(body["items"]) if item["input"]["x"] == "bad"]
        if bad:
            return httpx.Response(
                422,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "x is a number",
                        "param": f"items.{bad[0]}.input",
                    }
                },
            )
        logged = body["items"][1:]
        skipped = [body["items"][0]["prediction_id"]]
        data = [{"object": "prediction", "id": item["prediction_id"]} for item in logged]
        return httpx.Response(
            200, json={"object": "list", "data": data, "count": len(data), "skipped": skipped}
        )

    client = _answering(handler, max_retries=0)
    log = client.logger("credit", batch_size=5, flush_interval=0.05)
    for value in (1, 2, "bad", 3, 4):
        log.log({"x": value})
    assert log.flush(timeout=10)
    assert log.stats == {
        "queued": 5,
        "sent": 3,
        "skipped": 1,
        "dropped": 0,
        "sampled_out": 0,
        "failed": 1,
        "pending": 0,
    }
    log.close()
    client.close()


def test_the_logger_gives_up_on_a_batch_and_carries_on(no_pauses) -> None:
    state = {"down": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["down"]:
            raise httpx.ConnectError("refused")
        return _batch_answer(request)

    client = _answering(handler, max_retries=0)
    log = client.logger("credit", batch_size=2, flush_interval=0.05)
    log.log({"x": 1})
    log.log({"x": 2})
    assert log.flush(timeout=10)
    assert log.stats["failed"] == 2
    state["down"] = False
    log.log({"x": 3})
    assert log.flush(timeout=10) and log.stats["sent"] == 1
    log.close()
    client.close()


def test_the_logger_leaves_its_own_times_out_when_this_clock_runs_ahead(no_pauses) -> None:
    """API 1.15.0 refuses a time more than five minutes ahead of its clock. A logger on a machine whose clock is that
    far ahead would have had every batch refused: it sends them again without the times it gave."""
    seen = []
    old = datetime.now(timezone.utc) - timedelta(days=2)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append([item.get("timestamp") for item in body["items"]])
        ahead = [
            i
            for i, item in enumerate(body["items"])
            if item.get("timestamp") and datetime.fromisoformat(item["timestamp"]) > old + timedelta(days=1)
        ]
        if ahead:
            message = "items[0]: Value error, timestamp is more than five minutes ahead of the server's clock"
            return httpx.Response(
                422,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "code": "validation_error",
                        "message": message,
                        "param": f"items.{ahead[0]}.timestamp",
                    }
                },
            )
        return _batch_answer(request)

    client = _answering(handler, max_retries=0)
    log = client.logger("credit", batch_size=2, flush_interval=0.05)
    log.log({"x": 1})
    log.log({"x": 2}, timestamp=old)
    assert log.flush(timeout=10)
    log.log({"x": 3})
    assert log.flush(timeout=10)
    assert log.stats["sent"] == 3 and log.stats["failed"] == 0
    # Refused once with its own time, then sent without it; the time given on purpose is kept, and later
    # predictions go without one from the start.
    assert seen[0][0] is not None and seen[1] == [None, old.isoformat()] and seen[2] == [None]
    log.close()
    client.close()


def test_a_time_the_caller_gave_ahead_of_kaimei_leaves_out_only_that_prediction(no_pauses) -> None:
    """A naive local time from a zone ahead of UTC reads as hours ahead: that prediction is refused, not taken for
    this machine's clock running fast."""
    seen = []
    # Naive, as datetime.now() gives it in a zone three hours ahead of UTC.
    later = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=3)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append([item.get("timestamp") for item in body["items"]])
        for i, item in enumerate(body["items"]):
            if item.get("timestamp") and datetime.fromisoformat(item["timestamp"]) > datetime.now(
                timezone.utc
            ) + timedelta(minutes=5):
                return httpx.Response(
                    422,
                    json={
                        "error": {
                            "type": "invalid_request_error",
                            "code": "validation_error",
                            "message": "timestamp is more than five minutes ahead of the server's clock",
                            "param": f"items.{i}.timestamp",
                        }
                    },
                )
        return _batch_answer(request)

    client = _answering(handler, max_retries=0)
    log = client.logger("credit", batch_size=2, flush_interval=0.05)
    log.log({"x": 1})
    log.log({"x": 2}, timestamp=later)
    assert log.flush(timeout=10)
    log.log({"x": 3})
    assert log.flush(timeout=10)
    assert log.stats["sent"] == 2 and log.stats["failed"] == 1
    # The logger still times what it is given without a time.
    assert all(stamp is not None for stamp in seen[-1])
    log.close()
    client.close()
