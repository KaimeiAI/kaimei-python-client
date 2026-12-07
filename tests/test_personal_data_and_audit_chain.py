"""0.23.0, for Kaimei API 1.14.0: subjects, your own data, undoing deletions, the audit log's chain and stream, and
inputs the API hid from the caller."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from types import SimpleNamespace
from typing import Any, List, Tuple

import httpx
import pytest

from kaimei import Kaimei, display, verify_stream_signature
from kaimei.resources import audit_log as audit_log_module

Sent = List[Tuple[str, str, Any, str]]


def _answering(sent: Sent, answers: dict) -> Kaimei:
    """A client whose requests are recorded as ``(method, path, JSON body, query)`` and answered from ``answers``,
    keyed by ``"METHOD /path"``."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        sent.append((request.method, request.url.path, body, request.url.query.decode()))
        answer = answers.get(f"{request.method} {request.url.path}", {"object": "ok"})
        if isinstance(answer, bytes):
            return httpx.Response(200, content=answer, headers={"Content-Type": "application/json"})
        return httpx.Response(200, json=answer)

    client = Kaimei(api_key="km_test_x", base_url="https://api.kaimei.ai")
    client._transport._client = httpx.Client(base_url="https://api.kaimei.ai", transport=httpx.MockTransport(handler))
    return client


# --- subjects -------------------------------------------------------------------------------------------------------


def test_a_prediction_is_logged_with_its_subject() -> None:
    sent: Sent = []
    client = _answering(sent, {})
    client.predictions.create(model="credit", input={"income": 1}, output=0.4, subject="cust-0042")
    assert sent[-1][2]["subject"] == "cust-0042"
    client.predictions.create(model="credit", input={"income": 1})
    assert "subject" not in sent[-1][2]
    client.predictions.create_batch(model="credit", items=[{"input": {"income": 1}, "subject": "cust-0042"}])
    assert sent[-1][2]["items"][0]["subject"] == "cust-0042"


def test_the_background_logger_sends_the_subject() -> None:
    sent: Sent = []
    client = _answering(sent, {"POST /v1/predictions/batch": {"object": "list", "data": [], "count": 1}})
    log = client.logger("credit", batch_size=2, flush_interval=0.05)
    log.log({"income": 1}, 0.4, subject="cust-0042")
    log.log({"income": 2}, 0.6)
    assert log.flush(timeout=10)
    items = [item for _, path, body, _ in sent if path == "/v1/predictions/batch" for item in body["items"]]
    assert [item.get("subject") for item in items] == ["cust-0042", None]
    assert log.close(timeout=5)
    client.close()


def test_a_subject_is_looked_up_and_erased_from_the_body_never_the_address() -> None:
    sent: Sent = []
    client = _answering(
        sent,
        {
            "POST /v1/subjects/lookup": {"object": "subject", "decisions": 1, "items": [{"id": "APP-1"}]},
            "POST /v1/subjects/erase": {"object": "subject.erasure", "decisions": 1, "explanations": 2},
        },
    )
    found = client.subjects.lookup("cust/0042?x")
    assert found.decisions == 1 and found["items"][0]["id"] == "APP-1"
    assert sent[-1] == ("POST", "/v1/subjects/lookup", {"subject": "cust/0042?x"}, "")
    erased = client.subjects.erase("cust/0042?x")
    assert erased.object == "subject.erasure" and erased.explanations == 2
    assert sent[-1] == ("POST", "/v1/subjects/erase", {"subject": "cust/0042?x"}, "")


# --- your own data --------------------------------------------------------------------------------------------------


EXPORT = b'{"object":"account_export","exported_at":"2026-12-07T00:00:00+00:00","account":{"email":"ada@example.com"}}'


def test_your_data_is_exported_as_a_dict_or_to_a_file(tmp_path) -> None:
    sent: Sent = []
    client = _answering(sent, {"GET /v1/auth/me/export": EXPORT})
    document = client.auth.export()
    assert type(document) is dict and document["account"]["email"] == "ada@example.com"
    assert sent[-1][:2] == ("GET", "/v1/auth/me/export")

    written = client.auth.export(tmp_path / "mine.json")
    assert written == tmp_path / "mine.json" and written.read_bytes() == EXPORT
    assert client.auth.export(tmp_path) == tmp_path / "kaimei-account.json"
    assert (tmp_path / "kaimei-account.json").read_bytes() == EXPORT


def test_an_account_is_deleted_and_restored_with_a_password_and_a_code() -> None:
    sent: Sent = []
    client = _answering(
        sent,
        {
            "DELETE /v1/auth/me": {"object": "account", "id": "usr_1", "deleted": True, "restorable_until": "2027-01-06"},
            "POST /v1/auth/restore-account": {"object": "account", "id": "usr_1", "restored": True},
        },
    )
    gone = client.auth.delete_account(password="pw", code="123456")
    assert gone.deleted and sent[-1][:3] == ("DELETE", "/v1/auth/me", {"password": "pw", "code": "123456"})
    back = client.auth.restore_account(email="ada@example.com", password="pw", recovery_code="abcd-efgh")
    assert back.restored
    assert sent[-1][:3] == (
        "POST",
        "/v1/auth/restore-account",
        {"email": "ada@example.com", "password": "pw", "recovery_code": "abcd-efgh"},
    )


# --- organizations --------------------------------------------------------------------------------------------------


def test_deleting_an_organization_confirms_in_the_query_and_the_body() -> None:
    sent: Sent = []
    client = _answering(sent, {"DELETE /v1/organization": {"id": "org_team", "object": "organization", "deleted": True}})
    client.organization.delete(confirm="acme", password="pw", code="123456")
    method, path, body, query = sent[-1]
    assert (method, path, query) == ("DELETE", "/v1/organization", "confirm=acme")
    assert body == {"confirm": "acme", "password": "pw", "code": "123456"}


def test_deleted_organizations_are_listed_and_restored() -> None:
    sent: Sent = []
    row = {"object": "organization", "id": "org_team", "deleted_at": "2026-12-07", "purge_after": "2027-01-06"}
    client = _answering(
        sent,
        {
            "GET /v1/organizations/deleted": {"object": "list", "data": [row], "total": 1, "limit": 1, "offset": 0,
                                              "has_more": False},
            "POST /v1/organizations/org_team/restore": {**row, "deleted_at": None, "purge_after": None},
        },
    )
    page = client.organizations.deleted()
    assert page.total == 1 and page.data[0].purge_after == "2027-01-06"
    assert client.organizations.restore("org_team").deleted_at is None
    assert sent[-1][:2] == ("POST", "/v1/organizations/org_team/restore")


# --- the audit log's chain and stream -------------------------------------------------------------------------------


def test_the_chain_is_verified_and_the_stream_is_set_tried_and_stopped() -> None:
    sent: Sent = []
    stream = {"object": "audit_log.stream", "url": "https://siem.example.com/kaimei", "behind": 0, "failures": 0}
    client = _answering(
        sent,
        {
            "GET /v1/audit-log/verify": {"object": "audit_log.verification", "intact": True, "entries": 12, "unsealed": 0},
            "GET /v1/audit-log/stream": stream,
            "PUT /v1/audit-log/stream": {**stream, "secret": "whsec_once"},
            "POST /v1/audit-log/stream/test": {"object": "audit_log.stream_test", "delivered": True, "error": None},
            "DELETE /v1/audit-log/stream": {"object": "audit_log.stream", "deleted": True},
        },
    )
    assert client.audit_log.verify().intact
    assert client.audit_log.set_stream("https://siem.example.com/kaimei").secret == "whsec_once"
    assert sent[-1][:3] == ("PUT", "/v1/audit-log/stream", {"url": "https://siem.example.com/kaimei"})
    assert client.audit_log.stream().url == stream["url"]
    assert client.audit_log.test_stream().delivered
    assert sent[-1][:2] == ("POST", "/v1/audit-log/stream/test")
    assert client.audit_log.delete_stream().deleted
    assert [(method, path) for method, path, _, _ in sent] == [
        ("GET", "/v1/audit-log/verify"),
        ("PUT", "/v1/audit-log/stream"),
        ("GET", "/v1/audit-log/stream"),
        ("POST", "/v1/audit-log/stream/test"),
        ("DELETE", "/v1/audit-log/stream"),
    ]


def _signed(secret: str, stamp: int, body: bytes) -> str:
    """As the API signs a delivery (services/audit_chain.signature)."""
    mac = hmac.new(secret.encode("utf-8"), f"{stamp}.".encode("ascii") + body, hashlib.sha256).hexdigest()
    return f"t={stamp},v1={mac}"


@pytest.fixture
def now(monkeypatch) -> int:
    moment = 1_796_000_000
    monkeypatch.setattr(audit_log_module, "time", SimpleNamespace(time=lambda: float(moment)))
    return moment


def test_a_delivery_signed_with_the_secret_is_accepted(now: int) -> None:
    body = b'{"object":"list","data":[{"seq":1}]}'
    header = _signed("whsec_once", now, body)
    assert verify_stream_signature("whsec_once", header, body)
    assert verify_stream_signature("whsec_once", header, body.decode("utf-8"))
    # Within the tolerance either way, and with more than one signature, one of them right.
    assert verify_stream_signature("whsec_once", _signed("whsec_once", now - 299, body), body)
    assert verify_stream_signature("whsec_once", f"{header},v1={'0' * 64}", body)


def test_a_delivery_that_was_changed_replayed_or_not_signed_is_refused(now: int) -> None:
    body = b'{"object":"list","data":[{"seq":1}]}'
    header = _signed("whsec_once", now, body)
    assert not verify_stream_signature("another", header, body)
    assert not verify_stream_signature("whsec_once", header, body + b" ")
    assert not verify_stream_signature("whsec_once", _signed("whsec_once", now - 301, body), body)
    assert not verify_stream_signature("whsec_once", _signed("whsec_once", now + 301, body), body)
    assert verify_stream_signature("whsec_once", _signed("whsec_once", now - 400, body), body, tolerance_s=600)
    for broken in (None, "", "v1=abc", f"t={now}", f"t=soon,v1={header.split('v1=')[1]}", "nonsense"):
        assert not verify_stream_signature("whsec_once", broken, body)


def test_every_signature_is_compared_in_constant_time(now: int, monkeypatch) -> None:
    compared = []
    real = hmac.compare_digest
    monkeypatch.setattr(audit_log_module.hmac, "compare_digest", lambda a, b: compared.append(b) or real(a, b))
    body = b"{}"
    right = _signed("s", now, body).split("v1=")[1]
    assert verify_stream_signature("s", f"t={now},v1={right},v1={'0' * 64}", body)
    assert compared == [right, "0" * 64]


# --- inputs the API hid ---------------------------------------------------------------------------------------------


def _unstyled(html: str) -> str:
    return re.sub(r' style="[^"]*"', "", html)


HIDDEN = re.compile(r'<span class="km-muted"[^>]*>hidden</span>')


def test_a_hidden_input_reads_as_hidden_on_a_prediction() -> None:
    record = {
        "object": "prediction",
        "id": "pred_1",
        "model_id": "credit",
        "input": {"income": None, "utilization": 0.41},
        "masked_inputs": ["income"],
        "output": {"label": "approve", "probability": 0.8},
        "created_at": "2026-12-07T00:00:00Z",
    }
    card = _unstyled(display.html(record))
    assert len(HIDDEN.findall(card)) == 1
    assert ">0.41<" in card
    # A null the API did not hide still reads as no value.
    plain = _unstyled(display.html({**record, "masked_inputs": []}))
    assert not HIDDEN.search(plain) and "—" in plain
    listed = {"object": "list", "data": [record], "total": 1, "limit": 1, "offset": 0, "has_more": False}
    assert "income=hidden" in _unstyled(display.html(listed))


def test_a_hidden_input_reads_as_hidden_on_an_explanation() -> None:
    record = {
        "object": "explanation",
        "id": "exp_1",
        "model_id": "credit",
        "method": "kernel_shap",
        "input": {"income": None, "utilization": 0.41},
        "masked_inputs": ["income"],
        "output": {"label": "approve", "probability": 0.8},
        "base_value": 0.5,
        "attributions": {"income": 0.2, "utilization": 0.1},
        "top_features": [{"feature": "income", "value": None, "attribution": 0.2}],
        "counterfactual": {
            "found": True,
            "changes": [{"feature": "income", "from": None, "to": None, "output_after": 0.3}],
            "output_before": 0.8,
            "output_after": 0.3,
        },
        "created_at": "2026-12-07T00:00:00Z",
    }
    card = _unstyled(display.html(record))
    assert "income = hidden" in card  # the summary sentence, not "income = missing"
    assert '<span class="km-muted">· hidden</span>' in card  # the attribution bar
    assert len(HIDDEN.findall(card)) == 3  # the what-if's from and to, and the Input table
    assert "missing" not in card
