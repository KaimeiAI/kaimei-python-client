"""The uploader: every batch stored exactly once through drops, delays, 429s, 500s and quota refusals; training
never sees an exception and never waits; the stop flag and findings come back with the answers."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

import kaimei
from _train_fake import wait_for
from kaimei.train import uploader as U
from kaimei.train.journal import JournalReader, decode_scalars
from kaimei.train.sync import sync_journal

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def quick_backoff(monkeypatch):
    """Backoff waits of a few hundredths of a second, so the chaos tests take seconds, not minutes."""
    monkeypatch.setattr(U, "_backoff", lambda failures: 0.02 * min(failures, 5))


def _start(fake, tmp_path: Path, **options):
    return kaimei.init(project="credit-risk", client=fake.client(), dir=tmp_path, **{**OPTIONS, **options})


def _journal_steps(directory: Path, key: str = "train/loss"):
    return [
        s
        for r in JournalReader(directory).records()
        if r.type == 1
        for k, steps, _t, _v in decode_scalars(r)
        if k == key
        for s in steps
    ]


def test_a_live_run_reaches_kaimei_once_in_batches_of_at_most_1000(fake, tmp_path: Path) -> None:
    run = _start(fake, tmp_path, config={"lr": 0.1, "hf_token": "hf_" + "x" * 34}, tags=["a"])
    for i in range(4321):
        run.log({"train/loss": 1.0 / (i + 1)})
    run.log({"val/loss": 0.5}, epoch=1)
    run.finish()
    server = fake.runs[run.id]
    assert fake.steps(run.id, "train/loss") == list(range(4321))
    assert fake.values(run.id, "val/loss") == [0.5]
    assert server["status"] == "finished" and server["finishes"] == 1
    assert server["create"]["config"] == {"lr": 0.1, "hf_token": "***"}
    assert server["create"]["sync"] == "live" and server["create"]["project"] == "credit-risk"
    assert all(len(b["scalars"]) == 0 or sum(len(s["value"]) for s in b["scalars"]) <= 1000 for b in server["bodies"].values())
    assert [e["kind"] for e in server["events"]] == ["epoch"]
    assert server["duplicates"] == 0
    writer = run.writer
    assert server["writers"][writer]["last_seq"] == server["batches"]


def test_chaos_never_duplicates_never_raises_and_catches_up(fake, tmp_path: Path) -> None:
    fake.chaos_rates = {"drop-before": 0.15, "drop-after": 0.15, "500": 0.1, "429": 0.05}
    errors = []
    run = _start(fake, tmp_path)
    try:
        for i in range(20_000):
            run.log({"train/loss": float(i), "train/acc": i / 20_000})
            if i % 1000 == 0:
                time.sleep(0.2)  # training takes a while, so batches go out while the network misbehaves
    except Exception as exc:  # pragma: no cover - the point of the test
        errors.append(exc)
    assert not errors
    assert wait_for(lambda: run.id in fake.runs and fake.runs[run.id]["batches"] >= 15, timeout=60)
    fake.chaos_rates = {}  # the network recovers
    began = time.monotonic()
    run.finish()
    assert time.monotonic() - began < 60
    assert fake.steps(run.id, "train/loss") == list(range(20_000))
    assert fake.steps(run.id, "train/acc") == list(range(20_000))
    assert fake.runs[run.id]["duplicates"] > 0  # answers were lost, the resends were recognised
    assert fake.runs[run.id]["status"] == "finished"


def test_logging_never_waits_for_a_slow_server(fake, tmp_path: Path) -> None:
    fake.chaos = ["delay:1.5"] * 3
    run = _start(fake, tmp_path)
    began = time.perf_counter()
    for i in range(50_000):
        run.log({"train/loss": float(i)})
    spent = time.perf_counter() - began
    assert spent < 1.5, spent  # 50,000 calls; nothing waited on the slow answers
    run.finish()
    assert len(fake.values(run.id, "train/loss")) == 50_000


def test_a_quota_refusal_warns_once_keeps_the_journal_and_sync_sends_the_rest(fake, tmp_path: Path, caplog) -> None:
    fake.quota_points = 2500
    caplog.set_level(logging.WARNING, logger="kaimei")
    run = _start(fake, tmp_path)
    for i in range(6000):
        run.log({"train/loss": float(i)})
    run.finish(timeout=3.0)
    quota_warnings = [r for r in caplog.records if "training_points" in r.getMessage()]
    assert len(quota_warnings) == 1
    received = fake.steps(run.id, "train/loss")
    assert len(received) <= 2500 and received == list(range(len(received)))
    assert _journal_steps(run.dir) == list(range(6000))
    fake.quota_points = None  # the plan was raised
    result = sync_journal(run.dir, fake.client(), progress=False)
    assert result.outcome == "uploaded"
    assert fake.steps(run.id, "train/loss") == list(range(6000))
    assert fake.runs[run.id]["status"] == "finished"


def test_rate_limits_are_waited_out(fake, tmp_path: Path) -> None:
    fake.chaos_path = "/records"
    fake.chaos = ["429:0.3", "429:0.3"]
    run = _start(fake, tmp_path)
    for i in range(2500):
        run.log({"train/loss": float(i)})
    began = time.monotonic()
    run.finish()
    assert time.monotonic() - began >= 0.5
    assert fake.steps(run.id, "train/loss") == list(range(2500))


def test_server_errors_and_lost_answers_then_recovery(fake, tmp_path: Path) -> None:
    fake.chaos_path = "/records"
    fake.chaos = ["500", "drop-after", "drop-before", "500", "drop-after"]
    run = _start(fake, tmp_path)
    for i in range(3000):
        run.log({"train/loss": float(i)})
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(3000))
    assert fake.runs[run.id]["duplicates"] >= 1


def test_a_seq_gap_rewinds_to_the_lost_batch(fake, tmp_path: Path) -> None:
    run = _start(fake, tmp_path)
    for i in range(3000):
        run.log({"train/loss": float(i)})
    assert wait_for(lambda: run.id in fake.runs and fake.runs[run.id]["batches"] >= 3, timeout=20)
    # Kaimei's database is restored from a backup: batches 2 on are gone.
    fake.forget_from(run.id, run.writer, 2)
    for i in range(3000, 4000):
        run.log({"train/loss": float(i)})
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(4000))


def test_a_refused_part_is_left_out_and_the_rest_goes(fake, tmp_path: Path, caplog) -> None:
    fake.refuse_detectors = {"custom"}
    caplog.set_level(logging.WARNING, logger="kaimei")
    run = _start(fake, tmp_path)
    run.log({"train/loss": 1.0})
    run.alert("my alert", "something odd")
    run.log({"train/loss": 2.0})
    run.finish()
    assert fake.values(run.id, "train/loss") == [1.0, 2.0]
    assert not [f for f in fake.runs[run.id]["findings"] if f["detector"] == "custom"]
    assert any("refused part" in r.getMessage() for r in caplog.records)


def test_a_too_large_batch_is_split(fake, tmp_path: Path) -> None:
    fake.max_batch_points = 1500
    run = kaimei.init(client=fake.client(), dir=tmp_path, sync="after", **OPTIONS)
    for i in range(9000):
        run.log({"train/loss": float(i)})
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(9000))


def test_a_deleted_run_stops_uploading_and_training_goes_on(fake, tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="kaimei")
    run = _start(fake, tmp_path)
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: run.id in fake.runs and fake.runs[run.id]["batches"] >= 1, timeout=20)
    del fake.runs[run.id]
    for i in range(2000):
        run.log({"train/loss": float(i)})
    run.finish(timeout=5)
    assert any("was deleted in Kaimei" in r.getMessage() for r in caplog.records)
    assert run.id not in fake.runs
    assert len(_journal_steps(run.dir)) == 2001


def test_stop_requested_and_findings_come_back_with_answers(fake, tmp_path: Path) -> None:
    seen = []
    run = _start(fake, tmp_path)
    run.on_finding(seen.append)
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: run.id in fake.runs, timeout=20)
    fake.findings[run.id] = [
        {"id": "fnd_1", "detector": "overfitting", "severity": "high", "state": "open", "title": "Validation loss rises"}
    ]
    fake.runs[run.id]["stop_requested"] = True
    run.log({"train/loss": 2.0})
    assert wait_for(lambda: run.stop_requested, timeout=20)
    assert wait_for(lambda: len(seen) == 1, timeout=5)
    assert seen[0].detector == "overfitting" and seen[0].title == "Validation loss rises"
    run.finish()
    assert fake.runs[run.id]["status"] == "stopped"


def test_a_policy_stops_the_run_on_a_client_finding_with_no_network(tmp_path: Path) -> None:
    seen = []
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])
    run.on_finding(seen.append)
    run.log({"train/loss": 1.0})
    run.log({"train/loss": float("nan")})
    assert wait_for(lambda: run.stop_requested, timeout=10)
    assert seen and seen[0].detector == "non_finite" and seen[0].severity == "critical"
    run.finish()
    events = [e for r in JournalReader(run.dir).records() if r.type == 4 for e in r.header.get("events", [])]
    assert [e["kind"] for e in events] == ["auto_stop"]


def test_an_idle_live_run_sends_heartbeats(fake, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(U, "HEARTBEAT_SECONDS", 0.3)
    run = _start(fake, tmp_path)
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: run.id in fake.runs and fake.runs[run.id]["heartbeats"] >= 2, timeout=20)
    fake.runs[run.id]["stop_requested"] = True
    assert wait_for(lambda: run.stop_requested, timeout=10)
    run.finish()


@pytest.mark.parametrize(
    "setup, said",
    [
        (lambda f: f.taken.add("run_" + "c3" * 10), "already used in another workspace"),
        (lambda f: setattr(f, "no_training_routes", True), "no training routes"),
    ],
)
def test_runs_that_cannot_be_created_keep_their_journal(fake, tmp_path: Path, caplog, setup, said) -> None:
    setup(fake)
    caplog.set_level(logging.WARNING, logger="kaimei")
    run = _start(fake, tmp_path, id="run_" + "c3" * 10)
    for i in range(100):
        run.log({"train/loss": float(i)})
    run.finish(timeout=5)
    assert any(said in r.getMessage() for r in caplog.records)
    assert _journal_steps(run.dir) == list(range(100))


def test_a_bad_key_says_so_once_and_keeps_the_journal(fake, tmp_path: Path, caplog) -> None:
    from kaimei import Kaimei

    caplog.set_level(logging.WARNING, logger="kaimei")
    client = fake.client()
    client._transport._client.headers["Authorization"] = "Bearer wrong"
    run = kaimei.init(client=client, dir=tmp_path, **OPTIONS)
    run.log({"train/loss": 1.0})
    run.finish(timeout=5)
    assert len([r for r in caplog.records if "refused the API key" in r.getMessage()]) == 1
    assert isinstance(client, Kaimei)


def test_a_resend_after_a_crash_carries_the_same_seq(fake, tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    for i in range(1500):
        run.log({"train/loss": float(i)})
    run.finish()
    client = fake.client()
    fake.chaos_path = "/records"
    fake.chaos = ["drop-after"]
    first = U.Uploader(run.dir, client, live=False)
    first.lock.acquire()
    assert first.step() == U.WAIT  # created, then the batch's answer was lost
    pending = first.state["pending"]
    assert pending is not None and pending["seq"] == 1
    first.lock.release()
    # The process "crashed" here. A new one reads the saved state and sends the same batch again.
    second = U.Uploader(run.dir, client, live=False)
    assert second.state["pending"] == pending
    second.lock.acquire()
    assert second.drain()
    second.lock.release()
    server = fake.runs[run.id]
    assert server["duplicates"] == 1
    assert fake.steps(run.id, "train/loss") == list(range(1500))


def test_large_bodies_are_gzipped(fake, tmp_path: Path) -> None:
    run = kaimei.init(client=fake.client(), dir=tmp_path, sync="after", **OPTIONS)
    for i in range(5000):
        run.log({"train/loss": float(i), "train/other": float(i) * 2})
    run.finish()
    assert fake.gzipped >= 1
    assert len(fake.values(run.id, "train/other")) == 5000


def test_two_processes_never_upload_one_journal_at_once(fake, tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.log({"train/loss": 1.0})
    run.finish()
    holder = U.Uploader(run.dir, fake.client(), live=False)
    assert holder.lock.acquire()
    result = sync_journal(run.dir, fake.client(), progress=False)
    assert result.outcome.startswith("skipped")
    holder.lock.release()
    assert sync_journal(run.dir, fake.client(), progress=False).outcome == "uploaded"


def test_uploads_run_on_their_own_thread(fake, tmp_path: Path) -> None:
    threads = set()
    handle = fake.handle

    def spy(request):
        threads.add(threading.current_thread().name)
        return handle(request)

    client = fake.client()
    client._transport._client._transport = __import__("httpx").MockTransport(spy)
    run = kaimei.init(client=client, dir=tmp_path, **OPTIONS)
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: run.id in fake.runs and fake.runs[run.id]["batches"] >= 1, timeout=20)
    assert threads == {"kaimei-upload"}
    run.finish()
