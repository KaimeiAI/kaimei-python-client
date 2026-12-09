"""Run files sent straight to the API's object storage (contract §3, large files): over 16 MB, or any file logged with
``upload="object"``. An API without object storage (501) or without the routes (404) is said once and the client
goes back to the 16 MB rule; nothing raises into training."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

import kaimei
from _train_fake import wait_for
from kaimei.train import RawFile
from kaimei.train import uploader as U
from kaimei.train.sync import sync_journal

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def quick_backoff(monkeypatch):
    monkeypatch.setattr(U, "_backoff", lambda failures: 0.01 * min(failures, 5))


def _start(fake, tmp_path: Path, **options):
    return kaimei.init(project="credit-risk", client=fake.client(), dir=tmp_path, **{**OPTIONS, **options})


def _object_files(fake, run_id: str):
    return [f for f in fake.runs[run_id]["files"] if f.get("storage") == "object"]


def test_a_file_over_16_mb_goes_to_object_storage(fake, tmp_path: Path) -> None:
    big = bytes(range(256)) * (17 * 4096)  # 17 MB
    run = _start(fake, tmp_path)
    run.log({"train/loss": 1.0})
    run.log({"weights/final": RawFile(big, kind="artifact", extension=".pt")}, step=3)
    run.log({"train/loss": 0.5})
    run.finish(timeout=10.0)
    stored = _object_files(fake, run.id)
    assert len(stored) == 1 and stored[0]["file"] == big
    assert stored[0]["kind"] == "artifact" and stored[0]["key"] == "weights/final" and stored[0]["step"] == 3
    assert fake.values(run.id, "train/loss") == [1.0, 0.5]
    put = fake.object_puts[0]
    # The presigned URL is the credential: the API key never goes to object storage.
    assert "authorization" not in put and put["content-length"] == str(len(big))
    assert put["content-type"] == "application/octet-stream" and put["x-amz-checksum-sha256"]


def test_upload_object_sends_a_small_file_there_too(fake, tmp_path: Path) -> None:
    run = _start(fake, tmp_path)
    run.log({"notes": RawFile(b"tiny", kind="text", extension=".txt", content_type="text/plain", upload="object")})
    run.log({"other": RawFile(b"also tiny", kind="other")})
    run.finish(timeout=5.0)
    stored = _object_files(fake, run.id)
    assert [f["file"] for f in stored] == [b"tiny"]
    assert [f["kind"] for f in fake.runs[run.id]["files"] if f.get("storage") != "object"] == ["other"]


@pytest.mark.parametrize("server", ["501", "older-api"])
def test_without_object_storage_the_16_mb_rule_comes_back_once(fake, tmp_path: Path, caplog, monkeypatch, server) -> None:
    monkeypatch.setattr(U, "MAX_FILE_BYTES", 1000)
    if server == "501":
        fake.object_storage = False
    else:
        fake.no_object_routes = True
    caplog.set_level(logging.WARNING, logger="kaimei")
    run = _start(fake, tmp_path)
    run.log({"small": RawFile(b"s" * 10, upload="object")})
    run.log({"big": RawFile(b"b" * 5000)})
    run.log({"big2": RawFile(b"c" * 5000)})
    run.log({"train/loss": 0.25})
    run.finish(timeout=5.0)
    names = [f["name"] for f in fake.runs[run.id]["files"]]
    assert names == ["small-0.bin"]  # sent as before; the large ones wait in the journal
    assert fake.values(run.id, "train/loss") == [0.25] and fake.runs[run.id]["status"] == "finished"
    said = [r.getMessage() for r in caplog.records if "no object storage" in r.getMessage()]
    assert len(said) == 1
    assert len([r for r in caplog.records if "over 16 MB" in r.getMessage()]) == 1
    assert len(list((run.dir / "files").iterdir())) == 3


def test_a_refused_put_a_lost_connection_and_a_missing_upload_are_tried_again(fake, tmp_path: Path) -> None:
    fake.object_chaos = ["403", "drop", "500"]
    fake.incomplete = 1
    run = _start(fake, tmp_path)
    run.log({"weights": RawFile(b"w" * 2048, upload="object")})
    run.finish(timeout=10.0)
    stored = _object_files(fake, run.id)
    assert [f["file"] for f in stored] == [b"w" * 2048]  # stored once
    assert len(fake.uploads) == 2  # a new URL after the 403 only
    # 403 (a new URL), a lost connection and a 500 (waited out), a PUT whose completion found nothing, the last one.
    assert len(fake.object_puts) == 5


def test_a_file_object_storage_keeps_refusing_stays_in_the_journal(fake, tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="kaimei")
    fake.object_chaos = ["403"] * U.OBJECT_TRIES
    run = _start(fake, tmp_path)
    run.log({"weights": RawFile(b"x" * 100, upload="object")})
    run.log({"train/loss": 2.0})
    run.finish(timeout=10.0)
    assert _object_files(fake, run.id) == [] and fake.values(run.id, "train/loss") == [2.0]
    assert any("couldn't be sent to object storage" in r.getMessage() for r in caplog.records)
    assert len(fake.uploads) == U.OBJECT_TRIES


def test_an_upload_carries_on_from_upload_json_after_a_crash(fake, tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.log({"weights": RawFile(b"z" * 3000, upload="object")})
    run.finish()
    client = fake.client()
    fake.incomplete = 1  # the first completion finds nothing
    first = U.Uploader(run.dir, client, live=False)
    first.lock.acquire()
    while first.state.get("pending") is None or not first.state["pending"].get("object_tries"):
        assert first.step() != U.DONE
    state = first.state["pending"]["object"]
    assert state["put"] is False and len(fake.objects) == 1
    first.lock.release()
    # The process "crashed" here. A new one reads upload.json and PUTs to the same URL, then completes.
    second = U.Uploader(run.dir, client, live=False)
    assert second.state["pending"]["object"] == state
    second.lock.acquire()
    assert second.drain()
    second.lock.release()
    assert [f["file"] for f in _object_files(fake, run.id)] == [b"z" * 3000]
    assert len(fake.uploads) == 1 and len(fake.object_puts) == 2
    result = sync_journal(run.dir, fake.client(), progress=False)
    assert result.outcome == "up to date" and len(_object_files(fake, run.id)) == 1


BIG = bytes(range(256)) * (16 * 1024)  # 4 MB: 64 chunks, 3.2 s over the fake's slow link


@pytest.mark.parametrize("how", ["finish", "init"])
def test_finish_without_waiting_never_waits_on_a_transfer_in_progress(fake, tmp_path: Path, how) -> None:
    fake.object_gate = threading.Event()
    run = _start(fake, tmp_path)
    run.log({"weights": RawFile(BIG, upload="object")})
    assert wait_for(lambda: fake.puts_begun == 1)
    begun = time.monotonic()
    if how == "finish":
        run.finish(wait=False)
    else:
        _start(fake, tmp_path)  # the run still open is finished first, without waiting
    assert time.monotonic() - begun < 1.0
    assert not _object_files(fake, run.id)  # still on its way
    fake.object_gate.set()
    assert run._uploader is not None and run._uploader.done.wait(10.0)
    assert [f["file"] for f in _object_files(fake, run.id)] == [BIG] and len(fake.object_puts) == 1
    assert fake.runs[run.id]["status"] == "finished"


@pytest.mark.parametrize("sync", ["live", "after"])
def test_finish_with_a_timeout_stops_a_transfer_in_time_and_sync_sends_it(fake, tmp_path: Path, sync) -> None:
    """Live, the upload thread is mid-PUT when the run ends; after, finish's own drain starts the PUT. Either way the
    transfer stops at a chunk once the timeout passes, upload.json keeps the upload URL, and a later step sends it."""
    fake.object_gate = threading.Event()
    run = _start(fake, tmp_path, sync=sync)
    run.log({"weights": RawFile(BIG, upload="object")})
    run.log({"train/loss": 0.5})
    if sync == "live":
        assert wait_for(lambda: fake.puts_begun == 1)
    begun = time.monotonic()
    run.finish(timeout=0.5)
    assert time.monotonic() - begun < 2.0
    uploader = run._uploader
    assert uploader is not None
    with uploader._mutex:  # the halted step is over (it stopped at its next chunk)
        pass
    assert not _object_files(fake, run.id) and fake.runs[run.id]["status"] != "finished"
    saved = U.Uploader(run.dir, fake.client(), live=False).state["pending"]["object"]
    assert saved["put"] is False and saved["url"]
    fake.object_gate.set()
    result = sync_journal(run.dir, fake.client(), progress=False)
    assert result.outcome != "failed"
    assert [f["file"] for f in _object_files(fake, run.id)] == [BIG] and len(fake.uploads) == 1
    assert fake.values(run.id, "train/loss") == [0.5] and fake.runs[run.id]["status"] == "finished"
