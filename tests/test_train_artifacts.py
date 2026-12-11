"""Versioned artifacts (contract §14): ``run.log_artifact`` copies and hashes the files into the journal, the uploader
sends the manifest, only the files Kaimei lacks (large ones through object storage) and the commit, carrying on after
a crash; ``run.use_artifact`` downloads into the cache under the journal root, checking SHA-256s; an older API, a
missing artifact or no object storage are said once and never raise; and ``kaimei.compat.wandb``'s artifacts map
onto all of it."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest

import kaimei
from kaimei.train import artifacts as A
from kaimei.train import uploader as U

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def quick_backoff(monkeypatch):
    monkeypatch.setattr(U, "_backoff", lambda failures: 0.01 * min(failures, 5))


def _start(fake, tmp_path: Path, **options):
    return kaimei.init(project="vision", client=fake.client(), dir=tmp_path / "runs", **{**OPTIONS, **options})


def _dataset(folder: Path) -> Path:
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "images" / "a.png").write_bytes(b"\x89PNG" + b"a" * 100)
    (folder / "images" / "b.png").write_bytes(b"\x89PNG" + b"b" * 100)
    (folder / "labels.csv").write_text("file,label\na.png,1\nb.png,0\n", encoding="utf-8")
    return folder


def test_a_folder_is_logged_versioned_and_used(fake, tmp_path: Path) -> None:
    data = _dataset(tmp_path / "digits")
    run = _start(fake, tmp_path)
    logged = run.log_artifact(data, name="digits", aliases=["best"], metadata={"rows": 2})
    assert logged is not None and logged.files == 3 and logged.name == "digits"
    # A snapshot: changing the files after the call changes nothing logged.
    (data / "labels.csv").write_text("changed", encoding="utf-8")
    staged = sorted(p.name for p in (run.dir / A.ARTIFACTS_DIR).iterdir())
    assert len(staged) == 3 and all(len(name) == 64 for name in staged)
    run.log({"train/loss": 1.0})
    run.finish(timeout=10.0)
    [version] = [v for v in fake.artifact_versions.values()]
    assert version["status"] == "ready" and version["version"] == 0 and version["run"] == run.id
    assert version["aliases"] == ["latest", "best"] and version["metadata"] == {"rows": 2}
    assert [e["path"] for e in version["manifest"]] == ["images/a.png", "images/b.png", "labels.csv"]
    assert version["digest"] == logged.digest
    assert sorted(fake.blob_posts) == sorted(e["sha256"] for e in version["manifest"])
    assert fake.values(run.id, "train/loss") == [1.0]

    # Logged again unchanged (from the snapshot's content): no new version, no file sent again.
    (data / "labels.csv").write_text("file,label\na.png,1\nb.png,0\n", encoding="utf-8")
    again = _start(fake, tmp_path)
    again.log_artifact(data, name="digits", type="dataset")
    path = again.use_artifact("digits:best")
    again.finish(timeout=10.0)
    assert len([v for v in fake.artifact_versions.values() if v["status"] == "ready"]) == 1
    assert len(fake.blob_posts) == 3
    assert path is not None and path.parent.parent.name == ".artifacts" and path.name == "v0"
    assert (path / "labels.csv").read_text(encoding="utf-8") == "file,label\na.png,1\nb.png,0\n"
    assert (path / "images" / "a.png").read_bytes() == b"\x89PNG" + b"a" * 100
    assert fake.artifact_uses == [(again.id, version["id"])]


def test_file_types_come_from_pythons_own_table_on_every_computer(fake, tmp_path: Path, monkeypatch) -> None:
    # Windows' registry told mimetypes.guess_type that a .csv is application/vnd.ms-excel (Excel's), and the
    # artifact's file list said so. The table the client reads is Python's own, whatever the computer registered.
    import mimetypes

    monkeypatch.setitem(mimetypes.types_map, ".csv", "application/vnd.ms-excel")
    monkeypatch.setattr(mimetypes, "guess_type", lambda *args, **kwargs: ("application/vnd.ms-excel", None))
    run = _start(fake, tmp_path)
    run.log_artifact(_dataset(tmp_path / "digits"), name="digits")
    run.finish(timeout=10.0)
    [version] = list(fake.artifact_versions.values())
    types = {e["path"]: e["content_type"] for e in version["manifest"]}
    assert types == {"images/a.png": "image/png", "images/b.png": "image/png", "labels.csv": "text/csv"}


def test_only_missing_files_are_sent_and_a_new_version_moves_latest(fake, tmp_path: Path) -> None:
    data = _dataset(tmp_path / "set")
    run = _start(fake, tmp_path)
    run.log_artifact(data, name="set")
    (data / "extra.txt").write_text("more", encoding="utf-8")
    run.log_artifact(data, name="set", aliases=["candidate"])
    run.finish(timeout=10.0)
    ready = sorted((v for v in fake.artifact_versions.values() if v["status"] == "ready"), key=lambda v: v["version"])
    assert [v["version"] for v in ready] == [0, 1]
    assert ready[0]["aliases"] == [] and ready[1]["aliases"] == ["latest", "candidate"]
    assert len(fake.blob_posts) == 4  # three, then only the new one


def test_large_files_go_to_object_storage_and_come_back_verified(fake, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(A, "SENT_BYTES", 1000)
    weights = tmp_path / "model.bin"
    weights.write_bytes(bytes(range(256)) * 20)
    run = _start(fake, tmp_path)
    run.log_artifact(weights, name="model", type="model")
    run.finish(timeout=10.0)
    [version] = list(fake.artifact_versions.values())
    assert version["status"] == "ready" and fake.blob_posts == []
    assert len(fake.object_puts) == 1 and "authorization" not in fake.object_puts[0]
    reader = _start(fake, tmp_path)
    path = reader.use_artifact("vision/model:latest")
    reader.finish(timeout=10.0)
    assert path is not None and (path / "model.bin").read_bytes() == weights.read_bytes()
    # The presigned URL is the credential: the download never carried the API key there.
    assert fake.object_gets and all("authorization" not in headers for headers in fake.object_gets)
    # A copy already there and whole is used as it is.
    gets = len(fake.object_gets)
    third = _start(fake, tmp_path)
    assert third.use_artifact("model") == path
    third.finish(timeout=10.0)
    assert len(fake.object_gets) == gets


def test_a_wrong_download_is_refused_and_never_raises(fake, tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="kaimei")
    data = tmp_path / "one.txt"
    data.write_text("right", encoding="utf-8")
    run = _start(fake, tmp_path)
    run.log_artifact(data, name="one")
    run.finish(timeout=10.0)
    sha = hashlib.sha256(b"right").hexdigest()
    fake.blobs[sha] = b"wrong"  # the server now hands out other bytes
    reader = _start(fake, tmp_path)
    assert reader.use_artifact("one") is None
    assert reader.use_artifact("missing:v3") is None
    reader.finish(timeout=10.0)
    messages = [r.getMessage() for r in caplog.records]
    assert any("couldn't download artifact one" in m and "SHA-256" in m for m in messages)
    assert any("can't use artifact missing:v3" in m for m in messages)
    assert not list((tmp_path / "runs" / ".artifacts").rglob("one.txt"))


@pytest.mark.parametrize("server", ["older-api", "no-object-storage"])
def test_an_api_that_cant_take_it_is_said_once_and_training_goes_on(fake, tmp_path: Path, caplog, monkeypatch, server) -> None:
    caplog.set_level(logging.WARNING, logger="kaimei")
    if server == "older-api":
        fake.no_artifact_routes = True
    else:
        fake.object_storage = False
        monkeypatch.setattr(A, "SENT_BYTES", 10)
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 100)
    run = _start(fake, tmp_path)
    for _ in range(2):
        run.log_artifact(big, name="big")
    run.log({"train/loss": 0.5})
    assert run.use_artifact("big") is None
    run.finish(timeout=10.0)
    assert fake.values(run.id, "train/loss") == [0.5] and fake.runs[run.id]["status"] == "finished"
    assert not [v for v in fake.artifact_versions.values() if v["status"] == "ready"]
    messages = [r.getMessage() for r in caplog.records]
    if server == "older-api":
        assert sum("keeps its artifacts in its journal" in m for m in messages) == 1
    else:
        assert sum("only with object storage" in m for m in messages) == 1
    assert len(list((run.dir / A.ARTIFACTS_DIR).iterdir())) == 1  # the file stays in the journal


def test_an_offline_run_sends_its_artifacts_with_sync(fake, tmp_path: Path) -> None:
    from kaimei.train.sync import sync_journal

    data = _dataset(tmp_path / "offline")
    run = kaimei.init(project="vision", dir=tmp_path / "runs", sync="offline", **OPTIONS)
    run.log_artifact(data, name="offline-set")
    assert run.use_artifact("offline-set") is None  # nothing to look it up with offline
    run.finish()
    fake.chaos = ["500", "drop-before"]
    fake.chaos_path = "/v1/artifacts/blobs"
    result = sync_journal(run.dir, fake.client(), progress=False)
    assert result.outcome != "failed"
    [version] = list(fake.artifact_versions.values())
    assert version["status"] == "ready" and len(set(fake.blob_posts)) == 3


def test_the_crash_resume_carries_on_from_upload_json(fake, tmp_path: Path) -> None:
    data = _dataset(tmp_path / "resume")
    run = kaimei.init(project="vision", dir=tmp_path / "runs", sync="offline", **OPTIONS)
    run.log_artifact(data, name="resume")
    run.finish()
    client = fake.client()
    fake.chaos = ["500"]  # the first file sent fails: the process "crashes" with the version pending
    fake.chaos_path = "/v1/artifacts/blobs"
    first = U.Uploader(run.dir, client, live=False)
    first.lock.acquire()
    while not (first.state.get("pending") or {}).get("artifact", {}).get("version"):
        assert first.step() != U.DONE
    first.lock.release()
    second = U.Uploader(run.dir, client, live=False)
    second.lock.acquire()
    assert second.drain()
    second.lock.release()
    assert len([v for v in fake.artifact_versions.values()]) == 1  # one manifest, carried on


def test_each_step_sends_one_file_of_an_artifact(fake, tmp_path: Path) -> None:
    data = _dataset(tmp_path / "steps")
    run = kaimei.init(project="vision", dir=tmp_path / "runs", sync="offline", **OPTIONS)
    run.log_artifact(data, name="steps")
    run.finish()
    uploader = U.Uploader(run.dir, fake.client(), live=False)
    uploader.lock.acquire()
    sent = []
    for _ in range(50):
        before = len(fake.blob_posts)
        result = uploader.step()
        sent.append(len(fake.blob_posts) - before)
        if result in (U.DONE, U.IDLE):
            break
    uploader.lock.release()
    assert max(sent) == 1 and sum(sent) == 3  # one file a step, never the whole artifact at once
    [version] = list(fake.artifact_versions.values())
    assert version["status"] == "ready"


ESCAPES = ["D:evil.bat", "sub/D:evil.bat", "a:stream", "../evil.bat", "sub/../../evil.bat", "/evil.bat", "C:/evil.bat",
           "\\\\host\\share\\evil.bat", "sub\\..\\..\\evil.bat", "./evil.bat", "sub//evil.bat", "", "nul\x00.bat"]


@pytest.mark.parametrize("path", ESCAPES)
def test_a_manifest_path_that_could_land_outside_the_folder_has_no_target(tmp_path: Path, path: str) -> None:
    assert A._target(tmp_path / "dest", path) is None
    assert A._target(tmp_path / "dest", "sub/ok.txt") == tmp_path / "dest" / "sub" / "ok.txt"


def test_a_link_out_of_the_folder_has_no_target(tmp_path: Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    try:
        (dest / "out").symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks here")
    assert A._target(dest, "out/evil.bat") is None


@pytest.mark.parametrize("bad,name", [("{drive}evil.bat", "esc-drive"), ("sub/{drive}evil.bat", "esc-sub"), ("../evil.bat", "esc-up")])
def test_a_manifest_path_outside_the_cache_fails_use_artifact_and_writes_nothing(
    fake, tmp_path: Path, caplog, monkeypatch, bad: str, name: str
) -> None:
    caplog.set_level(logging.WARNING, logger="kaimei")
    # A drive-relative path ("C:evil.bat") lands in that drive's current folder: here, one the test can look in.
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    bad = bad.format(drive=tmp_path.drive or "C:")
    data = tmp_path / "one.txt"
    data.write_text("payload", encoding="utf-8")
    run = _start(fake, tmp_path)
    run.log_artifact(data, name=name)
    run.finish(timeout=10.0)
    [version] = list(fake.artifact_versions.values())
    entry = version["manifest"][0]
    # A server (or anyone between) handing out a manifest with a fine file and one that would land elsewhere.
    version["manifest"] = [dict(entry, path="fine.txt"), dict(entry, path=bad)]
    reader = _start(fake, tmp_path)
    assert reader.use_artifact(name) is None
    reader.finish(timeout=10.0)
    messages = [r.getMessage() for r in caplog.records]
    assert any(f"couldn't download artifact {name}" in m and "not a path inside" in m for m in messages)
    assert not list(tmp_path.rglob("*evil.bat")) and not list(cwd.iterdir())
    assert not list((tmp_path / "runs" / ".artifacts").rglob("fine.txt"))  # nothing of it was written


def test_wandb_artifacts(fake, tmp_path: Path) -> None:
    import kaimei.compat.wandb as wandb

    wandb._reset()
    try:
        wandb.configure(client=fake.client(max_retries=0), dir=str(tmp_path / "runs"), **OPTIONS)
        data = _dataset(tmp_path / "wb")
        weights = tmp_path / "model.pt"
        weights.write_bytes(b"weights")
        run = wandb.init(project="vision")
        artifact = wandb.Artifact("mnist", type="dataset", metadata={"source": "test"})
        artifact.add_dir(str(data), name="data")
        artifact.add_file(str(weights))
        artifact.add_reference("s3://bucket/raw.tar", name="raw")
        logged = run.log_artifact(artifact, aliases=["v-best"])
        assert logged is artifact and artifact.digest
        wandb.finish()
        [version] = list(fake.artifact_versions.values())
        paths = [e["path"] for e in version["manifest"]]
        assert paths == ["data/images/a.png", "data/images/b.png", "data/labels.csv", "model.pt", "raw"]
        assert {"path": "raw", "ref": "s3://bucket/raw.tar"} in version["manifest"]
        assert version["aliases"] == ["latest", "v-best"] and version["metadata"] == {"source": "test"}

        reader = wandb.init(project="vision")
        used = reader.use_artifact("mnist:v-best")
        assert used.version == "v0" and used.name == "mnist:v0"
        root = used.download(root=str(tmp_path / "here"))
        assert Path(root, "model.pt").read_bytes() == b"weights"
        assert Path(root, "data", "labels.csv").is_file() and not Path(root, "raw").exists()
        assert Path(used.download()).name == "v0"
        wandb.finish()
        assert len(fake.artifact_uses) == 1
    finally:
        wandb._reset()
