"""The ``kaimei`` command: login, sync, runs ls, export, gc and tensorboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kaimei
from _train_fake import serve
from kaimei import Kaimei
from kaimei.train import cli

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


def _offline_run(root: Path, points: int = 1500, **options):
    run = kaimei.init(dir=root, sync="offline", **{**QUIET, **options})
    for i in range(points):
        run.log({"train/loss": 1.0 / (i + 1)})
    run.event("note", text="hello")
    run.finish()
    return run


@pytest.fixture
def api(fake, monkeypatch):
    monkeypatch.setattr(cli, "_client", lambda args: fake.client())
    return fake


def test_login_stores_a_key_the_client_then_uses(fake, monkeypatch, capsys) -> None:
    server, url = serve(fake)
    try:
        monkeypatch.delenv("KAIMEI_API_KEY", raising=False)
        monkeypatch.delenv("KAIMEI_BASE_URL", raising=False)
        assert cli.main(["login", "--key", "km_wrong", "--base-url", url]) == 1
        assert "refused this key" in capsys.readouterr().out
        assert Kaimei()._transport.api_key is None
        assert cli.main(["login", "--key", "km_test_fake", "--base-url", url]) == 0
        client = Kaimei()
        assert client._transport.api_key == "km_test_fake" and client.base_url == url
        assert Kaimei(api_key="explicit")._transport.api_key == "explicit"
        monkeypatch.setenv("KAIMEI_API_KEY", "from-env")
        assert Kaimei()._transport.api_key == "from-env"
    finally:
        server.stop()


def test_login_without_checking(monkeypatch, capsys) -> None:
    monkeypatch.delenv("KAIMEI_API_KEY", raising=False)
    assert cli.main(["login", "--key", "km_live_abc", "--no-verify"]) == 0
    from kaimei import _credentials

    assert _credentials.stored() == {"api_key": "km_live_abc"}


def test_sync_uploads_offline_runs_once(api, tmp_path: Path, capsys) -> None:
    first = _offline_run(tmp_path)
    second = _offline_run(tmp_path, points=10)
    assert cli.main(["sync", "--dir", str(tmp_path), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert f"{first.id}: uploaded (1,500 points)" in out and f"{second.id}: uploaded (10 points)" in out
    assert len(api.values(first.id, "train/loss")) == 1500 and api.runs[first.id]["status"] == "finished"
    assert cli.main(["sync", "--dir", str(tmp_path), "--quiet", first.id]) == 0
    assert f"{first.id}: up to date" in capsys.readouterr().out
    assert len(api.values(first.id, "train/loss")) == 1500


def test_sync_says_when_there_is_nothing_or_no_key(tmp_path: Path, capsys, monkeypatch) -> None:
    assert cli.main(["sync", "--dir", str(tmp_path)]) == 0
    assert "No run journals" in capsys.readouterr().out
    _offline_run(tmp_path, points=3)
    monkeypatch.delenv("KAIMEI_API_KEY", raising=False)
    assert cli.main(["sync", "--dir", str(tmp_path)]) == 1
    assert "No API key" in capsys.readouterr().out
    assert cli.main(["sync", "--dir", str(tmp_path), "run_nothere00"]) == 1


def test_runs_ls_from_kaimei_and_local(api, tmp_path: Path, capsys) -> None:
    run = _offline_run(tmp_path, points=20, name="baseline")
    assert cli.main(["runs", "ls", "--local", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert run.id in out and "baseline" in out and "finished" in out and "offline" in out
    assert cli.main(["sync", "--dir", str(tmp_path), "--quiet"]) == 0
    capsys.readouterr()
    assert cli.main(["runs", "ls", "--local", "--dir", str(tmp_path)]) == 0
    assert " all " in capsys.readouterr().out
    assert cli.main(["runs", "ls"]) == 0
    out = capsys.readouterr().out
    assert run.id in out and "train/loss=" in out


def test_export_a_local_journal(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    run = _offline_run(tmp_path / "journals", points=30, config={"lr": 0.1})
    out = tmp_path / "out"
    assert cli.main(["export", run.id, "--dir", str(tmp_path / "journals"), "--out", str(out / "jsonl")]) == 0
    rows = [json.loads(line) for line in (out / "jsonl" / "series.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and rows[0]["key"] == "train/loss" and rows[0]["step"] == 0
    meta = json.loads((out / "jsonl" / "run.json").read_text())
    assert meta["config"] == {"lr": 0.1} and meta["status"] == "finished"
    assert json.loads((out / "jsonl" / "events.jsonl").read_text().splitlines()[0])["kind"] == "note"
    assert cli.main(["export", str(run.dir), "--format", "csv", "--out", str(out / "csv")]) == 0
    assert (out / "csv" / "series" / "train_loss.csv").read_text().splitlines()[0] == "step,time,value"
    assert cli.main(["export", run.id, "--dir", str(tmp_path / "journals"), "--format", "parquet", "--out", str(out / "pq")]) == 0
    import pyarrow.parquet as pq

    table = pq.read_table(out / "pq" / "series.parquet")
    assert table.num_rows == 30 and table.column_names == ["key", "step", "time", "value"]


def test_export_from_kaimei(api, tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    run = _offline_run(tmp_path / "journals", points=12)
    assert cli.main(["sync", "--dir", str(tmp_path / "journals"), "--quiet"]) == 0
    out = tmp_path / "out"
    assert cli.main(["export", run.id, "--remote", "--format", "zip", "--out", str(out / "run.zip")]) == 0
    assert (out / "run.zip").read_bytes()[:2] == b"PK"
    assert cli.main(["export", run.id, "--remote", "--format", "jsonl", "--out", str(out / "jsonl")]) == 0
    rows = [json.loads(line) for line in (out / "jsonl" / "series.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and rows[0]["key"] == "train_loss"
    assert cli.main(["export", run.id, "--remote", "--format", "csv", "--out", str(out / "csv")]) == 0
    assert (out / "csv" / "series" / "train_loss.csv").exists()
    assert cli.main(["export", run.id, "--remote", "--format", "parquet", "--out", str(out / "pq")]) == 0
    import pyarrow.parquet as pq

    assert pq.read_table(out / "pq" / "series.parquet").num_rows == 12


def test_gc_deletes_only_what_kaimei_holds(api, tmp_path: Path, capsys) -> None:
    uploaded = _offline_run(tmp_path, points=5)
    assert cli.main(["sync", "--dir", str(tmp_path), "--quiet"]) == 0
    kept = _offline_run(tmp_path, points=5)
    capsys.readouterr()
    assert cli.main(["gc", "--dir", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would delete" in out and uploaded.id in out and kept.id not in out
    assert uploaded.dir.exists()
    assert cli.main(["gc", "--dir", str(tmp_path)]) == 0
    assert not uploaded.dir.exists() and kept.dir.exists()
    assert cli.main(["gc", "--dir", str(tmp_path), "--older-than", "30"]) == 0
    assert kept.dir.exists()


def test_tensorboard_command(tmp_path: Path, capsys) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("tensorboard")  # PyTorch's SummaryWriter needs it
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(tmp_path / "logs" / "exp"))
    for step in range(3):
        writer.add_scalar("loss", 1.0 / (step + 1), step)
    writer.close()
    assert cli.main(["tensorboard", str(tmp_path / "logs"), "--sync", "offline", "--dir", str(tmp_path / "journals")]) == 0
    from kaimei.train.journal import find_journals

    journals = find_journals(tmp_path / "journals")
    assert len(journals) == 1
    from kaimei.train.export import read_journals

    data = read_journals(journals)
    assert [row["step"] for row in data["series"]] == [0, 1, 2] and data["run"]["name"] == "logs/exp"


def test_no_command_prints_help(capsys) -> None:
    assert cli.main([]) == 2
    assert "kaimei" in capsys.readouterr().out
