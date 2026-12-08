"""Importers: CSV and JSON Lines in the documented layout, TensorBoard event files written by a real writer, an
``mlruns`` folder written by MLflow (and one by hand), an MLflow server's REST API (recorded answers, with a rate
limit), W&B through a stand-in ``wandb.Api``, Neptune exports in both layouts, and Comet, ClearML and Aim through
stand-ins for their SDKs. Runs keep their original times, resume where they stopped, and are copied once."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

import httpx
import pytest

from _train_fake import serve
from kaimei.train import cli
from kaimei.train.export import read_journals
from kaimei.train.importers import (
    Importer,
    Pace,
    Point,
    SourceRun,
    epoch_ms,
    import_runs,
    importer_for,
    run_id_for,
)
from kaimei.train.importers.files import FilesImporter
from kaimei.train.importers.mlflow import MlflowImporter, read_meta

T0 = 1_733_400_000_000  # 2024-12-05T12:00:00Z in epoch milliseconds


def _offline(importer: Importer, tmp_path: Path, **options: Any):
    results = import_runs(importer, dir=tmp_path / "journals", offline=True, progress=False, **options)
    runs = {}
    for result in results:
        directory = tmp_path / "journals" / result.run_id
        if directory.is_dir():
            data = read_journals([directory])
            series: Dict[str, List[Any]] = {}
            for row in data["series"]:
                series.setdefault(row["key"], []).append((row["step"], row["value"], row["time"]))
            data["by_key"] = series
            runs[result.source_id] = data
    return results, runs


# --- CSV and JSON Lines --------------------------------------------------------------------------------------------


def test_a_wide_csv_file_is_one_run_with_its_own_times(tmp_path: Path) -> None:
    path = tmp_path / "baseline.csv"
    path.write_text("step,timestamp,train/loss,val/acc,note\n0,1733400000,1.0,0.5,a\n1,1733400001.5,0.5,,b\n2,1733400003,0.25,0.75,c\n", encoding="utf-8")
    results, runs = _offline(FilesImporter(str(path)), tmp_path)
    assert [r.outcome.split(" (")[0] for r in results] == [f"written to {tmp_path / 'journals' / results[0].run_id}"]
    run = runs["baseline"]
    assert run["by_key"]["train/loss"] == [(0, 1.0, T0), (1, 0.5, T0 + 1500), (2, 0.25, T0 + 3000)]
    assert run["by_key"]["val/acc"] == [(0, 0.5, T0), (2, 0.75, T0 + 3000)]
    assert "note" not in run["by_key"]
    assert run["run"]["source"] == "import" and run["run"]["name"] == "baseline" and run["run"]["sync"] == "after"
    assert run["run"]["started_at"].startswith("2024-12-05T12:00:00") and run["run"]["status"] == "finished"
    assert run["run"]["ended_at"].startswith("2024-12-05T12:00:03")


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / "runs.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "a1", "name": "first", "project": "credit", "tags": ["x", "y"], "status": "finished",
                 "started_at": "2024-12-05T12:00:00Z", "ended_at": "2024-12-05T13:00:00Z", "config": {"lr": 0.1}, "summary": {"best": 0.9}},
                {"id": "b2", "name": "second", "status": "failed", "config.depth": "4", "started_at": T0},
            ]
        ),
        encoding="utf-8",
    )
    (folder / "metrics.csv").write_text("run,key,step,value,time\na1,loss,0,2.0,1733400000000\na1,loss,1,1.0,1733400060000\nb2,loss,0,3.0,\n", encoding="utf-8")
    (folder / "b2.jsonl").write_text('{"_step": 5, "train": {"acc": 0.5}}\n{"_step": 6, "train": {"acc": 0.6}}\n', encoding="utf-8")
    (folder / "events.jsonl").write_text('{"run": "a1", "kind": "epoch", "step": 1, "time": 1733400060000, "payload": {"epoch": 1}}\n', encoding="utf-8")
    return folder


def test_a_folder_of_runs(tmp_path: Path) -> None:
    results, runs = _offline(FilesImporter(str(_folder(tmp_path))), tmp_path)
    assert sorted(r.source_id for r in results) == ["a1", "b2"]
    first, second = runs["a1"], runs["b2"]
    assert first["run"]["name"] == "first" and first["run"]["project"] == "credit" and first["run"]["tags"] == ["x", "y"]
    assert first["run"]["config"] == {"lr": 0.1} and first["run"]["summary"]["best"] == 0.9
    assert first["by_key"]["loss"] == [(0, 2.0, T0), (1, 1.0, T0 + 60_000)]
    assert [e["kind"] for e in first["events"]] == ["epoch"]
    assert first["run"]["ended_at"].startswith("2024-12-05T13:00:00")
    assert second["run"]["status"] == "failed" and second["run"]["config"] == {"depth": "4"}  # JSON keeps its types
    assert second["by_key"]["loss"] == [(0, 3.0, T0)]  # no time of its own: the run's start
    assert second["by_key"]["train/acc"] == [(5, 0.5, T0), (6, 0.6, T0)]


def test_import_uploads_once_and_a_second_import_skips(fake, tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    client = fake.client(max_retries=0)
    results = import_runs(FilesImporter(str(folder)), client=client, dir=tmp_path / "j", progress=False)
    assert [r.outcome for r in results] == ["imported", "imported"]
    stored = fake.runs[run_id_for("csv", FilesImporter(str(folder)).scope, "a1")]
    create = stored["create"]
    assert create["source"] == "import" and create["imported_from"] == {"tool": "csv", "id": "a1"}
    assert create["started_at"].startswith("2024-12-05T12:00:00") and stored["finish"]["ended_at"].startswith("2024-12-05T13:00:00")
    assert fake.values(stored["id"], "loss") == [2.0, 1.0] and stored["status"] == "finished"
    assert [t for _s, t, _v in stored["scalars"]["loss"]] == [T0, T0 + 60_000]
    again = import_runs(FilesImporter(str(folder)), client=client, dir=tmp_path / "j", progress=False)
    assert [r.outcome for r in again] == ["already imported", "already imported"]
    # The state file gone (another machine): Kaimei already has the runs, so they are still not copied twice.
    shutil.rmtree(tmp_path / "j")
    elsewhere = import_runs(FilesImporter(str(folder)), client=client, dir=tmp_path / "j", progress=False)
    assert [r.outcome for r in elsewhere] == ["already in Kaimei", "already in Kaimei"]
    assert fake.values(stored["id"], "loss") == [2.0, 1.0] and stored["creates"] == 1


class _Flaky(Importer):
    """Two runs; the second fails halfway through its history the first time it is read."""

    tool = "csv"

    def __init__(self, scope: str, broken: bool) -> None:
        super().__init__(scope)
        self.broken = broken
        self.reads: List[str] = []

    def runs(self) -> Iterator[SourceRun]:
        for name in ("one", "two"):
            yield SourceRun(tool=self.tool, id=name, name=name, started_at=T0, items=lambda name=name: self._points(name))

    def _points(self, name: str) -> Iterator[Point]:
        self.reads.append(name)
        for step in range(2500):
            if self.broken and name == "two" and step == 1200:
                raise ConnectionError("the source went away")
            yield Point("loss", step, 1.0 / (step + 1), T0 + step)


def test_an_interrupted_import_resumes_without_reading_or_sending_twice(fake, tmp_path: Path) -> None:
    client = fake.client(max_retries=0)
    first = import_runs(_Flaky("scope", broken=True), client=client, dir=tmp_path, progress=False)
    assert first[0].outcome == "imported" and first[1].outcome.startswith("failed: ConnectionError")
    # Read offline first (the journal written, not sent), then sent: the source isn't read again.
    retry = _Flaky("scope", broken=False)
    offline = import_runs(retry, dir=tmp_path, offline=True, progress=False)
    assert [r.outcome.split(" ")[0] for r in offline] == ["already", "written"]
    later = _Flaky("scope", broken=False)
    done = import_runs(later, client=client, dir=tmp_path, progress=False)
    assert [r.outcome for r in done] == ["already imported", "imported"] and later.reads == []
    for name in ("one", "two"):
        stored = fake.runs[run_id_for("csv", "scope", name)]
        assert fake.steps(stored["id"], "loss") == list(range(2500))


# --- TensorBoard ------------------------------------------------------------------------------------------------------


def test_tensorboard_event_files_with_their_wall_times(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    torch = pytest.importorskip("torch")
    from torch.utils.tensorboard import SummaryWriter

    logdir = tmp_path / "runs"
    for name in ("a", "b"):
        writer = SummaryWriter(str(logdir / name))
        for step in range(4):
            writer.add_scalar("train/loss", 1.0 / (step + 1), step, walltime=1733400000 + step)
        writer.add_histogram("weights", torch.arange(100.0), 3, walltime=1733400003)
        writer.add_text("notes", "hello", 3, walltime=1733400003)
        writer.add_hparams({"lr": 0.1, "layers": 2}, {"hparam/acc": 0.9}, run_name=".")
        writer.close()
    results, runs = _offline(importer_for("tensorboard", str(logdir)), tmp_path)
    assert sorted(r.source_id for r in results) == ["a", "b"]
    run = runs["a"]
    assert run["by_key"]["train/loss"] == [(s, pytest.approx(1.0 / (s + 1)), T0 + 1000 * s) for s in range(4)]
    assert run["run"]["name"] == "runs/a" and run["run"]["project"] == "runs" and run["run"]["started_at"].startswith("2024-12-05T12:00:00")
    assert len(run["distributions"]) == 1 and run["distributions"][0]["quantiles"][0] == 0.0
    assert [f["kind"] for f in run["files"]] == ["text"]
    assert run["run"]["config"] == {"lr": 0.1, "layers": 2}  # TensorBoard's hyperparameters


def test_tensorboard_add_hparams_folder_belongs_to_its_run(tmp_path: Path) -> None:
    """SummaryWriter.add_hparams without run_name writes into a new folder named by the time inside the run's own.
    Found end to end: each became a second run of one point, and the real run had no config."""
    pytest.importorskip("tensorboard")
    pytest.importorskip("torch")
    from torch.utils.tensorboard import SummaryWriter

    from kaimei.train.importers.tensorboard import event_dirs

    logdir = tmp_path / "runs"
    for name, lr in (("a", 0.1), ("b", 0.01)):
        writer = SummaryWriter(str(logdir / name))
        for step in range(3):
            writer.add_scalar("train/loss", 1.0 / (step + 1), step, walltime=1733400000 + step)
        writer.add_hparams({"lr": lr, "layers": 2}, {"hparam/acc": 0.9})
        writer.close()
    assert len(event_dirs(logdir)) == 4  # each run's folder and its add_hparams folder
    results, runs = _offline(importer_for("tensorboard", str(logdir)), tmp_path)
    assert sorted(r.source_id for r in results) == ["a", "b"]
    run = runs["a"]
    assert run["run"]["config"] == {"lr": 0.1, "layers": 2}
    assert run["run"]["summary"]["hparam/acc"] == pytest.approx(0.9)
    assert "hparam/acc" not in run["by_key"] and len(run["by_key"]["train/loss"]) == 3


# --- MLflow --------------------------------------------------------------------------------------------------------------


def test_an_mlruns_folder_written_by_mlflow(tmp_path: Path, monkeypatch: Any) -> None:
    mlflow = pytest.importorskip("mlflow")
    # MLflow 3.18 and later write a ./mlruns folder (what older setups have, and what kaimei import reads) only when
    # asked to.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    store = tmp_path / "mlruns"
    mlflow.set_tracking_uri(store.as_uri())
    mlflow.set_experiment("churn")
    with mlflow.start_run(run_name="parent") as parent:
        mlflow.log_params({"lr": 0.1, "layers": 3, "optimizer": "adam"})
        mlflow.set_tag("team", "risk")
        for step in range(5):
            mlflow.log_metric("train/loss", 1.0 / (step + 1), step=step)
        mlflow.log_text("hello", "notes/readme.txt")
        with mlflow.start_run(run_name="child", nested=True):
            mlflow.log_metric("val_auc", 0.8, step=0)
    with mlflow.start_run(run_name="gone") as gone:
        mlflow.log_metric("x", 1.0)
    mlflow.delete_run(gone.info.run_id)
    mlflow.set_tracking_uri("")
    results, runs = _offline(importer_for("mlflow", str(store)), tmp_path)
    assert sorted(runs[r.source_id]["run"]["name"] for r in results) == ["child", "parent"]
    run = runs[parent.info.run_id]
    assert run["run"]["project"] == "churn" and run["run"]["config"] == {"lr": 0.1, "layers": 3, "optimizer": "adam"}
    assert "team=risk" in run["run"]["tags"] and run["run"]["status"] == "finished"
    assert [(s, v) for s, v, _t in run["by_key"]["train/loss"]] == [(s, pytest.approx(1.0 / (s + 1))) for s in range(5)]
    assert all(t >= parent.info.start_time for _s, _v, t in run["by_key"]["train/loss"])
    assert run["run"]["started_at"] and epoch_ms(run["run"]["started_at"]) == parent.info.start_time
    assert {f["name"] for f in run["files"]} == {"notes/readme.txt", "mlflow-artifacts.json"}
    child = next(runs[r.source_id] for r in results if runs[r.source_id]["run"]["name"] == "child")
    assert child["run"]["parent_run_id"] == run_id_for("mlflow", importer_for("mlflow", str(store)).scope, parent.info.run_id)


def test_an_mlruns_folder_by_hand(tmp_path: Path) -> None:
    run_dir = tmp_path / "mlruns" / "7" / "abc123"
    (run_dir / "metrics" / "val").mkdir(parents=True)
    (run_dir / "params").mkdir()
    (run_dir / "tags").mkdir()
    (tmp_path / "mlruns" / "7" / "meta.yaml").write_text("artifact_location: file:///x\nexperiment_id: '7'\nlifecycle_stage: active\nname: 'old, quoted'\n", encoding="utf-8")
    (run_dir / "meta.yaml").write_text(
        "artifact_uri: file:///nowhere\nend_time: 1733400100000\nexperiment_id: '7'\nlifecycle_stage: active\nrun_id: abc123\n"
        "run_name: legacy\nstart_time: 1733400000000\nstatus: 4\nuser_id: sam\n",
        encoding="utf-8",
    )
    (run_dir / "metrics" / "val" / "loss").write_text("1733400000000 0.5 0\n1733400050000 0.25 1\n", encoding="utf-8")
    (run_dir / "metrics" / "old").write_text("1733400000000 3\n1733400001000 2\n", encoding="utf-8")
    (run_dir / "params" / "depth").write_text("4", encoding="utf-8")
    (run_dir / "tags" / "mlflow.note.content").write_text("a note", encoding="utf-8")
    (run_dir / "tags" / "mlflow.user").write_text("sam", encoding="utf-8")
    assert read_meta(tmp_path / "mlruns" / "7" / "meta.yaml")["name"] == "old, quoted"
    results, runs = _offline(MlflowImporter(str(tmp_path / "mlruns")), tmp_path)
    run = runs["abc123"]
    assert run["run"]["status"] == "failed" and run["run"]["notes"] == "a note" and run["run"]["project"] == "old, quoted"
    assert run["by_key"]["val/loss"] == [(0, 0.5, T0), (1, 0.25, T0 + 50_000)]
    assert run["by_key"]["old"] == [(0, 3.0, T0), (1, 2.0, T0 + 1000)]
    assert run["run"]["ended_at"].startswith("2024-12-05T12:01:40") and run["run"]["config"] == {"depth": 4}


class _MlflowServer:
    """Recorded MLflow REST answers, paged, with one 429 on the first history call."""

    def __init__(self) -> None:
        self.calls: List[str] = []
        self.limited = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append(path)
        assert request.headers.get("authorization") == "Bearer mlflow-token"
        if path.endswith("/experiments/search"):
            return httpx.Response(200, json={"experiments": [{"experiment_id": "1", "name": "remote-exp", "lifecycle_stage": "active"}]})
        if path.endswith("/runs/search"):
            body = json.loads(request.content)
            run = lambda i, status: {  # noqa: E731
                "info": {"run_id": f"r{i}", "run_name": f"run-{i}", "status": status, "start_time": T0, "end_time": T0 + 9000},
                "data": {"metrics": [{"key": "loss", "value": 0.1, "timestamp": T0, "step": 3}], "params": [{"key": "lr", "value": "0.01"}], "tags": [{"key": "mlflow.parentRunId", "value": "r0"}] if i else []},
            }
            if body.get("page_token") == "p2":
                return httpx.Response(200, json={"runs": [run(1, "FINISHED"), run(2, "RUNNING")]})
            return httpx.Response(200, json={"runs": [run(0, "FINISHED")], "next_page_token": "p2"})
        if path.endswith("/metrics/get-history"):
            if not self.limited:
                self.limited = True
                return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error_code": "REQUEST_LIMIT_EXCEEDED"})
            token = request.url.params.get("page_token")
            if token is None:
                return httpx.Response(200, json={"metrics": [{"key": "loss", "value": 1.0, "timestamp": T0, "step": 0}], "next_page_token": "h2"})
            return httpx.Response(200, json={"metrics": [{"key": "loss", "value": 0.5, "timestamp": T0 + 1000, "step": 1}]})
        if path.endswith("/artifacts/list"):
            if request.url.params.get("path") == "model":
                return httpx.Response(200, json={"files": [{"path": "model/model.pkl", "is_dir": False, "file_size": 1234}]})
            return httpx.Response(200, json={"root_uri": "s3://bucket", "files": [{"path": "model", "is_dir": True}]})
        return httpx.Response(404, json={"error_code": "ENDPOINT_NOT_FOUND"})


def test_an_mlflow_server_through_its_rest_api(tmp_path: Path) -> None:
    server = _MlflowServer()
    http = httpx.Client(base_url="https://mlflow.example.com", transport=httpx.MockTransport(server), headers={"Authorization": "Bearer mlflow-token"})
    importer = MlflowImporter("https://mlflow.example.com", client=http, token="mlflow-token")
    slept: List[float] = []
    importer.pace = Pace(rate=None, sleep=slept.append)
    results, runs = _offline(importer, tmp_path)
    assert [r.outcome.split(" ")[0] for r in results] == ["written", "written", "skipped:"]
    assert "still running" in results[2].outcome
    run = runs["r0"]
    assert run["by_key"]["loss"] == [(0, 1.0, T0), (1, 0.5, T0 + 1000)]
    assert run["run"]["project"] == "remote-exp" and run["run"]["config"] == {"lr": 0.01}
    assert slept and slept[0] >= 1.5  # the server's Retry-After was waited out
    listed = json.loads((tmp_path / "journals" / results[0].run_id / run["files"][0]["path"]).read_text(encoding="utf-8"))
    assert listed == [{"path": "model/model.pkl", "size": 1234}]
    assert runs["r1"]["run"]["parent_run_id"] == results[0].run_id


def test_pace_keeps_to_its_rate() -> None:
    pace = Pace(rate=20)
    began = time.perf_counter()
    for _ in range(5):
        pace.wait()
    assert time.perf_counter() - began >= 0.19  # four gaps of 0.05 s


def test_a_source_rate_limit_is_waited_out_then_the_call_goes_through() -> None:
    from kaimei.train.importers import RateLimited

    slept: List[float] = []
    tries: List[int] = []
    pace = Pace(rate=None, sleep=slept.append)

    def flaky() -> str:
        tries.append(1)
        if len(tries) < 3:
            raise RateLimited("slow down", retry_after=2.0 if len(tries) == 1 else None)
        return "ok"

    assert pace.call(flaky) == "ok" and len(tries) == 3
    assert slept[0] == 2.0 and 0.4 <= slept[1] <= 1.2
    with pytest.raises(ValueError):
        pace.call(lambda: (_ for _ in ()).throw(ValueError("not a rate limit")))


# --- W&B ---------------------------------------------------------------------------------------------------------------


class _WandbRun:
    def __init__(self, run_id: str, state: str = "finished") -> None:
        self.id = run_id
        self.name = f"name-{run_id}"
        self.state = state
        self.url = f"https://wandb.ai/acme/proj/runs/{run_id}"
        self.config = {"lr": {"value": 0.01, "desc": None}, "batch": 32, "_wandb": {"x": 1}}
        self.summary = SimpleNamespace(_json_dict={"best_acc": 0.9, "_runtime": 120.0, "_step": 2, "img": {"_type": "image-file"}})
        self.tags = ["baseline"]
        self.notes = "notes"
        self.group = "sweep-1"
        self.job_type = "train"
        self.created_at = "2024-12-05T12:00:00"
        self.metadata = {"python": "3.11", "os": "Linux", "git": {"commit": "abc", "remote": "git@x"}}
        self.scanned: List[int] = []

    def scan_history(self, page_size: int = 1000, **kwargs: Any) -> Iterator[Dict[str, Any]]:
        self.scanned.append(page_size)
        rows = [
            {"_step": 0, "_timestamp": 1733400000.0, "train/loss": 1.0, "nested": {"acc": 0.5}, "img": {"_type": "image-file"}},
            {"_step": 1, "_timestamp": 1733400010.0, "train/loss": 0.5, "grads": {"_type": "histogram", "bins": [0.0, 1.0, 2.0], "values": [3, 1]}},
            {"_step": 2, "_timestamp": 1733400020.0, "train/loss": None, "text": "skipped"},
        ]
        yield from rows

    def history(self, stream: str = "default", pandas: bool = True, samples: int = 500, **kwargs: Any) -> List[Dict[str, Any]]:
        assert stream == "system" and pandas is False
        return [
            {"_timestamp": 1733400005.0, "system.cpu": 50.0, "system.gpu.0.gpu": 90.0},
            {"_timestamp": 1733400015.0, "system.memory": 40.0},
        ]

    def files(self) -> List[Any]:
        return [SimpleNamespace(name="model.pt", size=100, mimetype="application/octet-stream", updated_at="t", url="https://f")]

    def logged_artifacts(self) -> List[Any]:
        return [SimpleNamespace(name="data:v0", type="dataset", version="v0", size=10, digest="d", aliases=["latest"])]


class _WandbApi:
    def __init__(self) -> None:
        self.paths: List[str] = []
        self.made = [_WandbRun("aaa111"), _WandbRun("bbb222", state="running")]

    def runs(self, path: str, filters: Any = None, per_page: int = 50) -> List[_WandbRun]:
        self.paths.append(path)
        return self.made

    def run(self, path: str) -> _WandbRun:
        return self.made[0]


def test_wandb_runs_through_the_public_api(tmp_path: Path) -> None:
    api = _WandbApi()
    results, runs = _offline(importer_for("wandb", "acme/proj", api=api), tmp_path)
    assert api.paths == ["acme/proj"] and results[0].outcome.startswith("written")
    assert results[1].outcome.startswith("skipped: still running in W&B")
    run = runs["aaa111"]
    assert run["run"]["name"] == "name-aaa111" and run["run"]["project"] == "proj" and run["run"]["group"] == "sweep-1"
    assert run["run"]["config"] == {"lr": 0.01, "batch": 32} and run["run"]["summary"] == {"best_acc": 0.9}
    assert run["by_key"]["train/loss"] == [(0, 1.0, T0), (1, 0.5, T0 + 10_000)]
    assert run["by_key"]["nested/acc"] == [(0, 0.5, T0)]
    assert run["by_key"]["system/cpu_percent"] == [(0, 50.0, T0 + 5000)] and run["by_key"]["system/gpu0/util"] == [(0, 90.0, T0 + 5000)]
    assert run["by_key"]["system/memory_percent"] == [(1, 40.0, T0 + 15_000)]  # at the step the run was at
    [dist] = run["distributions"]
    assert dist["key"] == "grads" and dist["step"] == 1 and sum(dist["hist"][1]) == 4
    assert run["run"]["started_at"].startswith("2024-12-05T12:00:00") and run["run"]["ended_at"].startswith("2024-12-05T12:02:00")
    assert run["run"]["environment"]["git"] == {"commit": "abc", "remote": "git@x"}
    [listed] = run["files"]
    content = json.loads(Path(listed["local"]).read_text(encoding="utf-8"))
    assert content["files"][0]["name"] == "model.pt" and content["artifacts"][0]["digest"] == "d"
    assert api.made[0].scanned == [1000]  # the full history, never a sample


def test_wandb_imported_from_carries_the_url(fake, tmp_path: Path) -> None:
    api = _WandbApi()
    api.made = api.made[:1]
    import_runs(importer_for("wandb", "acme/proj", api=api), client=fake.client(max_retries=0), dir=tmp_path, progress=False)
    [stored] = fake.runs.values()
    assert stored["create"]["imported_from"] == {"tool": "wandb", "id": "aaa111", "url": "https://wandb.ai/acme/proj/runs/aaa111"}


# --- Neptune ----------------------------------------------------------------------------------------------------------


def test_a_neptune_export_with_a_folder_per_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "neptune" / "acme-proj" / "CLS-12"
    (run_dir / "series" / "train").mkdir(parents=True)
    (run_dir / "series" / "monitoring" / "a1b2").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"sys": {"id": "CLS-12", "name": "baseline", "creation_time": "2024-12-05T12:00:00.000Z", "ping_time": "2024-12-05T12:10:00Z",
                            "tags": ["a"], "description": "d", "failed": False}, "parameters": {"lr": 0.1}, "source_code": {"git": "abc"}}),
        encoding="utf-8",
    )
    (run_dir / "series" / "train" / "loss.csv").write_text("step,value,timestamp\n0,1.0,2024-12-05 12:00:00\n1,0.5,2024-12-05 12:00:30\n", encoding="utf-8")
    (run_dir / "series" / "monitoring" / "a1b2" / "cpu.csv").write_text("step,value,timestamp\n0,55,1733400000\n", encoding="utf-8")
    results, runs = _offline(importer_for("neptune", str(tmp_path / "neptune")), tmp_path)
    run = runs["CLS-12"]
    assert run["run"]["name"] == "baseline" and run["run"]["project"] == "acme-proj" and run["run"]["notes"] == "d"
    assert run["run"]["config"] == {"parameters/lr": 0.1} and run["run"]["environment"] == {"git": "abc"}
    assert run["by_key"]["train/loss"] == [(0, 1.0, T0), (1, 0.5, T0 + 30_000)]
    assert run["by_key"]["system/cpu_percent"] == [(0, 55.0, T0)]
    assert run["run"]["ended_at"].startswith("2024-12-05T12:10:00")


def test_a_neptune_export_as_tables(tmp_path: Path) -> None:
    folder = tmp_path / "tables"
    folder.mkdir()
    (folder / "runs.csv").write_text("sys/id,sys/name,sys/creation_time,sys/failed,parameters/lr\nRUN-1,first,2024-12-05T12:00:00Z,True,0.3\n", encoding="utf-8")
    (folder / "metrics.csv").write_text("experiment,attribute,step,value,absolute_time\nRUN-1,loss,0,2.0,2024-12-05T12:00:00Z\nRUN-1,loss,1,1.0,2024-12-05T12:00:01Z\nRUN-2,acc,0,0.5,\n", encoding="utf-8")
    results, runs = _offline(importer_for("neptune", str(folder)), tmp_path)
    assert sorted(runs) == ["RUN-1", "RUN-2"]
    assert runs["RUN-1"]["run"]["status"] == "failed" and runs["RUN-1"]["run"]["config"] == {"parameters/lr": 0.3}
    assert runs["RUN-1"]["by_key"]["loss"] == [(0, 2.0, T0), (1, 1.0, T0 + 1000)]
    assert [v for _s, v, _t in runs["RUN-2"]["by_key"]["acc"]] == [0.5]


# --- Comet, ClearML, Aim ----------------------------------------------------------------------------------------------


class _CometExperiment:
    id = "exp1"
    name = "comet-run"
    url = "https://comet.com/ws/proj/exp1"

    def get_metadata(self) -> Dict[str, Any]:
        return {"startTimeMillis": T0, "endTimeMillis": T0 + 5000, "running": False, "hasCrashed": False}

    def get_parameters_summary(self) -> List[Dict[str, Any]]:
        return [{"name": "lr", "valueCurrent": "0.01"}, {"name": "opt", "valueCurrent": "adam"}]

    def get_others_summary(self) -> List[Dict[str, Any]]:
        return [{"name": "dataset", "valueCurrent": "v2"}]

    def get_tags(self) -> List[str]:
        return ["t1"]

    def get_metrics(self) -> List[Dict[str, Any]]:
        return [
            {"metricName": "loss", "metricValue": "0.5", "step": 1, "timestamp": T0 + 1000},
            {"metricName": "sys.cpu.percent.avg", "metricValue": "30", "step": 1, "timestamp": T0 + 1000},
        ]

    def get_asset_list(self) -> List[Dict[str, Any]]:
        return [{"fileName": "model.pkl", "fileSize": 10, "type": "model-element"}]


def test_comet_through_its_api(tmp_path: Path) -> None:
    api = SimpleNamespace(get_experiments=lambda workspace, project_name=None: [_CometExperiment()] if (workspace, project_name) == ("ws", "proj") else [])
    results, runs = _offline(importer_for("comet", "ws/proj", api=api), tmp_path)
    run = runs["exp1"]
    assert run["run"]["config"] == {"lr": 0.01, "opt": "adam"} and run["run"]["summary"] == {"dataset": "v2"}
    assert run["by_key"]["loss"] == [(1, 0.5, T0 + 1000)] and run["by_key"]["system/cpu_percent"] == [(1, 30.0, T0 + 1000)]
    assert run["run"]["tags"] == ["t1"] and len(run["files"]) == 1


class _ClearMLTask:
    def __init__(self, task_id: str, status: str) -> None:
        self.id = task_id
        self.name = f"task-{task_id}"
        self.status = status
        self.comment = "c"
        self.artifacts = {"model": SimpleNamespace(size=5, url="s3://m", type="pickle")}
        from datetime import datetime, timezone

        self.data = SimpleNamespace(started=datetime(2024, 12, 5, 12, 0, tzinfo=timezone.utc), completed=datetime(2024, 12, 5, 12, 5, tzinfo=timezone.utc), tags=["clear"])

    def get_status(self) -> str:
        return self.status

    def get_parameters(self) -> Dict[str, str]:
        return {"General/lr": "0.1", "General/name": "x"}

    def get_reported_scalars(self, max_samples: int = 0, x_axis: str = "iter") -> Dict[str, Any]:
        return {"loss": {"loss": {"x": [0, 1], "y": [1.0, 0.5]}, "val": {"x": [1], "y": [0.7]}}, ":monitor:machine": {"cpu_usage": {"x": [0], "y": [12.0]}}}

    def get_output_log_web_page(self) -> str:
        return f"https://app.clear.ml/{self.id}"


def test_clearml_through_its_task_api(tmp_path: Path) -> None:
    tasks = SimpleNamespace(get_tasks=lambda project_name=None: [_ClearMLTask("t1", "completed"), _ClearMLTask("t2", "in_progress")])
    results, runs = _offline(importer_for("clearml", "proj", task_class=tasks), tmp_path)
    assert "still running" in results[1].outcome
    run = runs["t1"]
    assert run["run"]["config"] == {"General/lr": 0.1, "General/name": "x"} and run["run"]["tags"] == ["clear"]
    assert run["by_key"]["loss"] == [(0, 1.0, T0), (1, 0.5, T0)] and run["by_key"]["loss/val"] == [(1, 0.7, T0)]
    assert "system/cpu_usage" in run["by_key"]
    assert run["run"]["ended_at"].startswith("2024-12-05T12:05:00")


class _AimMetric:
    def __init__(self, name: str, context: Dict[str, Any], steps: List[int], values: List[float]) -> None:
        self.name = name
        self.context = SimpleNamespace(to_dict=lambda: context)
        self.data = SimpleNamespace(items_list=lambda: (steps, (values, [0] * len(steps), [1733400000.0 + s for s in steps])))


class _AimRun:
    hash = "h1"
    name = "aim-run"
    experiment = "aim-exp"
    creation_time = 1733400000.0
    end_time = 1733400100.0
    active = False
    props = SimpleNamespace(tags=[SimpleNamespace(name="tag1")])

    def __getitem__(self, key: str) -> Any:
        return {"hparams": {"lr": 0.2}}[key]

    def metrics(self) -> List[_AimMetric]:
        return [_AimMetric("loss", {"subset": "train"}, [0, 1], [1.0, 0.5]), _AimMetric("loss", {}, [0], [2.0])]


def test_aim_through_its_repo(tmp_path: Path) -> None:
    repo = SimpleNamespace(iter_runs=lambda: iter([_AimRun()]))
    results, runs = _offline(importer_for("aim", str(tmp_path / "repo"), repo=repo), tmp_path)
    run = runs["h1"]
    assert run["run"]["project"] == "aim-exp" and run["run"]["config"] == {"lr": 0.2} and run["run"]["tags"] == ["tag1"]
    assert run["by_key"]["train/loss"] == [(0, 1.0, T0), (1, 0.5, T0 + 1000)] and run["by_key"]["loss"] == [(0, 2.0, T0)]


# --- the command ------------------------------------------------------------------------------------------------------


def test_kaimei_import_command(fake, tmp_path: Path, capsys, monkeypatch) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 0, "loss": 1.0, "time": 1733400000}\n{"step": 1, "loss": 0.5, "time": 1733400001}\n', encoding="utf-8")
    assert cli.main(["import", "jsonl", str(path), "--offline", "--dir", str(tmp_path / "j"), "--project", "imports"]) == 0
    assert "1 imported, 0 skipped, 0 failed." in capsys.readouterr().out
    server, url = serve(fake, port=0)
    try:
        monkeypatch.setenv("KAIMEI_API_KEY", "km_test_fake")
        args = ["import", "jsonl", str(path), "--dir", str(tmp_path / "j"), "--base-url", url, "--project", "imports", "--quiet"]
        assert cli.main(args) == 0
        out = capsys.readouterr().out
        assert "-> run_" in out and "imported" in out
        [stored] = fake.runs.values()
        assert stored["create"]["project"] == "imports" and fake.values(stored["id"], "loss") == [1.0, 0.5]
        assert cli.main(args) == 0
        assert "already imported" in capsys.readouterr().out
    finally:
        server.stop()
    # A source whose SDK isn't installed says so, without a traceback.
    assert cli.main(["import", "aim", str(tmp_path / "nowhere"), "--offline", "--dir", str(tmp_path / "j")]) == 1
    assert "needs the aim package" in capsys.readouterr().out


def test_epoch_ms_reads_every_kind_of_time() -> None:
    from datetime import datetime, timezone

    assert epoch_ms(1733400000) == T0 and epoch_ms(1733400000.5) == T0 + 500 and epoch_ms(T0) == T0
    assert epoch_ms(T0 * 1000) == T0 and epoch_ms("2024-12-05T12:00:00Z") == T0 and epoch_ms("2024-12-05 12:00:00") == T0
    assert epoch_ms(datetime(2024, 12, 5, 12, tzinfo=timezone.utc)) == T0 and epoch_ms(None) is None and epoch_ms("soon") is None
