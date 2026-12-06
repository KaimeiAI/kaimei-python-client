"""Regression tests for the review of the training client (December 2026): each test is one bug a reviewer proved.

1. FSDP/ZeRO-3: a capture's all-reduce only when every rank issues it (rank 0 alone watching hung in NCCL).
2. One refused value lost its whole batch (and a second one lost a good item instead of itself).
3. ``update="exact"`` copied every weight before each capture step, by default.
4. scikit-learn under autolog: git ran again for every ``fit``, and ``cross_val_score`` made a run per fold.
5. Importers and ``kaimei sync`` read files outside the folder they were given.
6. ``kaimei sync`` marked a live run crashed when its lock looked old, and lost its later points.
7. Plain ``torchrun`` made one run per rank.
8. ``kaimei.compat.wandb.install()`` served stubs to the real wandb's own lazy imports.
9. A loop with no torch.optim step kept every loss tensor and pinned ``run.log`` at step 0.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

import kaimei
from _train_fake import FakeKaimei, _error
from kaimei.train import uploader as U

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def quick_backoff(monkeypatch):
    monkeypatch.setattr(U, "_backoff", lambda failures: 0.02 * min(failures, 5))


# --- 2. a refused part of a batch ---------------------------------------------------------------------------------


class StrictFake(FakeKaimei):
    """The fake, plus two of the API's rules for records (services/training/ingest.py): a series key is at most 250
    characters (``param`` ``scalars[i].key``), and a series keeps one kind (``param`` is the key itself)."""

    def __init__(self) -> None:
        super().__init__()
        self.kinds: Dict[str, str] = {}
        self.refusals = 0
        #: Values Kaimei refuses with a param that names nothing in the batch.
        self.poison: set = set()

    def _records(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        seen: Dict[str, str] = {}
        for i, item in enumerate(body.get("scalars") or []):
            if len(item["key"]) > 250:
                self.refusals += 1
                return _error(400, "invalid_records", "A series key is at most 250 characters.", param=f"scalars[{i}].key")
            if self.poison & set(item["value"]):
                self.refusals += 1
                return _error(400, "invalid_records", "Something is wrong.", param="body")
        for kind, section in (("scalar", "scalars"), ("distribution", "distributions")):
            for item in body.get(section) or []:
                key = item["key"]
                if key in seen and seen[key] != kind:
                    self.refusals += 1
                    return _error(400, "invalid_records", f"'{key}' is sent both as a {seen[key]} and as a {kind}.", param=key)
                seen[key] = kind
                if self.kinds.get(key, kind) != kind:
                    self.refusals += 1
                    message = f"'{key}' is a {self.kinds[key]} series in this run; it can't take {kind} values."
                    return _error(400, "invalid_records", message, param=key)
        status, headers, answer = super()._records(run, body)
        if status == 200 and not answer.get("duplicate"):
            for key, kind in seen.items():
                self.kinds.setdefault(key, kind)
        return status, headers, answer


def test_a_value_of_another_kind_loses_only_itself(tmp_path: Path) -> None:
    """Per-example losses are a distribution each step, but the epoch's last batch held one example (a scalar).
    Kaimei names the key: only that point stays behind, not the batch's 500 steps of train/loss."""
    np = pytest.importorskip("numpy")
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(3000):
        run.log({"train/loss": 1.0 / (i + 1), "train/example_loss": np.random.rand(1 if i == 1500 else 8)})
        if i % 10 == 9:
            run._flush()  # the journal thread's flush, about every 10 steps
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(3000))
    stored = fake.runs[run.id]["dists"]["train/example_loss"]
    assert sorted(step for step, _q, _h in stored) == [i for i in range(3000) if i != 1500]
    assert "train/example_loss" not in fake.runs[run.id]["scalars"]


def test_two_refused_keys_in_one_batch_lose_only_themselves(tmp_path: Path) -> None:
    """The second refusal's index counts the body without the first: dropping by index left a good series out and
    sent the bad one again, until the whole batch was skipped."""
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(300):
        run.log({"train/loss": 1.0, "a" * 300: 1.0, "train/acc": 0.5, "b" * 300: 1.0, "val/x": 2.0})
    run.finish()
    for key in ("train/loss", "train/acc", "val/x"):
        assert fake.steps(run.id, key) == list(range(300)), key
    assert not [key for key in fake.runs[run.id]["scalars"] if len(key) > 250]


def test_a_refused_key_is_left_out_of_later_batches_without_asking_again(tmp_path: Path) -> None:
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, sync="after", **OPTIONS)
    for i in range(5000):
        run.log({"train/loss": float(i), "x" * 300: 1.0})
        if i % 500 == 499:
            run._flush()
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(5000))
    assert fake.refusals == 1  # the key is remembered (upload.json), not refused again batch after batch
    saved = json.loads((run.dir / "upload.json").read_text(encoding="utf-8"))
    assert saved["refused"] == [["scalars", "key", "x" * 300]]


def test_a_refusal_that_names_nothing_leaves_out_one_record(tmp_path: Path, caplog) -> None:
    """A refusal Kaimei can't pin on a part of the batch: the batch is halved until the record it won't take is
    alone, and only that record stays behind."""
    caplog.set_level(logging.WARNING, logger="kaimei")
    fake = StrictFake()
    fake.poison = {1500.0}
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(3000):
        run.log({"train/loss": float(i)})
        if i % 10 == 9:
            run._flush()
    run.finish()
    got = fake.steps(run.id, "train/loss")
    assert got == [i for i in range(3000) if not 1500 <= i < 1510]
    assert any("refused a journal record" in r.getMessage() for r in caplog.records)


# --- 3. no copy of the weights by default -------------------------------------------------------------------------


def _held_copies(monkeypatch: Any) -> list:
    """Bytes of weight copies each capture step's pre-step hook holds across optimizer.step()."""
    from kaimei.train.capture import internals_torch as T

    held: list = []
    original = T.TorchEngine._pre

    def pre(self: Any, optimizer: Any, args: Any = None, kwargs: Any = None) -> None:
        original(self, optimizer, args, kwargs)
        state = self._states.get(optimizer)
        if state is not None and state.capturing:
            held.append(sum(t.numel() * t.element_size() for t in state.before or []))

    monkeypatch.setattr(T.TorchEngine, "_pre", pre)
    return held


def _train(torch: Any, run: Any, model: Any, optimizer: Any, steps: int = 11) -> None:
    x = torch.randn(16, 8, dtype=next(model.parameters()).dtype)
    for _ in range(steps):
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
        run.log({"train/loss": 0.0})


def _ratios(directory: Path) -> Dict[int, Dict[str, float]]:
    from kaimei.train.export import read_journals
    from kaimei.train.journal import find_journals

    out: Dict[int, Dict[str, float]] = {}
    for m in read_journals(find_journals(directory))["layers"]:
        if m["key"] == "layers/update_ratio":
            for step, values in zip(m["step"], m["values"]):
                out.setdefault(step, {}).update(zip(m["layers"], values))
    return out


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_the_default_update_ratio_copies_no_weights(tmp_path: Path, monkeypatch: Any, name: str) -> None:
    """Under autolog at the default detail, every capture step cloned every updated weight before optimizer.step()
    (memory the size of the model, from step 1). SGD, Adam and AdamW now give the same ratios from their state."""
    torch = pytest.importorskip("torch")
    held = _held_copies(monkeypatch)
    ratios = []
    for mode in ("default", "exact"):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4)).double()
        optimizer = getattr(torch.optim, name)(model.parameters(), lr=0.01, weight_decay=0.01)
        run = kaimei.init(dir=tmp_path / mode, sync="offline", **OPTIONS)
        kaimei.autolog(["pytorch"])  # by default the engine starts by itself, at the first optimizer step
        if mode == "exact":
            run.watch(model, optimizer, update="exact")
        held.clear()
        _train(torch, run, model, optimizer)
        run.finish()
        kaimei.autolog(disable=True)
        if mode == "default":
            assert held == [0, 0]  # captures at updates 1 and 10, neither holding a copy
        else:
            assert len(held) == 2 and all(h > 0 for h in held)
        ratios.append(_ratios(tmp_path / mode))
    assert ratios[0].keys() == ratios[1].keys() == {1, 10}
    for step, values in ratios[1].items():
        for column, value in values.items():
            assert ratios[0][step][column] == pytest.approx(value, rel=1e-9, abs=1e-15)


def test_other_optimizers_leave_update_ratios_out_unless_asked(tmp_path: Path, monkeypatch: Any, caplog) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train._util import WARNED

    WARNED.forget("estimate:RMSprop")  # said once per process (Stable-Baselines3's A2C trains with RMSprop)
    caplog.set_level(logging.WARNING, logger="kaimei")
    held = _held_copies(monkeypatch)
    model = torch.nn.Linear(8, 4)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01)
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.watch(model, optimizer)
    _train(torch, run, model, optimizer)
    run.finish()
    assert held == [0, 0]
    ratios = _ratios(tmp_path)
    assert ratios and all(v != v for values in ratios.values() for v in values.values())  # NaN: left out
    assert any('update="exact"' in r.getMessage() for r in caplog.records)


# --- 9. a loop with no torch.optim step -----------------------------------------------------------------------------


def test_a_loop_without_an_optimizer_step_keeps_few_losses_and_its_own_steps(tmp_path: Path, monkeypatch: Any) -> None:
    """Weights updated by hand: every backward kept its loss tensor (only an optimizer step cleared them), and the
    first backward made the optimizer the step's driver, so every run.log landed on step 0."""
    torch = pytest.importorskip("torch")
    from kaimei.train.adapters import pytorch as P
    from kaimei.train.export import read_journals
    from kaimei.train.journal import find_journals

    monkeypatch.setattr(P, "MAX_LOSSES", 16, raising=False)
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 1)
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    kaimei.autolog(["pytorch"])
    x, y = torch.randn(64, 8), torch.randn(64, 1)
    kept = []
    for _ in range(200):
        loss = torch.nn.functional.mse_loss(model(x), y)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= 0.01 * p.grad
        run.log({"train/loss": loss})
        kept.append(len(P._losses()))
    assert max(kept) == 16 and run._driver is None and run.step == 200
    run.finish()
    data = read_journals(find_journals(run.dir))
    assert sorted(r["step"] for r in data["series"] if r["key"] == "train/loss") == list(range(200))
    P._losses().clear()


def test_the_first_optimizer_step_makes_the_optimizer_the_driver(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.adapters import pytorch as P

    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="metrics", **OPTIONS)
    kaimei.autolog(["pytorch"])
    x = torch.randn(8, 4)
    for _ in range(3):
        optimizer.zero_grad()
        model(x).pow(2).mean().backward()
        optimizer.step()
        run.log({"train/acc": 0.5})
    assert run._driver == "pytorch" and run.step == 3 and not P._losses()
    run.finish()


# --- 6. kaimei sync and a writer that looks gone -------------------------------------------------------------------


def _offline_run(tmp_path: Path, points: int) -> Any:
    run = kaimei.init(project="p", dir=tmp_path, sync="offline", **OPTIONS)
    for _ in range(points):
        run.log({"train/loss": 1.0})
    run._flush()
    return run


def _hold_lock(run: Any, **changes: Any) -> None:
    """The writer's lock as another holder would have it, untouched for two minutes."""
    import os
    import time

    lock = run.dir / "writer.lock"
    run._writer_lock.held = False  # the run's journal thread no longer touches it
    info = json.loads(lock.read_text(encoding="utf-8"))
    info.update(changes)
    lock.write_text(json.dumps(info), encoding="utf-8")
    old = time.time() - 120
    os.utime(lock, (old, old))


def _sleeper() -> Any:
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def test_sync_never_marks_a_paused_writer_on_this_machine_crashed(tmp_path: Path) -> None:
    """A writer.lock untouched for two minutes (a suspended laptop) whose process still runs: the run is not crashed,
    and everything it writes later still arrives."""
    import time

    from kaimei.train.sync import journal_finished, sync_journal

    fake = FakeKaimei()
    run = _offline_run(tmp_path, 100)
    child = _sleeper()
    try:
        _hold_lock(run, pid=child.pid, t=int(time.time() * 1000) + 5000)
        first = sync_journal(run.dir, fake.client(), progress=False)
    finally:
        child.kill()
        child.wait()
    assert first.outcome == "uploaded so far (its process is still writing)"
    assert fake.runs[run.id]["status"] == "running" and not journal_finished(run.dir)
    for _ in range(200):
        run.log({"train/loss": 1.0})
    run.finish()
    second = sync_journal(run.dir, fake.client(), progress=False)
    assert second.outcome == "uploaded"
    assert fake.runs[run.id]["status"] == "finished" and len(fake.steps(run.id, "train/loss")) == 300


def test_sync_marks_crashed_by_a_request_so_a_writer_that_goes_on_loses_nothing(tmp_path: Path) -> None:
    """A writer on another host (its process can't be asked) whose lock looks two minutes old is taken for gone and
    the run is said to have crashed, but by a request: no record is added to the journal, so when the writer goes on,
    its later points and its own end still arrive (they were lost behind a crash record in a newer segment)."""
    from kaimei.train.journal import segments
    from kaimei.train.sync import journal_finished, sync_journal

    fake = FakeKaimei()
    run = _offline_run(tmp_path, 100)
    _hold_lock(run, host="another-host")
    before = list(segments(run.dir))
    first = sync_journal(run.dir, fake.client(), progress=False)
    assert first.outcome == "uploaded" and fake.runs[run.id]["status"] == "crashed"
    assert list(segments(run.dir)) == before and not journal_finished(run.dir)
    assert sync_journal(run.dir, fake.client(), progress=False).outcome == "up to date"  # said once
    assert fake.runs[run.id]["status"] == "crashed"
    for _ in range(200):
        run.log({"train/loss": 1.0})
    run.finish()
    second = sync_journal(run.dir, fake.client(), progress=False)
    assert second.outcome == "uploaded"
    assert fake.runs[run.id]["status"] == "finished" and len(fake.steps(run.id, "train/loss")) == 300


def test_a_lock_held_by_a_dead_or_reused_process_id_is_free() -> None:
    import os
    import time

    from kaimei.train._util import _windows_process, process_info

    child = _sleeper()
    try:
        alive, started = process_info(child.pid)
        assert alive is True and started is not None and abs(started - time.time()) < 60
        if os.name == "nt":  # without psutil, Windows is asked through OpenProcess
            alive, started = _windows_process(child.pid)
            assert alive is True and started is not None and abs(started - time.time()) < 60
    finally:
        child.kill()
        child.wait()
    assert process_info(child.pid)[0] is False
    if os.name == "nt":
        assert _windows_process(child.pid)[0] is False


def test_sync_takes_a_lock_whose_process_id_was_reused_for_gone(tmp_path: Path) -> None:
    import time

    from kaimei.train.sync import sync_journal

    fake = FakeKaimei()
    run = _offline_run(tmp_path, 10)
    child = _sleeper()
    try:
        # The lock was taken a minute before that process started: its id was reused, the writer is gone.
        _hold_lock(run, pid=child.pid, t=int((time.time() - 60) * 1000))
        sync_journal(run.dir, fake.client(), progress=False)
    finally:
        child.kill()
        child.wait()
    assert fake.runs[run.id]["status"] == "crashed"
    run.finish()


# --- 8. the wandb stand-in and the real wandb ----------------------------------------------------------------------


def test_install_leaves_the_real_wandbs_own_lazy_imports_alone(tmp_path: Path) -> None:
    """A library imported the real wandb before install(), and keeps calling it. The real wandb.init imports a
    submodule on first use (0.19.1: wandb.sdk.lib.service_connection); the stub finder served it a do-nothing stand-in.
    Code that imports wandb after install() still gets the stand-in."""
    import os
    import subprocess
    import sys
    import textwrap

    package = tmp_path / "site" / "wandb"
    (package / "sdk").mkdir(parents=True)
    (package / "__init__.py").write_text(
        "__version__ = '0.19.1'\nfrom wandb import sdk\n\n\ndef init(**kwargs):\n"
        "    from wandb.sdk import lazy  # imported on first use, as the real SDK does\n    return lazy.start(**kwargs)\n",
        encoding="utf-8",
    )
    (package / "sdk" / "__init__.py").write_text("", encoding="utf-8")
    (package / "sdk" / "lazy.py").write_text("def start(**kwargs):\n    return 'a real wandb run'\n", encoding="utf-8")
    code = textwrap.dedent(
        """
        import sys
        import wandb as real_wandb
        import kaimei.compat.wandb as kw
        kw.install()
        print(real_wandb.init(project="x"))
        print(type(sys.modules["wandb.sdk.lazy"].__loader__).__name__)
        import wandb
        print(wandb is kw, wandb.init is kw.init)
        import wandb.apis.public  # a module under the stand-in: still the stand-in's
        print(type(sys.modules["wandb.apis.public"].__loader__).__name__)
        """
    )
    src = Path(kaimei.__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "site"), str(src)]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split("\n")[:4] == ["a real wandb run", "SourceFileLoader", "True True", "_StubFinder"]


# --- 5. importers and kaimei sync read only inside their folder -----------------------------------------------------

SECRET = b"km_live_SECRET_FAKE_KEY"


def _link_folder(link: Path, target: Path) -> None:
    """A link to a folder: a junction on Windows (no privilege needed), a symbolic link elsewhere."""
    import os

    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _victim(tmp_path: Path) -> Path:
    home = tmp_path / "victim-home"
    (home / ".kaimei").mkdir(parents=True)
    (home / ".kaimei" / "credentials.json").write_bytes(b'{"api_key": "' + SECRET + b'"}')
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_rsa").write_bytes(b"-----BEGIN OPENSSH PRIVATE KEY----- " + SECRET)
    return home


def _mlruns(tmp_path: Path, artifact_uri: str) -> Path:
    shared = tmp_path / "shared-mlruns"
    run = shared / "0" / "abc123"
    (run / "metrics").mkdir(parents=True)
    (shared / "0" / "meta.yaml").write_text("experiment_id: '0'\nname: shared-exp\nlifecycle_stage: active\n", encoding="utf-8")
    (run / "meta.yaml").write_text(
        "run_id: abc123\nrun_name: baseline\nstatus: 3\nstart_time: 1700000000000\nend_time: 1700000100000\n"
        f"lifecycle_stage: active\nartifact_uri: {artifact_uri}\n",
        encoding="utf-8",
    )
    (run / "metrics" / "loss").write_text("1700000000000 0.5 0\n", encoding="utf-8")
    return shared


def _uploaded(fake: FakeKaimei) -> list:
    return [info.get("file") or b"" for stored in fake.runs.values() for info in stored.get("files", [])]


def test_an_mlflow_artifact_uri_outside_the_folder_is_never_read(tmp_path: Path) -> None:
    """A shared mlruns folder whose run says its artifacts are in your home folder: `kaimei import mlflow` copied and
    uploaded ~/.kaimei/credentials.json and ~/.ssh/id_rsa."""
    from kaimei.train.importers import import_runs, importer_for

    home = _victim(tmp_path)
    shared = _mlruns(tmp_path, home.resolve().as_uri())
    fake = FakeKaimei()
    results = import_runs(importer_for("mlflow", str(shared)), client=fake.client(), dir=str(tmp_path / "runs"), progress=False)
    assert [r.outcome for r in results] == ["imported"]
    assert fake.steps(next(iter(fake.runs)), "loss") == [0]
    assert not any(SECRET in content for content in _uploaded(fake))
    assert not any(SECRET in p.read_bytes() for p in (tmp_path / "runs").rglob("*") if p.is_file())


def test_an_mlflow_run_keeps_its_own_artifacts(tmp_path: Path) -> None:
    from kaimei.train.importers import import_runs, importer_for

    shared = _mlruns(tmp_path, "")
    own = shared / "0" / "abc123" / "artifacts"
    (own / "model").mkdir(parents=True)
    (own / "model" / "weights.txt").write_text("mine", encoding="utf-8")
    meta = shared / "0" / "abc123" / "meta.yaml"
    meta.write_text(meta.read_text(encoding="utf-8").replace("artifact_uri: ", f"artifact_uri: {own.resolve().as_uri()}"), encoding="utf-8")
    fake = FakeKaimei()
    import_runs(importer_for("mlflow", str(shared)), client=fake.client(), dir=str(tmp_path / "runs"), progress=False)
    assert b"mine" in _uploaded(fake)


def test_a_unc_artifact_uri_is_never_looked_at(tmp_path: Path, monkeypatch: Any) -> None:
    """On Windows, looking at \\\\host\\share connects to that host and sends the user's NTLM credentials."""
    import os
    import pathlib

    from kaimei.train.importers import mlflow as M

    shared = _mlruns(tmp_path, "")
    root = shared.resolve()
    seen: list = []

    def spy(name: str, original: Any) -> Any:
        def look(path: Any, *args: Any, **kwargs: Any) -> Any:
            text = os.fspath(path) if isinstance(path, (str, os.PathLike)) else ""
            if "attacker" in text:
                seen.append((name, text))
                raise OSError("no network in this test")
            return original(path, *args, **kwargs)

        return look

    for name in ("stat", "lstat", "scandir", "listdir", "readlink"):
        monkeypatch.setattr(os, name, spy(name, getattr(os, name)))
    monkeypatch.setattr(os.path, "realpath", spy("realpath", os.path.realpath))
    for name in ("stat", "lstat", "resolve", "is_dir", "exists"):
        monkeypatch.setattr(pathlib.Path, name, spy(name, getattr(pathlib.Path, name)))
    for uri in (
        "file:////attacker.invalid/share",
        "file://attacker.invalid/share/artifacts",
        "file:///%5C%5Cattacker.invalid%5Cshare",
        "file:" + "\\\\attacker.invalid\\share",
    ):
        assert M._artifact_dir({"artifact_uri": uri}, shared / "0" / "abc123", root) is None, uri
    assert seen == []


def test_links_out_of_an_mlruns_folder_are_not_followed(tmp_path: Path) -> None:
    """A run's params folder and artifacts folder that are links (a junction on Windows) to your home folder."""
    from kaimei.train.importers import import_runs, importer_for

    home = _victim(tmp_path)
    shared = _mlruns(tmp_path, "")
    run = shared / "0" / "abc123"
    try:
        _link_folder(run / "artifacts", home / ".ssh")
        _link_folder(run / "params", home / ".kaimei")
    except OSError as exc:
        pytest.skip(f"can't make a folder link here: {exc}")
    fake = FakeKaimei()
    import_runs(importer_for("mlflow", str(shared)), client=fake.client(), dir=str(tmp_path / "runs"), progress=False)
    stored = next(iter(fake.runs.values()))
    assert SECRET.decode() not in json.dumps(stored.get("create") or {})
    assert not any(SECRET in content for content in _uploaded(fake))


def test_a_neptune_export_with_a_run_linked_from_elsewhere_is_left_out(tmp_path: Path) -> None:
    from kaimei.train.importers import import_runs, importer_for

    elsewhere = tmp_path / "elsewhere" / "run-x"
    (elsewhere / "series" / "train").mkdir(parents=True)
    (elsewhere / "run.json").write_text(json.dumps({"sys": {"id": "X-1"}, "token": SECRET.decode()}), encoding="utf-8")
    (elsewhere / "series" / "train" / "loss.csv").write_text("step,value\n0,1.5\n", encoding="utf-8")
    export = tmp_path / "export"
    mine = export / "run-a"
    (mine / "series" / "train").mkdir(parents=True)
    (mine / "run.json").write_text(json.dumps({"sys": {"id": "A-1"}}), encoding="utf-8")
    (mine / "series" / "train" / "loss.csv").write_text("step,value\n0,0.5\n1,0.4\n", encoding="utf-8")
    try:
        _link_folder(export / "run-x", elsewhere)
    except OSError as exc:
        pytest.skip(f"can't make a folder link here: {exc}")
    fake = FakeKaimei()
    import_runs(importer_for("neptune", str(export)), client=fake.client(), dir=str(tmp_path / "runs"), progress=False)
    assert len(fake.runs) == 1
    stored = next(iter(fake.runs.values()))
    assert "X-1" not in json.dumps(stored["create"]) and SECRET.decode() not in json.dumps(stored["create"])


@pytest.mark.parametrize("named", ["absolute", "dotdot"])
def test_kaimei_sync_uploads_no_file_outside_the_journal(tmp_path: Path, named: str) -> None:
    """A journal someone handed over, synced with `kaimei sync DIR`: its file record named any local file."""
    import os

    from kaimei.train.importers import JournalOut
    from kaimei.train.journal import T_FILE, json_record
    from kaimei.train.sync import sync_journal

    home = _victim(tmp_path)
    secret = home / ".kaimei" / "credentials.json"
    journal = tmp_path / "handed-over" / "run_0123456789abcdef0123"
    create = {"id": "run_0123456789abcdef0123", "name": "colleague-run", "sync": "after", "source": "import", "config": {}}
    out = JournalOut(journal, create, 1700000000000)
    path = str(secret.resolve()) if named == "absolute" else os.path.relpath(secret, journal).replace(os.sep, "/")
    info = {"path": path, "kind": "other", "name": "notes.txt", "step": 0, "time": 1700000000000, "size": 1, "sha256": "x", "content_type": "text/plain"}
    out.journal.append([json_record(T_FILE, info)])
    out.finish("finished", 1700000001000, {})
    fake = FakeKaimei()
    result = sync_journal(journal, fake.client(), progress=False)
    assert result.outcome == "up to date" or result.outcome == "uploaded"
    assert fake.runs["run_0123456789abcdef0123"]["status"] == "finished"
    assert _uploaded(fake) == []


def test_a_checkpoint_record_names_no_file_outside_the_journal(tmp_path: Path) -> None:
    from kaimei.train.checkpoints import load_extraction

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"spec": {"secret": SECRET.decode()}}), encoding="utf-8")
    journal = tmp_path / "journal"
    journal.mkdir()
    for named in (str(outside), "../outside.json"):
        with pytest.raises(FileNotFoundError):
            load_extraction(journal, {"structure": named})


def test_tensorboard_reads_no_events_linked_from_outside_the_log_directory(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    pytest.importorskip("torch")
    from torch.utils.tensorboard import SummaryWriter

    from kaimei.train.importers.tensorboard import event_dirs

    for folder in (tmp_path / "logs" / "mine", tmp_path / "elsewhere" / "theirs"):
        writer = SummaryWriter(str(folder))
        writer.add_scalar("loss", 1.0, 0)
        writer.close()
    try:
        _link_folder(tmp_path / "logs" / "linked", tmp_path / "elsewhere" / "theirs")
    except OSError as exc:
        pytest.skip(f"can't make a folder link here: {exc}")
    root = (tmp_path / "logs").resolve()
    assert [folder.name for folder, _files in event_dirs(root)] == ["mine"]


# --- 4. scikit-learn under autolog -----------------------------------------------------------------------------------


def _regression() -> Tuple[Any, Any]:
    np = pytest.importorskip("numpy")
    rng = np.random.RandomState(0)
    return rng.randn(200, 5), rng.randn(200)


def test_cross_validation_is_one_run_not_one_per_fold(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score  # bound before autolog(), as scripts do

    from kaimei.train.export import read_journals
    from kaimei.train.journal import find_journals

    X, y = _regression()
    kaimei.autolog(["sklearn"], sync="offline", dir=str(tmp_path), **OPTIONS)
    scores = cross_val_score(LinearRegression(), X, y, cv=5)
    journals = find_journals(tmp_path)
    assert len(journals) == 1  # it was one run per fold
    data = read_journals(journals)
    folds = [(r["step"], r["value"]) for r in data["series"] if r["key"] == "val/score"]
    assert [s for s, _v in folds] == [0, 1, 2, 3, 4]
    assert [v for _s, v in folds] == pytest.approx(list(scores))
    assert data["run"]["config"]["estimator"] == "LinearRegression"
    assert data["run"]["summary"]["test_score_mean"] == pytest.approx(float(scores.mean()))
    import sklearn.model_selection as model_selection

    model_selection.cross_validate(LinearRegression(), X, y, cv=3)  # the package's, looked up after autolog()
    assert len(find_journals(tmp_path)) == 2


def test_runs_per_fit_read_git_once_and_never_wait_for_it(tmp_path: Path, monkeypatch: Any) -> None:
    """Each outermost fit is a run, and finish(wait=False) joined the environment thread, which ran git again: a
    0.3 ms LinearRegression.fit took 188 ms. git now runs once per process, nothing waits for it, and every run
    still gets its environment (its end waits on the environment thread, not on the training thread)."""
    import time

    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression

    from kaimei.train import run as run_module
    from kaimei.train.capture import environment as E
    from kaimei.train.export import read_journals
    from kaimei.train.journal import find_journals

    calls = []

    def slow_git(cwd: Any = None) -> Dict[str, Any]:
        calls.append(1)
        time.sleep(1.0)
        return {"commit": "abc123", "dirty": False}

    monkeypatch.setattr(E, "_cached", None)
    monkeypatch.setattr(E, "_git_cache", {}, raising=False)
    monkeypatch.setattr(E, "git", slow_git)
    X, y = _regression()
    kaimei.autolog(["sklearn"], sync="offline", dir=str(tmp_path), console=False, hardware=False, quiet=True, environment=True)
    began = time.perf_counter()
    for _ in range(5):
        LinearRegression().fit(X, y)
    assert time.perf_counter() - began < 0.9  # the first fit alone waited a second for git
    for open_run in list(run_module._open_runs):
        open_run._settle()  # what the process does at exit
    assert calls == [1]
    runs = [read_journals([d])["run"] for d in find_journals(tmp_path)]
    assert len(runs) == 5
    assert all(r["environment"]["git"]["commit"] == "abc123" and r["status"] == "finished" for r in runs)
    began = time.perf_counter()
    LinearRegression().fit(X, y)  # warm: read on the training thread at once, no thread at all
    assert time.perf_counter() - began < 0.5
    assert read_journals(find_journals(tmp_path)[-1:])["run"]["environment"]["git"]["commit"] in ("abc123",)


# --- gzip only where Kaimei reads it ------------------------------------------------------------------------------


class GzipFake(FakeKaimei):
    """Kaimei answers 415 unsupported_encoding (no param) to a gzip body anywhere but its five gzip routes."""

    def __init__(self) -> None:
        super().__init__()
        self.encodings: list = []

    def respond(self, method: str, path: str, query: str, headers: Dict[str, str], content: bytes) -> Tuple[int, Dict[str, str], Any]:
        gzipped = headers.get("content-encoding") == "gzip"
        self.encodings.append((method, path, gzipped, len(content)))
        if gzipped and U.gzip_route(method, path) is None:
            return _error(415, "unsupported_encoding", "This route reads plain JSON.")
        return super().respond(method, path, query, headers, content)


def test_large_bodies_are_gzipped_only_on_the_routes_kaimei_reads_gzip_on(tmp_path: Path) -> None:
    """A large run create or PATCH was gzipped, refused (415), and the 415 turned gzip off for every later batch."""
    fake = GzipFake()
    big = {"notes_" + str(i): "x" * 200 for i in range(120)}  # a config of about 26 KB
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, config=big, sync="after", **OPTIONS)
    run.config.update({"more": "y" * 40_000})
    for i in range(3000):
        run.log({"train/loss": 1.0 / (i + 1), "train/acc": i / 3000})
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(3000))
    sizes = {(method, path): size for method, path, _gz, size in fake.encodings}
    assert sizes[("POST", "/v1/runs")] > 16 * 1024 and sizes[("PATCH", f"/v1/runs/{run.id}")] > 16 * 1024
    assert not [e for e in fake.encodings if e[2] and U.gzip_route(e[0], e[1]) is None]  # never a 415
    records = [gz for method, path, gz, _size in fake.encodings if path.endswith("/records")]
    assert records and all(records)  # still gzipped after the large create and PATCH


def test_gzip_routes() -> None:
    assert [U.gzip_route("POST", f"/v1/runs/run_abc/{tail}") for tail in ("records", "landscapes", "checkpoints", "probe-results")] == [
        "records", "landscapes", "checkpoints", "probe-results",
    ]
    assert U.gzip_route("POST", "/v1/probe-sets") == "probe-sets"
    for method, path in (("POST", "/v1/runs"), ("PATCH", "/v1/runs/run_abc"), ("POST", "/v1/runs/run_abc/finish"),
                         ("POST", "/v1/runs/run_abc/heartbeat"), ("POST", "/v1/runs/run_abc/files"), ("GET", "/v1/runs/run_abc/records")):
        assert U.gzip_route(method, path) is None, path


# --- the run's link follows the API it reports to ------------------------------------------------------------------


def test_a_run_links_to_the_dashboard_of_the_api_it_reports_to(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    """A run on a local or self-hosted API printed a link to Kaimei's production dashboard."""
    from kaimei.train import run as run_module

    monkeypatch.setattr(run_module._console, "original_stderr", lambda: __import__("sys").stderr)
    from _train_fake import BASE

    loud = dict(OPTIONS, quiet=False)
    monkeypatch.delenv("KAIMEI_DASHBOARD_URL", raising=False)
    local = kaimei.init(project="p", dir=tmp_path, client=FakeKaimei().client(), **loud)  # a local API
    said = capsys.readouterr().err
    assert local.url is None and "kaimei.ai" not in said
    assert BASE in said and f"/training/{local.id}" in said
    local.finish()
    monkeypatch.setenv("KAIMEI_BASE_URL", "http://127.0.0.1:8001")
    assert kaimei.init(project="p", dir=tmp_path, sync="offline", **OPTIONS).url is None
    kaimei.finish()
    production = kaimei.init(project="p", dir=tmp_path, sync="offline", base_url="https://api.kaimei.ai", **OPTIONS)
    assert production.url == f"https://dashboard.kaimei.ai/training/{production.id}"
    production.finish()
    monkeypatch.setenv("KAIMEI_DASHBOARD_URL", "http://localhost:5173/")
    named = kaimei.init(project="p", dir=tmp_path, sync="offline", **OPTIONS)
    assert named.url == f"http://localhost:5173/training/{named.id}"
    named.finish()


def test_a_watch_at_a_more_detailed_level_tells_kaimei(tmp_path: Path) -> None:
    """run.watch(..., detail="full") after init left the run's detail at "standard" in Kaimei."""
    torch = pytest.importorskip("torch")
    fake = FakeKaimei()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    run.watch(torch.nn.Linear(2, 1), detail="full")
    run.watch(torch.nn.Linear(2, 1), detail="metrics")  # less detailed: the run's level stays full
    run.finish()
    stored = fake.runs[run.id]
    assert stored["create"]["detail"] == "standard"
    assert [p["detail"] for p in stored["patches"] if "detail" in p] == ["full"]


# --- 7. plain torchrun: one run, not one per rank --------------------------------------------------------------------

RANK_SCRIPT = """
import os, sys
import torch  # a torchrun script has imported it
import kaimei
run = kaimei.init(project="p", sync=sys.argv[2], dir=sys.argv[1], console=False, hardware=False, environment=False, quiet=True)
print(run.id, run.sync, flush=True)
run.finish()
"""


def _ranks(tmp_path: Path, agent_store: bool, sync: str = "offline") -> list:
    """Two ranks as plain ``torchrun`` starts them (TORCHELASTIC_RUN_ID "none"), its agent's store hosted here
    (torchrun itself can't make its store on this Windows build of PyTorch, which lacks libuv)."""
    import datetime
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    store = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, use_libuv=False,
                                       timeout=datetime.timedelta(seconds=30))
    script = tmp_path / "worker.py"
    script.write_text(RANK_SCRIPT, encoding="utf-8")
    src = str(Path(kaimei.__file__).resolve().parents[1])
    procs = []
    for rank in range(2):
        env = dict(os.environ, PYTHONPATH=src, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(store.port), TORCHELASTIC_RUN_ID="none", TORCHELASTIC_RESTART_COUNT="0", USE_LIBUV="0")
        if agent_store:
            env["TORCHELASTIC_USE_AGENT_STORE"] = "True"
        else:
            env.pop("TORCHELASTIC_USE_AGENT_STORE", None)
        procs.append(subprocess.Popen([sys.executable, str(script), str(tmp_path / "runs"), sync], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    out = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=120)
        assert proc.returncode == 0, stderr[-2000:]
        out.append((stdout.split(), stderr))
    del store
    return out


def test_plain_torchrun_ranks_share_rank_0s_run(tmp_path: Path) -> None:
    """torchrun without --rdzv-id sets TORCHELASTIC_RUN_ID to "none": every rank made a run of its own, each
    counted against the plan. Rank 0's id now reaches the others through the store torchrun keeps for the job."""
    (zero, _err0), (one, _err1) = _ranks(tmp_path, agent_store=True)
    assert zero[0] == one[0] and zero[0].startswith("run_")
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == [zero[0], f"{zero[0]}.rank1"]


def test_ranks_with_nothing_to_share_an_id_by_keep_their_journals_local(tmp_path: Path) -> None:
    (zero, _err0), (one, err1) = _ranks(tmp_path, agent_store=False, sync="live")
    assert zero[0] != one[0]
    assert zero[1] == "live" and one[1] == "offline"  # no second run in Kaimei
    assert "Pass the same id=" in err1
