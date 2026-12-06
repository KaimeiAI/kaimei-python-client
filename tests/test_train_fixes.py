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
