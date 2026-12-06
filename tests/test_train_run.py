"""The run: what ``log`` accepts and where it reads tensors, steps, the three sync modes, the context manager,
masking, the process's exit, and never raising into training."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import kaimei
from _train_fake import BASE, serve, wait_for
from kaimei.train import journal as J
from kaimei.train._mask import mask_argv, mask_config, scrub_text, strip_url_credentials
from kaimei.train._util import default_goal
from kaimei.train._values import QUANTILES, distribution

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


def _offline(tmp_path: Path, **options):
    return kaimei.init(dir=tmp_path, sync="offline", **{**OPTIONS, **options})


def _records(run):
    return list(J.JournalReader(run.dir).records())


def _scalars(run):
    out = {}
    for record in _records(run):
        if record.type == J.T_SCALARS:
            for key, steps, times, values in J.decode_scalars(record):
                out.setdefault(key, []).extend(zip(steps, values))
    return out


def _items(run, name):
    return [item for r in _records(run) if r.type == J.T_ITEMS for item in r.header.get(name, [])]


# --- import and the module-level API -------------------------------------------------------------------------------


def test_import_kaimei_stays_light() -> None:
    code = "import sys, kaimei; print('kaimei.train' in sys.modules, 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]
    code = "import sys, kaimei; kaimei.init; print('kaimei.train' in sys.modules, 'numpy' in sys.modules, 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "True" and out[2] == "False"


def test_module_level_functions_use_the_current_run(tmp_path: Path) -> None:
    run = _offline(tmp_path)
    assert kaimei.run is run
    kaimei.log({"train/loss": 1.0})
    kaimei.log({"train/loss": 0.5})
    kaimei.finish()
    assert kaimei.run is None
    assert _scalars(run)["train/loss"] == [(0, 1.0), (1, 0.5)]
    kaimei.log({"train/loss": 1.0})  # no run: nothing happens, nothing raises


def test_a_second_init_finishes_the_first(tmp_path: Path) -> None:
    first = _offline(tmp_path)
    second = _offline(tmp_path)
    assert first.finished and not second.finished and kaimei.run is second
    second.finish()


# --- values --------------------------------------------------------------------------------------------------------


def test_numbers_of_every_kind(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    run = _offline(tmp_path)
    run.log(
        {
            "a": 1,
            "b": 2.5,
            "c": True,
            "d": np.float32(0.25),
            "e": np.int64(7),
            "f": np.array(3.0),
            "g": float("nan"),
            "h": float("inf"),
            "nested": {"x": 1.0, "y": {"z": 2.0}},
            "none": None,
            "obj": object(),
        }
    )
    run.finish()
    values = {k: v[0][1] for k, v in _scalars(run).items()}
    assert values["a"] == 1.0 and values["b"] == 2.5 and values["c"] == 1.0 and values["d"] == 0.25
    assert values["e"] == 7.0 and values["f"] == 3.0 and math.isnan(values["g"]) and values["h"] == math.inf
    assert values["nested/x"] == 1.0 and values["nested/y/z"] == 2.0
    assert "none" not in values and "obj" not in values


def test_tensors_are_read_on_the_journal_thread_never_the_training_thread(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    reads = []
    original_item = torch.Tensor.item
    original_tolist = torch.Tensor.tolist
    original_float = torch.Tensor.__float__

    def item(self):
        reads.append(threading.current_thread().name)
        return original_item(self)

    def tolist(self):
        reads.append(threading.current_thread().name)
        return original_tolist(self)

    def to_float(self):
        reads.append(threading.current_thread().name)
        return original_float(self)

    monkeypatch.setattr(torch.Tensor, "item", item)
    monkeypatch.setattr(torch.Tensor, "tolist", tolist)
    monkeypatch.setattr(torch.Tensor, "__float__", to_float)
    run = _offline(tmp_path)
    loss = torch.tensor(2.0, requires_grad=True) * 1.5
    for i in range(50):
        run.log({"train/loss": loss + i, "train/lr": torch.tensor([0.1])})
    run.log({"weights": torch.randn(100)})
    assert reads == []  # nothing read while training
    assert wait_for(lambda: bool(reads), timeout=10)
    assert set(reads) == {"kaimei-journal"}
    run.finish()
    series = _scalars(run)
    assert [v for _s, v in series["train/loss"]] == [3.0 + i for i in range(50)]
    assert all(v == pytest.approx(0.1) for _s, v in series["train/lr"])
    # The graph is not kept alive: what was logged is detached.
    assert loss.grad_fn is not None


def test_an_in_place_update_after_logging_does_not_change_what_was_logged(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    run = _offline(tmp_path)
    total = torch.tensor(1.0)
    run.log({"total": total})
    total += 100
    run.finish()
    assert _scalars(run)["total"] == [(0, 1.0)]


def test_arrays_become_distributions(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    data = np.random.default_rng(0).normal(size=10_000)
    run = _offline(tmp_path)
    run.log({"weights": data, "listed": [1.0, 2.0, 3.0, 4.0], "with_nan": np.array([1.0, np.nan, 3.0])})
    run.finish()
    rows = {row["key"]: row for r in _records(run) if r.type == J.T_DISTS for row in J.decode_dists(r)}
    weights = rows["weights"]
    assert weights["quantiles"] == pytest.approx(np.quantile(data, QUANTILES).tolist())
    edges, counts = weights["hist"]
    assert len(edges) == 65 and len(counts) == 64 and sum(counts) == 10_000
    assert edges[0] == pytest.approx(data.min()) and edges[-1] == pytest.approx(data.max())
    assert rows["listed"]["quantiles"][0] == 1.0 and rows["listed"]["quantiles"][-1] == 4.0
    assert sum(rows["with_nan"]["hist"][1]) == 2


def test_the_plain_distribution_matches_numpy() -> None:
    np = pytest.importorskip("numpy")
    from kaimei.train._values import _distribution_plain

    data = np.random.default_rng(1).normal(size=999).tolist()
    plain_q, plain_h = _distribution_plain(data, True)
    numpy_q, numpy_h = distribution(data)
    assert plain_q == pytest.approx(numpy_q)
    assert plain_h[1] == numpy_h[1]


def test_images_text_and_tables_become_run_files(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    run = _offline(tmp_path)
    run.log(
        {
            "samples/image": kaimei.Image(np.random.default_rng(0).random((3, 8, 6)), caption="a"),
            "samples/text": "a generated sentence",
            "samples/table": kaimei.Table(columns=["x", "y"], data=[[1, "a"], [2, float("nan")]]),
        },
        step=7,
    )
    run.finish()
    files = [r.header for r in _records(run) if r.type == J.T_FILE]
    assert {f["kind"] for f in files} == {"media", "text", "table"}
    assert all(f["step"] == 7 for f in files)
    image = next(f for f in files if f["kind"] == "media")
    content = (run.dir / image["path"]).read_bytes()
    assert content[:8] == b"\x89PNG\r\n\x1a\n" and image["content_type"] == "image/png" and image["caption"] == "a"
    table = json.loads((run.dir / next(f for f in files if f["kind"] == "table")["path"]).read_text())
    assert table == {"columns": ["x", "y"], "data": [[1, "a"], [2, "NaN"]]}


# --- steps ---------------------------------------------------------------------------------------------------------


def test_steps_follow_wandb_without_an_adapter(tmp_path: Path) -> None:
    run = _offline(tmp_path)
    run.log({"a": 1.0})  # step 0
    run.log({"a": 2.0})  # step 1
    run.log({"b": 1.0}, commit=False)  # step 2, stays
    run.log({"a": 3.0})  # step 2
    run.log({"a": 4.0}, step=10)
    run.log({"a": 5.0})  # 10, then 11
    run.log({"a": 6.0})  # 11
    assert run.step == 12
    run.log({"val/loss": 0.3}, epoch=2)
    run.finish()
    series = _scalars(run)
    assert [s for s, _v in series["a"]] == [0, 1, 2, 10, 10, 11]
    assert series["b"] == [(2, 1.0)]
    assert series["axis/epoch"] == [(12, 2.0)]
    assert [(e["kind"], e["payload"]) for e in _items(run, "events")] == [("epoch", {"epoch": 2})]


def test_define_event_note_alert_dataset(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    run = _offline(tmp_path)
    run.define("val/auc")
    run.define("train/loss", goal="min", unit="nats")
    run.event("eval", accuracy=0.9)
    run.event("my-thing", detail=1)
    run.note("lowered the lr")
    run.alert("Too slow", "throughput fell", severity="low")
    fp = run.dataset("train", np.arange(10))
    assert fp.startswith("sha256:")
    assert run.dataset("named", "abc") == "abc"
    with pytest.raises(ValueError):
        run.define("x", goal="up")
    run.finish()
    assert _items(run, "defines") == [
        {"key": "val/auc", "goal": "max", "unit": None},
        {"key": "train/loss", "goal": "min", "unit": "nats"},
    ]
    events = _items(run, "events")
    assert [e["kind"] for e in events] == ["eval", "custom", "note"]
    assert events[1]["payload"] == {"name": "my-thing", "detail": 1}
    findings = _items(run, "findings")
    assert findings[0]["detector"] == "custom" and findings[0]["severity"] == "low"
    patches = [r.header for r in _records(run) if r.type == J.T_PATCH]
    assert patches[0]["environment"]["datasets"][-1] == {"name": "named", "fingerprint": "abc"}


def test_goal_defaults_follow_the_contract() -> None:
    assert default_goal("train/loss") == "min" and default_goal("val/rmse") == "min"
    assert default_goal("val/acc") == "max" and default_goal("rollout/reward") == "max"
    assert default_goal("system/cpu_percent") == "none"
    # Kaimei's own measurements have no better direction, whatever words they hold (found end to end).
    assert default_goal("opt/loss_scale") == "none" and default_goal("perf/steps_per_sec") == "none"


# --- sync modes ----------------------------------------------------------------------------------------------------


def test_offline_makes_no_request_until_kaimei_sync(fake, tmp_path: Path) -> None:
    from kaimei.train.sync import sync_journal

    client = fake.client()
    run = kaimei.init(dir=tmp_path, sync="offline", client=client, **OPTIONS)
    for i in range(1200):
        run.log({"train/loss": float(i)})
    run.finish()
    assert fake.log == []
    result = sync_journal(run.dir, client, progress=False)
    assert result.outcome == "uploaded" and result.points == 1200
    assert fake.runs[run.id]["create"]["sync"] == "offline"
    assert fake.runs[run.id]["status"] == "finished"


def test_after_reserves_the_id_at_start_and_uploads_at_the_end(fake, tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="after", client=fake.client(), **OPTIONS)
    assert fake.log == [("POST", "/v1/runs")]
    assert fake.runs[run.id]["create"]["sync"] == "after"
    for i in range(3000):
        run.log({"train/loss": float(i)})
    time.sleep(1.5)
    assert fake.log == [("POST", "/v1/runs")]  # nothing during training
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(3000))
    assert fake.runs[run.id]["status"] == "finished"


def test_after_shows_a_progress_bar(fake, tmp_path: Path) -> None:
    import io

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    screen = Terminal()
    run = kaimei.init(dir=tmp_path, sync="after", client=fake.client(), console=False, hardware=False, environment=False)
    run._stderr = screen
    for i in range(30_000):
        run.log({"train/loss": float(i)})
    run.finish()
    out = screen.getvalue()
    assert "uploading" in out and "30,000 of 30,000 points" in out and "done" in out


def test_live_without_a_key_only_writes_its_journal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("KAIMEI_API_KEY", raising=False)
    run = kaimei.init(dir=tmp_path, **OPTIONS)
    run.log({"train/loss": 1.0})
    run.finish()
    assert run._uploader is None
    assert _scalars(run)["train/loss"] == [(0, 1.0)]


def test_resume_continues_the_same_journal(fake, tmp_path: Path) -> None:
    client = fake.client()
    first = kaimei.init(dir=tmp_path, id="run_" + "d4" * 10, client=client, **OPTIONS)
    for i in range(5):
        first.log({"train/loss": float(i)})
    first.finish()
    again = kaimei.init(dir=tmp_path, id="run_" + "d4" * 10, client=client, **OPTIONS)
    assert again.dir == first.dir and again.writer == first.writer and again.step == 5
    again.log({"train/loss": 99.0})
    again.finish()
    assert fake.steps(again.id, "train/loss") == [0, 1, 2, 3, 4, 5]
    assert fake.runs[again.id]["creates"] == 2 and fake.runs[again.id]["create"]["resume"] is False
    assert fake.runs[again.id]["finishes"] == 2
    assert [e["kind"] for e in fake.runs[again.id]["events"]] == ["resume"]


def test_a_finish_with_an_unknown_model_still_finishes(fake, tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, client=fake.client(), **OPTIONS)
    run.log({"train/loss": 1.0})
    run.finish(model="no-such-model")
    assert fake.runs[run.id]["status"] == "finished"
    assert "model" not in fake.runs[run.id]["finish"]
    run2 = kaimei.init(dir=tmp_path, client=fake.client(), **OPTIONS)
    run2.finish(model="credit-risk", summary={"best": 1})
    assert fake.runs[run2.id]["finish"]["model"] == "credit-risk"
    assert fake.runs[run2.id]["finish"]["summary"] == {"best": 1}


# --- the end of a run ----------------------------------------------------------------------------------------------


def test_a_block_that_raises_marks_the_run_failed(fake, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        with kaimei.init(dir=tmp_path, client=fake.client(), **OPTIONS) as run:
            run.log({"train/loss": 1.0})
            raise ValueError("bad batch, token sk-" + "a" * 30)
    finish = fake.runs[run.id]["finish"]
    assert finish["status"] == "failed"
    assert finish["exit"]["exception"] == "ValueError" and finish["exit"]["code"] == 1
    assert "bad batch" in finish["exit"]["message"] and "sk-aaaa" not in finish["exit"]["message"]
    assert "raise ValueError" in finish["exit"]["traceback"]


def test_ctrl_c_in_a_block_marks_the_run_stopped(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        with _offline(tmp_path) as run:
            raise KeyboardInterrupt
    finish = [r.header for r in _records(run) if r.type == J.T_FINISH][0]
    assert finish["status"] == "stopped" and finish["exit"]["code"] == 130


EXIT_CHILD = textwrap.dedent(
    """
    import sys, kaimei
    run = kaimei.init(project="p", dir=sys.argv[1], id=sys.argv[2], base_url=sys.argv[3], api_key="km_test_fake",
                      hardware=False, environment=False)
    print("hello from training", flush=True)
    for i in range(100):
        run.log({"train/loss": 1.0 / (i + 1)})
    if sys.argv[4] == "raise":
        raise RuntimeError("diverged")
    """
)


@pytest.mark.parametrize("how, status", [("exit", "finished"), ("raise", "failed")])
def test_the_process_exit_finishes_an_open_run(fake, tmp_path: Path, how: str, status: str) -> None:
    server, url = serve(fake)
    try:
        run_id = "run_" + ("e5" if how == "exit" else "f6") * 10
        done = subprocess.run(
            [sys.executable, "-c", EXIT_CHILD, str(tmp_path), run_id, url, how], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == (0 if how == "exit" else 1), done.stderr
        server_run = fake.runs[run_id]
        assert server_run["status"] == status
        assert fake.steps(run_id, "train/loss") == list(range(100))
        assert any(line["text"] == "hello from training" for line in server_run["console"])
        if how == "raise":
            assert server_run["finish"]["exit"]["exception"] == "RuntimeError"
            assert "diverged" in server_run["finish"]["exit"]["message"]
    finally:
        server.stop()


# --- never raising ---------------------------------------------------------------------------------------------------


def test_nothing_raises_into_training(tmp_path: Path, monkeypatch) -> None:
    run = _offline(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(run._journal, "append", broken)
    run.log({"train/loss": 1.0})
    run.log({"bad": object()})
    run.log("not a dict")  # type: ignore[arg-type]
    run.event("note", text=object())
    run.config["x"] = object()
    run.config.update(None)
    run.summary["s"] = object()
    run.note(None)  # type: ignore[arg-type]
    run.dataset("d", object())
    run.watch(object())
    run._flush()
    run.finish()
    run.finish()  # twice is fine
    run.log({"train/loss": 2.0})  # after finish: ignored


def test_invalid_arguments_to_init_are_said_at_once(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        kaimei.init(dir=tmp_path, sync="sometimes")
    with pytest.raises(ValueError):
        kaimei.init(dir=tmp_path, detail="everything")
    with pytest.raises(ValueError):
        kaimei.init(dir=tmp_path, id="my run")


def test_a_full_buffer_drops_points_instead_of_waiting(tmp_path: Path, monkeypatch) -> None:
    from kaimei.train import run as run_module

    monkeypatch.setattr(run_module, "MAX_PENDING", 100)
    run = _offline(tmp_path)
    with run._flush_lock:  # the journal thread is stuck
        for i in range(500):
            run.log({"x": float(i)})
        assert run._dropped > 0
    run.finish()


# --- config, environment, masking -----------------------------------------------------------------------------------


def test_secret_looking_config_values_are_masked() -> None:
    config = {
        "lr": 0.1,
        "api_key": "abc123",
        "apiKey": "abc",
        "hub_token": "hf_" + "a" * 34,
        "max_tokens": 512,
        "key_dim": 64,
        "pad_token": "[PAD]",
        "eos_token": "</s>",
        "db": {"password": "hunter2", "host": "db.local"},
        "note": "uses sk-" + "b" * 30,
        "credentials": {"user": "me"},
        "url": "https://user:pa55@example.com/x",
    }
    masked = mask_config(config)
    assert masked["lr"] == 0.1 and masked["max_tokens"] == 512 and masked["key_dim"] == 64
    assert masked["api_key"] == masked["apiKey"] == masked["hub_token"] == "***"
    assert masked["pad_token"] == "[PAD]" and masked["eos_token"] == "</s>"
    assert masked["db"] == {"password": "***", "host": "db.local"}
    assert masked["credentials"] == {"user": "***"}
    assert masked["note"] == "uses ***"
    assert masked["url"] == "https://user:***@example.com/x"


def test_command_lines_are_masked() -> None:
    argv = ["train.py", "--lr", "0.1", "--api-key", "abc", "--token=xyz", "--max-tokens", "512", "WANDB_API_KEY=k", "ghp_" + "c" * 36]
    assert mask_argv(argv) == ["train.py", "--lr", "0.1", "--api-key", "***", "--token=***", "--max-tokens", "512", "WANDB_API_KEY=***", "***"]


def test_console_text_is_scrubbed() -> None:
    text = "auth Bearer abcdefghijklmnop and km_live_" + "x" * 20 + " password=swordfish AKIA" + "A" * 16
    assert scrub_text(text) == "auth Bearer *** and *** password=*** ***"
    assert strip_url_credentials("https://bob:ghp_abc@github.com/org/repo.git") == "https://github.com/org/repo.git"
    assert strip_url_credentials("git@github.com:org/repo.git") == "git@github.com:org/repo.git"


def test_console_lines_are_captured_scrubbed_and_restored(tmp_path: Path, capsys) -> None:
    import sys as system

    before = system.stdout
    run = kaimei.init(dir=tmp_path, sync="offline", hardware=False, environment=False, quiet=True)
    print("step 1 loss 0.5")
    print("token hf_" + "z" * 34)
    system.stdout.write("progress 10%\rprogress 100%\n")
    run.finish()
    assert system.stdout is before
    lines = [c["text"] for c in _items(run, "console") if c["stream"] == "stdout"]
    assert lines == ["step 1 loss 0.5", "token ***", "progress 100%"]
    assert "step 1 loss 0.5" in capsys.readouterr().out  # the terminal still shows it


def test_a_tee_outlives_its_run_for_threads_still_printing(tmp_path: Path, capsys) -> None:
    """print() holds only a borrowed reference to sys.stdout while it writes, so a thread printing (an on_finding
    callback) while the run finishes used a freed Tee: AttributeError, then an access violation on Windows (found end
    to end). The Tee is kept alive, and once retired it only writes through."""
    import gc
    import sys as system
    import weakref

    from kaimei.train.capture.console import Tee

    run = kaimei.init(dir=tmp_path, sync="offline", hardware=False, environment=False, quiet=True)
    tee = system.stdout
    assert isinstance(tee, Tee)
    alive = weakref.ref(tee)
    del tee
    run.finish()
    gc.collect()
    retired = alive()
    assert retired is not None and retired.active is False
    retired.write("after the run\n")
    retired.flush()
    assert "after the run" in capsys.readouterr().out
    assert not [c for c in _items(run, "console") if c["text"] == "after the run"]
    # A Tee that never had its stream (a copy made without __init__) fails plainly, not by endless recursion.
    blank = Tee.__new__(Tee)
    with pytest.raises(AttributeError):
        blank.flush()


def test_the_environment_is_captured_without_environment_variables(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SECRET_THING", "do-not-send")
    monkeypatch.setattr(sys, "argv", ["train.py", "--password", "pw"])
    run = kaimei.init(dir=tmp_path, sync="offline", console=False, hardware=False, quiet=True)
    run.finish()
    manifest = J.read_manifest(run.dir)
    env = dict(manifest["create"]["environment"])
    for record in _records(run):
        if record.type == J.T_PATCH:
            env.update(record.header.get("environment") or {})
    assert env["argv"] == ["train.py", "--password", "***"] and env["program"] == "train.py"
    assert env["python"] and env["os"] and "packages" in env and "kaimei" in env["packages"]
    assert "do-not-send" not in json.dumps(env)
    if env.get("git"):
        assert "@" not in (env["git"].get("remote") or "").split("//", 1)[-1].split("/", 1)[0] or "git@" in env["git"]["remote"]


def test_hardware_is_sampled_under_system(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("psutil")
    from kaimei.train import run as run_module

    monkeypatch.setattr(run_module, "HARDWARE_INTERVAL", 0.2)
    run = kaimei.init(dir=tmp_path, sync="offline", console=False, environment=False, quiet=True)
    assert wait_for(lambda: run._flush() or "system/cpu_percent" in _scalars(run), timeout=15)
    run.finish()
    assert "system/memory_percent" in _scalars(run)


def test_other_ranks_log_hardware_but_not_metrics(tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", rank=1, world_size=2, id="run_" + "77" * 10, **OPTIONS)
    run.log({"train/loss": 1.0})
    run._system({"cpu_percent": 5.0})
    run.finish()
    assert run.dir.name.endswith(".rank1")
    assert set(_scalars(run)) == {"system/rank1/cpu_percent"}
    assert J.read_manifest(run.dir)["rank"] == 1


def test_ranks_of_one_job_share_a_run_id(monkeypatch) -> None:
    from kaimei.train.run import _shared_id

    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job-42")
    assert _shared_id(4) == _shared_id(4) and _shared_id(4).startswith("run_") and len(_shared_id(4)) == 24
    assert _shared_id(1) is None


def test_the_module_tree_of_a_torch_model(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.capture import module_tree

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    model[2].bias.requires_grad_(False)
    tree = module_tree(model)
    assert tree["framework"] == "pytorch" and tree["param_count"] == 4 * 8 + 8 + 8 * 2 + 2
    names = {m["name"]: m for m in tree["modules"]}
    assert names[""]["parent"] is None and names["0"]["parent"] == ""
    assert names["0"]["params"] == [
        {"name": "0.weight", "shape": [8, 4], "trainable": True},
        {"name": "0.bias", "shape": [8], "trainable": True},
    ]
    assert names["2"]["params"][1]["trainable"] is False
    run = _offline(tmp_path)
    run.watch(model)
    run.finish()
    patch = [r.header for r in _records(run) if r.type == J.T_PATCH][0]
    assert patch["module_tree"]["param_count"] == tree["param_count"]


def test_config_updates_are_patches(tmp_path: Path) -> None:
    import argparse

    run = _offline(tmp_path, config=argparse.Namespace(lr=0.1, secret_key="s3cr3t"))
    assert dict(run.config) == {"lr": 0.1, "secret_key": "***"}
    run.config["batch_size"] = 32
    run.config.epochs = 3
    run.config.update({"password": "x"}, warmup=10)
    run.tags = ["baseline"]
    run.notes = "first try"
    run.name = "renamed"
    run.finish()
    patches = [r.header for r in _records(run) if r.type == J.T_PATCH]
    merged = patches[0]
    assert merged["config"] == {"batch_size": 32, "epochs": 3, "password": "***", "warmup": 10}
    assert merged["tags"] == ["baseline"] and merged["notes"] == "first try" and merged["name"] == "renamed"
    assert run.config.lr == 0.1


def test_runs_resource(fake) -> None:
    client = fake.client()
    run_id = "run_" + "99" * 10
    fake._create({"id": run_id, "sync": "live"})
    fake.runs[run_id]["scalars"]["train/loss"] = [(0, 1, 0.5)]
    page = client.runs.list(limit=5)
    assert [r.id for r in page.items] == [run_id]
    assert client.runs.get(run_id).status == "running"
    assert client.runs.stop(run_id).stop_requested is True
    zipped = client.runs.export(run_id)
    assert zipped[:2] == b"PK"
    assert client.runs.update(run_id, tags=["x"]).id == run_id
    assert client.runs.delete(run_id).deleted is True
    assert BASE.startswith("https://")


def test_scipy_callback_logs_iterations_and_stops(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    optimize = pytest.importorskip("scipy.optimize")

    def rosen(x):
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

    run = _offline(tmp_path)
    result = optimize.minimize(rosen, np.zeros(3), method="BFGS", callback=run.scipy_callback())
    series = _scalars(run) if run._flush() is None else {}
    losses = [v for _s, v in series["train/loss"]]
    assert len(losses) == result.nit and losses[-1] == pytest.approx(result.fun, rel=1e-6)
    assert "opt/step_size" in series
    with_gradient = optimize.minimize(rosen, np.zeros(3), method="trust-constr", callback=run.scipy_callback())
    run._flush()
    assert "opt/grad_norm" in _scalars(run) and with_gradient.nit > 1
    run._stop_requested = True
    stopped = optimize.minimize(rosen, np.zeros(3), method="BFGS", callback=run.scipy_callback())
    assert stopped.nit == 1
    # A method that hands the callback only the point (TNC, COBYLA, and SLSQP in older SciPy) gets the objective from
    # fun=, and isn't stopped: only a method that takes StopIteration is. SciPy's rewritten SLSQP now takes it, so
    # the point-only call is made here directly rather than through a method.
    old_style = run.scipy_callback(fun=rosen)
    old_style(np.zeros(3))
    run._flush()
    assert _scalars(run)["train/loss"][-1][1] == pytest.approx(rosen(np.zeros(3)))
    run.finish()


def test_journals_land_under_kaimei_dir_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KAIMEI_DIR", str(tmp_path / "elsewhere"))
    run = kaimei.init(sync="offline", **OPTIONS)
    run.finish()
    assert run.dir.parent == tmp_path / "elsewhere"
    assert os.path.exists(run.dir / "manifest.json")
