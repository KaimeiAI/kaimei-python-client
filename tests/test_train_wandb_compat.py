"""``kaimei.compat.wandb``: an unmodified W&B script with one changed import lands in Kaimei, ``install()`` catches
the Hugging Face trainer's ``report_to="wandb"``, unsupported calls warn once and never stop training, and
``tee=True`` keeps writing to W&B (a recording stand-in, and the real package offline)."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from _train_fake import serve

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def shim():
    import kaimei.compat.wandb as wandb

    wandb._reset()
    yield wandb
    if wandb.run is not None:
        wandb.finish()
    wandb._reset()


def _env(url: str, tmp_path: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env.update(
        KAIMEI_API_KEY="km_test_fake",
        KAIMEI_BASE_URL=url,
        KAIMEI_DIR=str(tmp_path / "journals"),
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]),
        WANDB_MODE="online",
        HTTP_PROXY="http://127.0.0.1:9",
        HTTPS_PROXY="http://127.0.0.1:9",
        NO_PROXY="127.0.0.1,localhost",
    )
    env.pop("WANDB_PROJECT", None)
    return env


W_AND_B_SCRIPT = """
    import numpy as np
    import kaimei.compat.wandb as wandb       # the one changed line (was: import wandb)

    run = wandb.init(project="credit-risk", name="baseline", config={"lr": 0.01, "api_key": "sk-abcdefghijklmnop"},
                     tags=["baseline"], notes="first try")
    wandb.config.update({"batch_size": 32})
    wandb.config.epochs = 3
    wandb.define_metric("val/auc", summary="max")
    wandb.define_metric("val/*", step_metric="epoch")
    for epoch in range(3):
        for i in range(5):
            wandb.log({"train/loss": 1.0 / (epoch * 5 + i + 1)})
        wandb.log({"epoch": epoch, "val/auc": 0.7 + epoch / 10, "val/loss": 0.5 - epoch / 10})
    wandb.log({"weights": wandb.Histogram(np.random.default_rng(0).normal(size=1000)),
               "sample": wandb.Image(np.zeros((8, 8, 3))),
               "preds": wandb.Table(columns=["input", "label"], data=[["a", 1], ["b", 0]])})
    wandb.log({"clip": wandb.Video(np.zeros((1, 3, 4, 4)))})     # not supported: warns once, records nothing
    wandb.log({"chart": wandb.plot.line_series(xs=[0, 1], ys=[[1, 2]])})
    wandb.alert(title="AUC is low", text="val/auc under 0.9", level=wandb.AlertLevel.WARN)
    wandb.summary["best_auc"] = 0.9
    import os, pathlib
    weights = pathlib.Path(os.environ["KAIMEI_DIR"]).parent / "model.pt"
    weights.write_bytes(b"weights")
    artifact = wandb.Artifact("model", type="model")
    artifact.add_file(str(weights))
    run.log_artifact(artifact, aliases=["best"])
    wandb.save("*.pt")
    print("RUN", run.id, wandb.run.name, wandb.run.url)
    wandb.finish()
    print("AFTER", wandb.run)
"""


def test_an_unmodified_wandb_script_lands_in_kaimei(fake, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    server, url = serve(fake, port=0)
    try:
        script = tmp_path / "train.py"
        script.write_text(textwrap.dedent(W_AND_B_SCRIPT), encoding="utf-8")
        out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=_env(url, tmp_path), timeout=180)
    finally:
        server.stop()
    assert out.returncode == 0, out.stderr[-3000:]
    assert "AFTER None" in out.stdout
    [stored] = fake.runs.values()
    create = stored["create"]
    assert create["source"] == "wandb" and create["project"] == "credit-risk" and create["name"] == "baseline"
    assert create["tags"] == ["baseline"] and create["notes"] == "first try"
    assert stored["config"]["lr"] == 0.01 and stored["config"]["api_key"] == "***"
    assert stored["config"]["batch_size"] == 32 and stored["config"]["epochs"] == 3
    loss = stored["scalars"]["train/loss"]
    assert [s for s, _t, _v in loss] == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16]
    # The epoch is a chart axis, not the step: validation points stay on the run's own steps.
    assert [(s, v) for s, _t, v in stored["scalars"]["val/auc"]] == [(5, pytest.approx(0.7)), (11, pytest.approx(0.8)), (17, pytest.approx(0.9))]
    assert [v for _s, _t, v in stored["scalars"]["axis/epoch"]] == [0, 1, 2]
    assert {"key": "val/auc", "goal": "max", "unit": None} in stored["defines"]
    assert len(stored["dists"]["weights"]) == 1
    kinds = {f["key"]: f["kind"] for f in stored["files"]}
    assert kinds == {"sample": "media", "preds": "table"}
    assert stored["summary"]["best_auc"] == 0.9 and stored["status"] == "finished"
    [alert] = stored["findings"]
    assert alert["detector"] == "custom" and alert["severity"] == "medium" and alert["title"] == "AUC is low"
    warned = [line for line in out.stderr.splitlines() if "isn't supported by kaimei.compat.wandb" in line]
    assert len(warned) == len(set(warned)) and any("Video" in line for line in warned) and any("save" in line for line in warned)
    assert any("plot" in line for line in warned) and not any("Artifact" in line for line in warned)
    [version] = list(fake.artifact_versions.values())
    assert version["status"] == "ready" and [e["path"] for e in version["manifest"]] == ["model.pt"]
    assert version["aliases"] == ["latest", "best"] and version["run"] == stored["id"]


def test_install_catches_the_hugging_face_trainer(fake, tmp_path: Path, shim, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    monkeypatch.setenv("WANDB_PROJECT", "hf-demo")
    shim.install(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    assert importlib.util.find_spec("wandb") is not None
    import wandb  # noqa: F401 - what the trainer's integration does

    assert sys.modules["wandb"] is shim and wandb is shim
    from wandb.sdk.lib.config_util import ConfigError  # what the trainer's setup imports

    assert issubclass(ConfigError, Exception)
    config = transformers.BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, num_labels=2)
    model = transformers.BertForSequenceClassification(config)

    class Data(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, index: int):
            return {"input_ids": torch.tensor([1, 2, 3, index % 7 + 4]), "labels": torch.tensor(index % 2)}

    arguments = transformers.TrainingArguments(
        output_dir=str(tmp_path / "hf"), per_device_train_batch_size=4, logging_steps=1, report_to="wandb",
        save_strategy="no", eval_strategy="epoch", num_train_epochs=2, use_cpu=True, run_name="bert-tiny",
    )
    trainer = transformers.Trainer(model=model, args=arguments, train_dataset=Data(), eval_dataset=Data())
    assert any(type(c).__name__ == "WandbCallback" for c in trainer.callback_handler.callbacks)
    trainer.train()
    shim.finish()
    [stored] = fake.runs.values()
    assert stored["create"]["source"] == "wandb" and stored["create"]["project"] == "hf-demo"
    assert stored["create"]["name"] == "bert-tiny"
    # The trainer's global step is W&B's step metric for every key, so Kaimei's steps are the trainer's.
    assert [s for s, _t, _v in stored["scalars"]["train/loss"]] == list(range(1, 9))
    assert len(stored["scalars"]["eval/loss"]) == 2 and "train/learning_rate" in stored["scalars"]
    assert stored["config"]["per_device_train_batch_size"] == 4 and stored["config"]["model/num_parameters"] > 0
    assert "train_runtime" in stored["summary"]
    assert stored["status"] == "finished"


def test_install_and_uninstall_put_wandb_back(shim) -> None:
    before = sys.modules.get("wandb")
    shim.install()
    assert shim.installed() and sys.modules["wandb"] is shim
    import wandb.integration.anything as anything  # any submodule a library asks for

    assert callable(anything.whatever)
    shim.uninstall()
    assert not shim.installed() and sys.modules.get("wandb") is before
    assert "wandb.integration.anything" not in sys.modules


def test_unsupported_calls_warn_once_and_never_raise(fake, tmp_path: Path, shim, caplog) -> None:
    shim.configure(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        shim.log({"x": 1})  # before init: nothing, said once
        run = shim.init(project="p")
        for _ in range(3):
            shim.save("model.pt")
            shim.use_artifact("data:latest").download()
            run.log_code(".")
            shim.plot.confusion_matrix(probs=None)
            with shim.Artifact("a", type="dataset").new_file("x.txt") as handle:
                handle.write("ignored")
        assert isinstance(shim.Video(object()), shim.Video)
        shim.finish()
    messages = [r.getMessage() for r in caplog.records]
    assert sum("wandb.save isn't supported" in m for m in messages) == 1
    assert sum("can't use artifact data:latest" in m for m in messages) == 1  # an artifact Kaimei doesn't have
    assert sum("wandb.log was called before wandb.init()" in m for m in messages) == 1
    assert fake.runs and list(fake.runs.values())[0]["status"] == "finished"


def test_modes_ids_and_the_context_manager(fake, tmp_path: Path, shim) -> None:
    shim.configure(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    disabled = shim.init(mode="disabled")
    shim.log({"x": 1.0})
    assert disabled.disabled and disabled.url is None
    shim.finish()
    resumed = shim.init(project="p", id="abc12345", resume="allow")
    assert resumed._kaimei.id == "run_abc12345" and resumed.id == "abc12345"
    shim.finish()
    with pytest.raises(RuntimeError):
        with shim.init(project="p", id="def67890") as run:
            run.log({"loss": 1.0})
            raise RuntimeError("boom")
    assert fake.runs["run_def67890"]["status"] == "failed"
    offline = shim.init(project="p", mode="offline")
    shim.log({"loss": 0.5})
    shim.finish()
    assert offline.offline and offline._kaimei.id not in fake.runs
    assert shim.run is None


def _recording_wandb() -> Tuple[types.ModuleType, List[Tuple[Any, ...]]]:
    calls: List[Tuple[Any, ...]] = []
    real = types.ModuleType("wandb")

    class Recorder:
        def __init__(self, name: str) -> None:
            self.name = name

        def update(self, *args: Any, **kwargs: Any) -> None:
            calls.append((f"{self.name}.update", args, kwargs))

    class Image:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(("Image", args, kwargs))

    def function(name: str):
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, args, kwargs))
            return f"real-{name}"

        return call

    for name in ("init", "log", "finish", "define_metric", "watch", "alert", "login"):
        setattr(real, name, function(name))
    real.config = Recorder("config")  # type: ignore[attr-defined]
    real.summary = Recorder("summary")  # type: ignore[attr-defined]
    real.Image = Image  # type: ignore[attr-defined]
    real.AlertLevel = types.SimpleNamespace(INFO="INFO", WARN="WARN", ERROR="ERROR")  # type: ignore[attr-defined]
    return real, calls


def test_tee_writes_to_wandb_as_well(fake, tmp_path: Path, shim, monkeypatch) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    real, calls = _recording_wandb()
    monkeypatch.setitem(sys.modules, "wandb", real)
    shim.configure(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    run = shim.init(project="p", config={"lr": 0.1}, tee=True)
    assert run._real_run == "real-init"
    shim.config.update({"batch": 8})
    shim.define_metric("val/acc", goal="maximize")
    shim.log({"loss": 0.5, "img": shim.Image(np.zeros((4, 4)))})
    shim.summary["best"] = 1
    shim.alert("t", "x", level=shim.AlertLevel.ERROR)
    shim.finish()
    names = [c[0] for c in calls]
    assert names == ["init", "config.update", "define_metric", "Image", "log", "summary.update", "alert", "finish"]
    assert calls[0][2]["project"] == "p" and calls[0][2]["config"] == {"lr": 0.1}
    assert calls[4][1][0]["loss"] == 0.5 and calls[6][2]["level"] == "ERROR"
    stored = fake.runs[run._kaimei.id]
    assert stored["config"] == {"lr": 0.1, "batch": 8} and [v for _s, _t, v in stored["scalars"]["loss"]] == [0.5]


def test_tee_survives_wandb_failing(fake, tmp_path: Path, shim, monkeypatch, caplog) -> None:
    real, _calls = _recording_wandb()

    def broken(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("W&B is down")

    real.log = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", real)
    shim.configure(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run = shim.init(project="p", tee=True)
        for i in range(3):
            shim.log({"loss": float(i)})
        shim.finish()
    assert sum("W&B (tee) failed in wandb.log" in r.getMessage() for r in caplog.records) == 1
    assert [v for _s, _t, v in fake.runs[run._kaimei.id]["scalars"]["loss"]] == [0.0, 1.0, 2.0]


def test_install_with_tee_keeps_the_real_wandb_working_offline(tmp_path: Path) -> None:
    """The real package, offline (no network), behind install(tee=True): both W&B and Kaimei record the run."""
    pytest.importorskip("wandb")
    code = textwrap.dedent(
        """
        import os, sys
        import kaimei.compat.wandb as shim
        shim.install(tee=True, sync="offline", console=False, hardware=False, environment=False, quiet=True)
        import wandb
        assert wandb is shim
        run = wandb.init(project="p", name="both")
        for i in range(5):
            wandb.log({"loss": 1.0 / (i + 1)})
        wandb.finish()
        from kaimei.train.export import read_journals
        from kaimei.train.journal import find_journals
        [journal] = find_journals(os.environ["KAIMEI_DIR"])
        data = read_journals([journal])
        print("KAIMEI", sorted({row["key"] for row in data["series"]}), data["run"]["status"])
        print("WANDB", sorted(os.listdir(os.path.join(os.environ["WANDB_DIR"], "wandb"))))
        """
    )
    env = _env("http://127.0.0.1:9", tmp_path)
    env.update(WANDB_MODE="offline", WANDB_DIR=str(tmp_path), WANDB_SILENT="true", WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-3000:]
    assert "KAIMEI ['loss'] finished" in out.stdout
    assert any(line.startswith("WANDB") and "offline-run-" in line for line in out.stdout.splitlines())


def test_the_shim_imports_neither_wandb_nor_a_framework() -> None:
    code = "import sys, kaimei.compat.wandb as w; print('wandb' in sys.modules, 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]


def test_find_spec_and_import_wait_for_install(shim) -> None:
    assert importlib.util.find_spec("kaimei.compat.wandb") is not None
    shim.install()
    try:
        spec = importlib.util.find_spec("wandb")
        assert spec is not None and importlib.import_module("wandb") is shim
    finally:
        shim.uninstall()
