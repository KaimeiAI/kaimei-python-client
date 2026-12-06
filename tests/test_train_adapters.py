"""Each framework adapter on a tiny real training run (skipped when the framework isn't installed): what it logs,
under which keys, and that it stops the framework's loop when the run is asked to stop."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from kaimei.train.export import read_journals
from kaimei.train.journal import find_journals

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


def _autolog(tmp_path: Path, *frameworks: str) -> None:
    kaimei.autolog(list(frameworks) or None, sync="offline", dir=str(tmp_path), **QUIET)


def _runs(tmp_path: Path) -> List[Dict[str, Any]]:
    out = []
    for directory in find_journals(tmp_path):
        data = read_journals([directory])
        series: Dict[str, List[Any]] = {}
        for row in data["series"]:
            series.setdefault(row["key"], []).append((row["step"], row["value"]))
        data["by_key"] = series
        data["dir"] = directory
        out.append(data)
    return out


def _one(tmp_path: Path) -> Dict[str, Any]:
    runs = _runs(tmp_path)
    assert len(runs) == 1, [r["run"].get("name") for r in runs]
    return runs[0]


# --- PyTorch ---------------------------------------------------------------------------------------------------------


def test_pytorch_plain_loop(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    kaimei.autolog("pytorch")
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    x, y = torch.randn(64, 3), torch.randn(64, 1)
    losses = []
    for step in range(30):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        run.log({"train/acc": 0.5})
    assert run.step == 30
    run.finish()
    data = _one(tmp_path)["by_key"]
    # The step counts updates: what describes update k (its loss, lr, gradient norm) is at k, and so is what the
    # loop logs after optimizer.step().
    assert [s for s, _v in data["train/loss"]] == list(range(1, 31))
    assert [v for _s, v in data["train/loss"]] == pytest.approx(losses)
    assert [s for s, _v in data["train/acc"]] == list(range(1, 31))
    lrs = dict(data["opt/lr"])
    assert lrs[1] == pytest.approx(0.1) and lrs[11] == pytest.approx(0.05) and lrs[21] == pytest.approx(0.025)
    assert [s for s, _v in data["opt/grad_norm"]] == list(range(1, 31))
    assert {v for _s, v in data["opt/clipped"]} <= {0.0, 1.0}
    assert "opt/momentum" in data and "perf/steps_per_sec" in data


def test_pytorch_stands_down_when_the_loop_logs_its_own_loss(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    kaimei.autolog("pytorch")
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(5):
        optimizer.zero_grad()
        loss = model(torch.randn(8, 2)).pow(2).mean()
        loss.backward()
        run.log({"train/loss": loss})
        optimizer.step()
    run.finish()
    data = _one(tmp_path)["by_key"]
    assert [s for s, _v in data["train/loss"]] == [0, 1, 2, 3, 4]  # once per step, the loop's own


def test_pytorch_amp_loss_scale(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    try:
        scaler = torch.amp.GradScaler("cpu")
    except Exception:  # pragma: no cover - older torch
        pytest.skip("no CPU GradScaler")
    if not getattr(scaler, "_enabled", False):
        pytest.skip("GradScaler disabled on CPU here")
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    kaimei.autolog("pytorch")
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    losses = []
    for _ in range(3):
        optimizer.zero_grad()
        loss = model(torch.randn(4, 2)).pow(2).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    run.finish()
    data = _one(tmp_path)["by_key"]
    assert len(data["opt/loss_scale"]) == 3 and data["opt/loss_scale"][0][1] > 1
    assert {v for _s, v in data["opt/skipped"]} <= {0.0, 1.0}
    # train/loss is the loss the loop computed, not scaler.scale(loss) (65,536 times larger; found end to end).
    assert [v for _s, v in data["train/loss"]] == pytest.approx(losses)


def test_pytorch_amp_overflow_is_no_nonfinite_gradient(tmp_path: Path) -> None:
    """A GradScaler's overflow (an infinite norm of the gradients it just unscaled; it skips that step) is healthy
    mixed precision: it is no point of opt/grad_norm and no non_finite finding (found end to end: every AMP run
    with clipping got a critical non_finite)."""
    torch = pytest.importorskip("torch")
    try:
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0**127)
    except Exception:  # pragma: no cover - older torch
        pytest.skip("no CPU GradScaler")
    if not getattr(scaler, "_enabled", False):
        pytest.skip("GradScaler disabled on CPU here")
    torch.manual_seed(0)
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    kaimei.autolog("pytorch")
    found = []
    run.on_finding(found.append)
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x, y = torch.randn(16, 4) * 10, torch.randn(16, 1) * 10
    for _ in range(8):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    run.finish()
    data = _one(tmp_path)
    by_key = data["by_key"]
    assert 1.0 in {v for _s, v in by_key["opt/skipped"]}  # the scaler did overflow and skip
    assert by_key["opt/grad_norm"] and all(v == v and abs(v) != float("inf") for _s, v in by_key["opt/grad_norm"])
    assert not [f for f in found if getattr(f, "detector", None) == "non_finite" or (isinstance(f, dict) and f.get("detector") == "non_finite")]


def test_autolog_hooks_frameworks_imported_later(tmp_path: Path) -> None:
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        f"""
        import kaimei, sys
        kaimei.autolog(sync="offline", dir={str(tmp_path)!r}, console=False, hardware=False, environment=False, quiet=True)
        assert "xgboost" not in sys.modules
        import numpy as np, xgboost
        dtrain = xgboost.DMatrix(np.random.rand(50, 3), label=np.random.randint(0, 2, 50))
        xgboost.train({{"objective": "binary:logistic"}}, dtrain, 3, evals=[(dtrain, "train")])
        """
    )
    pytest.importorskip("xgboost")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    data = _one(tmp_path)
    assert [s for s, _v in data["by_key"]["train/logloss"]] == [0, 1, 2]
    assert data["run"]["source"] == "autolog" and data["run"]["framework"] == "xgboost"


# --- Lightning -------------------------------------------------------------------------------------------------------


def _lightning_module(L, torch):
    class Tiny(L.LightningModule):
        def __init__(self, lr: float = 0.05) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.layer = torch.nn.Linear(4, 1)

        def training_step(self, batch, batch_idx):
            x, y = batch
            loss = torch.nn.functional.mse_loss(self.layer(x), y)
            self.log("train_loss", loss)
            return loss

        def validation_step(self, batch, batch_idx):
            x, y = batch
            self.log("val_loss", torch.nn.functional.mse_loss(self.layer(x), y))

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

    data = torch.utils.data.TensorDataset(torch.randn(64, 4), torch.randn(64, 1))
    return Tiny(), torch.utils.data.DataLoader(data, batch_size=8), torch.utils.data.DataLoader(data, batch_size=16)


def _trainer(L, tmp_path: Path, **options):
    return L.Trainer(
        default_root_dir=str(tmp_path / "pl"),
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        log_every_n_steps=1,
        accelerator="cpu",
        **options,
    )


def test_lightning(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    L = pytest.importorskip("lightning.pytorch")
    _autolog(tmp_path, "lightning", "pytorch")
    module, train, val = _lightning_module(L, torch)
    trainer = _trainer(L, tmp_path, max_epochs=2, logger=False)
    trainer.fit(module, train, val)
    data = _one(tmp_path)
    series = data["by_key"]
    assert data["run"]["source"] == "autolog" and data["run"]["framework"] == "lightning"
    assert data["run"]["status"] == "finished"
    assert len(series["train_loss"]) == 16 and len(series["val_loss"]) == 2
    assert [v for _s, v in series["axis/epoch"]][-1] == 1
    assert "opt/lr" in series
    assert "train/loss" not in series  # the PyTorch adapter stays quiet inside Lightning
    assert data["run"]["config"]["lr"] == 0.05
    assert data["run"]["module_tree"]["framework"] == "pytorch"
    kinds = [e["kind"] for e in data["events"]]
    assert kinds.count("epoch") == 2 and kinds.count("eval") == 2


def test_lightning_stops_when_asked(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    L = pytest.importorskip("lightning.pytorch")
    from kaimei.train.adapters.lightning import classes

    built = classes("lightning.pytorch")
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)

    class Stopper(L.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step == 3:
                run._stop_requested = True

    module, train, val = _lightning_module(L, torch)
    trainer = _trainer(L, tmp_path, max_epochs=5, logger=built["KaimeiLogger"](run=run), callbacks=[Stopper(), built["KaimeiCallback"]()])
    trainer.fit(module, train, val)
    assert trainer.global_step < 10
    run.finish()
    assert _one(tmp_path)["run"]["status"] == "stopped"


# --- Hugging Face ----------------------------------------------------------------------------------------------------


def _hf_parts(tmp_path: Path, **args: Any):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    config = transformers.BertConfig(
        vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, num_labels=2
    )
    model = transformers.BertForSequenceClassification(config)

    class Data(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, index: int):
            return {"input_ids": torch.tensor([1, 2, 3, index % 7 + 4]), "labels": torch.tensor(index % 2)}

    arguments = transformers.TrainingArguments(
        output_dir=str(tmp_path / "hf"),
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        logging_steps=1,
        report_to=[],
        save_strategy="no",
        eval_strategy="epoch",
        use_cpu=True,
        hub_token="hf_" + "q" * 34,
        **args,
    )
    return transformers, model, arguments, Data()


def test_transformers_trainer(tmp_path: Path) -> None:
    transformers, model, arguments, data = _hf_parts(tmp_path, num_train_epochs=2)
    _autolog(tmp_path, "transformers", "pytorch")
    trainer = transformers.Trainer(model=model, args=arguments, train_dataset=data, eval_dataset=data)
    trainer.train()
    run = _one(tmp_path)
    series = run["by_key"]
    assert [s for s, _v in series["train/loss"]] == list(range(1, 9))
    assert "opt/lr" in series and "opt/grad_norm" in series and "axis/epoch" in series
    assert len(series["eval/loss"]) == 2
    assert "train_runtime" in run["run"]["summary"]
    assert run["run"]["config"]["hub_token"] in ("***", "<HUB_TOKEN>")
    assert run["run"]["config"]["model_config"]["hidden_size"] == 16
    assert run["run"]["module_tree"]["param_count"] > 0
    assert run["run"]["framework"] == "transformers" and run["run"]["status"] == "finished"


def test_transformers_fp16_overflow_is_no_nonfinite_gradient(tmp_path: Path) -> None:
    """With fp16 the trainer's GradScaler overflows by design (it skips that step): the infinite grad_norm the trainer
    logs then is no point of opt/grad_norm. Without fp16 a non-finite norm is a real one and is kept."""
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from kaimei.train.adapters.transformers import callback_class

    for fp16 in (True, False):
        folder = tmp_path / ("fp16" if fp16 else "fp32")
        run = kaimei.init(dir=folder, sync="offline", **QUIET)
        callback = callback_class()(run=run)
        state = SimpleNamespace(global_step=8, is_world_process_zero=True)
        callback.on_log(SimpleNamespace(fp16=fp16), state, SimpleNamespace(), logs={"loss": 0.7, "grad_norm": float("inf")})
        state.global_step = 16
        callback.on_log(SimpleNamespace(fp16=fp16), state, SimpleNamespace(), logs={"loss": 0.6, "grad_norm": 1.5})
        run.finish()
        series = _one(folder)["by_key"]
        assert [v for _s, v in series["train/loss"]] == pytest.approx([0.7, 0.6])
        norms = [v for _s, v in series["opt/grad_norm"]]
        assert norms == ([1.5] if fp16 else [float("inf"), 1.5])


def test_transformers_stops_when_asked(tmp_path: Path) -> None:
    transformers, model, arguments, data = _hf_parts(tmp_path, num_train_epochs=5)
    from kaimei.train.adapters.transformers import callback_class

    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)

    class Stopper(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                run._stop_requested = True

    trainer = transformers.Trainer(
        model=model, args=arguments, train_dataset=data, eval_dataset=data, callbacks=[Stopper(), callback_class()(run=run)]
    )
    trainer.train()
    assert trainer.state.global_step == 2
    run.finish()


def test_accelerate_tracker(tmp_path: Path) -> None:
    pytest.importorskip("accelerate")
    from accelerate import Accelerator

    from kaimei.train.adapters.accelerate import tracker_class

    tracker = tracker_class()(sync="offline", dir=str(tmp_path), **QUIET)
    accelerator = Accelerator(log_with=tracker, cpu=True)
    accelerator.init_trackers("demo", config={"lr": 0.1, "token": "secret-ish"})
    for step in range(3):
        accelerator.log({"train/loss": 1.0 / (step + 1), "label": "text"}, step=step)
    accelerator.end_training()
    run = _one(tmp_path)
    assert run["by_key"]["train/loss"] == [(0, 1.0), (1, 0.5), (2, pytest.approx(1 / 3))]
    assert run["run"]["config"] == {"lr": 0.1, "token": "***"}
    assert run["run"]["status"] == "finished"


# --- Keras -----------------------------------------------------------------------------------------------------------


def _keras():
    import importlib.util
    import sys

    # Keras 3 defaults to TensorFlow; where only PyTorch is installed, it runs on PyTorch.
    if (
        "keras" not in sys.modules
        and "KERAS_BACKEND" not in os.environ
        and importlib.util.find_spec("tensorflow") is None
        and importlib.util.find_spec("torch") is not None
    ):
        os.environ["KERAS_BACKEND"] = "torch"
    keras = pytest.importorskip("keras")
    if keras.backend.backend() not in ("torch", "jax", "tensorflow", "numpy"):
        pytest.skip("no Keras backend")
    return keras


def test_keras_fit(tmp_path: Path) -> None:
    keras = _keras()
    np = pytest.importorskip("numpy")
    _autolog(tmp_path, "keras", "pytorch")
    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.01), loss="mse", metrics=["mae"])
    x, y = np.random.rand(64, 4).astype("float32"), np.random.rand(64, 1).astype("float32")
    model.fit(x, y, batch_size=16, epochs=2, validation_split=0.25, verbose=0)
    run = _one(tmp_path)
    series = run["by_key"]
    assert [s for s, _v in series["train/loss"]] == list(range(6))  # 48 rows / 16, two epochs
    assert [v for _s, v in series["axis/epoch"]] == [1, 2]
    assert "val/loss" in series and "val/mae" in series and "train/epoch_loss" in series and "opt/lr" in series
    assert "train/loss" in series and all(s < 6 for s, _v in series["train/loss"])
    assert run["run"]["module_tree"]["framework"] == "keras"
    assert run["run"]["framework"] == "keras"


def test_keras_stops_when_asked(tmp_path: Path) -> None:
    keras = _keras()
    np = pytest.importorskip("numpy")
    from kaimei.train.adapters.keras import callback_class

    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run._stop_requested = True
    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    history = model.fit(np.random.rand(32, 2), np.random.rand(32, 1), batch_size=8, epochs=10, verbose=0, callbacks=[callback_class()(run=run)])
    assert len(history.epoch) == 1
    run.finish()


# --- Boosting --------------------------------------------------------------------------------------------------------


def _binary(n: int = 200):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 4))
    return x, (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)


def test_xgboost(tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    x, y = _binary()
    _autolog(tmp_path, "xgboost")
    dtrain, dvalid = xgboost.DMatrix(x[:150], label=y[:150]), xgboost.DMatrix(x[150:], label=y[150:])
    xgboost.train({"objective": "binary:logistic", "max_depth": 3}, dtrain, 6, evals=[(dtrain, "train"), (dvalid, "eval")])
    run = _one(tmp_path)
    series = run["by_key"]
    assert [s for s, _v in series["train/logloss"]] == list(range(6)) and len(series["valid/logloss"]) == 6
    assert all(v >= 0 for _s, v in series["tree/gain"]) and max(v for _s, v in series["tree/depth"]) <= 3
    assert all(v >= 1 for _s, v in series["tree/leaves"]) and "tree/round_time" in series
    assert run["run"]["config"]["xgboost"]["max_depth"] == "3"
    assert run["run"]["status"] == "finished"


def test_xgboost_sklearn_api_and_stop(tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    _autolog(tmp_path, "xgboost")
    model = xgboost.XGBClassifier(n_estimators=4, max_depth=2)
    model.fit(x, y, eval_set=[(x, y)], verbose=False)
    run._stop_requested = True
    stopped = xgboost.train({"objective": "binary:logistic"}, xgboost.DMatrix(x, label=y), 50)
    assert stopped.num_boosted_rounds() == 1
    run.finish()
    series = _one(tmp_path)["by_key"]
    assert len(series["valid/logloss"]) == 4


def test_lightgbm(tmp_path: Path) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    x, y = _binary()
    _autolog(tmp_path, "lightgbm")
    train = lightgbm.Dataset(x[:150], label=y[:150])
    valid = lightgbm.Dataset(x[150:], label=y[150:], reference=train)
    lightgbm.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, train, 5, valid_sets=[train, valid], valid_names=["train", "valid"])
    run = _one(tmp_path)
    series = run["by_key"]
    assert [s for s, _v in series["train/binary_logloss"]] == list(range(5)) and len(series["valid/binary_logloss"]) == 5
    assert all(v <= 4 for _s, v in series["tree/leaves"]) and "tree/gain" in series
    assert run["run"]["status"] == "finished"
    # Its parameters are the run's config, as with XGBoost (found end to end: a LightGBM run's config was empty).
    params = run["run"]["config"]["lightgbm"]
    assert params["objective"] == "binary" and params["num_leaves"] == 4


def test_lightgbm_stops_when_asked(tmp_path: Path) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    from kaimei.train.adapters.lightgbm import KaimeiCallback

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run._stop_requested = True
    booster = lightgbm.train({"objective": "binary", "verbose": -1}, lightgbm.Dataset(x, label=y), 50, callbacks=[KaimeiCallback(run=run)])
    assert booster.current_iteration() == 1
    run.finish()


def test_catboost(tmp_path: Path) -> None:
    catboost = pytest.importorskip("catboost")
    x, y = _binary()
    _autolog(tmp_path, "catboost")
    model = catboost.CatBoostClassifier(iterations=5, depth=2, verbose=False, train_dir=str(tmp_path / "cb"))
    model.fit(x[:150], y[:150], eval_set=(x[150:], y[150:]))
    run = _one(tmp_path)
    series = run["by_key"]
    assert [s for s, _v in series["train/Logloss"]] == list(range(5)) and len(series["valid/Logloss"]) == 5
    assert run["run"]["status"] == "finished"


def test_catboost_stops_when_asked(tmp_path: Path) -> None:
    catboost = pytest.importorskip("catboost")
    from kaimei.train.adapters.catboost import KaimeiCallback

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run._stop_requested = True
    model = catboost.CatBoostClassifier(iterations=50, verbose=False, train_dir=str(tmp_path / "cb"))
    model.fit(x, y, callbacks=[KaimeiCallback(run=run)])
    assert model.tree_count_ == 1
    run.finish()


# --- scikit-learn ------------------------------------------------------------------------------------------------------


def test_sklearn_fit_and_search(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GridSearchCV
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y = _binary()
    _autolog(tmp_path, "sklearn")
    StandardScaler().fit(x)  # a lone transformer is not a training run
    MLPClassifier(hidden_layer_sizes=(5,), max_iter=20, random_state=0).fit(x, y)
    mlp = next(r for r in _runs(tmp_path))
    assert len(_runs(tmp_path)) == 1
    assert [s for s, _v in mlp["by_key"]["train/loss"]] == list(range(20))
    assert mlp["run"]["config"]["estimator"] == "MLPClassifier" and mlp["run"]["config"]["params"]["max_iter"] == 20
    assert mlp["run"]["summary"]["fit_time_seconds"] > 0
    assert mlp["run"]["module_tree"]["framework"] == "sklearn"

    search = GridSearchCV(
        make_pipeline(StandardScaler(), MLPClassifier(max_iter=5, random_state=0)),
        {"mlpclassifier__alpha": [1e-4, 1e-2], "mlpclassifier__hidden_layer_sizes": [(3,), (4,)]},
        cv=2,
        return_train_score=True,
    )
    search.fit(x, y)
    runs = _runs(tmp_path)
    searches = [r for r in runs if r["run"].get("name") == "GridSearchCV"]
    candidates = [r for r in runs if r["run"].get("job_type") == "search-candidate"]
    assert len(searches) == 1 and len(candidates) == 4 and len(runs) == 6
    group = searches[0]["run"]["group"]
    assert group and all(c["run"]["group"] == group for c in candidates)
    assert all(c["run"]["parent_run_id"] == searches[0]["run"]["id"] for c in candidates)
    assert all("val/score" in c["by_key"] and "train/score" in c["by_key"] for c in candidates)
    assert sorted(c["run"]["config"]["mlpclassifier__alpha"] for c in candidates) == [1e-4, 1e-4, 1e-2, 1e-2]
    assert "best_params" in searches[0]["run"]["summary"]


def test_sklearn_partial_fit_logs_into_the_open_run(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import SGDClassifier
    from sklearn.neural_network import MLPRegressor

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    _autolog(tmp_path, "sklearn")
    sgd, mlp = SGDClassifier(), MLPRegressor(hidden_layer_sizes=(3,))
    for _ in range(4):
        sgd.partial_fit(x, y, classes=[0, 1])
        mlp.partial_fit(x, y.astype(float))
    run.finish()
    series = _one(tmp_path)["by_key"]
    assert len(series["perf/step_time"]) == 8 and len(series["train/loss"]) == 4


# --- Optuna ----------------------------------------------------------------------------------------------------------


def test_optuna_trials_are_runs(tmp_path: Path) -> None:
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _autolog(tmp_path, "optuna")

    def objective(trial):
        x = trial.suggest_float("x", -2, 2)
        for step in range(3):
            trial.report((x - step) ** 2, step)
        if trial.number == 2:
            raise optuna.TrialPruned()
        kaimei.log({"inside/value": x})
        return (x - 1) ** 2

    study = optuna.create_study(study_name="tune-x", direction="minimize")
    study.optimize(objective, n_trials=3)
    runs = sorted(_runs(tmp_path), key=lambda r: r["run"]["name"])
    assert [r["run"]["name"] for r in runs] == ["trial-0", "trial-1", "trial-2"]
    assert {r["run"]["group"] for r in runs} == {"tune-x"} and {r["run"]["job_type"] for r in runs} == {"trial"}
    assert [r["run"]["status"] for r in runs] == ["finished", "finished", "stopped"]
    assert all([s for s, _v in r["by_key"]["objective"]] == [0, 1, 2] for r in runs)
    assert all("x" in r["run"]["config"] for r in runs)
    assert "inside/value" in runs[0]["by_key"]  # what the objective logs lands in its trial's run
    assert runs[0]["run"]["summary"]["value"] == pytest.approx((runs[0]["run"]["config"]["x"] - 1) ** 2)


# --- Stable-Baselines3 -------------------------------------------------------------------------------------------------


def test_stable_baselines3(tmp_path: Path) -> None:
    sb3 = pytest.importorskip("stable_baselines3")
    pytest.importorskip("gymnasium")
    _autolog(tmp_path, "stable_baselines3")
    model = sb3.A2C("MlpPolicy", "CartPole-v1", n_steps=8, seed=0, device="cpu")
    model.learn(total_timesteps=160, log_interval=1)
    run = _one(tmp_path)
    series = run["by_key"]
    assert "train/value_loss" in series and "time/fps" in series
    assert all(s % 8 == 0 for s, _v in series["train/value_loss"])
    assert run["run"]["config"]["algorithm"] == "A2C" and run["run"]["module_tree"]["param_count"] > 0
    assert run["run"]["status"] == "finished"


def test_stable_baselines3_stops_when_asked(tmp_path: Path) -> None:
    sb3 = pytest.importorskip("stable_baselines3")
    from kaimei.train.adapters.sb3 import classes

    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run._stop_requested = True
    model = sb3.A2C("MlpPolicy", "CartPole-v1", n_steps=8, seed=0, device="cpu")
    model.learn(total_timesteps=10_000, callback=classes()["KaimeiCallback"](run=run))
    assert model.num_timesteps <= 8
    run.finish()


# --- TensorBoard ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["torch.utils.tensorboard", "tensorboardX"])
def test_tensorboard_writers_are_mirrored(tmp_path: Path, module: str) -> None:
    np = pytest.importorskip("numpy")
    if module == "torch.utils.tensorboard":
        pytest.importorskip("torch")
    tb = pytest.importorskip(module)
    _autolog(tmp_path / "journals", "tensorboard")
    writer = tb.SummaryWriter(str(tmp_path / "logs" / "exp1"))
    for step in range(5):
        writer.add_scalar("Loss/train", 1.0 / (step + 1), step)
        writer.add_scalars("acc", {"train": 0.5, "val": 0.4}, step)
    writer.add_histogram("weights", np.random.default_rng(0).normal(size=500), 4)
    writer.add_text("note", "hello", 4)
    writer.add_image("img", np.random.default_rng(0).random((3, 4, 4)), 4)
    writer.add_hparams({"lr": 0.1, "depth": 3}, {"hparam/accuracy": 0.9})
    writer.close()
    run = _one(tmp_path / "journals")
    series = run["by_key"]
    assert [s for s, _v in series["Loss/train"]] == list(range(5)) and len(series["acc/val"]) == 5
    assert "hparam/accuracy" not in series  # add_hparams' own scalars are not logged twice
    assert run["distributions"][0]["key"] == "weights" and run["distributions"][0]["step"] == 4
    assert sorted(f["kind"] for f in run["files"]) == ["media", "text"]
    assert run["run"]["config"] == {"lr": 0.1, "depth": 3} and run["run"]["summary"]["hparam/accuracy"] == 0.9
    assert run["run"]["name"] == "exp1" and run["run"]["source"] == "tensorboard" and run["run"]["status"] == "finished"


def _write_events(folder: Path, steps: int = 4) -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("tensorboard")  # PyTorch's SummaryWriter needs it (not Kaimei's minimal reader)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(folder))
    for step in range(steps):
        writer.add_scalar("train/loss", 2.0 / (step + 1), step)
    writer.add_histogram("w", np.random.default_rng(0).normal(size=300), steps - 1)
    writer.add_text("t", "some text", 0)
    writer.add_hparams({"lr": 0.01}, {"m": 1.0}, run_name=".")
    writer.close()
    del torch


@pytest.mark.parametrize("reader", ["tensorboard", "minimal"])
def test_tensorboard_event_files_become_runs(tmp_path: Path, monkeypatch, reader: str) -> None:
    from kaimei.train.importers import tensorboard as T

    logs = tmp_path / "logs"
    _write_events(logs / "a")
    _write_events(logs / "b", steps=2)
    if reader == "minimal":
        monkeypatch.setattr(T, "parser", lambda: T.parse_event_minimal)
    else:
        pytest.importorskip("tensorboard")
    runs = T.mirror(logs, sync="offline", dir=str(tmp_path / "journals"), quiet=True)
    assert sorted(r.name for r in runs) == ["logs/a", "logs/b"]
    by_name = {r["run"]["name"]: r for r in _runs(tmp_path / "journals")}
    assert [s for s, _v in by_name["logs/a"]["by_key"]["train/loss"]] == [0, 1, 2, 3]
    assert by_name["logs/a"]["by_key"]["train/loss"][1][1] == pytest.approx(1.0)
    assert [s for s, _v in by_name["logs/b"]["by_key"]["train/loss"]] == [0, 1]
    dist = by_name["logs/a"]["distributions"][0]
    assert dist["key"] == "w" and len(dist["quantiles"]) == 9 and sum(dist["hist"][1]) == pytest.approx(300, abs=2)
    assert [f["kind"] for f in by_name["logs/a"]["files"]] == ["text"]
    if reader == "tensorboard":
        assert by_name["logs/a"]["run"]["config"] == {"lr": 0.01}
    # Mirroring again continues the same runs and adds nothing twice.
    _write_events(logs / "a", steps=1)
    T.mirror(logs, sync="offline", dir=str(tmp_path / "journals"), quiet=True)
    again = {r["run"]["name"]: r for r in _runs(tmp_path / "journals")}
    assert len(again["logs/a"]["by_key"]["train/loss"]) == 5 and len(again["logs/b"]["by_key"]["train/loss"]) == 2


def test_tensorboard_follow_tails_new_events(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorboard")
    from torch.utils.tensorboard import SummaryWriter

    from kaimei.train.importers import tensorboard as T

    logs = tmp_path / "logs"
    writer = SummaryWriter(str(logs / "live"))
    writer.add_scalar("loss", 1.0, 0)
    writer.flush()
    import threading

    def more() -> None:
        import time

        time.sleep(0.6)
        writer.add_scalar("loss", 0.5, 1)
        writer.flush()

    threading.Thread(target=more).start()
    T.mirror(logs, follow=True, poll=0.1, max_seconds=2.0, sync="offline", dir=str(tmp_path / "journals"), quiet=True)
    writer.close()
    run = _one(tmp_path / "journals")
    assert run["by_key"]["loss"] == [(0, 1.0), (1, 0.5)]
    del torch


def test_sklearn_methods_stay_as_available_as_they_were(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.neural_network import MLPClassifier

    _autolog(tmp_path, "sklearn")
    assert not hasattr(MLPClassifier(solver="lbfgs"), "partial_fit")
    assert hasattr(MLPClassifier(solver="adam"), "partial_fit")
    import inspect

    assert "sample_weight" in inspect.signature(__import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression.fit).parameters
