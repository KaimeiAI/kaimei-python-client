"""Checkpoints and probe sets (phase 6): each checkpoint upload mode against the fake Kaimei (the structure through
the same code as ``client.models.upload_structure``), quota refusals that never reach training, offline runs sent by
``kaimei sync``, and probe predictions computed here for PyTorch, scikit-learn, XGBoost, LightGBM and Keras."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from kaimei.train import journal as J
from kaimei.train.sync import sync_journal

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


def _live(fake, tmp_path: Path, **options: Any):
    return kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **{**OPTIONS, **options})


def _records(run, rtype: int) -> List[Dict[str, Any]]:
    return [r.header for r in J.JournalReader(run.dir).records() if r.type == rtype]


def _net(torch: Any, inputs: int = 4, outputs: int = 3, hidden: int = 8) -> Any:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, outputs))


# --- checkpoints --------------------------------------------------------------------------------------------------


def test_checkpoint_none_records_the_steps_metrics_and_the_local_path(fake, tmp_path: Path) -> None:
    run = _live(fake, tmp_path)
    for step in range(5):
        run.log({"train/loss": 1.0 / (step + 1), "system/cpu_percent": 50.0})
    run.log({"val/loss": 0.7}, step=4)
    made = run.checkpoint(label="epoch-0", upload="none", path=tmp_path / "ckpt.pt", metrics={"val/auc": 0.9})
    run.finish()
    assert made is not None and made.step == 5 and made.structure is False
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    assert checkpoint["upload"] == "none" and checkpoint["model"] is None and checkpoint["label"] == "epoch-0"
    assert checkpoint["local_path"] == str(tmp_path / "ckpt.pt")
    # The last value of each series at the step; hardware is left out; given metrics win.
    assert checkpoint["metrics"] == {"train/loss": 0.2, "val/loss": 0.7, "val/auc": 0.9}
    events = [e for e in fake.runs[run.id]["events"] if e["kind"] == "checkpoint"]
    assert events and events[0]["payload"]["label"] == "epoch-0" and events[0]["payload"]["path"].endswith("ckpt.pt")


def test_checkpoint_auto_sends_the_structure_with_weights_summarised(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    model = _net(torch)
    run = _live(fake, tmp_path)
    run.log({"train/loss": 0.5})
    made = run.checkpoint(model, label="epoch-1")
    run.finish()
    assert made is not None and made.upload == "auto" and made.structure is True
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    assert checkpoint["upload"] == "auto" and checkpoint["model"] is not None
    stored = fake.models_made[checkpoint["model"]["id"]]
    spec = stored["structure"]
    assert spec["weights"] == "summary" and stored["tensors"] == {}
    weights = [layer["weight"] for layer in spec["layers"] if "weight" in layer]
    # Shapes (and statistics, for tensors of 256 values or more), never the values.
    assert weights and all(isinstance(w, dict) and "$shape" in w and "$tensor" not in w for w in weights)
    assert spec["metadata"]["training_run"] == run.id and spec["metadata"]["checkpoint"] == "epoch-1"


def test_checkpoint_of_a_conv_net_reads_it_where_it_computes(fake, tmp_path: Path) -> None:
    """The example a checkpoint's structure is read with is made on the module's device and in its float type: a
    CNN training on a GPU had every checkpoint refused ("weight is on cuda:0, ... other tensors on cpu"; found end to
    end). Double precision stands in for the GPU here; the mode the loop left the model in is kept."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3),
    ).double()
    model.train()
    run = _live(fake, tmp_path)
    run.log({"train/loss": 0.5})
    made = run.checkpoint(model, label="epoch-0", structure={"input_shape": [1, 1, 8, 8]})
    run.finish()
    assert made is not None and made.structure is True
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    assert checkpoint["model"] is not None
    assert model.training and all(layer.training for layer in model.modules())


def test_checkpoint_structure_sends_every_weight_through_the_structure_upload(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    model = _net(torch, inputs=300, outputs=2, hidden=300)  # 90,000 weights: uploaded as a binary tensor
    run = _live(fake, tmp_path)
    run.checkpoint(model, label="best", upload="structure")
    run.finish()
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    stored = fake.models_made[checkpoint["model"]["id"]]
    assert "weights" not in stored["structure"] or stored["structure"]["weights"] != "summary"
    assert len(stored["tensors"]) == 1
    [(key, tensor)] = stored["tensors"].items()
    assert tensor["shape"] == "300,300" and tensor["dtype"] == "f32"
    first, second = _weights(stored["structure"])[:2]
    assert first["$tensor"] == key
    expected = model[2].weight.detach().numpy()
    assert np.allclose(_values(np, second), expected, atol=1e-6)


def _weights(structure: Dict[str, Any]) -> List[Any]:
    """A structure's weights in order: its layers' own (Kaimei's readers), or its graph's constants (the ONNX route,
    which a PyTorch model takes when onnx is installed)."""
    if "layers" in structure:
        return [layer["weight"] for layer in structure["layers"] if "weight" in layer]
    return [value for name, value in structure["graph"]["constants"].items() if name.endswith("weight")]


def _values(np: Any, held: Any) -> Any:
    """A weight's numbers, however the structure holds them: a list, base64 float32 (``$b64``) or ``data``."""
    import base64

    if isinstance(held, dict) and "$b64" in held:
        return np.frombuffer(base64.b64decode(held["$b64"]), dtype=np.float32).reshape(held["shape"])
    if isinstance(held, dict) and "data" in held:
        return np.asarray(held["data"], dtype=np.float32).reshape(held["shape"])
    return np.asarray(held, dtype=np.float32)


def test_checkpoint_results_sends_probe_predictions_only(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _net(torch)
    x = torch.randn(10, 4)
    run = _live(fake, tmp_path)
    run.probe(x, labels=[i % 3 for i in range(10)], every="checkpoint")
    run.checkpoint(model, upload="results")
    run.finish()
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    assert checkpoint["model"] is None and checkpoint["upload"] == "results"
    [results] = fake.runs[run.id]["probe_results"]
    assert results["checkpoint"] == checkpoint["id"] and len(results["predictions"]) == 10


def test_a_quota_refusal_warns_once_and_keeps_the_metrics(fake, tmp_path: Path, caplog) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    fake.checkpoint_quota = 1
    model = _net(torch)
    run = _live(fake, tmp_path)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        for epoch in range(3):
            run.log({"train/loss": 1.0 - epoch / 10})
            run.checkpoint(model, label=f"epoch-{epoch}")
        run.finish()
    rows = fake.runs[run.id]["checkpoints"]
    assert [c["label"] for c in rows] == ["epoch-0", "epoch-1", "epoch-2"]
    assert [c["model"] is not None for c in rows] == [True, False, False]
    assert [c["metrics"]["train/loss"] for c in rows] == [1.0, 0.9, 0.8]
    said = [r for r in caplog.records if "Checkpoint structures used up" in r.getMessage()]
    assert len(said) == 1 and fake.runs[run.id]["status"] == "finished"


def test_a_model_kaimei_cannot_read_still_gets_its_checkpoint(fake, tmp_path: Path, caplog) -> None:
    run = _live(fake, tmp_path)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        made = run.checkpoint(object(), label="odd")
    run.finish()
    assert made is not None and made.structure is False
    assert fake.runs[run.id]["checkpoints"][0]["model"] is None
    assert any("couldn't read object's structure" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError):
        run.checkpoint(upload="everything")


def test_an_offline_run_sends_its_checkpoints_and_probes_with_kaimei_sync(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    model = _net(torch)
    x = torch.randn(6, 4)
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    probe = run.probe(x, labels=[0, 1, 2, 0, 1, 2], model=model)
    for epoch in range(2):
        run.log({"train/loss": 1.0, "val/loss": 0.5}, epoch=epoch)  # a new epoch: the probe set is evaluated
        run.checkpoint(model, label=f"epoch-{epoch}")
    run.finish()
    assert fake.runs == {}
    assert len(_records(run, J.T_CHECKPOINT)) == 2 and len(_records(run, J.T_PROBE_SET)) == 1
    result = sync_journal(run.dir, fake.client(max_retries=0), progress=False)
    assert result.outcome == "uploaded"
    stored = fake.runs[run.id]
    assert [c["label"] for c in stored["checkpoints"]] == ["epoch-0", "epoch-1"]
    assert all(c["model"] for c in stored["checkpoints"]) and len(fake.models_made) == 2
    # Steps 0 (epoch 0), 1 (its checkpoint; epoch 1 begins at the same step, with the same weights, so it isn't
    # evaluated twice) and 2 (the second checkpoint), all of one registered set.
    assert [r["step"] for r in stored["probe_results"]] == [0, 1, 2] and len(fake.probe_sets) == 1
    assert [bool(r["checkpoint"]) for r in stored["probe_results"]] == [False, True, True]
    assert probe.evaluations == 3
    # Sending again stores nothing twice.
    again = sync_journal(run.dir, fake.client(max_retries=0), progress=False)
    assert again.outcome == "up to date" and len(fake.runs[run.id]["checkpoints"]) == 2


def test_a_lost_answer_does_not_make_a_second_checkpoint(fake, tmp_path: Path) -> None:
    run = _live(fake, tmp_path)
    fake.chaos_path = "/checkpoints"
    fake.chaos = ["drop-after"]
    run.checkpoint(label="once", upload="none")
    run.finish()
    assert [c["label"] for c in fake.runs[run.id]["checkpoints"]] == ["once"]  # the retry carried the same key


def test_an_api_without_the_routes_keeps_them_in_the_journal(fake, tmp_path: Path, caplog) -> None:
    fake.no_understanding_routes = True
    run = _live(fake, tmp_path)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run.log({"train/loss": 1.0})
        run.checkpoint(label="x", upload="none")
        run.log({"train/loss": 0.5})
        run.finish()
    assert fake.runs[run.id]["status"] == "finished" and fake.values(run.id, "train/loss") == [1.0, 0.5]
    assert sum("has no checkpoint routes yet" in r.getMessage() for r in caplog.records) == 1


# --- probes ---------------------------------------------------------------------------------------------------------


def test_torch_classifier_probes(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _net(torch)
    x = torch.randn(7, 4)
    labels = [0, 1, 2, 0, 1, 2, 1]
    run = _live(fake, tmp_path, project="credit-risk")
    probe = run.probe(x, labels=labels, ids=[f"ex{i}" for i in range(7)], model=model, name="hard-cases")
    run.evaluate_probes(step=3)
    run.finish()
    [registered] = fake.probe_sets.values()
    assert registered["name"] == "hard-cases" and registered["task"] == "classification" and registered["size"] == 7
    assert registered["example_ids"] == [f"ex{i}" for i in range(7)] and registered["labels"] == labels
    assert registered["classes"] == [0, 1, 2] and registered["project"] == "credit-risk"
    assert registered["fingerprint"] == probe.fingerprint and probe.fingerprint.startswith("sha256:")
    [results] = fake.runs[run.id]["probe_results"]
    assert results["probe_set"] == registered["id"] and results["step"] == 3 and results["checkpoint"] is None
    expected = torch.softmax(model(x), dim=1).detach().numpy()
    assert len(results["predictions"]) == 7 and all(len(row) == 3 for row in results["predictions"])
    flat = [p for row in results["predictions"] for p in row]
    assert flat == pytest.approx(expected.ravel().tolist(), abs=1e-5)
    assert results["losses"] == pytest.approx([-math.log(expected[i][labels[i]]) for i in range(7)], abs=1e-4)
    assert model.training  # evaluating put it back in training mode
    assert not any(f.get("key", "").startswith("probes/") for f in fake.runs[run.id]["files"])  # inputs stayed here


def test_torch_regression_probes_and_inputs_sent_only_when_asked(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    model = _net(torch, outputs=1)
    x = torch.randn(5, 4)
    run = _live(fake, tmp_path)
    run.probe(x, labels=[0.5, 1.5, -0.2, 3.3, 0.1], model=model, name="targets", send_inputs=True)
    run.evaluate_probes(step=1)
    run.finish()
    [registered] = fake.probe_sets.values()
    assert registered["task"] == "regression" and registered["classes"] is None
    [results] = fake.runs[run.id]["probe_results"]
    expected = model(x).detach().numpy().ravel()
    assert results["predictions"] == pytest.approx(expected.tolist(), abs=1e-5)
    assert results["losses"][0] == pytest.approx((expected[0] - 0.5) ** 2, abs=1e-4)
    [inputs] = [f for f in fake.runs[run.id]["files"] if f.get("key") == "probes/targets/inputs"]
    assert inputs["name"].endswith(".npy")


def test_sklearn_probes_after_fit_and_partial_fit(fake, tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sklearn = pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression, SGDRegressor

    del sklearn
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = np.array(["no", "yes"])[(x[:, 0] > 0).astype(int)]
    run = _live(fake, tmp_path)
    kaimei.autolog("sklearn")
    probe = run.probe(x[:8], labels=y[:8])
    LogisticRegression().fit(x, y)
    regressor = SGDRegressor(random_state=0)
    target = x @ np.array([1.0, -2.0, 0.5])
    second = run.probe(x[:4], labels=target[:4], name="reg", task="regression")
    for _ in range(3):
        regressor.partial_fit(x, target)
    run.finish()
    rows = fake.runs[run.id]["probe_results"]
    first = [r for r in rows if r["probe_set"] == fake_id(fake, probe.name)]
    assert len(first) >= 1 and all(len(p) == 2 and abs(sum(p) - 1) < 1e-4 for p in first[0]["predictions"])
    registered = next(p for p in fake.probe_sets.values() if p["name"] == probe.name)
    assert registered["classes"] == ["no", "yes"] and registered["task"] == "classification"
    regression = [r for r in rows if r["probe_set"] == fake_id(fake, second.name)]
    assert len(regression) >= 3 and all(isinstance(v, float) for v in regression[-1]["predictions"])


def fake_id(fake, name: str) -> str:
    return next(p["id"] for p in fake.probe_sets.values() if p["name"] == name)


def test_xgboost_probes_at_the_current_round(fake, tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype(int)
    run = _live(fake, tmp_path)
    kaimei.autolog("xgboost")
    run.probe(x[:6], labels=y[:6].tolist())
    booster = xgboost.train({"objective": "binary:logistic", "max_depth": 2}, xgboost.DMatrix(x, label=y), 4)
    run.finish()
    rows = fake.runs[run.id]["probe_results"]
    assert [r["step"] for r in rows] == [0, 1, 2, 3]
    assert all(len(r["predictions"]) == 6 and all(len(p) == 2 for p in r["predictions"]) for r in rows)
    final = booster.predict(xgboost.DMatrix(x[:6]))
    assert [p[1] for p in rows[-1]["predictions"]] == pytest.approx(final.tolist(), abs=1e-5)
    first = booster.predict(xgboost.DMatrix(x[:6]), iteration_range=(0, 1))
    assert [p[1] for p in rows[0]["predictions"]] == pytest.approx(first.tolist(), abs=1e-5)


def test_lightgbm_probes_at_the_current_iteration(fake, tmp_path: Path) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 4))
    y = (x[:, 1] > 0).astype(int)
    run = _live(fake, tmp_path)
    kaimei.autolog("lightgbm")
    run.probe(x[:5], labels=y[:5].tolist(), every=2)
    booster = lightgbm.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, lightgbm.Dataset(x, label=y), 6)
    run.finish()
    rows = fake.runs[run.id]["probe_results"]
    assert [r["step"] for r in rows] == [0, 2, 4]
    assert [p[1] for p in rows[-1]["predictions"]] == pytest.approx(booster.predict(x[:5], num_iteration=5).tolist(), abs=1e-5)


def test_keras_probes_each_epoch(fake, tmp_path: Path) -> None:
    from test_train_adapters import _keras

    keras = _keras()
    np = pytest.importorskip("numpy")
    run = _live(fake, tmp_path)
    kaimei.autolog("keras")
    model = keras.Sequential([keras.Input((3,)), keras.layers.Dense(4, activation="softmax")])
    model.compile(optimizer="sgd", loss="sparse_categorical_crossentropy")
    x = np.random.rand(32, 3).astype("float32")
    y = np.random.randint(0, 4, size=32)
    run.probe(x[:5], labels=y[:5].tolist())
    model.fit(x, y, batch_size=8, epochs=2, verbose=0)
    run.finish()
    rows = fake.runs[run.id]["probe_results"]
    assert len(rows) == 2 and all(len(p) == 4 for p in rows[0]["predictions"])
    assert [sum(p) for p in rows[1]["predictions"]] == pytest.approx([1.0] * 5, abs=1e-4)


def test_probes_every_n_steps_in_a_plain_loop(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _net(torch)
    run = _live(fake, tmp_path)
    run.watch(model)
    run.probe(torch.randn(3, 4), labels=[0, 1, 2], every=10)
    for step in range(25):
        run.log({"train/loss": 1.0})
    run.finish()
    assert [r["step"] for r in fake.runs[run.id]["probe_results"]] == [0, 10, 20]


def test_a_probe_set_over_the_plan_is_left_out_quietly(fake, tmp_path: Path, caplog) -> None:
    torch = pytest.importorskip("torch")
    fake.probe_quota = 3
    model = _net(torch)
    run = _live(fake, tmp_path)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run.probe(torch.randn(5, 4), labels=[0, 1, 2, 0, 1], model=model)
        run.evaluate_probes()
        run.log({"train/loss": 1.0})
        run.finish()
    assert fake.probe_sets == {} and fake.runs[run.id]["probe_results"] == []
    assert fake.values(run.id, "train/loss") == [1.0]
    assert sum("Probe set too large" in r.getMessage() for r in caplog.records) == 1


def test_probe_arguments_are_checked_at_once(tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    with pytest.raises(ValueError):
        run.probe([[1.0], [2.0]], labels=[1])
    with pytest.raises(ValueError):
        run.probe([[1.0], [2.0]], ids=["a", "a"])
    with pytest.raises(ValueError):
        run.probe([[1.0]], every="hourly")
    run.finish()


# --- probe inputs for the checkpoint filmstrip ----------------------------------------------------------------------


def _npz_arrays(content: bytes) -> Dict[str, Any]:
    import io

    np = pytest.importorskip("numpy")
    with np.load(io.BytesIO(content), allow_pickle=False) as packed:
        return {name: packed[name] for name in packed.files}


def test_probe_inputs_are_uploaded_once_and_linked_to_the_set(fake, tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    x = np.arange(24, dtype=np.float32).reshape(6, 4)
    labels = [0, 1, 0, 1, 1, 0]
    run = _live(fake, tmp_path / "a", project="vision")
    run.probe(x, labels=labels, classes=[0, 1], name="val", upload_inputs=True)
    run.finish()
    [registered] = fake.probe_sets.values()
    [sent] = [f for f in fake.runs[run.id]["files"] if f.get("key") == "probes/val/inputs"]
    assert sent["name"] == "inputs.npz" and sent["kind"] == "other"
    assert registered["inputs"]["file"] == "rfl_1" and registered["inputs"]["run"] == run.id
    assert np.array_equal(_npz_arrays(sent["file"])["x"], x)
    # Another run of the same set and inputs finds them linked: nothing is uploaded again.
    again = _live(fake, tmp_path / "b", project="vision")
    again.probe(x, labels=labels, classes=[0, 1], name="val", upload_inputs=True)
    again.finish()
    assert len(fake.probe_sets) == 1 and fake.runs[again.id]["files"] == []


def test_probe_inputs_by_name_and_too_large_or_an_old_api(fake, tmp_path: Path, caplog, monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    columns = {"age": np.array([30, 41, 52]), "plan": np.array(["a", "b", "a"], dtype=object)}
    run = _live(fake, tmp_path / "a")
    run.probe(columns, labels=[0, 1, 1], classes=[0, 1], name="named", upload_inputs=True)
    run.finish()
    [sent] = fake.runs[run.id]["files"]
    arrays = _npz_arrays(sent["file"])
    assert arrays["age"].tolist() == [30, 41, 52] and arrays["plan"].tolist() == ["a", "b", "a"]

    from kaimei.train import run as run_module

    monkeypatch.setattr(run_module, "MAX_FILE_BYTES", 10)
    big = _live(fake, tmp_path / "b")
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        probe = big.probe(np.zeros((3, 2)), labels=[0, 1, 0], classes=[0, 1], name="big", upload_inputs=True)
        big.finish()
    assert probe.inputs_file is None and fake.runs[big.id]["files"] == []
    assert sum("over the 0 MB a run file holds" in r.getMessage() for r in caplog.records) == 1
    assert any(item["name"] == "big" for item in fake.probe_sets.values())  # the set itself still goes
    monkeypatch.setattr(run_module, "MAX_FILE_BYTES", 16 * 1024 * 1024)

    caplog.clear()
    fake.probe_inputs_route = False
    old = _live(fake, tmp_path / "c")
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        old.probe(np.ones((2, 2)), labels=[0, 1], classes=[0, 1], name="old", upload_inputs=True)
        old.log({"train/loss": 1.0})
        old.finish()
    assert fake.runs[old.id]["files"] == [] and fake.values(old.id, "train/loss") == [1.0]
    assert sum("can't take probe inputs yet" in r.getMessage() for r in caplog.records) == 1
