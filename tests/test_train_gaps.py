"""Regression tests for the gaps the training showcase found (December 2026), each one a bug seen on a real run.

1. ``kaimei.autolog()`` numbered optimizers across runs: a second run in the same process (a notebook kernel, a
   script with two runs) saw its optimizer as ``opt1`` while the first run's was alive, so its steps never moved
   (every point, and every data-map evaluation, at step 0) and its losses went to ``train/loss/opt1``.
2. ``dead_units`` fired only for units that died during training, not for a layer dead from the first capture.
3. The client's own health checks judged at ``normal`` whatever the project's settings said.
4. An import into one Kaimei server (a scratch API, say) made an import into another skip the runs.
5. A PyTorch network on flat vectors was described with one input, so Kaimei refused its checkpoint structure.
6. A random plane around a model that is one parameter vector (SciPy) was flat: every direction was zero.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

import kaimei
from kaimei.train.health import Health
from kaimei.train.health import _detectors as D
from kaimei.train.importers import ImportState
from kaimei.train.journal import find_journals

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


# --- 1. a second run in the same process -----------------------------------------------------------------------------


def test_a_second_run_in_the_same_process_counts_its_own_steps(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.export import read_journals

    kept = []  # the first run's optimizer stays alive, as in a notebook
    runs = []
    for number in (1, 2):
        run = kaimei.init(dir=tmp_path / str(number), sync="offline", detail="metrics", **OPTIONS)
        kaimei.autolog(["pytorch"])
        model = torch.nn.Linear(4, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        kept.append(optimizer)
        x = torch.randn(8, 4)
        for _ in range(5):
            loss = model(x).pow(2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        assert run.step == 5, f"run {number} is at step {run.step}"
        run.finish()
        runs.append(run)
    keys = {r["key"] for r in read_journals(find_journals(runs[1].dir))["series"]}
    assert "train/loss" in keys and not any("/opt1" in key for key in keys), keys


# --- 2. units dead from the start ------------------------------------------------------------------------------------


def _with_zeros(fraction: Any) -> Any:
    steps = list(range(0, 2000, 50))
    layers = ["fc1", "act1", "fc2"]
    rows = [[0.0, fraction(step), 0.0] for step in steps]
    loss = D.Series("train/loss", step=steps, value=[2.3 - 0.0001 * s for s in steps])
    matrix = D.Matrix("layers/act_zero_frac", layers=layers, step=steps, rows=rows)
    tree = {"modules": [{"name": "fc1", "type": "Linear"}, {"name": "act1", "type": "ReLU"}, {"name": "fc2", "type": "Linear"}]}
    return D.RunData(scalars={"train/loss": loss}, matrices={"layers/act_zero_frac": matrix}, meta=D.RunMeta(module_tree=tree))


def test_a_layer_dead_from_the_first_capture_is_found() -> None:
    found = [f for f in D.evaluate(_with_zeros(lambda step: 0.99), detectors=["dead_units"]).findings]
    assert len(found) == 1 and found[0].layer == "act1"
    assert "never came alive" in found[0].summary
    healthy = D.evaluate(_with_zeros(lambda step: 0.5), detectors=["dead_units"]).findings
    assert healthy == []
    dying = D.evaluate(_with_zeros(lambda step: min(0.99, 0.5 + step / 2000)), detectors=["dead_units"]).findings
    assert len(dying) == 1 and "up from" in dying[0].summary


# --- 3. the project's health settings --------------------------------------------------------------------------------


def test_the_clients_checks_take_the_projects_settings() -> None:
    health = Health()
    assert health.sensitivity == "normal" and health.overrides == {}
    health.configure({"sensitivity": "low", "detectors": {"loss_spike": "high", "nope": "low", "divergence": "max"}})
    assert health.sensitivity == "low" and health.overrides == {"loss_spike": "high"}
    health.configure(None)  # an older API says nothing: nothing changes
    health.configure({"sensitivity": "loud"})
    assert health.sensitivity == "low"


def test_a_run_applies_the_settings_kaimei_answers_with(tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run._on_created({"id": run.id, "name": "n", "health": {"sensitivity": "high", "detectors": {"non_finite": "low"}}})
    assert run._health.sensitivity == "high" and run._health.overrides == {"non_finite": "low"}
    run.finish()


# --- 4. imports into more than one server ----------------------------------------------------------------------------


def test_an_import_into_a_test_server_doesnt_make_the_real_one_skip_runs(fake, tmp_path: Path) -> None:
    from _train_fake import FakeKaimei
    from kaimei.train.importers import import_runs, run_id_for
    from test_train_importers import _Flaky

    trial = FakeKaimei()
    trial_client = trial.client(max_retries=0)
    trial_client._transport.base_url = "http://127.0.0.1:8000"  # a scratch API on this machine
    first = import_runs(_Flaky("scope", broken=False), client=trial_client, dir=tmp_path, progress=False)
    assert [r.outcome for r in first] == ["imported", "imported"]
    real = fake.client(max_retries=0)
    again = import_runs(_Flaky("scope", broken=False), client=real, dir=tmp_path, progress=False)
    assert [r.outcome for r in again] == ["imported", "imported"]
    assert run_id_for("csv", "scope", "one") in fake.runs and run_id_for("csv", "scope", "one") in trial.runs
    twice = _Flaky("scope", broken=False)
    assert [r.outcome for r in import_runs(twice, client=real, dir=tmp_path, progress=False)] == ["already imported"] * 2
    assert twice.reads == []
    entry = ImportState(tmp_path, "csv", "scope").get("one")
    assert entry["servers"] == sorted(["http://127.0.0.1:8000", real._transport.base_url])


# --- 5. a network on flat vectors -------------------------------------------------------------------------------------


@pytest.mark.parametrize("width", [784, 794])
def test_a_flat_input_network_is_read_with_its_inputs(width: int) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.structure import extract_structure

    nn = torch.nn
    model = nn.Sequential(nn.Flatten(), nn.Linear(width, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 10))
    spec = extract_structure(model, via="native").spec
    assert len(spec["feature_names"]) == width
    first = next(layer for layer in spec["layers"] if layer.get("type") == "dense")
    assert len(first["weight"][0]) == width
    shaped = extract_structure(nn.Sequential(nn.Linear(width, 4)), via="native", input_shape=[width]).spec
    assert len(shaped["feature_names"]) == width
    assert math.isfinite(float(first["weight"][0][0]))


# --- 6. a model that is one parameter vector -------------------------------------------------------------------------


def test_a_random_plane_around_a_parameter_vector_is_not_flat(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    target = np.array([4.0, -2.0, 1.5, 2.0, 1.5, 8.0])

    def loss(p: Any) -> float:
        return float(np.sum((np.asarray(p) - target) ** 2 * np.arange(1, 7)))

    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    found = run.landscape("random-plane", model=target.copy(), loss=loss, resolution=9)
    grid = np.array(found["grid"]["loss"], float)
    assert found["ranges"] == [[-0.1, 0.1], [-0.1, 0.1]]
    assert grid.max() > grid.min() and abs(grid[4, 4]) < 1e-12 and np.isfinite(grid).all()
    run.finish()
