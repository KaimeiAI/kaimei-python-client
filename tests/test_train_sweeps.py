"""Sweeps: ``kaimei.sweep`` and ``kaimei.sweep_agent`` (each trial a run with the trial's values as config, linked with
``sweep=``), ``kaimei.init(sweep=)``, an API from before sweeps, the W&B mapping and the Optuna adapter's link."""

from __future__ import annotations

import logging
import types
from pathlib import Path

import pytest

import kaimei
from kaimei.train._util import WARNED
from kaimei.train.adapters import optuna as optuna_adapter

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture
def shim():
    import kaimei.compat.wandb as wandb

    wandb._reset()
    yield wandb
    if wandb.run is not None:
        wandb.finish()
    wandb._reset()


def _forget(*keys: str) -> None:
    for key in keys:
        WARNED.forget(key)


def test_the_agent_runs_each_trial_as_a_linked_run(fake, tmp_path: Path) -> None:
    client = fake.client(max_retries=0)
    sweep_id = kaimei.sweep(
        {
            "method": "grid",
            "metric": {"name": "val/loss", "goal": "minimize"},
            "parameters": {"lr": {"values": [0.1, 0.01]}, "layers": {"values": [2, 3]}},
            "program": "train.py",
        },
        project="search",
        client=client,
    )
    assert sweep_id == "swp_00000001"
    assert fake.sweeps[sweep_id]["body"]["project"] == "search"
    seen = []

    def train() -> None:
        run = kaimei.init(client=client, dir=tmp_path, config={"lr": 5.0, "epochs": 2}, **QUIET)
        seen.append((run.id, dict(run.config), run.sweep_id))
        run.log({"val/loss": run.config["lr"] * run.config["layers"]})

    assert kaimei.sweep_agent(sweep_id, train, count=3, client=client) == 3
    # The trial's values win over the config given; the rest of it stays.
    assert [config for _, config, _ in seen] == [
        {"lr": 0.1, "epochs": 2, "layers": 2},
        {"lr": 0.01, "epochs": 2, "layers": 2},
        {"lr": 0.1, "epochs": 2, "layers": 3},
    ]
    assert all(found == sweep_id for _, _, found in seen)
    for number, (run_id, config, _) in enumerate(seen):
        stored = fake.runs[run_id]
        assert stored["status"] == "finished" and stored["create"]["sweep"] == sweep_id
        assert stored["sweep"]["trial"] == number and stored["create"]["project"] == "search"
    # The rest of the grid, then the sweep is done.
    assert kaimei.sweep_agent(sweep_id, train, client=client) == 1
    assert fake.sweeps[sweep_id]["status"] == "finished" and len(seen) == 4
    assert kaimei.run is None


def test_a_failing_trial_is_failed_and_the_agent_goes_on(fake, tmp_path: Path, caplog) -> None:
    client = fake.client(max_retries=0)
    sweep_id = kaimei.sweep({"method": "random", "parameters": {"x": {"values": [1, 2, 3]}}}, client=client)
    made = []

    def train() -> None:
        run = kaimei.init(client=client, dir=tmp_path, **QUIET)
        made.append(run.id)
        if len(made) == 1:
            raise ValueError("diverged")

    with caplog.at_level(logging.WARNING, logger="kaimei"):
        assert kaimei.sweep_agent(sweep_id, train, count=2, client=client) == 2
    assert [fake.runs[run_id]["status"] for run_id in made] == ["failed", "finished"]
    assert "diverged" in caplog.text
    # A function that never calls kaimei.init records nothing, and says so once.
    _forget("agent-no-init")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        kaimei.sweep_agent(sweep_id, lambda: None, count=2, client=client)
    assert caplog.text.count("didn't call kaimei.init()") == 1
    assert len(fake.runs) == 2


def test_init_with_a_sweep_and_what_kaimei_refuses(fake, tmp_path: Path, caplog) -> None:
    client = fake.client(max_retries=0)
    sweep_id = kaimei.sweep({"method": "random", "parameters": {}}, client=client)
    run = kaimei.init(client=client, dir=tmp_path, sweep=sweep_id, config={"x": 1}, **QUIET)
    run.finish()
    assert fake.runs[run.id]["sweep"] == {"id": sweep_id, "name": "calm-otter-3", "trial": 0}
    assert run.sweep_trial == 0
    # A sweep that isn't there: the run is recorded without it.
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        lost = kaimei.init(client=client, dir=tmp_path, sweep="swp_nothere", **QUIET)
        lost.finish()
    assert fake.runs[lost.id]["status"] == "finished"
    assert fake.runs[lost.id]["sweep"] is None and "no sweep swp_nothere" in caplog.text
    # A configuration Kaimei refuses raises, with why.
    with pytest.raises(kaimei.KaimeiError) as refused:
        kaimei.sweep({"method": "anneal", "parameters": {}}, client=client)
    assert refused.value.code == "invalid_sweep"


def test_an_api_from_before_sweeps_says_so_once_and_carries_on(fake, tmp_path: Path, caplog) -> None:
    fake.no_sweep_routes = True
    client = fake.client(max_retries=0)
    _forget("sweep-no-route", "agent-no-sweep", "sweep-old-api")
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        sweep_id = kaimei.sweep({"method": "grid", "parameters": {"x": {"values": [1]}}}, client=client)
        assert sweep_id is None
        assert kaimei.sweep_agent(sweep_id, lambda: None, client=client) == 0
        assert kaimei.sweep_agent("swp_00000001", lambda: None, client=client) == 0
        run = kaimei.init(client=client, dir=tmp_path, sweep="swp_00000001", **QUIET)
        run.log({"loss": 1.0})
        run.finish()
    assert caplog.text.count("has no sweeps yet") == 2  # the routes once, the run's link once
    assert fake.runs[run.id]["status"] == "finished" and run.sweep_trial is None


def test_wandb_sweep_and_agent(fake, tmp_path: Path, shim) -> None:
    shim.configure(client=fake.client(max_retries=0), dir=str(tmp_path), **QUIET)
    sweep_id = shim.sweep(
        {"method": "grid", "parameters": {"lr": {"values": [0.1, 0.2]}}, "metric": {"name": "loss", "goal": "minimize"}},
        project="wb",
    )
    seen = []

    def train() -> None:
        with shim.init(config={"batch": 8}) as run:
            seen.append((run.sweep_id, shim.config.lr, shim.config.batch, run._kaimei.id))
            shim.log({"loss": shim.config.lr})

    shim.agent(sweep_id, function=train, count=5)
    assert [(found, lr, batch) for found, lr, batch, _ in seen] == [(sweep_id, 0.1, 8), (sweep_id, 0.2, 8)]
    for _, _, _, run_id in seen:
        assert fake.runs[run_id]["status"] == "finished" and fake.runs[run_id]["create"]["source"] == "wandb"
        assert fake.runs[run_id]["create"]["project"] == "wb"
    assert shim.run is None


def test_the_optuna_adapter_links_trials_to_a_sweep(fake, tmp_path: Path) -> None:
    client = fake.client(max_retries=0)
    sweep_id = kaimei.sweep({"method": "random", "parameters": {}}, client=client)
    study = types.SimpleNamespace(study_name="study", directions=["StudyDirection.MINIMIZE"])
    trial = types.SimpleNamespace(number=0, params={"x": 0.5}, study=study)
    tracked = optuna_adapter.track(lambda t: t.params["x"] ** 2, client=client, dir=tmp_path, sweep=sweep_id, **QUIET)
    assert tracked(trial) == 0.25
    from kaimei.train import uploader

    uploader.UPLOADS.wait_all(stall=3.0)
    (stored,) = fake.runs.values()
    assert stored["create"]["sweep"] == sweep_id and stored["sweep"]["trial"] == 0
    assert stored["config"] == {"x": 0.5}
