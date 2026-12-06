"""The client's health checks (non_finite, divergence, loss_spike, exploding_gradients, loss_scale_collapse) on
synthetic streams, the stop policy with no network, on_finding for client and server findings, a checkpoint on
stop, and each framework adapter stopping its loop when a client finding asks it to.

The detector tests use only the interface the API's detectors module has (``RunData``, ``Series``, ``evaluate``) and
signals strong enough for any sound implementation, so they hold for the client's own module and for the API's
byte-for-byte copy that replaces it."""

from __future__ import annotations

import math
import random
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from _train_fake import wait_for
from kaimei.train import journal as J
from kaimei.train.health import MIRRORED, Health, watched
from kaimei.train.health._detectors import CLIENT_DETECTORS, RunData, Series, evaluate

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


def _evaluate(series: Dict[str, List[float]], start: int = 0) -> List[Dict[str, Any]]:
    data = RunData(scalars={k: Series(k, step=list(range(start, start + len(v))), value=list(v)) for k, v in series.items()})
    return [finding.as_dict() for finding in evaluate(data, detectors=CLIENT_DETECTORS).findings]


def _of(found: List[Dict[str, Any]], detector: str) -> List[Dict[str, Any]]:
    return [f for f in found if f["detector"] == detector]


def _healthy_loss(n: int, seed: int = 0) -> List[float]:
    rng = random.Random(seed)
    return [2.3 * math.exp(-i / 800) + 0.2 + rng.gauss(0, 0.03) for i in range(n)]


def test_the_client_runs_the_five_detectors_that_act_at_once() -> None:
    assert MIRRORED == CLIENT_DETECTORS == ("non_finite", "divergence", "loss_spike", "exploding_gradients", "loss_scale_collapse")
    assert watched("train/loss") and watched("opt/grad_norm") and watched("opt/loss_scale") and watched("opt/skipped")
    assert not watched("system/cpu_percent") and not watched("val/acc")


def test_healthy_runs_raise_nothing() -> None:
    rng = random.Random(3)
    found = _evaluate(
        {
            "train/loss": _healthy_loss(5000),
            "val/loss": [0.9 - 0.0001 * i + rng.gauss(0, 0.01) for i in range(5000)],
            "opt/grad_norm": [abs(1.0 + rng.gauss(0, 0.25)) for _ in range(5000)],
            "opt/loss_scale": [65536.0] * 5000,
            "opt/skipped": [1.0 if i in (3, 900) else 0.0 for i in range(5000)],
            "train/accuracy": [min(0.99, 0.5 + i / 8000) for i in range(5000)],
        }
    )
    assert found == []


def test_non_finite_fires_at_once() -> None:
    found = _evaluate({"train/loss": [1.0, float("nan"), float("nan")], "opt/grad_norm": [1.0, float("inf")], "train/acc": [float("nan")]})
    hits = _of(found, "non_finite")
    assert hits and all(f["severity"] == "critical" for f in hits)
    assert min(f["step_lo"] for f in hits) == 1 and "train/loss" in [k for f in hits for k in f["evidence"]["series"]]
    assert all(f["advice"] and f["title"] for f in hits)
    assert not any("train/acc" in f["evidence"]["series"] for f in hits)  # not a loss: not this check's to call


def test_divergence_after_the_warmup() -> None:
    loss = _healthy_loss(600)
    loss += [loss[-1] * (1.03 ** i) for i in range(1, 200)]
    hits = _of(_evaluate({"train/loss": loss}), "divergence")
    assert len(hits) == 1 and hits[0]["severity"] == "critical" and hits[0]["evidence"]["series"] == ["train/loss"]
    assert hits[0]["step_hi"] > 600 and hits[0]["step_lo"] <= hits[0]["step_hi"]
    # The same climb inside the first 200 steps is never called divergence; nor is a validation loss alone.
    assert not _of(_evaluate({"train/loss": [0.5 * (1.05 ** i) for i in range(150)]}), "divergence")
    assert not _of(_evaluate({"val/loss": loss}), "divergence")


def test_a_loss_spike_and_one_that_does_not_recover() -> None:
    rng = random.Random(1)
    base = [1.0 + rng.gauss(0, 0.01) for _ in range(500)]
    recovered = base + [5.0] + [1.0 + rng.gauss(0, 0.01) for _ in range(100)]
    hits = _of(_evaluate({"train/loss": recovered}), "loss_spike")
    assert hits and all(f["severity"] == "medium" and f["step_lo"] == 500 for f in hits)
    stuck = base + [5.0] * 40
    hits = _of(_evaluate({"train/loss": stuck}), "loss_spike")
    assert any(f["severity"] == "high" and f["step_lo"] == 500 for f in hits)
    # A spike before step 200 is part of the warmup.
    assert not _of(_evaluate({"train/loss": base[:100] + [5.0] + base[:50]}), "loss_spike")


def test_exploding_gradients_by_size_and_by_growth() -> None:
    rng = random.Random(2)
    calm = [abs(1.0 + rng.gauss(0, 0.2)) for _ in range(400)]
    hits = _of(_evaluate({"opt/grad_norm": calm + [25.0, 30.0, 40.0, 1.0]}), "exploding_gradients")
    assert hits and all(f["severity"] == "high" for f in hits) and 400 <= min(f["step_lo"] for f in hits) <= 403
    growing = calm + [1.0 * (1.35 ** i) for i in range(1, 40)]
    assert _of(_evaluate({"train/grad_norm": growing}), "exploding_gradients")
    assert not _of(_evaluate({"opt/grad_norm": calm + [8.0, 1.0, 9.0]}), "exploding_gradients")


def test_loss_scale_collapse() -> None:
    scale = [65536.0 / (2 ** min(i // 20, 16)) for i in range(600)]
    hits = _of(_evaluate({"opt/loss_scale": scale}), "loss_scale_collapse")
    assert len(hits) >= 1 and hits[0]["severity"] == "high"
    skipped = [1.0 if i % 10 == 0 else 0.0 for i in range(400)]
    assert _of(_evaluate({"opt/skipped": skipped}), "loss_scale_collapse")
    assert not _evaluate({"opt/skipped": [1.0 if i % 50 == 0 else 0.0 for i in range(400)]})


def test_the_hook_reports_each_finding_once_and_never_raises() -> None:
    health = Health()
    found = health.check({"train/loss": ([0, 1], [0, 0], [1.0, float("nan")]), "system/cpu_percent": ([0], [0], [5.0])})
    assert [f["detector"] for f in found] == ["non_finite"] and found[0]["step_lo"] == 1
    assert health.check({"train/loss": ([2, 3], [0, 0], [float("nan"), 2.0])}, force=True) == []  # the same finding
    assert health.check({"loss": (["x"], [0], ["y"])}) == []  # nonsense in, nothing out, no exception
    assert list(health.series) == ["train/loss"]  # only what the detectors read is kept


# --- the run ---------------------------------------------------------------------------------------------------------


def _journal_findings(run) -> List[Dict[str, Any]]:
    return [f for r in J.JournalReader(run.dir).records() if r.type == J.T_ITEMS for f in r.header.get("findings", [])]


def _journal_events(run) -> List[Dict[str, Any]]:
    return [e for r in J.JournalReader(run.dir).records() if r.type == J.T_ITEMS for e in r.header.get("events", [])]


def test_a_diverging_run_stops_itself_offline(tmp_path: Path) -> None:
    seen: List[Any] = []
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["divergence"])
    run.on_finding(seen.append)
    loss = _healthy_loss(600) + [0.6 * (1.03 ** i) for i in range(1, 400)]
    for value in loss:
        run.log({"train/loss": value})
    # The journal thread checks what arrived within its next flush (a second), with no network.
    assert wait_for(lambda: run.stop_requested, timeout=10)
    diverged = [f for f in seen if f.detector == "divergence"]
    assert diverged and diverged[0].source == "client" and diverged[0].state == "open" and diverged[0].severity == "critical"
    assert 600 < diverged[0].step_hi < 1000
    run.finish()
    assert "divergence" in [f["detector"] for f in _journal_findings(run)]
    stops = [e for e in _journal_events(run) if e["kind"] == "auto_stop"]
    assert len(stops) == 1 and stops[0]["payload"]["detector"] == "divergence"


def test_a_non_finite_loss_is_seen_within_moments(tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on="non_finite")
    run.log({"train/loss": 1.0})
    run.log({"train/loss": float("inf")})
    # The journal thread is woken for a non-finite number rather than waiting for its next flush.
    assert wait_for(lambda: run.stop_requested, timeout=0.9)
    run.finish()
    assert _journal_findings(run)[0]["step_lo"] == 1


def test_on_finding_hears_client_and_server_findings(fake, tmp_path: Path) -> None:
    seen: List[Any] = []
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **OPTIONS)
    run.on_finding(seen.append)
    run.on_finding(lambda f: 1 / 0)  # a callback that raises is logged, never passed on
    run.log({"train/loss": float("nan")})
    assert wait_for(lambda: any(f.source == "client" for f in seen), timeout=10)
    assert wait_for(lambda: run.id in fake.runs, timeout=20)
    fake.findings[run.id] = [{"id": "fnd_1", "detector": "overfitting", "severity": "high", "state": "open", "title": "x", "source": "server"}]
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: any(f.get("source") == "server" for f in seen), timeout=20)
    run.finish()
    assert [f["detector"] for f in fake.runs[run.id]["findings"]] == ["non_finite"]  # the client's, sent in a batch


def test_a_policy_on_a_server_finding_stops_and_the_policy_warns_on_unknown_names(fake, tmp_path: Path, caplog) -> None:
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **OPTIONS)
    run.policy(stop_on=["overfitting", "overfit"])
    assert any("no health check is called overfit" in r.getMessage() for r in caplog.records)
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: run.id in fake.runs, timeout=20)
    fake.findings[run.id] = [{"id": "fnd_2", "detector": "overfitting", "severity": "high", "state": "open", "title": "y"}]
    run.log({"train/loss": 0.9})
    assert wait_for(lambda: run.stop_requested, timeout=20)
    run.finish()
    assert fake.runs[run.id]["status"] == "stopped"


def test_checkpoint_on_stop_is_taken_on_the_training_thread(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.watch(model)
    run.policy(stop_on=["non_finite"], checkpoint_on_stop=True)
    threads: List[str] = []
    original = run.checkpoint

    def spy(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread().name)
        return original(*args, **kwargs)

    run.checkpoint = spy  # type: ignore[method-assign]
    run.log({"train/loss": float("nan")})
    assert wait_for(lambda: run._stop_requested, timeout=5)
    assert run.stop_requested  # read here: the checkpoint is taken now, on this thread
    run.finish()
    assert threads == [threading.current_thread().name]
    records = [r.header for r in J.JournalReader(run.dir).records() if r.type == J.T_CHECKPOINT]
    assert len(records) == 1 and records[0]["label"] == "stop-non_finite" and records[0]["upload"] == "auto"
    assert records[0]["create_model"] is True  # the structure, weights summarised


# --- each adapter stops on a client finding ----------------------------------------------------------------------------


def _nan_then_wait(run) -> None:
    run.log({"train/loss": float("nan")})
    assert wait_for(lambda: run.stop_requested, timeout=5)


def test_lightning_stops_on_a_client_finding(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    L = pytest.importorskip("lightning.pytorch")
    from kaimei.train.adapters.lightning import classes
    from test_train_adapters import _lightning_module, _trainer

    built = classes("lightning.pytorch")
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])

    class Poison(L.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step == 3:
                _nan_then_wait(run)

    module, train, val = _lightning_module(L, torch)
    trainer = _trainer(L, tmp_path, max_epochs=5, logger=built["KaimeiLogger"](run=run), callbacks=[Poison(), built["KaimeiCallback"]()])
    trainer.fit(module, train, val)
    assert trainer.global_step < 10 and trainer.should_stop
    run.finish()


def test_transformers_stops_on_a_client_finding(tmp_path: Path) -> None:
    from test_train_adapters import _hf_parts

    transformers, model, arguments, data = _hf_parts(tmp_path, num_train_epochs=5)
    from kaimei.train.adapters.transformers import callback_class

    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])

    class Poison(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                _nan_then_wait(run)

    trainer = transformers.Trainer(
        model=model, args=arguments, train_dataset=data, eval_dataset=data, callbacks=[Poison(), callback_class()(run=run)]
    )
    trainer.train()
    assert trainer.state.global_step == 2
    run.finish()


def test_keras_stops_on_a_client_finding(tmp_path: Path) -> None:
    from test_train_adapters import _keras

    keras = _keras()
    np = pytest.importorskip("numpy")
    from kaimei.train.adapters.keras import callback_class

    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])

    class Poison(keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            if batch == 1:
                _nan_then_wait(run)

    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    history = model.fit(np.random.rand(32, 2), np.random.rand(32, 1), batch_size=8, epochs=10, verbose=0, callbacks=[Poison(), callback_class()(run=run)])
    assert len(history.epoch) == 1
    run.finish()


def test_xgboost_stops_on_a_client_finding(tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    from kaimei.train.adapters.xgboost import callback_class
    from test_train_adapters import _binary

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])

    class Poison(xgboost.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            if epoch == 3:
                _nan_then_wait(run)
            return False

    booster = xgboost.train({"objective": "binary:logistic"}, xgboost.DMatrix(x, label=y), 50, callbacks=[Poison(), callback_class()(run=run)])
    # XGBoost keeps its callbacks in a set: Kaimei's sees the stop in round 4, or in round 5 when it ran first.
    assert booster.num_boosted_rounds() in (4, 5)
    run.finish()


def test_lightgbm_stops_on_a_client_finding(tmp_path: Path) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    from kaimei.train.adapters.lightgbm import KaimeiCallback
    from test_train_adapters import _binary

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    run.policy(stop_on=["non_finite"])

    def poison(env: Any) -> None:
        if env.iteration == 2:
            _nan_then_wait(run)

    booster = lightgbm.train({"objective": "binary", "verbose": -1}, lightgbm.Dataset(x, label=y), 50, callbacks=[poison, KaimeiCallback(run=run)])
    assert booster.current_iteration() == 3
    run.finish()


def test_a_plain_pytorch_loop_stops_on_a_nan_loss(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    run = kaimei.init(dir=tmp_path, sync="offline", **OPTIONS)
    kaimei.autolog("pytorch")
    run.policy(stop_on=["non_finite"])
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.randn(16, 3), torch.randn(16, 1)
    steps = 0
    for step in range(200):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y) * (float("nan") if step == 5 else 1.0)
        loss.backward()
        optimizer.step()
        steps += 1
        if step == 5:
            assert wait_for(lambda: run.stop_requested, timeout=5)  # read off the training thread, a moment later
        if run.stop_requested:
            break
    assert steps == 6
    run.finish()
    assert [f["detector"] for f in _journal_findings(run)] == ["non_finite"]
