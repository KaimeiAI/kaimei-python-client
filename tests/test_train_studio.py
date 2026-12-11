"""Training Studio (contract §18, §20, §22): landscapes of models with batch norm evaluated on each batch's own
statistics (and everything put back bit for bit), a plane's zoom levels and third trajectory coordinate, probe
embeddings read in the probe's own forward pass, and a run's expected length from ``init``, ``expect`` and the
adapters."""

from __future__ import annotations

import base64
import json
import logging
import math
import textwrap
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from _train_fake import wait_for
from kaimei.train import journal as J
from kaimei.train.export import read_journals
from kaimei.train.journal import find_journals
from kaimei.train.sync import sync_journal

np = pytest.importorskip("numpy")

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def _one_thread():
    try:
        import torch
    except ImportError:
        yield
        return
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


# --- a small convolutional net with batch norm ------------------------------------------------------------------------


def _bn_net(torch: Any, momentum: float = 0.5) -> Any:
    """Two convolutions with batch norm, dropout and a linear head. A batch norm that follows its batches closely
    (``momentum``), so a few steps are enough for its running statistics to be those of the last weights only."""
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4, momentum=momentum), torch.nn.ReLU(),
        torch.nn.Conv2d(4, 8, 3, padding=1), torch.nn.BatchNorm2d(8, momentum=momentum), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(8, 3),
    )


def _bn_data(torch: Any, n: int = 48) -> Any:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(n, 1, 8, 8, generator=generator)
    return x, (x.mean(dim=(1, 2, 3)) > 0).long() + (x[:, 0, 0, 0] > 0.5).long()


def _bn_optimizer(torch: Any, model: Any, lr: float = 0.1, decay: float = 2.0) -> Any:
    """Weight decay on the convolutions alone: under batch norm their scale is free, so they shrink step by step
    while the function stays the same, and the batch-norm statistics shrink with them."""
    convs = [p for name, p in model.named_parameters() if name.startswith(("0.", "3."))]
    rest = [p for name, p in model.named_parameters() if not name.startswith(("0.", "3."))]
    return torch.optim.SGD([{"params": convs, "weight_decay": decay}, {"params": rest}], lr=lr)


def _loss(model: Any, batch: Any) -> Any:
    import torch

    return torch.nn.functional.cross_entropy(model(batch[0]), batch[1])


def _whole(model: Any) -> Dict[str, Any]:
    """Every parameter and buffer, and every module's mode."""
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    state["modes"] = [m.training for m in model.modules()]
    return state


def _alike(torch: Any, a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return a.keys() == b.keys() and a["modes"] == b["modes"] and all(torch.equal(a[k], b[k]) for k in a if k != "modes")


def _as_trained(torch: Any, model: Any, batch: Any, on_batch: Any = None) -> float:
    """The loss the model has on ``batch`` now, as its training computes it but without dropout: batch norm on the
    batch's own statistics (only the layers in ``on_batch`` when given). The model is left as it was."""
    kept = _whole(model)
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and (on_batch is None or module in on_batch):
            module.train()
    with torch.no_grad():
        value = float(_loss(model, batch))
    model.load_state_dict({k: v for k, v in kept.items() if k != "modes"})
    for module, mode in zip(model.modules(), kept["modes"]):
        module.training = mode
    return value


def _trained_with_snapshots(torch: Any, tmp_path: Path, steps: int = 30, every: int = 3, dtype: str = "float32") -> Any:
    """Train the net ``steps`` steps, keeping a snapshot and the as-trained loss every ``every`` steps."""
    from kaimei.train.landscape import Snapshots, as_model

    model, data = _bn_net(torch), _bn_data(torch)
    optimizer = _bn_optimizer(torch, model)
    adapter = as_model(model, loss=_loss)
    store = Snapshots(tmp_path / "snapshots", adapter.names, adapter.shapes(), dtype=dtype)
    model.train()
    losses = {0: _as_trained(torch, model, data)}
    store.add(0, adapter.numpy(adapter.get()))
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        _loss(model, data).backward()
        optimizer.step()
        if step % every == 0:
            losses[step] = _as_trained(torch, model, data)
            if step < steps:
                store.add(step, adapter.numpy(adapter.get()))
    return model, data, store, losses


# --- §18: batch norm on the evaluation batch's own statistics ------------------------------------------------------------


def test_a_trajectory_reads_the_losses_the_run_had_not_ones_blown_up_by_the_final_statistics(tmp_path: Path) -> None:
    """Each snapshot's loss is the one the model had at that step. On the final running statistics (the old way) the
    early snapshots, whose weights are several times larger than the last ones, read many times too high, and so does
    the grid around them."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate

    model, data, store, had = _trained_with_snapshots(torch, tmp_path)
    before = _whole(model)
    found = {}
    for batchnorm in ("batch", "running"):
        body = calculate(
            "pca-plane", model, data, loss=_loss, snapshots=store, center_step=30, batches=1, batch_size=48,
            resolution=5, batchnorm=batchnorm, levels=1,
        )
        assert body["stats"]["batchnorm"] == batchnorm
        assert _alike(torch, before, _whole(model))
        found[batchnorm] = body
    batch, running = ({p["step"]: p["loss"] for p in found[k]["trajectory"]} for k in ("batch", "running"))
    assert sorted(batch) == sorted(had) == list(range(0, 31, 3))
    for step, loss in had.items():
        assert math.isfinite(batch[step]) and batch[step] == pytest.approx(loss, abs=1e-5)
    # The run's loss went from 1.09 down; on the final statistics its start reads above 5 (22.8 here).
    assert had[0] < 1.2 and running[0] > 5 * had[0]
    assert running[30] == pytest.approx(had[30], rel=0.2)  # the final point's statistics are its own: about right
    grid = {k: [v for row in found[k]["grid"]["loss"] for v in row] for k in found}
    assert all(math.isfinite(v) for v in grid["batch"]) and max(grid["batch"]) < 2 * max(had.values())
    assert max(grid["running"]) > 5 * max(grid["batch"])


def test_every_kind_leaves_parameters_buffers_and_modes_bit_for_bit(tmp_path: Path) -> None:
    """Planes, lines, Hessians and the noise scale on a net with batch norm and dropout, on either statistics and
    from either mode: every parameter, every buffer (running means and variances, ``num_batches_tracked``) and every
    module's mode is as it was, and the training's random stream is untouched."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate

    model, data, store, _had = _trained_with_snapshots(torch, tmp_path, steps=9)
    start = [p.detach().clone() + 0.01 for p in model.parameters()]
    for training in (True, False):
        model.train(training)
        before, rng = _whole(model), torch.get_rng_state()
        assert before["1.num_batches_tracked"].item() > 0
        for batchnorm in ("batch", "running"):
            options: Dict[str, Any] = dict(loss=_loss, batch_size=12, batchnorm=batchnorm)
            calculate("random-plane", model, data, resolution=3, levels=2, **options)
            calculate("pca-plane", model, data, snapshots=store, resolution=3, **options)
            calculate("line", model, data, start=start, alphas=[0.0, 0.5, 1.0], **options)
            calculate("hessian", model, data, top=2, iterations=4, trace_samples=2, density_runs=1, **options)
            calculate("noise-scale", model, data, **options)
            assert _alike(torch, before, _whole(model))
        assert torch.equal(rng, torch.get_rng_state())


def test_scheduled_landscapes_leave_training_exactly_as_it_would_have_been(tmp_path: Path) -> None:
    """Step probes, sharpness, the noise scale, planes and a Hessian computed between the optimizer's steps: the
    weights, the batch-norm statistics and the dropout masks of every later step are those of the same training
    without them."""
    torch = pytest.importorskip("torch")

    def train(run: Any) -> Any:
        model, data = _bn_net(torch), _bn_data(torch)
        optimizer = _bn_optimizer(torch, model, decay=0.5)
        if run is not None:
            options: Dict[str, Any] = dict(model=model, loss=_loss, data=data, batch_size=12, optimizer=optimizer)
            run.landscape("step-probe", every=2, **options)
            run.landscape("sharpness", every=3, iterations=4, trace=True, trace_samples=2, **options)
            run.landscape("noise-scale", every=4, **options)
            run.landscape("random-plane", every=5, resolution=3, **options)
            run.landscape("hessian", every=6, top=1, iterations=3, trace_samples=1, density_runs=1, **options)
            run.landscape("trajectory", at="end", every=2, resolution=3, **options)
            run.landscape("line", at="end", **options)
        torch.manual_seed(7)
        model.train()
        for _ in range(12):
            optimizer.zero_grad()
            _loss(model, data).backward()  # dropout draws from the global stream
            optimizer.step()
            if run is not None:
                run.log({"train/loss": 0.0})
        return model

    plain = _whole(train(None))
    run = kaimei.init(dir=tmp_path, sync="offline", detail="metrics", **QUIET)
    model = train(run)
    assert _alike(torch, plain, _whole(model))
    run.finish()
    assert _alike(torch, plain, _whole(model))  # and after the plane and the line computed at the end
    journal = read_journals(find_journals(tmp_path))
    assert {b["kind"] for b in journal["landscapes"]} == {"random-plane", "hessian", "pca-plane", "line"}
    assert all(b["stats"]["batchnorm"] == "batch" for b in journal["landscapes"])
    keys = {row["key"] for row in journal["series"]}
    assert {"landscape/sharpness", "landscape/hessian_trace", "landscape/noise_scale", "landscape/step_probe/x1"} <= keys
    measured = [row["value"] for row in journal["series"] if row["key"].startswith(("landscape/sharpness", "landscape/step_probe/"))]
    assert measured and all(math.isfinite(value) for value in measured)


def test_run_landscape_takes_batchnorm_and_uploads_the_plane_with_its_inset(fake, tmp_path: Path) -> None:
    """``run.landscape("trajectory", at="end")`` through the optimizer's hooks: the snapshots' losses are the run's
    own (16-bit snapshots: closely), the plane comes with an inset around its end, and Kaimei takes both."""
    torch = pytest.importorskip("torch")
    model, data = _bn_net(torch), _bn_data(torch)
    optimizer = _bn_optimizer(torch, model)
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **QUIET)
    job = run.landscape("trajectory", at="end", model=model, loss=_loss, data=data, batches=1, batch_size=48, every=3, resolution=5, optimizer=optimizer)
    assert job.model.batchnorm == "batch"
    model.train()
    had = {0: _as_trained(torch, model, data)}
    for step in range(1, 31):
        optimizer.zero_grad()
        _loss(model, data).backward()
        optimizer.step()
        had[step] = _as_trained(torch, model, data)
        run.log({"train/loss": had[step]})
    model.eval()  # as a last validation leaves it
    run.finish()
    [plane] = fake.runs[run.id]["landscapes"]
    assert plane["kind"] == "pca-plane" and plane["stats"]["batchnorm"] == "batch" and plane["stats"]["levels"] == 2
    points = plane["trajectory"]
    # A snapshot after the n-th update is stamped with the step that update was logged at, n - 1; the final point
    # with the run's step, 30.
    assert [p["step"] for p in points] == [0, *range(2, 30, 3), 30]
    for point in points:
        updates = 0 if point["step"] == 0 else 30 if point["step"] == 30 else point["step"] + 1
        assert point["loss"] == pytest.approx(had[updates], rel=0.02)
    [inset] = plane["insets"]
    assert inset["label"] == "last 25% of the path" and len(inset["grid"]["loss"]) == 5
    assert not any(m.training for m in model.modules())  # left as it was found


def test_frozen_layers_and_batches_of_one_stay_on_running_statistics(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import as_model, calculate, fixed_batches
    from kaimei.train.landscape.methods import evaluate

    model, data, _store, _had = _trained_with_snapshots(torch, tmp_path, steps=6)
    first, second = model[1], model[4]
    # One layer frozen (in eval mode while the model trains): it is evaluated as it trains, on its running statistics.
    model.train()
    second.eval()
    before = _whole(model)
    evalset = fixed_batches(data, batches=1, batch_size=48)
    adapter = as_model(model, loss=_loss)
    with adapter.evaluating():
        assert first.training and not second.training and not model[8].training  # dropout off, one layer on its batch
        value, _extra = evaluate(adapter, evalset)
    assert _alike(torch, before, _whole(model)) and adapter.batchnorm_used() == "batch"
    assert value == pytest.approx(_as_trained(torch, model, data, on_batch=[first]), abs=1e-6)
    assert value != pytest.approx(_as_trained(torch, model, data), abs=1e-4)
    # Seen frozen at the optimizer's step, the layer stays frozen for a plane computed with the model in eval mode.
    adapter.remember()
    model.eval()
    with adapter.evaluating():
        assert first.training and not second.training
    assert not any(m.training for m in model.modules())
    # Both frozen: nothing runs on batch statistics, and the body says so.
    model.train()
    first.eval()
    second.eval()
    frozen = calculate("random-plane", model, data, loss=_loss, batch_size=12, resolution=3)
    old = calculate("random-plane", model, data, loss=_loss, batch_size=12, resolution=3, batchnorm="running")
    assert frozen["stats"]["batchnorm"] == "running" and frozen["grid"]["loss"] == old["grid"]["loss"]
    # A batch of one example has no statistics of its own (PyTorch refuses it in training mode): running ones.
    model.train()
    before = _whole(model)
    ones = calculate("random-plane", model, data, loss=_loss, batches=3, batch_size=1, resolution=3)
    old = calculate("random-plane", model, data, loss=_loss, batches=3, batch_size=1, resolution=3, batchnorm="running")
    assert ones["stats"]["batchnorm"] == "running" and ones["grid"]["loss"] == old["grid"]["loss"]
    assert all(math.isfinite(v) for row in ones["grid"]["loss"] for v in row) and _alike(torch, before, _whole(model))
    # A batch of one beside larger ones: it alone is read on the running statistics, as they were, at every point.
    mixed = [(data[0][:24], data[1][:24]), (data[0][24:25], data[1][24:25])]
    body = calculate("random-plane", model, mixed, loss=_loss, resolution=3, metrics={"again": _loss})
    assert body["stats"]["batchnorm"] == "batch" and _alike(torch, before, _whole(model))
    centre = (24 * _as_trained(torch, model, mixed[0]) + _as_trained(torch, model, mixed[1], on_batch=[])) / 25
    assert body["grid"]["loss"][1][1] == pytest.approx(centre, abs=1e-6)
    assert body["grid"]["metrics"]["again"][1][1] == pytest.approx(centre, abs=1e-6)
    with pytest.raises(ValueError, match="batchnorm"):
        calculate("random-plane", model, data, loss=_loss, batchnorm="frozen")


def test_a_loss_function_that_sets_the_mode_itself(tmp_path: Path, caplog) -> None:
    """A loss function that calls ``model.eval()`` before its forward pass decides the statistics itself: the
    landscape is on the running ones, is recorded so, and says why once. One that only puts the mode back after its
    forward pass changes nothing."""
    torch = pytest.importorskip("torch")
    from kaimei.train._util import WARNED
    from kaimei.train.landscape import calculate

    model, data, _store, _had = _trained_with_snapshots(torch, tmp_path, steps=6)
    model.train()
    before = _whole(model)

    def evaluates(m: Any, batch: Any) -> Any:
        m.eval()
        return _loss(m, batch)

    def restores(m: Any, batch: Any) -> Any:
        was = m.training
        value = _loss(m, batch)
        m.train(was)  # eval mode, as the landscape has the model: the batch norms with it
        return value

    options: Dict[str, Any] = dict(batch_size=12, resolution=3)
    on_batch = calculate("random-plane", model, data, loss=_loss, **options)
    on_running = calculate("random-plane", model, data, loss=_loss, batchnorm="running", **options)
    WARNED.forget("landscape-loss-eval")
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        own = calculate("random-plane", model, data, loss=evaluates, **options)
        calculate("random-plane", model, data, loss=evaluates, **options)
        kept = calculate("random-plane", model, data, loss=restores, **options)
    assert own["stats"]["batchnorm"] == "running" and own["grid"]["loss"] == on_running["grid"]["loss"]
    assert sum("puts the model in eval mode itself" in r.getMessage() for r in caplog.records) == 1
    assert kept["stats"]["batchnorm"] == "batch" and kept["grid"]["loss"] == on_batch["grid"]["loss"]
    assert on_batch["grid"]["loss"] != on_running["grid"]["loss"] and _alike(torch, before, _whole(model))
    # A metric that sets eval mode itself reads the running statistics as they were, at every point, whatever the
    # loss beside it has run on; and the loss is on its batches' own again after it.
    both = calculate("random-plane", model, data, loss=_loss, metrics={"own": evaluates, "same": _loss}, **options)
    assert both["grid"]["loss"] == on_batch["grid"]["loss"] and both["grid"]["metrics"]["own"] == on_running["grid"]["loss"]
    assert _alike(torch, before, _whole(model))


def test_gradients_and_hessians_are_of_the_loss_on_batch_statistics() -> None:
    """Lines, step probes, the noise scale's gradients and the Hessian's products all go through the same evaluation:
    each is of the loss as training computes it (batch statistics), checked here against autograd by hand; and on
    ``batchnorm="running"`` each is of the eval-mode loss, as before."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import as_model, calculate, fixed_batches, noise_scale, step_probe

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 3, 3, padding=1), torch.nn.BatchNorm2d(3), torch.nn.Tanh(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2),
    ).double()
    norm = model[1]
    with torch.no_grad():  # running statistics that are not the batches' own
        norm.running_mean.copy_(torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64))
        norm.running_var.copy_(torch.tensor([2.0, 0.5, 1.5], dtype=torch.float64))
    data = (torch.randn(24, 1, 6, 6, dtype=torch.float64), torch.randint(0, 2, (24,)))
    model.train()
    before = _whole(model)
    names = [name for name, _p in model.named_parameters()]
    shapes = [p.shape for p in model.parameters()]
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    def by_hand(on_batch: bool, batch: Any, what: str) -> Any:
        """The loss, its gradient or its Hessian's eigenvalues on ``batch``, with the norm on batch or running
        statistics and the model left as it was."""
        model.eval()
        norm.train(on_batch)

        def f(vector: Any) -> Any:
            params, at = {}, 0
            for name, shape in zip(names, shapes):
                count = int(np.prod(shape))
                params[name] = vector[at : at + count].reshape(shape)
                at += count
            return torch.nn.functional.cross_entropy(torch.func.functional_call(model, params, batch[0]), batch[1])

        if what == "loss":
            found = f(flat).item()
        elif what == "grad":
            found = torch.autograd.functional.jacobian(f, flat)
        else:
            found = torch.linalg.eigvalsh(torch.autograd.functional.hessian(f, flat)).flip(0)
        model.load_state_dict({k: v for k, v in before.items() if k != "modes"})
        for module, mode in zip(model.modules(), before["modes"]):
            module.training = mode
        return found

    for batchnorm in ("batch", "running"):
        on_batch = batchnorm == "batch"
        sharp = calculate("hessian", model, data, loss=_loss, batches=1, batch_size=24, top=2, iterations=44, trace_samples=0, density_runs=0, batchnorm=batchnorm)
        dense = by_hand(on_batch, data, "hessian")
        assert sharp["stats"]["batchnorm"] == batchnorm
        assert sharp["stats"]["top_eigenvalues"][0] == pytest.approx(dense[0].item(), rel=1e-5)
        assert sharp["stats"]["top_eigenvalues"][1] == pytest.approx(dense[1].item(), rel=1e-4)
        adapter = as_model(model, loss=_loss, batchnorm=batchnorm)
        evalset = fixed_batches(data, batches=3, batch_size=8)
        grads = [by_hand(on_batch, batch, "grad") for batch in evalset.batches]
        small = sum((g @ g).item() for g in grads) / 3
        whole = torch.stack(grads).mean(0)
        big = (whole @ whole).item()
        found = noise_scale(adapter, evalset)
        assert found["trace_sigma"] == pytest.approx(8 * 3 * (small - big) / 2, rel=1e-9)
        assert found["gradient_norm_sq"] == pytest.approx((3 * big - small) / 2, rel=1e-9)
        start = adapter.get()
        probe = step_probe(adapter, start, [torch.zeros_like(p) for p in start], evalset.batches[0])
        assert probe[1.0] == pytest.approx(by_hand(on_batch, evalset.batches[0], "loss"), abs=1e-12)
        along = calculate("line", model, data, loss=_loss, batches=1, batch_size=24, start=start, end=start, alphas=[0.0, 1.0], batchnorm=batchnorm)
        assert along["line"]["loss"][0] == pytest.approx(by_hand(on_batch, data, "loss"), abs=1e-12)
        assert _alike(torch, before, _whole(model))
    assert by_hand(True, data, "hessian")[0].item() != pytest.approx(by_hand(False, data, "hessian")[0].item(), rel=1e-2)


def test_sync_batch_norm_of_a_distributed_job_stays_on_its_running_statistics(monkeypatch) -> None:
    """In training mode a ``SyncBatchNorm`` of a distributed job gathers its statistics from every rank, and the other
    ranks are not evaluating the landscape: it is left in eval mode. In one process it is a batch norm like any."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 3, 3, padding=1), torch.nn.SyncBatchNorm(3), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2),
    )
    data = (torch.randn(16, 1, 6, 6), torch.randint(0, 2, (16,)))
    model.train()
    alone = calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3)
    assert alone["stats"]["batchnorm"] == "batch"
    old = calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3, batchnorm="running")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    ranked = calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3)
    assert ranked["stats"]["batchnorm"] == "running" and ranked["grid"]["loss"] == old["grid"]["loss"]
    assert alone["grid"]["loss"] != old["grid"]["loss"]


def test_a_model_without_batch_norm_reads_the_same_on_either_setting() -> None:
    """Nothing changes for a model with no layer that keeps running statistics: the same numbers as before (eval
    mode: dropout off), whichever setting, and no ``batchnorm`` in the body."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate, fixed_batches, random_directions
    from kaimei.train.landscape.models import as_model

    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(3, 6), torch.nn.LayerNorm(6), torch.nn.Tanh(), torch.nn.Dropout(0.5), torch.nn.Linear(6, 2)).double()
    model.train()
    data = (torch.randn(32, 3, dtype=torch.float64), torch.randint(0, 2, (32,)))
    bodies = [
        calculate(kind, model, data, loss=_loss, batch_size=8, resolution=3, seed=5, batchnorm=batchnorm, **options)
        for kind, options in (("random-plane", {}), ("hessian", dict(top=2, iterations=6, trace_samples=2, density_runs=1)))
        for batchnorm in ("batch", "running")
    ]
    for one, other in (bodies[:2], bodies[2:]):
        assert "batchnorm" not in one["stats"] and "batchnorm" not in other["stats"]
        assert {k: v for k, v in one.items() if k != "compute_seconds"} == {k: v for k, v in other.items() if k != "compute_seconds"}
    # And they are the eval-mode losses, computed here by hand at two corners of the plane.
    evalset = fixed_batches(data, batches=4, batch_size=8, seed=5)
    adapter = as_model(model, loss=_loss)
    d1, d2 = random_directions(adapter, adapter.get(), seed=5)
    center = [p.detach().clone() for p in model.parameters()]
    model.eval()
    for j, i in ((0, 0), (2, 1)):
        with torch.no_grad():
            for p, c, a, b in zip(model.parameters(), center, d1, d2):
                p.copy_(c + (i - 1) * a + (j - 1) * b)
            direct = sum(_loss(model, batch).item() * size for batch, size in zip(evalset.batches, evalset.sizes)) / evalset.examples
            for p, c in zip(model.parameters(), center):
                p.copy_(c)
        assert bodies[0]["grid"]["loss"][j][i] == pytest.approx(direct, abs=1e-12)


def test_kaimei_landscape_evaluates_a_module_on_batch_statistics(tmp_path: Path, monkeypatch) -> None:
    """``kaimei landscape --model``: the checkpoints set the module's parameters and its batch norm keeps the last
    checkpoint's statistics, the case the batch's own statistics are for. ``--batchnorm running`` and ``--levels``
    reach the computation."""
    torch = pytest.importorskip("torch")
    from kaimei.train.cli import main

    folder = tmp_path / "ckpt"
    folder.mkdir()
    module = tmp_path / "studio_task.py"
    module.write_text(
        textwrap.dedent(
            """
            import torch

            def make_model():
                torch.manual_seed(0)
                return torch.nn.Sequential(
                    torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4, momentum=0.5), torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3),
                )

            generator = torch.Generator().manual_seed(1)
            x = torch.randn(48, 1, 8, 8, generator=generator)
            eval_batches = (x, (x.mean(dim=(1, 2, 3)) > 0).long())

            def loss_fn(model, batch):
                return torch.nn.functional.cross_entropy(model(batch[0]), batch[1])
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    task = importlib.import_module("studio_task")
    model = task.make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=1.0)
    for step in range(6):
        torch.save(model.state_dict(), folder / f"step-{step * 5}.pt")
        for _ in range(5):
            optimizer.zero_grad()
            task.loss_fn(model, task.eval_batches).backward()
            optimizer.step()
    args = ["landscape", "--run", "run_" + "5d" * 10, "--checkpoints", str(folder), "--loss", "studio_task:loss_fn",
            "--data", "studio_task:eval_batches", "--model", "studio_task:make_model", "--resolution", "3",
            "--batch-size", "16", "--no-upload"]
    assert main(args + ["--out", str(tmp_path / "batch.json")]) == 0
    assert main(args + ["--out", str(tmp_path / "running.json"), "--batchnorm", "running", "--levels", "1"]) == 0
    batch, running = (json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8")) for name in ("batch", "running"))
    assert batch["stats"]["batchnorm"] == "batch" and batch["stats"]["levels"] == 2 and len(batch["insets"]) == 1
    assert running["stats"]["batchnorm"] == "running" and running["stats"]["levels"] == 1 and running["insets"] == []
    assert [p["step"] for p in batch["trajectory"]] == [0, 5, 10, 15, 20, 25]
    assert all(isinstance(p["loss"], float) and p["loss"] < 3 for p in batch["trajectory"])
    assert batch["trajectory"][0]["loss"] != pytest.approx(running["trajectory"][0]["loss"], rel=0.05)


# --- §18: zoom levels and the third coordinate ---------------------------------------------------------------------------


def _path_snapshots(tmp_path: Path, coords: List[Any], dims: int = 3) -> Any:
    """Snapshots at ``coords`` (two or three numbers each) in a fixed orthonormal frame around a final point, for a
    quadratic bowl centred a little off it."""
    from kaimei.train.landscape import Snapshots, VectorModel

    rng = np.random.default_rng(0)
    frame, _r = np.linalg.qr(rng.normal(size=(40, dims)))
    final = rng.normal(size=40)
    store = Snapshots(tmp_path / f"path-{len(coords)}-{dims}", ["x"], [(40,)], dtype="float32")
    for step, point in enumerate(coords):
        store.add(step * 10, [final + frame[:, : len(point)] @ np.asarray(point, dtype=np.float64)])
    model = VectorModel(final, lambda x: float(np.sum((x - final - 0.1) ** 2)))
    return store, model, final, frame


def test_zoom_ranges_of_a_path() -> None:
    from kaimei.train.landscape import path_zooms, zoom_levels

    coords = [(-float(k), 0.0) for k in range(16, 0, -1)]  # sixteen snapshots walking to the final point at (0, 0)
    rx, ry = [-19.2, 3.2], [-0.2, 0.2]  # the main ranges: the path with a fifth of its span around it
    zooms = path_zooms(coords, rx, ry, 3)
    # (A third inset, the last 64th of the path, would need 64 snapshots.)
    assert [label for label, _ranges in zooms] == ["last 25% of the path", "last 6.25% of the path"]
    spans = []
    for _label, ((x0, x1), (y0, y1)) in zooms:
        assert x0 == -x1 and y0 == -y1  # centred on the final point
        assert rx[0] <= x0 and x1 <= rx[1] and ry[0] <= y0 and y1 <= ry[1]  # inside the main ranges
        assert (x1 - x0) / (y1 - y0) == pytest.approx((rx[1] - rx[0]) / (ry[1] - ry[0]))  # in their proportions
        spans.append((x1 - x0) / (rx[1] - rx[0]))
        assert 1 / 64 <= spans[-1] <= 1 / 3
    # The last quarter reaches 4 from the final point, more than the main ranges leave beyond it: the inset stops at
    # their edge. The last sixteenth reaches 1: held with 35% of room around it.
    assert zooms[0][1][0] == pytest.approx([-3.2, 3.2]) and zooms[1][1][0] == pytest.approx([-1.35, 1.35])
    assert spans[1] < spans[0]
    # Fewer levels, never an error: too few snapshots, a path that ends where it stands, a final point at the edge.
    assert path_zooms(coords[:3], rx, ry, 3) == []
    assert len(path_zooms(coords[:5], rx, ry, 3)) == 1
    assert path_zooms(coords[:12] + [(0.0, 0.0)] * 4, rx, ry, 3) == []
    assert path_zooms(coords, [-19.2, 0.0], ry, 3) == [] and path_zooms(coords, [1.0, 5.0], ry, 3) == []
    assert path_zooms(coords, rx, [0.0, 0.0], 3) == [] and path_zooms(coords, rx, ry, 0) == []
    # A tail far smaller than the grid is drawn at the smallest size, 1/64 of the main span, once.
    tiny = [(-16.0, 0.0)] * 12 + [(-1e-9, 0.0)] * 4
    [(_label, ((x0, x1), _y))] = path_zooms(tiny, rx, ry, 3)
    assert (x1 - x0) / 22.4 == pytest.approx(1 / 64)
    assert [zoom_levels(None, kind) for kind in ("pca-plane", "random-plane")] == [2, 1]
    assert zoom_levels(3) == 3 and zoom_levels(np.int64(2)) == 2 and zoom_levels(40) == 9  # eight insets at most
    for wrong in (0, -1, 1.5, "2", True):
        with pytest.raises(ValueError, match="levels"):
            zoom_levels(wrong)


def test_a_trajectory_plane_comes_with_insets_around_its_end(tmp_path: Path) -> None:
    from kaimei.train.landscape import calculate, pca_plane

    coords = [(-float(k), 0.02 * k * math.sin(k)) for k in range(20, 0, -1)]  # a path that winds in to its end
    store, model, _final, _frame = _path_snapshots(tmp_path, coords, dims=2)
    body = calculate("pca-plane", model, snapshots=store, center_step=200, resolution=5, levels=3)
    assert body["stats"]["levels"] == 3 and "batchnorm" not in body["stats"]
    assert [inset["label"] for inset in body["insets"]] == ["last 25% of the path", "last 6.25% of the path"]
    (mx0, mx1), (my0, my1) = body["ranges"]
    final_loss = body["trajectory"][-1]["loss"]
    assert body["trajectory"][-1] == {"step": 200, "x": 0.0, "y": 0.0, "loss": final_loss}  # a path in a plane: no z
    assert final_loss == pytest.approx(40 * 0.1**2, rel=1e-6)  # the bowl's depth at the final point
    for inset in body["insets"]:
        (x0, x1), (y0, y1) = inset["ranges"]
        grid = inset["grid"]
        assert x0 == -x1 and y0 == -y1 and mx0 <= x0 and x1 <= mx1 and my0 <= y0 and y1 <= my1
        assert (x1 - x0) / (y1 - y0) == pytest.approx((mx1 - mx0) / (my1 - my0))
        assert len(grid["x"]) == 5 and len(grid["y"]) == 5 and [len(row) for row in grid["loss"]] == [5] * 5
        assert grid["x"][0] == x0 and grid["x"][-1] == x1 and grid["x"][2] == 0.0 and grid["y"][2] == 0.0
        assert grid["loss"][2][2] == pytest.approx(final_loss, abs=1e-9)  # its centre is the final point
        assert grid["metrics"] == {}
    assert body["insets"][1]["ranges"][0][1] < body["insets"][0]["ranges"][0][1]  # widest first
    # The grid's own plane and directions: every grid reads the same function of (x, y), here worked out by hand.
    dx, dy = (np.asarray(d[0], dtype=np.float64) for d in pca_plane(model, store)["directions"])
    for grid in (body["grid"], body["insets"][0]["grid"], body["insets"][1]["grid"]):
        by_hand = float(np.sum((grid["x"][4] * dx + grid["y"][0] * dy - 0.1) ** 2))
        assert grid["loss"][0][4] == pytest.approx(by_hand, rel=1e-5)
    wide = body["grid"]
    # One level is the grid alone, as before; a path too short for an inset has none.
    alone = calculate("pca-plane", model, snapshots=store, center_step=200, resolution=5, levels=1)
    assert alone["insets"] == [] and alone["stats"]["levels"] == 1 and alone["grid"] == wide
    short, small, _final, _frame = _path_snapshots(tmp_path, coords[:3], dims=2)
    few = calculate("pca-plane", small, snapshots=short, resolution=3)
    assert few["insets"] == [] and few["stats"]["levels"] == 1
    with pytest.raises(ValueError, match="levels"):
        calculate("pca-plane", model, snapshots=store, levels=0)


def test_a_random_plane_takes_levels_too() -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate, range_zooms

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2)).double()
    data = (torch.randn(32, 3, dtype=torch.float64), torch.randint(0, 2, (32,)))
    plain = calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3)
    assert plain["insets"] == [] and plain["stats"]["levels"] == 1
    body = calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3, levels=3, ranges=[[-1, 1], [-0.5, 0.5]])
    assert body["stats"]["levels"] == 3 and body["grid"] == calculate("random-plane", model, data, loss=_loss, batch_size=8, resolution=3, ranges=[[-1, 1], [-0.5, 0.5]])["grid"]
    assert [(i["label"], i["ranges"]) for i in body["insets"]] == [
        ("1/4 of the range", [[-0.25, 0.25], [-0.125, 0.125]]),
        ("1/16 of the range", [[-0.0625, 0.0625], [-0.03125, 0.03125]]),
    ]
    for inset in body["insets"]:
        assert inset["grid"]["loss"][1][1] == pytest.approx(body["grid"]["loss"][1][1], abs=1e-12)  # the weights' own point
        assert len(inset["grid"]["x"]) == 3 and inset["grid"]["x"][0] == inset["ranges"][0][0]
    # About the middle of ranges that don't hold the weights' own point; none of a range with no extent.
    assert range_zooms([1.0, 5.0], [-2.0, 2.0], 1) == [("1/4 of the range", [[2.5, 3.5], [-0.5, 0.5]])]
    assert range_zooms([1.0, 1.0], [-2.0, 2.0], 2) == []
    # The grid and its insets share 1,048,576 cells: a grid that takes them all gets no inset, whatever was asked.
    from kaimei.train.landscape.methods import _inset_count

    assert [_inset_count(9, "random-plane", n, n) for n in (31, 400, 512, 1024)] == [8, 5, 3, 0]


def test_a_path_that_leaves_its_plane_gets_a_third_coordinate(tmp_path: Path) -> None:
    from kaimei.train.landscape import calculate, pca_plane

    coords = [(-8.0, 2.0, 0.5), (-6.0, 3.0, -0.25), (-5.0, 1.0, 0.75), (-3.0, -2.0, 0.5), (-2.0, 1.5, -0.5), (-1.0, 0.5, 0.25)]
    store, model, final, _frame = _path_snapshots(tmp_path, coords)
    plane = pca_plane(model, store)
    got = np.asarray(plane["coords"])
    assert got.shape == (6, 3) and len(plane["directions"]) == 2
    shares = plane["explained_variance"]
    assert len(shares) == 3 and sum(shares) == pytest.approx(1.0, abs=1e-9) and shares[0] >= shares[1] >= shares[2] > 0
    true = np.asarray(coords)
    assert np.allclose(got @ got.T, true @ true.T, atol=1e-4)  # three coordinates keep every distance of a 3-D path
    d1, d2 = (np.asarray(d[0], dtype=np.float64) for d in plane["directions"])
    for point, snapshot in zip(got, range(6)):
        offset = np.asarray(store.read(snapshot)[0], dtype=np.float64) - final
        assert offset @ d1 == pytest.approx(point[0], abs=1e-4) and offset @ d2 == pytest.approx(point[1], abs=1e-4)
        # What is left of the snapshot off the plane is its third coordinate, up to its sign.
        assert np.linalg.norm(offset - point[0] * d1 - point[1] * d2) == pytest.approx(abs(point[2]), abs=1e-4)
    body = calculate("pca-plane", model, snapshots=store, center_step=60, resolution=3, levels=1)
    assert [p["z"] for p in body["trajectory"][:-1]] == [c[2] for c in plane["coords"]]
    assert body["trajectory"][-1] == {"step": 60, "x": 0.0, "y": 0.0, "z": 0.0, "loss": body["trajectory"][-1]["loss"]}
    assert body["explained_variance"] == shares and len(body["grid"]["x"]) == 3  # the grid is on the first two
    # A path inside a plane has two coordinates and two shares, as before.
    flat_store, flat_model, _f, _fr = _path_snapshots(tmp_path, [c[:2] for c in coords], dims=2)
    flat = pca_plane(flat_model, flat_store)
    assert np.asarray(flat["coords"]).shape == (6, 2) and len(flat["explained_variance"]) == 2
    assert "z" not in calculate("pca-plane", flat_model, snapshots=flat_store, resolution=3)["trajectory"][0]


def test_keras_batch_norm_is_recorded_as_running(tmp_path: Path, caplog) -> None:
    """Keras evaluates on its moving statistics (batch statistics would need training=True, dropout with it): the
    body says ``running``, and the model's moving statistics are untouched."""
    from test_train_adapters import _keras

    keras = _keras()
    from kaimei.train._util import WARNED
    from kaimei.train.landscape import calculate

    WARNED.forget("landscape-keras-batchnorm")
    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(6), keras.layers.BatchNormalization(), keras.layers.Dropout(0.5), keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    x, y = np.random.default_rng(0).normal(size=(32, 4)).astype("float32"), np.zeros((32, 1), dtype="float32")
    before = [np.array(w) for w in model.get_weights()]
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        body = calculate("random-plane", model, (x, y), batch_size=8, resolution=3)
        again = calculate("random-plane", model, (x, y), batch_size=8, resolution=3, batchnorm="running")
    assert body["stats"]["batchnorm"] == "running" and again["stats"]["batchnorm"] == "running"
    assert body["grid"]["loss"] == again["grid"]["loss"]
    assert all(np.array_equal(a, b) for a, b in zip(before, model.get_weights()))
    assert sum("moving statistics" in r.getMessage() for r in caplog.records) == 1
    plain = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1)])
    plain.compile(optimizer="sgd", loss="mse")
    assert "batchnorm" not in calculate("random-plane", plain, (x, y), batch_size=8, resolution=3)["stats"]


# --- §20: probe embeddings ------------------------------------------------------------------------------------------------


def _live(fake, tmp_path: Path, **options: Any):
    return kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **{**QUIET, **options})


def _rows(body: Dict[str, Any]) -> Any:
    """An embeddings body's values: ``rows`` by ``dim`` little-endian 16-bit floats in base64."""
    values = np.frombuffer(base64.b64decode(body["data"]), dtype="<f2")
    assert body["encoding"] == "f16" and values.size == body["rows"] * body["dim"]
    return values.reshape(body["rows"], body["dim"]).astype(np.float64)


def _head_net(torch: Any, width: int = 8) -> Any:
    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.Tanh())
            self.drop = torch.nn.Dropout(0.5)
            self.fc = torch.nn.Linear(width, 3)

        def forward(self, x: Any) -> Any:
            return self.fc(self.drop(self.body(x)))

    torch.manual_seed(0)
    return Net()


def _hooks(model: Any) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_embed_true_sends_what_the_last_linear_layer_reads(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _head_net(torch)
    x = torch.randn(10, 4)
    labels = [i % 3 for i in range(10)]
    run = _live(fake, tmp_path)
    probe = run.probe(x, labels=labels, model=model, embed=True, batch_size=4)  # three forward passes
    model.train()
    model.body.eval()  # a part kept in eval mode while the model trains (frozen) stays so
    assert run.evaluate_probes(step=3) == 1
    assert _hooks(model) == 0  # the hook is gone, and every module's mode is back
    assert model.training and model.drop.training and not model.body.training and not model.body[0].training
    run.finish()
    [registered] = fake.probe_sets.values()
    [body] = fake.runs[run.id]["probe_embeddings"]
    assert {k: v for k, v in body.items() if k != "data"} == {
        "probe_set": registered["id"], "step": 3, "layer": "fc", "source_dim": 8, "dim": 8, "rows": 10,
        "projection": "none", "encoding": "f16",
    }
    model.eval()
    with torch.no_grad():
        read = model.body(x).numpy()  # dropout is off in the probe's pass: the head reads the body's output
        expected = torch.softmax(model(x), dim=1).numpy()
    assert np.allclose(_rows(body), read, atol=1e-3)
    # The predictions are what they are without embed=.
    [results] = fake.runs[run.id]["probe_results"]
    assert np.allclose(np.asarray(results["predictions"]), expected, atol=1e-5) and probe.embedded == 1
    with pytest.raises(ValueError, match="embed"):
        run.probe(x, labels=labels, embed=3)


def test_a_wide_layer_is_projected_by_the_same_matrix_at_every_evaluation(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train import probes

    matrix = probes.projection(96)
    assert matrix is probes.projection(96) and matrix.shape == (96, 64) and matrix.dtype == np.float32
    assert np.array_equal(matrix, (np.random.default_rng(0).standard_normal((96, 64)) / 8.0).astype(np.float32))
    # Made a block of rows at a time: the same numbers as one draw of the whole matrix.
    assert np.array_equal(probes.projection(5000), (np.random.default_rng(0).standard_normal((5000, 64)) / 8.0).astype(np.float32))
    model = _head_net(torch, width=96)
    x = torch.randn(12, 4)
    run = _live(fake, tmp_path)
    run.probe(x, labels=[i % 3 for i in range(12)], model=model, embed=True)
    run.evaluate_probes(step=1)
    run.evaluate_probes(step=2)  # the same weights: the same points
    with torch.no_grad():
        model.body[0].weight.mul_(1.5)
    run.evaluate_probes(step=3)
    run.finish()
    first, second, third = fake.runs[run.id]["probe_embeddings"]
    assert [b["step"] for b in (first, second, third)] == [1, 2, 3]
    assert all((b["source_dim"], b["dim"], b["projection"], b["layer"]) == (96, 64, "gaussian-64-seed0", "fc") for b in (first, second, third))
    assert first["data"] == second["data"] != third["data"]
    model.eval()
    with torch.no_grad():
        read = model.body(x).numpy()
    assert np.allclose(_rows(third), read @ matrix, atol=2e-3)
    assert _hooks(model) == 0


def test_embeddings_are_averaged_over_tokens_and_over_a_convolutions_map(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    class Tokens(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(10, 6)
            self.head = torch.nn.Linear(6, 3)

        def forward(self, ids: Any) -> Any:
            return self.head(self.embed(ids)).mean(dim=1)  # the head reads [N, T, D]

    class Picture(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 5, 3, padding=1)
            self.head = torch.nn.Linear(5, 3)

        def forward(self, x: Any) -> Any:
            return self.head(torch.relu(self.conv(x)).mean(dim=(2, 3)))

    torch.manual_seed(0)
    tokens, picture = Tokens(), Picture()
    ids = torch.randint(0, 10, (7, 4))
    images = torch.randn(6, 1, 8, 8)
    run = _live(fake, tmp_path)
    run.probe(ids, labels=[i % 3 for i in range(7)], model=tokens, embed=True, name="tokens")
    run.probe(ids, labels=[i % 3 for i in range(7)], model=tokens, embed="embed", name="named")
    run.probe(images, labels=[i % 3 for i in range(6)], model=picture, embed="conv", name="picture")
    run.evaluate_probes(step=1)
    run.finish()
    by_set = {fake.probe_sets[b["probe_set"]]["name"]: b for b in fake.runs[run.id]["probe_embeddings"]}
    with torch.no_grad():
        words = tokens.embed(ids).mean(dim=1).numpy()  # [N, T, D] to [N, D]
        maps = picture.conv(images).mean(dim=(2, 3)).numpy()  # [N, C, H, W] to [N, C]
    assert by_set["tokens"]["layer"] == "head" and by_set["tokens"]["rows"] == 7 and by_set["tokens"]["dim"] == 6
    assert np.allclose(_rows(by_set["tokens"]), words, atol=1e-3)
    assert by_set["named"]["layer"] == "embed" and np.allclose(_rows(by_set["named"]), words, atol=1e-3)
    assert by_set["picture"]["layer"] == "conv" and (by_set["picture"]["rows"], by_set["picture"]["dim"]) == (6, 5)
    assert np.allclose(_rows(by_set["picture"]), maps, atol=1e-3)
    assert _hooks(tokens) == 0 and _hooks(picture) == 0


def test_only_the_first_5000_examples_are_embedded_and_the_body_is_compressed(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _head_net(torch, width=64)
    x = torch.randn(5003, 4)
    run = _live(fake, tmp_path)
    run.probe(x, labels=[i % 3 for i in range(5003)], model=model, embed=True, batch_size=1024)
    run.evaluate_probes(step=1)
    assert _hooks(model) == 0
    run.finish()
    [body] = fake.runs[run.id]["probe_embeddings"]
    assert body["rows"] == 5000 and body["dim"] == 64 and body["projection"] == "none"
    [results] = fake.runs[run.id]["probe_results"]
    assert len(results["predictions"]) == 5003  # every example is still predicted
    model.eval()
    with torch.no_grad():
        read = model.body(x[:5000]).numpy()
    assert np.allclose(_rows(body), read, atol=1e-3)
    assert fake.gzipped >= 1  # 640 kB of 16-bit floats went compressed


def test_a_layer_that_cannot_be_read_is_said_once_and_the_predictions_go_on(fake, tmp_path: Path, caplog) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    model = _head_net(torch)
    x = torch.randn(6, 4)
    labels = [0, 1, 2, 0, 1, 2]

    class Folded(torch.nn.Module):
        """Its last Linear layer reads rows that are not the examples: tokens folded into the batch."""

        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(4, 3)

        def forward(self, x: Any) -> Any:
            return self.head(x.repeat(2, 1))[: x.shape[0]]

    folded = Folded()
    convolution = torch.nn.Sequential(torch.nn.Conv1d(4, 3, 1), torch.nn.Flatten())  # no Linear layer at all
    run = _live(fake, tmp_path)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run.probe(x, labels=labels, model=model, embed="nowhere", name="missing")
        run.probe(x, labels=labels, model=folded, embed=True, name="folded")
        run.probe(x.reshape(6, 4, 1), labels=labels, model=convolution, embed=True, name="no-linear")
        run.probe(x.numpy(), labels=labels, model=LogisticRegression().fit(x.numpy(), labels), embed=True, name="sklearn")
        for step in (1, 2):  # each set is evaluated twice: its reason is said once
            assert run.evaluate_probes(step=step) == 4
        run.finish()
    said = [r.getMessage() for r in caplog.records if "records no embeddings" in r.getMessage()]
    assert len(said) == 4
    assert any("missing" in m and "no module named 'nowhere'" in m for m in said)
    assert any("folded" in m and "not a row for each of the batch's 6 examples" in m for m in said)
    assert any("no-linear" in m and "no nn.Linear layer" in m for m in said)
    assert any("sklearn" in m and "LogisticRegression" in m for m in said)
    assert fake.runs[run.id]["probe_embeddings"] == []
    # Every evaluation's predictions arrived all the same.
    names = [fake.probe_sets[r["probe_set"]]["name"] for r in fake.runs[run.id]["probe_results"]]
    assert sorted(names) == sorted(["folded", "missing", "no-linear", "sklearn"] * 2)
    assert _hooks(model) == 0 and _hooks(folded) == 0 and _hooks(convolution) == 0


def _embedding_posts(fake, run_id: str) -> int:
    return sum(1 for method, path in fake.log if method == "POST" and path == f"/v1/runs/{run_id}/probe-embeddings")


def test_an_older_api_without_the_route_is_said_once_and_sent_no_more(fake, tmp_path: Path, caplog) -> None:
    torch = pytest.importorskip("torch")
    fake.no_embedding_route = True
    model = _head_net(torch)
    x, labels = torch.randn(6, 4), [0, 1, 2, 0, 1, 2]
    # A live run: once Kaimei has answered that it has no such route, the set stops reading its layer.
    run = _live(fake, tmp_path / "live")
    probe = run.probe(x, labels=labels, model=model, embed=True)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run.evaluate_probes(step=1)
        assert wait_for(lambda: run._uploader.no_embeddings)
        run.evaluate_probes(step=2)
        run.evaluate_probes(step=3)
        run.log({"train/loss": 1.0})
        run.finish()
    assert _embedding_posts(fake, run.id) == 1 and probe.embedded == 1 and _hooks(model) == 0
    assert sum("has no probe-embedding route yet" in r.getMessage() for r in caplog.records) == 1
    stored = fake.runs[run.id]
    assert [r["step"] for r in stored["probe_results"]] == [1, 2, 3] and stored["probe_embeddings"] == []
    assert stored["status"] == "finished" and fake.values(run.id, "train/loss") == [1.0]
    assert len([r for r in J.JournalReader(run.dir).records() if r.type == J.T_PROBE_EMBEDDINGS]) == 1
    # A journal written offline holds every evaluation's: the first is refused, the others are not sent at all.
    caplog.clear()
    offline = kaimei.init(dir=tmp_path / "offline", sync="offline", **QUIET)
    offline.probe(x, labels=labels, model=model, embed=True, name="later")
    for step in (1, 2, 3):
        offline.evaluate_probes(step=step)
    offline.log({"train/loss": 0.5})
    offline.finish()
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        assert sync_journal(offline.dir, fake.client(max_retries=0), progress=False).outcome == "uploaded"
    assert _embedding_posts(fake, offline.id) == 1
    assert sum("has no probe-embedding route yet" in r.getMessage() for r in caplog.records) == 1
    assert len(fake.runs[offline.id]["probe_results"]) == 3 and fake.values(offline.id, "train/loss") == [0.5]
    assert len([r for r in J.JournalReader(offline.dir).records() if r.type == J.T_PROBE_EMBEDDINGS]) == 3


def test_offline_embeddings_go_with_kaimei_sync_once_each(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _head_net(torch)
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run.probe(torch.randn(6, 4), labels=[0, 1, 2, 0, 1, 2], model=model, embed=True)
    for step in (1, 2):
        run.log({"train/loss": 1.0 / step}, step=step)
        run.evaluate_probes(step=step)
    run.finish()
    assert fake.log == []
    records = [r for r in J.JournalReader(run.dir).records() if r.type == J.T_PROBE_EMBEDDINGS]
    assert [(r.header["step"], r.header["rows"], r.header["dim"], len(r.blob)) for r in records] == [(1, 6, 8, 96), (2, 6, 8, 96)]
    fake.chaos, fake.chaos_path = ["500", "drop-after"], "/probe-embeddings"  # an error, then an answer lost on the way
    result = sync_journal(run.dir, fake.client(max_retries=0), progress=False)
    assert result.outcome == "uploaded"
    stored = fake.runs[run.id]
    assert [b["step"] for b in stored["probe_embeddings"]] == [1, 2] and stored["status"] == "finished"
    posts = [path for method, path in fake.log if method == "POST" and path.endswith("/probe-embeddings")]
    assert len(posts) == 4  # the first one three times (refused, lost, repeated under the same key), the second once
    again = sync_journal(run.dir, fake.client(max_retries=0), progress=False)
    assert again.outcome == "up to date" and len(fake.runs[run.id]["probe_embeddings"]) == 2


def test_a_run_keeps_embeddings_at_200_evaluations(fake, tmp_path: Path, caplog, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train import probes

    monkeypatch.setattr(probes, "EMBED_EVALUATIONS", 2)
    model = _head_net(torch)
    run = _live(fake, tmp_path / "a")
    probe = run.probe(torch.randn(6, 4), labels=[0, 1, 2, 0, 1, 2], model=model, embed=True)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        for step in range(1, 5):
            run.evaluate_probes(step=step)
        run.finish()
    assert probe.embedded == 2 and [b["step"] for b in fake.runs[run.id]["probe_embeddings"]] == [1, 2]
    assert len(fake.runs[run.id]["probe_results"]) == 4
    assert sum("the most a run keeps" in r.getMessage() for r in caplog.records) == 1
    # A run resumed past them: Kaimei refuses the first one more, and no other is sent.
    caplog.clear()
    monkeypatch.setattr(probes, "EMBED_EVALUATIONS", 200)
    fake.embedding_evaluations = 1
    other = kaimei.init(dir=tmp_path / "b", sync="offline", **QUIET)
    other.probe(torch.randn(6, 4), labels=[0, 1, 2, 0, 1, 2], model=model, embed=True, name="again")
    for step in range(1, 4):
        other.log({"train/loss": 1.0 / step}, step=step)
        other.evaluate_probes(step=step)
    other.finish()
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        assert sync_journal(other.dir, fake.client(max_retries=0), progress=False).outcome == "uploaded"
    assert [b["step"] for b in fake.runs[other.id]["probe_embeddings"]] == [1]
    posts = [path for method, path in fake.log if method == "POST" and path == f"/v1/runs/{other.id}/probe-embeddings"]
    assert len(posts) == 2 and sum("refused probe embeddings" in r.getMessage() for r in caplog.records) == 1
    assert len(fake.runs[other.id]["probe_results"]) == 3


def test_keras_embeddings_beside_the_predictions(fake, tmp_path: Path) -> None:
    from test_train_adapters import _keras

    keras = _keras()
    from kaimei.train import probes

    model = keras.Sequential([
        keras.Input((6, 3)), keras.layers.Dense(80, activation="tanh", name="wide"), keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(4, activation="softmax", name="head"),
    ])
    weights = [np.array(w) for w in model.get_weights()]
    layers = list(model.layers)
    x = np.random.default_rng(0).normal(size=(9, 6, 3)).astype("float32")
    run = _live(fake, tmp_path)
    run.probe(x, labels=[i % 4 for i in range(9)], model=model, embed=True, name="head-input")
    run.probe(x, labels=[i % 4 for i in range(9)], model=model, embed="wide", name="tokens")
    run.evaluate_probes(step=1)
    run.finish()
    by_set = {fake.probe_sets[b["probe_set"]]["name"]: b for b in fake.runs[run.id]["probe_embeddings"]}
    hidden = np.tanh(x @ weights[0] + weights[1]).mean(axis=1)  # [N, T, D] to [N, D]: what the head reads
    for name, layer in (("head-input", "head"), ("tokens", "wide")):
        body = by_set[name]
        assert (body["layer"], body["rows"], body["source_dim"], body["dim"], body["projection"]) == (layer, 9, 80, 64, "gaussian-64-seed0")
        assert np.allclose(_rows(body), hidden @ probes.projection(80), atol=2e-3)
    results = fake.runs[run.id]["probe_results"]
    assert len(results) == 2 and np.allclose(np.asarray(results[0]["predictions"]), model.predict(x, verbose=0), atol=1e-5)
    # The model itself is as it was: its layers, and its weights.
    assert list(model.layers) == layers and all(np.array_equal(a, b) for a, b in zip(weights, model.get_weights()))


# --- §22: the run's expected length ------------------------------------------------------------------------------------------


def _summary(tmp_path: Path) -> Dict[str, Any]:
    [directory] = find_journals(tmp_path)
    return read_journals([directory])["run"]["summary"]


def test_total_steps_through_init_and_expect(fake, tmp_path: Path) -> None:
    run = _live(fake, tmp_path / "a", total_steps=100)
    assert run.summary["total_steps"] == 100
    run.log({"train/loss": 1.0})
    assert wait_for(lambda: fake.runs.get(run.id, {}).get("summary", {}).get("total_steps") == 100)  # with the first batch
    run.expect(steps=250)
    run.log({"train/loss": 0.5})
    assert wait_for(lambda: fake.runs[run.id]["summary"].get("total_steps") == 250)  # and again when it changes
    run.finish()
    stored = fake.runs[run.id]
    sent = [body["summary"]["total_steps"] for body in stored["bodies"].values() if "total_steps" in body.get("summary", {})]
    assert sent == [100, 250] and stored["finish"]["summary"]["total_steps"] == 250
    # Whole numbers of steps, 1 or more; a wrong one is refused before the run is made.
    for wrong in (0, -5, 2.5, "100", True):
        with pytest.raises(ValueError, match="total_steps"):
            kaimei.init(dir=tmp_path / "b", sync="offline", total_steps=wrong, **QUIET)
    assert find_journals(tmp_path / "b") == []
    other = kaimei.init(dir=tmp_path / "c", sync="offline", **QUIET)
    assert "total_steps" not in other.summary
    with pytest.raises(ValueError, match="total_steps"):
        other.expect(steps=0)
    other.expect(3510.0)  # a whole float counts
    other.finish()
    assert _summary(tmp_path / "c")["total_steps"] == 3510


def test_adapters_say_the_length_only_when_the_run_has_none(tmp_path: Path) -> None:
    run = kaimei.init(dir=tmp_path / "a", sync="offline", **QUIET)
    run._expect_steps(400)
    assert run.summary["total_steps"] == 400
    run._expect_steps(600)  # the adapter's own earlier count: replaced (a second fit)
    assert run.summary["total_steps"] == 600
    run.expect(steps=1000)
    run._expect_steps(700)  # yours stays
    assert run.summary["total_steps"] == 1000
    for wrong in (None, "many", float("inf"), float("nan"), 0, -3):
        run._expect_steps(wrong)  # never raises
    assert run.summary["total_steps"] == 1000
    run.finish()
    own = kaimei.init(dir=tmp_path / "b", sync="offline", **QUIET)
    own.summary["total_steps"] = 50  # set as a summary value by hand: yours too
    own._expect_steps(700)
    assert own.summary["total_steps"] == 50
    own.finish()
    past = kaimei.init(dir=tmp_path / "c", sync="offline", **QUIET)
    for _ in range(20):
        past.log({"train/loss": 1.0})
    past._expect_steps(10)  # a short fit inside a longer run says nothing of the run's length
    assert "total_steps" not in past.summary
    past.finish()


def test_keras_says_its_batches_times_its_epochs(tmp_path: Path) -> None:
    from test_train_adapters import _keras

    keras = _keras()
    kaimei.autolog(["keras"], sync="offline", dir=str(tmp_path / "auto"), **QUIET)
    x, y = np.random.rand(48, 4).astype("float32"), np.random.rand(48, 1).astype("float32")

    def model() -> Any:
        made = keras.Sequential([keras.Input((4,)), keras.layers.Dense(1)])
        made.compile(optimizer="sgd", loss="mse")
        return made

    model().fit(x, y, batch_size=16, epochs=2, verbose=0)
    assert _summary(tmp_path / "auto")["total_steps"] == 6  # 3 batches, 2 epochs
    kaimei.autolog(disable=True)
    # In a run of your own: a fit that starts at a later epoch has fewer steps to come, a second fit goes on from
    # the first, and a length you gave stays.
    from kaimei.train.adapters.keras import callback_class

    run = kaimei.init(dir=tmp_path / "own", sync="offline", **QUIET)
    net = model()
    net.fit(x, y, batch_size=16, epochs=5, initial_epoch=3, verbose=0, callbacks=[callback_class()(run=run)])
    assert run.summary["total_steps"] == 6 and run.step == 6
    net.fit(x, y, batch_size=8, epochs=1, verbose=0, callbacks=[callback_class()(run=run)])
    assert run.summary["total_steps"] == 12 and run.step == 12
    run.finish()
    given = kaimei.init(dir=tmp_path / "given", sync="offline", total_steps=999, **QUIET)
    model().fit(x, y, batch_size=16, epochs=1, verbose=0, callbacks=[callback_class()(run=given)])
    assert given.summary["total_steps"] == 999
    given.finish()


def test_boosting_rounds_are_the_length(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4))
    y = (x[:, 0] > 0).astype(int)
    lightgbm = pytest.importorskip("lightgbm")
    kaimei.autolog(["lightgbm"], sync="offline", dir=str(tmp_path / "lightgbm"), **QUIET)
    lightgbm.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, lightgbm.Dataset(x, label=y), 7)
    assert _summary(tmp_path / "lightgbm")["total_steps"] == 7
    kaimei.autolog(disable=True)
    xgboost = pytest.importorskip("xgboost")
    kaimei.autolog(["xgboost"], sync="offline", dir=str(tmp_path / "xgboost"), **QUIET)
    xgboost.train({"objective": "binary:logistic", "max_depth": 2}, xgboost.DMatrix(x, label=y), num_boost_round=6)
    assert _summary(tmp_path / "xgboost")["total_steps"] == 6
    kaimei.autolog(disable=True)
    # The scikit-learn API trains through the same function: its n_estimators are the rounds.
    kaimei.autolog(["xgboost"], sync="offline", dir=str(tmp_path / "xgb-sklearn"), **QUIET)
    xgboost.XGBClassifier(n_estimators=4, max_depth=2).fit(x, y)
    assert _summary(tmp_path / "xgb-sklearn")["total_steps"] == 4
    kaimei.autolog(disable=True)
    catboost = pytest.importorskip("catboost")
    kaimei.autolog(["catboost"], sync="offline", dir=str(tmp_path / "catboost"), **QUIET)
    catboost.CatBoostClassifier(iterations=5, depth=2, verbose=False, train_dir=str(tmp_path / "cb")).fit(x, y)
    assert _summary(tmp_path / "catboost")["total_steps"] == 5


def test_trainers_say_their_own_count_of_steps(tmp_path: Path) -> None:
    """Hugging Face's ``state.max_steps``, and Lightning's ``estimated_stepping_batches`` once its loaders are up."""
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from kaimei.train.adapters.transformers import callback_class

    run = kaimei.init(dir=tmp_path / "hf", sync="offline", **QUIET)
    callback = callback_class()(run=run)
    state = SimpleNamespace(global_step=0, max_steps=120, is_world_process_zero=True)
    callback.on_train_begin(SimpleNamespace(to_dict=lambda: {}), state, SimpleNamespace())
    assert run.summary["total_steps"] == 120
    run.finish()
    torch = pytest.importorskip("torch")
    L = pytest.importorskip("lightning.pytorch")
    from test_train_adapters import _lightning_module, _trainer

    kaimei.autolog(["lightning", "pytorch"], sync="offline", dir=str(tmp_path / "pl"), **QUIET)
    module, train, val = _lightning_module(L, torch)
    _trainer(L, tmp_path, max_epochs=2, logger=False, accumulate_grad_batches=2).fit(module, train, val)
    assert _summary(tmp_path / "pl")["total_steps"] == 8  # 8 batches an epoch, a step every 2, 2 epochs


def test_stable_baselines3_says_its_total_timesteps(tmp_path: Path) -> None:
    sb3 = pytest.importorskip("stable_baselines3")
    pytest.importorskip("gymnasium")
    kaimei.autolog(["stable_baselines3"], sync="offline", dir=str(tmp_path), **QUIET)
    sb3.A2C("MlpPolicy", "CartPole-v1", n_steps=8, seed=0, device="cpu").learn(total_timesteps=160)
    assert _summary(tmp_path)["total_steps"] == 160


# --- the model as Kaimei found it, and the training's own passes -----------------------------------------------------------


def _lora_net(torch: Any) -> Any:
    """A linear layer with a low-rank update as loralib writes it (merged into the weight by ``eval()``, taken apart
    again by ``train()``), and a layer that caches for evaluation and drops what it cached in ``train()``."""

    class LoRA(torch.nn.Linear):
        def __init__(self) -> None:
            super().__init__(4, 6)
            self.weight.requires_grad_(False)
            self.a = torch.nn.Parameter(torch.randn(2, 4) * 0.3)
            self.b = torch.nn.Parameter(torch.randn(6, 2) * 0.3)
            self.merged = False

        def train(self, mode: bool = True) -> Any:
            super().train(mode)
            if mode and self.merged:
                self.weight.data -= self.b.data @ self.a.data
                self.merged = False
            elif not mode and not self.merged:
                self.weight.data += self.b.data @ self.a.data
                self.merged = True
            return self

        def forward(self, x: Any) -> Any:
            out = super().forward(x)
            return out if self.merged else out + x @ (self.b @ self.a).T

    class Cached(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(6))
            self.cache: Any = None

        def train(self, mode: bool = True) -> Any:
            super().train(mode)
            if mode:
                self.cache = None
            return self

        def forward(self, x: Any) -> Any:
            if self.training:
                return x * self.scale
            if self.cache is None:
                self.cache = self.scale.detach().clone()
            return x * self.cache

    torch.manual_seed(0)
    return torch.nn.Sequential(LoRA(), Cached(), torch.nn.Tanh(), torch.nn.Linear(6, 3))


def test_a_module_whose_train_does_more_than_keep_a_flag_is_asked_through_it(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate

    model = _lora_net(torch)
    lora, cached = model[0], model[1]
    x = torch.randn(10, 4)
    labels = [i % 3 for i in range(10)]
    data = (x, torch.tensor(labels))
    run = _live(fake, tmp_path)
    run.probe(x, labels=labels, model=model)
    model.train()
    weight = lora.weight.detach().clone()
    assert run.evaluate_probes(step=1) == 1
    # Merged for the probe's eval() and taken apart again: the adapters are what training reads, and moves.
    assert model.training and lora.training and not lora.merged and cached.cache is None
    assert torch.allclose(lora.weight, weight, atol=1e-6)
    _loss(model, data).backward()
    assert float(lora.a.grad.abs().sum()) > 0 and float(lora.b.grad.abs().sum()) > 0
    model.zero_grad()
    # A landscape: bit for bit, whatever train() did to the weights on the way.
    before = _whole(model)
    calculate("random-plane", model, data, loss=_loss, resolution=3)
    assert _alike(torch, before, _whole(model)) and not lora.merged and cached.cache is None
    # The layer kept in eval mode (merged) inside a training model stays so, for both.
    lora.eval()
    before = _whole(model)
    assert lora.merged and model.training and not lora.training
    calculate("random-plane", model, data, loss=_loss, resolution=3)
    assert _alike(torch, before, _whole(model)) and lora.merged
    assert run.evaluate_probes(step=2) == 1
    assert lora.merged and model.training and not lora.training and cached.training and cached.cache is None
    assert torch.allclose(lora.weight, before["0.weight"], atol=1e-6)
    run.finish()


def test_layers_frozen_at_the_optimizers_steps_stay_so_for_every_job(tmp_path: Path) -> None:
    """What is frozen is read at the optimizer's steps, where the model is as it trains: a model trained wholly in
    eval mode has every batch norm frozen, and a frozen layer stays frozen for a plane computed when the whole model
    is in eval mode: at an epoch's end, at the run's, and one asked for there and then."""
    torch = pytest.importorskip("torch")

    def trained(folder: Path, as_it_trains: Any) -> List[str]:
        model, data = _bn_net(torch), _bn_data(torch)
        optimizer = _bn_optimizer(torch, model, decay=0.5)
        run = kaimei.init(dir=folder, sync="offline", detail="metrics", **QUIET)
        options: Dict[str, Any] = dict(model=model, loss=_loss, data=data, batch_size=12, resolution=3)
        run.landscape("random-plane", every="epoch", **options)
        run.landscape("random-plane", at="end", seed=1, **options)
        for step in range(1, 5):
            as_it_trains(model)
            optimizer.zero_grad()
            _loss(model, data).backward()
            optimizer.step()
            run.log({"train/loss": 0.0})
            model.eval()  # a validation
            if step == 2:
                run.log({"val/loss": 0.0}, epoch=1, commit=False)
                run.landscape("random-plane", seed=2, **options)
        run.finish()
        bodies = read_journals(find_journals(folder))["landscapes"]
        assert len(bodies) == 3
        return [body["stats"]["batchnorm"] for body in bodies]

    def backbone_frozen(model: Any) -> None:
        model.train()
        model[1].eval()
        model[4].eval()

    assert trained(tmp_path / "eval", lambda model: model.eval()) == ["running"] * 3
    assert trained(tmp_path / "frozen", backbone_frozen) == ["running"] * 3
    assert trained(tmp_path / "plain", lambda model: model.train()) == ["batch"] * 3


def test_kaimeis_own_passes_are_not_recorded_as_a_training_steps(tmp_path: Path) -> None:
    """``detail="max"``: the hooks armed for the next training step (activations, batch-norm drift, per-example
    losses, micro-batch gradients) leave a landscape's passes alone, though its batch norms are in training mode and
    it takes gradients."""
    torch = pytest.importorskip("torch")

    def layers(folder: Path, landscapes: bool) -> Dict[str, Any]:
        model, data = _bn_net(torch), _bn_data(torch)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        run = kaimei.init(dir=folder, sync="offline", detail="max", **QUIET)
        run.watch(model, optimizer)
        model.train()
        other = (data[0] * 3.0 + 1.0, data[1])  # not the training's batch: its statistics would show
        if landscapes:
            options: Dict[str, Any] = dict(model=model, loss=_loss, data=other, batches=1, batch_size=48)
            run.landscape("random-plane", resolution=3, **options)
            run.landscape("sharpness", iterations=3, **options)
        torch.manual_seed(3)
        for _ in range(2):
            optimizer.zero_grad()
            _loss(model, data).backward()
            optimizer.step()
            run.log({"train/loss": 0.0})
        run.finish()
        journal = read_journals(find_journals(folder))
        found: Dict[str, Any] = {}
        for row in journal["layers"]:
            if row["key"].startswith(("layers/act_", "layers/bn_")):
                found.setdefault(row["key"], (row["layers"], row["values"]))
        for row in journal["series"]:
            if row["key"].startswith(("train/example_loss", "opt/noise")):
                found.setdefault("series", []).append((row["key"], row["step"], row["value"]))
        return found

    plain = layers(tmp_path / "plain", False)
    assert {"layers/act_std", "layers/bn_var_drift"} <= set(plain)
    assert layers(tmp_path / "with", True) == plain


def test_a_named_layer_is_read_as_it_answered_and_by_its_kind(fake, tmp_path: Path) -> None:
    """``embed="<module>"``: the module's own answer, though an in-place layer follows it; a 1-D convolution's
    ``[N, C, L]`` is averaged over its positions, a block is read as its last layer says, and a block that reshapes
    a convolution's map into tokens is read as tokens."""
    torch = pytest.importorskip("torch")

    class Patches(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Conv2d(1, 7, 4, stride=4)

        def forward(self, x: Any) -> Any:
            return self.proj(x).flatten(2).transpose(1, 2)  # [N, 7, 2, 2] to [N, 4, 7]

    class Sight(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patches = Patches()
            self.head = torch.nn.Linear(7, 3)

        def forward(self, x: Any) -> Any:
            return self.head(self.patches(x).mean(dim=1))

    torch.manual_seed(0)
    picture = torch.nn.Sequential()
    picture.add_module("conv", torch.nn.Conv2d(1, 5, 3, padding=1))
    picture.add_module("bn", torch.nn.BatchNorm2d(5))
    picture.add_module("relu", torch.nn.ReLU(inplace=True))
    picture.add_module("pool", torch.nn.AdaptiveAvgPool2d(1))
    picture.add_module("flat", torch.nn.Flatten())
    picture.add_module("fc", torch.nn.Linear(5, 3))
    signal = torch.nn.Sequential()
    signal.add_module("block", torch.nn.Sequential(torch.nn.Conv1d(2, 6, 3, padding=1), torch.nn.ReLU()))
    signal.add_module("pool", torch.nn.AdaptiveAvgPool1d(1))
    signal.add_module("flat", torch.nn.Flatten())
    signal.add_module("fc", torch.nn.Linear(6, 3))
    sight = Sight()
    images, waves = torch.randn(6, 1, 8, 8), torch.randn(6, 2, 20)
    labels = [i % 3 for i in range(6)]
    run = _live(fake, tmp_path)
    run.probe(images, labels=labels, model=picture, embed="bn", name="picture")
    run.probe(waves, labels=labels, model=signal, embed="block.0", name="conv1d")
    run.probe(waves, labels=labels, model=signal, embed="block", name="block")
    run.probe(images, labels=labels, model=sight, embed="patches", name="patches")
    run.evaluate_probes(step=1)
    run.finish()
    by_set = {fake.probe_sets[b["probe_set"]]["name"]: b for b in fake.runs[run.id]["probe_embeddings"]}
    for model in (picture, signal, sight):
        model.eval()
    with torch.no_grad():
        answered = picture.bn(picture.conv(images))
        own = answered.mean(dim=(2, 3)).numpy()
        clipped = torch.relu(answered).mean(dim=(2, 3)).numpy()
        channels = signal.block[0](waves).mean(dim=2).numpy()  # [N, C, L] to [N, C]
        block = signal.block(waves).mean(dim=2).numpy()
        tokens = sight.patches(images).mean(dim=1).numpy()  # [N, T, D] to [N, D]
    assert not np.allclose(own, clipped, atol=1e-2)
    assert np.allclose(_rows(by_set["picture"]), own, atol=2e-3)
    assert (by_set["conv1d"]["rows"], by_set["conv1d"]["dim"]) == (6, 6) and np.allclose(_rows(by_set["conv1d"]), channels, atol=2e-3)
    assert by_set["block"]["dim"] == 6 and np.allclose(_rows(by_set["block"]), block, atol=2e-3)
    assert by_set["patches"]["dim"] == 7 and np.allclose(_rows(by_set["patches"]), tokens, atol=2e-3)
    assert _hooks(picture) == 0 and _hooks(signal) == 0 and _hooks(sight) == 0


def test_a_set_kaimei_takes_no_more_embeddings_of_stops_reading_its_layer(fake, tmp_path: Path, caplog) -> None:
    """A live run resumed past the evaluations a run keeps: the first refusal is the last record made."""
    torch = pytest.importorskip("torch")
    fake.embedding_evaluations = 1
    model = _head_net(torch)
    run = _live(fake, tmp_path)
    probe = run.probe(torch.randn(6, 4), labels=[0, 1, 2, 0, 1, 2], model=model, embed=True)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        for step in (1, 2):
            run.evaluate_probes(step=step)
        wait_for(lambda: probe.ref in run._uploader._embeddings_refused)
        for step in (3, 4, 5):
            run.evaluate_probes(step=step)
        run.finish()
    assert probe.embedded == 2 and [b["step"] for b in fake.runs[run.id]["probe_embeddings"]] == [1]
    assert _embedding_posts(fake, run.id) == 2 and len(fake.runs[run.id]["probe_results"]) == 5
    assert sum("refused probe embeddings" in r.getMessage() for r in caplog.records) == 1


def test_probes_of_a_compiled_model_are_evaluated_and_their_layer_read(fake, tmp_path: Path) -> None:
    """A ``torch.compile``d module has no truth value (it answers with its length, and most modules have none), and
    its graphs know nothing of a hook put on after they were traced: the probe is still evaluated, and with
    ``embed=True`` the layer is read from the module itself, also after a validation pass compiled the eval graph."""
    torch = pytest.importorskip("torch")
    try:
        compiled = torch.compile(_head_net(torch), backend="eager")
    except Exception as exc:  # noqa: BLE001 - a build of PyTorch without the compiler front end
        pytest.skip(f"torch.compile is not available here: {exc}")
    with pytest.raises(TypeError):
        bool(compiled)
    x = torch.randn(10, 4)
    run = _live(fake, tmp_path)
    probe = run.probe(x, labels=[i % 3 for i in range(10)], model=compiled, embed=True, batch_size=4)
    compiled.eval()
    with torch.no_grad():
        compiled(x)  # a validation pass: the eval-mode graph is compiled here, with no hook on the layer
    compiled.train()
    assert run.evaluate_probes(step=1) == 1
    assert run.evaluate_probes(step=2) == 1
    run.finish()
    bodies = fake.runs[run.id]["probe_embeddings"]
    assert [body["step"] for body in bodies] == [1, 2] and all(body["layer"] == "fc" for body in bodies)
    assert len(fake.runs[run.id]["probe_results"]) == 2 and probe.embedded == 2
    with torch.no_grad():
        read = compiled._orig_mod.body.eval()(x).numpy()
    compiled.train()
    assert np.allclose(_rows(bodies[0]), read, atol=1e-3)
    assert compiled.training and compiled._orig_mod.drop.training and _hooks(compiled) == 0


def test_kaimeis_own_pass_is_known_on_every_thread() -> None:
    """PyTorch runs a backward pass on a worker thread of its own for a model on a GPU: the hooks there must know."""
    import threading

    from kaimei.train import _modes

    seen: List[bool] = []
    assert not _modes.in_own_pass()
    with _modes.own_pass():
        worker = threading.Thread(target=lambda: seen.append(_modes.in_own_pass()))
        worker.start()
        worker.join()
        with _modes.own_pass():
            pass
        assert _modes.in_own_pass()
    assert seen == [True] and not _modes.in_own_pass()
