"""Loss landscapes (phase 5): grids exact against direct evaluation, trajectories built inside a known plane, the
top Hessian eigenvalue against a dense eigendecomposition, weights restored bit for bit, fixed batches and their
fingerprints, ``run.landscape`` on schedules, uploads (live, offline then ``kaimei sync``, refused), and the
``kaimei landscape`` command."""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, List

import pytest

import kaimei
from _train_fake import serve
from kaimei.train.export import read_journals
from kaimei.train.journal import T_LANDSCAPE, JournalReader, find_journals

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


def _torch_setup(double: bool = True) -> Any:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2))
    if double:
        model = model.double()
    dtype = torch.float64 if double else torch.float32
    x, y = torch.randn(64, 3, dtype=dtype), torch.randint(0, 2, (64,))

    def loss(m: Any, batch: Any) -> Any:
        return torch.nn.functional.cross_entropy(m(batch[0]), batch[1])

    return torch, model, (x, y), loss


def _state(model: Any) -> List[Any]:
    return [t.detach().clone() for t in list(model.parameters()) + list(model.buffers())]


def _same(torch: Any, a: List[Any], b: List[Any]) -> bool:
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


# --- grids, directions, lines --------------------------------------------------------------------------------------------


def test_random_plane_grid_is_exact_against_direct_evaluation() -> None:
    torch, model, data, loss = _torch_setup()
    from kaimei.train.landscape import as_model, fixed_batches, random_directions
    from kaimei.train.landscape.methods import compute

    before = _state(model)
    adapter = as_model(model, loss=loss)
    evalset = fixed_batches(data, batches=4, batch_size=16, seed=3)
    body = compute("random-plane", adapter, evalset, resolution=5, ranges=[[-1, 1], [-0.5, 0.5]], seed=11)
    assert _same(torch, before, _state(model))
    d1, d2 = random_directions(adapter, adapter.get(), seed=11)
    center = [p.detach().clone() for p in model.parameters()]
    xs, ys = body["grid"]["x"], body["grid"]["y"]
    assert len(xs) == 5 and len(ys) == 5 and ys[0] == -0.5 and xs[-1] == 1
    for j in (0, 2, 4):
        for i in (0, 1, 3, 4):
            with torch.no_grad():
                for p, c, a, b in zip(model.parameters(), center, d1, d2):
                    p.copy_(c + xs[i] * a + ys[j] * b)
                direct = sum(loss(model, batch).item() * size for batch, size in zip(evalset.batches, evalset.sizes)) / evalset.examples
                for p, c in zip(model.parameters(), center):
                    p.copy_(c)
            assert abs(body["grid"]["loss"][j][i] - direct) <= 1e-6
    assert body["eval_fingerprint"] == evalset.fingerprint and body["normalization"] == "filter"


def test_filter_normalised_directions() -> None:
    torch, model, _data, loss = _torch_setup()
    from kaimei.train.landscape import as_model, random_directions

    adapter = as_model(model, loss=loss)
    center = adapter.get()
    d1, d2 = random_directions(adapter, center, seed=1)
    for w, d in zip(center, d1):
        if w.dim() <= 1:
            assert torch.count_nonzero(d) == 0  # biases don't move (Li et al.)
        else:
            assert torch.allclose(d.norm(dim=1), w.norm(dim=1), rtol=1e-9)
    assert not all(torch.equal(a, b) for a, b in zip(d1, d2))
    with_bias = random_directions(adapter, center, seed=1, bias=True)[0]
    assert torch.allclose(with_bias[1].norm(), center[1].norm())


def test_line_between_two_points() -> None:
    torch, model, data, loss = _torch_setup()
    from kaimei.train.landscape import calculate

    start = [p.detach().clone() for p in model.parameters()]
    end = [p + 0.3 for p in start]
    body = calculate("line", model, data, loss=loss, start=start, end=end, alphas=[0.0, 0.5, 1.0], batches=1, batch_size=64)
    with torch.no_grad():
        for p, a, b in zip(model.parameters(), start, end):
            p.copy_(0.5 * a + 0.5 * b)
        middle = loss(model, data).item()
        for p, a in zip(model.parameters(), start):
            p.copy_(a)
    assert body["line"]["loss"][1] == pytest.approx(middle, abs=1e-9)
    assert body["line"]["loss"][0] == pytest.approx(loss(model, data).item(), abs=1e-9)
    # Contract §7: a line's resolution is [points]. The API refuses [points, 1] (found end to end).
    assert body["resolution"] == [3]


# --- the trajectory plane ---------------------------------------------------------------------------------------------------


def _plane_snapshots(tmp_path: Path, dtype: str) -> Any:
    from kaimei.train.landscape import Snapshots, VectorModel

    rng = np.random.default_rng(0)
    dim = 50
    # Exactly representable in float16, as are the coordinates and every sum below.
    u = rng.integers(-4, 5, size=dim) / 8.0
    v = rng.integers(-4, 5, size=dim) / 8.0
    final = rng.integers(-64, 64, size=dim) / 16.0
    coords = [(a / 4.0, b / 4.0) for a, b in [(-8, 3), (-6, 5), (-5, 1), (-3, -2), (-2, 2), (-1, 1)]]
    store = Snapshots(tmp_path / dtype, ["x"], [(dim,)], dtype=dtype)
    for step, (a, b) in enumerate(coords):
        store.add(step * 10, [final + a * u + b * v])
    model = VectorModel(final, lambda x: float(np.sum(x**2)))
    return store, model, final, u, v, coords


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_trajectory_inside_a_known_plane_projects_exactly(tmp_path: Path, dtype: str) -> None:
    from kaimei.train.landscape import pca_plane

    store, model, final, u, v, coords = _plane_snapshots(tmp_path, dtype)
    plane = pca_plane(model, store)
    assert sum(plane["explained_variance"]) == pytest.approx(1.0, abs=1e-12)
    got = np.asarray(plane["coords"])
    true = np.asarray([[a, b] for a, b in coords]) @ np.vstack([u, v])  # each snapshot's offset from the final point
    # Coordinates in an orthonormal basis of the plane: every distance and angle is kept exactly.
    assert np.allclose(got @ got.T, true @ true.T, atol=1e-9)
    d1, d2 = (np.asarray(d[0], dtype=np.float64) for d in plane["directions"])
    assert abs(d1 @ d1 - 1) < 1e-6 and abs(d2 @ d2 - 1) < 1e-6 and abs(d1 @ d2) < 1e-6
    for (x, y), offset in zip(got, true):
        assert np.allclose(x * d1 + y * d2, offset, atol=1e-5)  # the snapshot is on the plane, at (x, y)


def test_snapshots_thin_to_40_and_the_gram_streams(tmp_path: Path) -> None:
    from kaimei.train.landscape import Snapshots

    rng = np.random.default_rng(1)
    shapes = [(30, 7), (11,)]
    store = Snapshots(tmp_path, ["a", "b"], shapes, limit=40, dtype="float32")
    arrays = []
    thinned = 0
    for step in range(57):
        snap = [rng.normal(size=s).astype(np.float32) for s in shapes]
        arrays.append((step, snap))
        thinned += store.add(step, snap)
    assert len(store) <= 40 and thinned >= 1 and store.steps[0] == 0 and store.steps[-1] == 56
    final = [rng.normal(size=s).astype(np.float32) for s in shapes]
    kept = dict(arrays)
    diffs = np.stack([np.concatenate([(kept[s][t] - final[t]).reshape(-1) for t in range(2)]) for s in store.steps]).astype(np.float64)
    gram = store.gram(final, chunk=17)  # chunks that cut across tensors
    assert np.allclose(gram, diffs @ diffs.T, rtol=1e-6)
    assert np.allclose(store.read(3)[0], kept[store.steps[3]][0], rtol=0, atol=1e-6)  # float32 differences


# --- the Hessian ------------------------------------------------------------------------------------------------------------


def _dense_hessian(torch: Any, model: Any, data: Any, loss: Any) -> Any:
    names = [n for n, _p in model.named_parameters()]
    shapes = [p.shape for p in model.parameters()]
    flat = torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    def f(vector: Any) -> Any:
        params, at = {}, 0
        for name, shape in zip(names, shapes):
            count = int(np.prod(shape))
            params[name] = vector[at : at + count].reshape(shape)
            at += count
        return torch.nn.functional.cross_entropy(torch.func.functional_call(model, params, data[0]), data[1])

    return torch.autograd.functional.hessian(f, flat)


def test_top_hessian_eigenvalue_matches_a_dense_eigendecomposition() -> None:
    torch, model, data, loss = _torch_setup()
    from kaimei.train.landscape import calculate

    before = _state(model)
    body = calculate("hessian", model, data, loss=loss, batches=1, batch_size=64, top=3, iterations=40, trace_samples=200, density_runs=2)
    assert _same(torch, before, _state(model))
    dense = torch.linalg.eigvalsh(_dense_hessian(torch, model, data, loss)).flip(0)
    tops = body["stats"]["top_eigenvalues"]
    assert abs(tops[0] - dense[0].item()) <= 1e-4 * abs(dense[0].item())
    assert tops[1] == pytest.approx(dense[1].item(), rel=1e-4)
    trace = torch.trace(_dense_hessian(torch, model, data, loss)).item()
    assert body["stats"]["trace"] == pytest.approx(trace, rel=0.25)  # Hutchinson: an estimate
    density = body["stats"]["density"]
    values, xs = np.asarray(density["values"]), np.asarray(density["grid"])
    area = float(np.sum((values[1:] + values[:-1]) * np.diff(xs)) / 2)
    assert area == pytest.approx(1.0, rel=1e-6) and len(density["grid"]) == 200


def test_hessian_of_other_models() -> None:
    """A JAX pytree (exact forward-over-reverse), a scipy-style vector with ``hessp``, and the protocol with finite
    differences: each on a quadratic whose eigenvalues are known."""
    from kaimei.train.landscape import ProtocolModel, VectorModel, calculate, top_eigenvalues
    from kaimei.train.landscape.data import EvalSet

    a = np.diag([5.0, 2.0, 0.5, -1.0])
    vector = VectorModel(np.ones(4), lambda x: 0.5 * x @ a @ x, jac=lambda x: a @ x, hessp=lambda x, p: a @ p)
    assert top_eigenvalues(vector, EvalSet([None]), k=2, iterations=10) == [pytest.approx(5.0), pytest.approx(2.0)]

    class Quadratic:
        def __init__(self) -> None:
            self.x = np.ones(4)

        def params(self) -> List[Any]:
            return [self.x]

        def set_params(self, arrays: List[Any]) -> None:
            self.x = np.asarray(arrays[0], dtype=np.float64)

        def loss(self, batch: Any) -> float:
            return float(0.5 * self.x @ a @ self.x)

    protocol = ProtocolModel(Quadratic())
    assert top_eigenvalues(protocol, EvalSet([None]), k=1, iterations=6)[0] == pytest.approx(5.0, rel=1e-3)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    params = {"w": jnp.ones(4)}
    matrix = jnp.asarray(a)
    body = calculate("hessian", params, None, loss=lambda p, batch: 0.5 * p["w"] @ matrix @ p["w"], top=2, iterations=8, trace_samples=0, density_runs=0)
    assert body["stats"]["top_eigenvalues"] == [pytest.approx(5.0, rel=1e-5), pytest.approx(2.0, rel=1e-5)]
    _ = jax


def test_noise_scale_and_step_probe() -> None:
    torch, model, data, loss = _torch_setup()
    from kaimei.train.landscape import as_model, fixed_batches, noise_scale, step_probe

    adapter = as_model(model, loss=loss)
    evalset = fixed_batches(data, batches=4, batch_size=16)
    before = _state(model)
    found = noise_scale(adapter, evalset)
    grads = []
    for batch in evalset.batches:
        model.zero_grad()
        loss(model, batch).backward()
        grads.append(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))
    model.zero_grad()
    small = sum((g @ g).item() for g in grads) / 4
    whole = torch.stack(grads).mean(0)
    big = (whole @ whole).item()
    expected = 16 * 4 * (small - big) / 3 / ((4 * big - small) / 3)
    assert found["noise_scale"] == pytest.approx(expected, rel=1e-9) and found["batch_size"] == 16
    start = adapter.get()
    update = [torch.full_like(p, 0.01) for p in start]
    probe = step_probe(adapter, start, update, evalset.batches[0])
    with torch.no_grad():
        for p, s, u in zip(model.parameters(), start, update):
            p.copy_(s + 2.0 * u)
        direct = loss(model, evalset.batches[0]).item()
        for p, s in zip(model.parameters(), start):
            p.copy_(s)
    assert probe[2.0] == pytest.approx(direct, abs=1e-12) and set(probe) == {0.0, 0.25, 0.5, 1.0, 2.0, 4.0}
    for p in model.parameters():
        p.grad = None
    assert _same(torch, before, _state(model))


def test_weights_and_mode_are_restored_bit_for_bit() -> None:
    """Batch norm's running statistics, dropout and the training mode stay as they were, whatever is computed."""
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import calculate

    torch.manual_seed(2)
    model = torch.nn.Sequential(torch.nn.Linear(3, 6), torch.nn.BatchNorm1d(6), torch.nn.Dropout(0.5), torch.nn.Linear(6, 2))
    model.train()
    data = (torch.randn(32, 3), torch.randint(0, 2, (32,)))
    loss = torch.nn.CrossEntropyLoss()  # a loss module: loss(model(x), y)
    before = _state(model)
    rng = torch.get_rng_state()
    for kind in ("random-plane", "hessian", "noise-scale"):
        calculate(kind, model, data, loss=loss, resolution=3, batch_size=8, iterations=4, trace_samples=2, density_runs=1)
        assert _same(torch, before, _state(model)) and model.training
    assert torch.equal(rng, torch.get_rng_state())  # the training's random stream is untouched


# --- fixed batches --------------------------------------------------------------------------------------------------------------


def test_fixed_batches_are_chosen_by_seed() -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.landscape import fixed_batches

    x, y = np.arange(200.0).reshape(100, 2), np.arange(100)
    a, b, c = (fixed_batches((x, y), batches=3, batch_size=10, seed=s) for s in (0, 0, 1))
    assert a.fingerprint == b.fingerprint != c.fingerprint and a.examples == 30
    assert len({int(v) for batch in a.batches for v in batch[1]}) == 30  # no example twice
    dataset = torch.utils.data.TensorDataset(torch.as_tensor(x), torch.as_tensor(y))
    loader = torch.utils.data.DataLoader(dataset, batch_size=10, shuffle=True)
    d, e = fixed_batches(loader, batches=2, seed=4), fixed_batches(loader, batches=2, seed=4)
    assert d.fingerprint == e.fingerprint and d.sizes == [10, 10]
    listed = fixed_batches([(x[:5], y[:5]), (x[5:9], y[5:9])], batches=4)
    assert listed.sizes == [5, 4]


# --- run.landscape ------------------------------------------------------------------------------------------------------------------


def _train(torch: Any, run: Any, model: Any, optimizer: Any, data: Any, steps: int, epochs: int = 1) -> None:
    for epoch in range(epochs):
        for _ in range(steps):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(data[0]), data[1]).backward()
            optimizer.step()
            run.log({"train/loss": 0.0})
        run.log({}, epoch=epoch + 1, commit=False)


def test_run_landscape_on_schedules_and_at_the_end(tmp_path: Path) -> None:
    torch, model, data, loss = _torch_setup()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="metrics", **QUIET)
    run.watch(model, optimizer)
    run.landscape("step-probe", every=5, loss=loss, data=data, batch_size=16)
    run.landscape("sharpness", every="epoch", loss=loss, data=data, batch_size=16, iterations=8)
    run.landscape("trajectory", at="end", loss=loss, data=data, batch_size=16, resolution=5, every=3)
    run.landscape("line", at="end", loss=loss, data=data, batch_size=16)
    now = run.landscape("random-plane", loss=loss, data=data, batch_size=16, resolution=3)
    assert now["kind"] == "random-plane" and now["center_step"] == 0
    _train(torch, run, model, optimizer, data, steps=10, epochs=2)
    final = _state(model)
    run.finish()
    assert _same(torch, final, _state(model))
    journal = read_journals(find_journals(tmp_path))
    probes = {r["key"]: r for r in journal["series"] if r["key"].startswith("landscape/step_probe/")}
    assert set(probes) == {f"landscape/step_probe/x{k}" for k in ("0", "0.25", "0.5", "1", "2", "4")}
    assert sorted({r["step"] for r in journal["series"] if r["key"] == "landscape/step_probe/x1"}) == [4, 9, 14, 19]
    sharp = [(r["step"], r["value"]) for r in journal["series"] if r["key"] == "landscape/sharpness"]
    assert [s for s, _v in sharp] == [10, 20] and all(v > 0 for _s, v in sharp)
    assert {r["value"] for r in journal["series"] if r["key"] == "landscape/stability_line"} == {4.0}  # 2 / lr
    landscapes = journal["landscapes"]
    assert [b["kind"] for b in landscapes] == ["random-plane", "pca-plane", "line"]
    pca = landscapes[1]
    assert pca["center_step"] == 20 and len(pca["trajectory"]) >= 5 and pca["normalization"] == "pca"
    # (A network's path leaves its plane: every point has its coordinate along the third direction, and the final
    # point, the origin, has 0.)
    assert pca["trajectory"][0]["step"] == 0 and pca["trajectory"][-1] == {"step": 20, "x": 0.0, "y": 0.0, "z": 0.0, "loss": pytest.approx(pca["trajectory"][-1]["loss"])}
    assert sum(pca["explained_variance"]) <= 1 + 1e-9 and pca["explained_variance"][0] >= pca["explained_variance"][1]
    assert len(pca["explained_variance"]) == 3 and pca["explained_variance"][1] >= pca["explained_variance"][2] > 0
    assert pca["stats"]["levels"] == 1 + len(pca["insets"]) and "batchnorm" not in pca["stats"]
    line = landscapes[2]["line"]
    assert line["from_step"] == 0 and line["to_step"] == 20 and len(line["alpha"]) == 51
    timed = [e for e in journal["events"] if e["kind"] == "custom" and e["payload"].get("name") == "landscape"]
    assert {e["payload"]["landscape"] for e in timed} == {"step-probe", "sharpness", "pca-plane", "line", "random-plane"}
    assert all(e["payload"]["compute_seconds"] >= 0 for e in timed)


def test_trajectory_snapshots_are_written_off_the_training_thread(tmp_path: Path, monkeypatch: Any) -> None:
    # 0.25.0 wrote each snapshot on the training thread: ResNet-50 trained 24% slower while its trajectory was young.
    torch, model, data, loss = _torch_setup()
    from kaimei.train.landscape.snapshots import Snapshots

    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="metrics", **QUIET)
    run.watch(model, optimizer)
    release, writers = threading.Event(), []
    add = Snapshots.add

    def held(self: Any, step: int, arrays: Any) -> bool:
        writers.append((step, threading.current_thread().name))
        if len(writers) == 2:
            release.wait(30)  # the writer holds the snapshot of the 10th update (step 9) until training is done
        return add(self, step, arrays)

    monkeypatch.setattr(Snapshots, "add", held)
    run.landscape("trajectory", at="end", loss=loss, data=data, batch_size=16, resolution=5)
    began = time.perf_counter()
    _train(torch, run, model, optimizer, data, steps=40)
    assert time.perf_counter() - began < 20  # training never waited for the writer
    assert [step for step, _name in writers] == [0, 9]  # the snapshots due meanwhile waited instead
    assert {name for _step, name in writers} == {"kaimei-landscape-snapshots"}
    job = run._landscapes.jobs[0]
    assert job.snap_every >= 20 and job.due  # behind: the default schedule slowed down
    release.set()
    run.finish()
    pca = read_journals(find_journals(tmp_path))["landscapes"][0]
    assert pca["kind"] == "pca-plane" and [p["step"] for p in pca["trajectory"]][:2] == [0, 9]
    assert pca["trajectory"][-1]["step"] == 40


def test_landscapes_upload_live_with_retries(fake, tmp_path: Path) -> None:
    torch, model, data, loss = _torch_setup()
    fake.chaos = ["500", "drop-after"]
    fake.chaos_path = "/landscapes"
    run = kaimei.init(dir=tmp_path, client=fake.client(), **QUIET)
    run.landscape("random-plane", model=model, loss=loss, data=data, batch_size=16, resolution=4)
    run.landscape("hessian", model=model, loss=loss, data=data, batch_size=16, iterations=6, trace_samples=2, density_runs=1)
    run.finish()
    stored = fake.runs[run.id]["landscapes"]
    assert [b["kind"] for b in stored] == ["random-plane", "hessian"]  # once each, after a 500 and a lost answer
    assert len(stored[0]["grid"]["loss"]) == 4 and stored[1]["stats"]["top_eigenvalues"]


def test_offline_landscapes_go_with_kaimei_sync_and_refusals_never_block(fake, tmp_path: Path) -> None:
    from kaimei.train.sync import sync_journal

    torch, model, data, loss = _torch_setup()
    client = fake.client()
    run = kaimei.init(dir=tmp_path, sync="offline", client=client, **QUIET)
    for i in range(3):
        run.log({"train/loss": float(i)})
        run.landscape("random-plane", model=model, loss=loss, data=data, batch_size=16, resolution=3, seed=i)
    run.finish()
    assert fake.log == []
    assert sum(1 for r in JournalReader(run.dir).records() if r.type == T_LANDSCAPE) == 3
    fake.quota_landscapes = 2
    result = sync_journal(run.dir, client, progress=False)
    assert result.outcome == "uploaded"
    server = fake.runs[run.id]
    assert len(server["landscapes"]) == 2 and server["status"] == "finished"  # the third was refused; nothing else waited
    assert fake.steps(run.id, "train/loss") == [0, 1, 2]


def test_an_api_without_landscape_routes_keeps_the_rest_flowing(fake, tmp_path: Path) -> None:
    torch, model, data, loss = _torch_setup()
    original = fake._route

    def no_landscapes(method: str, path: str, *args: Any) -> Any:
        if path.endswith("/landscapes"):
            return 404, {}, {"error": {"type": "not_found_error", "code": "not_found", "message": "Not found"}}
        return original(method, path, *args)

    fake._route = no_landscapes
    run = kaimei.init(dir=tmp_path, client=fake.client(), **QUIET)
    run.landscape("random-plane", model=model, loss=loss, data=data, batch_size=16, resolution=3)
    run.log({"train/loss": 1.0})
    run.finish()
    assert fake.runs[run.id]["status"] == "finished" and fake.values(run.id, "train/loss") == [1.0]


# --- kaimei landscape ----------------------------------------------------------------------------------------------------------


def test_kaimei_landscape_from_checkpoints(fake, tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.cli import main

    folder = tmp_path / "ckpt"
    folder.mkdir()
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    x, y = torch.randn(64, 3), torch.randint(0, 2, (64,))
    for step in range(6):
        torch.save(model.state_dict(), folder / f"step-{step * 10}.pt")
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    module = tmp_path / "landscape_task.py"
    module.write_text(
        textwrap.dedent(
            """
            import torch
            torch.manual_seed(0)
            x, y = torch.randn(64, 3), torch.randint(0, 2, (64,))
            eval_batches = (x, y)

            def loss_fn(params, batch):
                logits = batch[0] @ params["weight"].T + params["bias"]
                return torch.nn.functional.cross_entropy(logits, batch[1])
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "pca.json"
    args = ["landscape", "--run", "run_" + "c5" * 10, "--checkpoints", str(folder), "--loss", "landscape_task:loss_fn",
            "--data", "landscape_task:eval_batches", "--resolution", "5", "--batch-size", "16"]
    assert main(args + ["--out", str(out), "--no-upload"]) == 0
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["kind"] == "pca-plane" and body["center_step"] == 50 and [p["step"] for p in body["trajectory"]] == [0, 10, 20, 30, 40, 50]
    assert sum(body["explained_variance"]) == pytest.approx(1.0, abs=1e-6) or sum(body["explained_variance"]) < 1.0
    # Uploading: the run exists in Kaimei.
    client = fake.client()
    run = kaimei.init(dir=tmp_path / "runs", id="run_" + "c5" * 10, client=client, **QUIET)
    run.finish()
    server, url = serve(fake, port=0)
    try:
        code = main(args + ["--kind", "hessian", "--api-key", "km_test_fake", "--base-url", url])
    finally:
        server.stop()
    assert code == 0
    stored = fake.runs[run.id]["landscapes"]
    assert stored[-1]["kind"] == "hessian" and stored[-1]["stats"]["checkpoints"] == 6


def test_the_protocol_and_scikit_learn(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    from kaimei.train.landscape import calculate

    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3))
    y = (x[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(x, y)
    coef, intercept = model.coef_.copy(), model.intercept_.copy()
    body = calculate("random-plane", model, (x, y), resolution=3, batch_size=40, normalization="layer", bias=True)
    assert np.array_equal(model.coef_, coef) and np.array_equal(model.intercept_, intercept)
    center = body["grid"]["loss"][1][1]
    assert center == pytest.approx(float(-np.mean(np.log(model.predict_proba(x[:120])[np.arange(120), y]))), rel=0.2)
    assert center <= min(body["grid"]["loss"][0][0], body["grid"]["loss"][2][2])  # the fit sits in a valley
    sharp = calculate("hessian", model, (x, y), batch_size=40, top=1, iterations=4, trace_samples=0, density_runs=0)
    assert sharp["stats"]["top_eigenvalues"][0] > 0


def test_import_of_the_landscape_package_is_light() -> None:
    import subprocess

    code = "import sys; import kaimei.train.landscape; print('torch' in sys.modules, 'jax' in sys.modules, 'keras' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=dict(os.environ)).stdout.split()
    assert out == ["False", "False", "False"]
