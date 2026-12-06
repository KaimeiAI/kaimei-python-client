"""Distributed capture on 2 CPU processes (gloo): plain DDP captures on rank 0 only; FSDP2 (DTensor shards) sums
each rank's shards with one all-reduce. Both must equal an unsharded single-process run on the whole batch within
float tolerance. (The reduction math itself is also checked with simulated shards in test_train_internals.)"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from kaimei.train.export import read_journals
from kaimei.train.journal import find_journals

SCRIPT = textwrap.dedent(
    """
    import os, sys
    rank, world, store, out, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    import torch
    import torch.distributed as dist
    import kaimei

    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).double()
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(32, 6, dtype=torch.float64, generator=generator)
    y = torch.randint(0, 3, (32,), generator=generator)
    if mode != "single":
        dist.init_process_group("gloo", init_method="file:///" + store.replace(os.sep, "/"), rank=rank, world_size=world)
        half = 32 // world
        x, y = x[rank * half:(rank + 1) * half], y[rank * half:(rank + 1) * half]
    if mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model)
    elif mode == "fsdp2":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        fully_shard(model, mesh=init_device_mesh("cpu", (world,)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    run = kaimei.init(dir=os.path.join(out, f"rank{rank}"), sync="offline", detail="full", rank=rank,
                      world_size=world if mode != "single" else 1, console=False, hardware=False, environment=False,
                      quiet=True)
    run.watch(model, optimizer)
    for step in range(11):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        run.log({"train/loss": 0.0})
    run.finish()
    if mode != "single":
        dist.barrier()
        dist.destroy_process_group()
    """
)

MEASURES = ("layers/grad_norm", "layers/weight_norm", "layers/update_ratio", "layers/grad_zero_frac", "layers/nonfinite")


def _launch(tmp_path: Path, mode: str, world: int) -> None:
    script = tmp_path / "worker.py"
    script.write_text(SCRIPT, encoding="utf-8")
    store = tmp_path / f"store-{mode}"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(kaimei.__file__).parents[1])] + sys.path), USE_LIBUV="0")
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(rank), str(world), str(store), str(tmp_path / mode), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for rank in range(world)
    ]
    errors = []
    for proc in procs:
        try:
            _out, err = proc.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            proc.kill()
            _out, err = proc.communicate()
        if proc.returncode != 0:
            errors.append(err[-2500:])
    if errors:
        if any("unsupported gloo device" in e for e in errors):
            pytest.skip("gloo can't make a device on this machine (this PyTorch build's Windows gloo)")
        if mode == "fsdp2" and any("fully_shard" in e or "DTensor" in e or "not supported" in e.lower() for e in errors):
            pytest.skip(f"FSDP2 doesn't run on CPU here: {errors[0][-300:]}")
        raise AssertionError("\n".join(errors))


def _matrices(directory: Path) -> Dict[str, Dict[int, Dict[str, float]]]:
    data = read_journals(find_journals(directory))
    out: Dict[str, Dict[int, Dict[str, float]]] = {}
    for m in data["layers"]:
        for step, values in zip(m["step"], m["values"]):
            out.setdefault(m["key"], {}).setdefault(step, {}).update(zip(m["layers"], values))
    out["_dists"] = {0: {}}
    for d in data["distributions"]:
        if d["key"].startswith(("dist/grad/", "dist/weight/", "dist/update/")):
            kind, tensor = d["key"].rsplit("/", 1)[0], d["key"].split("/", 2)[2]
            out["_dists"].setdefault(d["step"], {})[f"{kind}/{_strip(tensor)}"] = d["quantiles"]  # type: ignore[assignment]
    return out


def _strip(name: str) -> str:
    return name[len("module.") :] if name.startswith("module.") else name


@pytest.fixture(scope="module")
def reference(tmp_path_factory: Any) -> Dict[str, Any]:
    pytest.importorskip("torch")
    tmp = tmp_path_factory.mktemp("single")
    _launch(tmp, "single", 1)
    return _matrices(tmp / "single" / "rank0")


@pytest.mark.parametrize("mode", ["ddp", "fsdp2"])
def test_distributed_capture_equals_unsharded(tmp_path: Path, reference: Dict[str, Any], mode: str) -> None:
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("no gloo")
    _launch(tmp_path, mode, 2)
    got = _matrices(tmp_path / mode / "rank0")
    assert not _matrices(tmp_path / mode / "rank1").get("layers/grad_norm")  # rank 1 records nothing
    for key in MEASURES:
        assert sorted(got[key]) == sorted(reference[key]) == [0, 9], key
        for step in (0, 9):
            mine = {_strip(n): v for n, v in got[key][step].items()}
            assert set(mine) == set(reference[key][step])
            for name, value in reference[key][step].items():
                assert mine[name] == pytest.approx(value, rel=1e-9, abs=1e-12), (key, step, name)
    # Distributions: replicated (DDP) ones are the same sample; sharded ones are read from merged histograms, with
    # exact extremes.
    for step in (0, 9):
        for key, quantiles in reference["_dists"].get(step, {}).items():
            mine = got["_dists"][step][key]
            assert mine[0] == pytest.approx(quantiles[0], rel=1e-12) and mine[-1] == pytest.approx(quantiles[-1], rel=1e-12)
            if mode == "ddp":
                assert mine == pytest.approx(quantiles, rel=1e-12)
            else:
                span = quantiles[-1] - quantiles[0]
                assert all(abs(a - b) <= span / 2 + 1e-12 for a, b in zip(mine, quantiles))


class _Collective:
    """``all_reduce`` across threads that stand for ranks: each rank's tensor is summed (or maxed) with the others'."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.cond = threading.Condition()
        self.round = 0
        self.arrived: Dict[int, Any] = {}
        self.result: Any = None
        self.local = threading.local()
        self.calls = 0

    def reduce(self, tensor: Any, op: str) -> Any:
        import torch

        with self.cond:
            generation = self.round
            self.arrived[self.local.rank] = tensor.clone()
            if len(self.arrived) == self.world:
                stacked = torch.stack([self.arrived[r] for r in range(self.world)])
                self.result = stacked.sum(0) if op == "sum" else stacked.amax(0)
                self.arrived = {}
                self.round += 1
                self.calls += 1
                self.cond.notify_all()
            else:
                while self.round == generation:
                    self.cond.wait(timeout=30)
            return self.result.clone()


def test_sharded_engine_with_a_simulated_all_reduce(tmp_path: Path, monkeypatch: Any) -> None:
    """The engine's sharded path end to end, without gloo: two ranks (threads) each hold half of every parameter
    (flat shards, as FSDP2 holds rows), take the same SGD steps on their halves, and meet in a simulated all-reduce.
    Rank 0's records must equal those of one engine on the whole model."""
    torch = pytest.importorskip("torch")
    from kaimei.train.capture import internals_torch as T

    world = 2
    collective = _Collective(world)

    def all_reduce_sum(tensors: List[Any]) -> List[Any]:
        shapes = [t.shape for t in tensors]
        flat = collective.reduce(torch.cat([t.reshape(-1).to(torch.float64) for t in tensors]), "sum")
        out, at = [], 0
        for shape, tensor in zip(shapes, tensors):
            count = int(tensor.numel())
            out.append(flat[at : at + count].reshape(shape))
            at += count
        return out

    def all_reduce_max(tensors: List[Any]) -> None:
        flat = collective.reduce(torch.cat([t.reshape(-1) for t in tensors]), "max")
        at = 0
        for tensor in tensors:
            count = int(tensor.numel())
            tensor.copy_(flat[at : at + count].reshape(tensor.shape))
            at += count

    monkeypatch.setattr(T, "_all_reduce_sum", all_reduce_sum)
    monkeypatch.setattr(T, "_all_reduce_max", all_reduce_max)
    monkeypatch.setattr(T, "_world", lambda: world)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 9), torch.nn.ReLU(), torch.nn.Linear(9, 3)).double()
    names = [n for n, _p in model.named_parameters()]
    reference_optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    reference = kaimei.init(dir=tmp_path / "whole", sync="offline", detail="full", console=False, hardware=False, environment=False, quiet=True, make_current=False)
    reference.watch(model, reference_optimizer)
    sharded = kaimei.init(dir=tmp_path / "sharded", sync="offline", detail="full", console=False, hardware=False, environment=False, quiet=True, make_current=False)
    shards, optimizers = [], []
    for rank in range(world):
        mine = [torch.nn.Parameter(p.detach().reshape(-1).chunk(world)[rank].clone()) for p in model.parameters()]
        optimizer = torch.optim.SGD(mine, lr=0.1, momentum=0.9)
        engine = T.TorchEngine(sharded, None, optimizer, named=list(zip(names, mine)), detail="full")
        engine.mode, engine.emits, engine._collective = "sharded", rank == 0, True  # the ranks agreed (see _agree)
        shards.append(mine)
        optimizers.append(optimizer)
    generator = torch.Generator().manual_seed(1)
    x, y = torch.randn(32, 6, dtype=torch.float64, generator=generator), torch.randint(0, 3, (32,), generator=generator)

    def step(rank: int) -> None:
        collective.local.rank = rank
        optimizers[rank].step()

    for _ in range(11):
        reference_optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        for rank in range(world):
            for shard, p in zip(shards[rank], model.parameters()):
                shard.grad = p.grad.detach().reshape(-1).chunk(world)[rank].clone()
        threads = [threading.Thread(target=step, args=(rank,)) for rank in range(world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        reference_optimizer.step()
        for run in (reference, sharded):
            run.log({"train/loss": 0.0})
    for run in (reference, sharded):
        run.finish()
    assert collective.calls >= 2 * 2  # two captures, each one sum and one max reduction at least
    whole, parts = _matrices(tmp_path / "whole"), _matrices(tmp_path / "sharded")
    for key in MEASURES + ("layers/adam_m_norm", "layers/eff_lr"):
        assert sorted(parts[key]) == [0, 9], key
        for step_number in (0, 9):
            for name in names:
                assert parts[key][step_number][name] == pytest.approx(whole[key][step_number][name], rel=1e-9, abs=1e-15), (key, name)
    for step_number in (0, 9):
        for key, quantiles in whole["_dists"][step_number].items():
            if key.startswith("dist/act/"):
                continue
            mine = parts["_dists"][step_number][key]
            assert mine[0] == pytest.approx(quantiles[0], rel=1e-12) and mine[-1] == pytest.approx(quantiles[-1], rel=1e-12)
