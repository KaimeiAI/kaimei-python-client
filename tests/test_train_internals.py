"""Per-layer internals (phase 4): the schedule and governor, selection, the statistics against naive per-tensor
computation, sharded reductions against unsharded ones, every engine (PyTorch, Keras, JAX, trees, scikit-learn),
that capture never changes training, and that the matrices reach Kaimei."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List

import pytest

import kaimei
from kaimei.train.capture import internals as I
from kaimei.train.export import read_journals
from kaimei.train.journal import find_journals

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def _one_thread():
    """Tiny models are far faster on one thread (and the numbers don't depend on it)."""
    try:
        import torch
    except ImportError:
        yield
        return
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _data(directory: Path) -> Dict[str, Any]:
    return read_journals(find_journals(directory))


def _matrix(data: Dict[str, Any], key: str) -> Dict[int, Dict[str, float]]:
    """``{step: {column: value}}`` of one matrix measure."""
    out: Dict[int, Dict[str, float]] = {}
    for m in data["layers"]:
        if m["key"] != key:
            continue
        for step, values in zip(m["step"], m["values"]):
            out.setdefault(step, {}).update(zip(m["layers"], values))
    return out


def _series(data: Dict[str, Any], key: str) -> List[Any]:
    return [(r["step"], r["value"]) for r in data["series"] if r["key"] == key]


# --- schedule, governor, selection ---------------------------------------------------------------------------------------


def test_schedule_is_every_10_steps_to_500_then_every_50() -> None:
    schedule = I.Schedule()
    due = [n for n in range(1, 701) if schedule.due(n)]
    assert due[:4] == [1, 10, 20, 30]
    assert 500 in due and 510 not in due and 550 in due and 600 in due
    assert len(due) == 1 + 50 + 4
    schedule.slow_down()
    assert [n for n in range(2, 61) if schedule.due(n)] == [20, 40, 60]
    assert schedule.interval(1000) == 100


def test_governor_doubles_the_interval_past_the_budget() -> None:
    schedule = I.Schedule()
    governor = I.Governor(schedule, budget=0.03)
    for _ in range(10):
        governor.step(0.010)  # 10 ms steps
    assert governor.captured(0.001, 10) is None  # 1 ms every 10 steps: 1 %
    slowed = governor.captured(0.050, 20)  # the average capture is now far past 3 % of 10 steps
    assert slowed is not None and slowed["interval"] == 2 * slowed["interval_before"] == 20
    assert slowed["overhead"] > 0.03 and schedule.factor == 2
    off = I.Governor(I.Schedule(), budget=0.03, enabled=False)
    for _ in range(10):
        off.step(0.010)
    assert off.captured(1.0, 10) is None  # detail="max" ignores the budget


def test_the_first_capture_is_a_warm_up_the_governor_ignores() -> None:
    """On a GPU the first capture loads kernels once (seconds); later ones take milliseconds. Found end to end: the
    warm-up counted, and a 5 ms-per-step CUDA run was slowed from every 10 steps to every 6,400, for good."""
    schedule = I.Schedule()
    governor = I.Governor(schedule, budget=0.03)
    for _ in range(10):
        governor.step(0.005)
    assert governor.captured(6.5, 1) is None  # the warm-up
    for n in range(10, 200, 10):
        assert governor.captured(0.001, n) is None  # 1 ms every 10 steps of 5 ms: 2 %
    assert schedule.factor == 1
    assert governor.total_capture == pytest.approx(6.5 + 19 * 0.001)


def test_the_governor_speeds_captures_back_up_far_under_the_budget() -> None:
    """Captures of 55 ms on 5 ms steps: the governor slows them to fit 3 % while the schedule says every 10 steps.
    After step 500 the schedule's own interval is 5 times longer, and the factor set early left captures every 3,200
    steps, at 0.3 % (found end to end). Far under the budget, it halves the factor again, and settles."""
    schedule = I.Schedule()
    governor = I.Governor(schedule, budget=0.03)
    for _ in range(10):
        governor.step(0.005)
    events, factors = [], {}
    for n in range(1, 20_001):
        if schedule.due(n):
            event = governor.captured(0.055, n)
            if event:
                events.append(event)
        factors[n] = schedule.factor
    assert factors[500] >= 32  # early: every 10 steps, slowed to fit
    assert any(e["interval"] < e["interval_before"] for e in events)  # sped back up after step 500
    share = 0.055 / (schedule.interval(20_000) * 0.005)
    assert 0.03 / 4 <= share <= 0.03 and schedule.interval(20_000) < 3_200
    assert factors[20_000] == factors[15_000]  # settled


def test_layers_globs_and_the_tensor_limit(caplog) -> None:
    names = [f"encoder.{i}.weight" for i in range(10)] + ["head.weight", "head.bias"]
    assert I.select(names, "head.*") == [10, 11]
    assert I.select(names, ["encoder.3", "head.bias"]) == [3, 11]
    assert I.select(names, "encoder") == list(range(10))
    spread = I.select(names, None, limit=4)
    assert len(spread) == 4 and spread[0] == 0 and spread[-1] >= 8  # spread over the model, not the first four
    with pytest.raises(ValueError):
        I.level("verbose")


# --- the statistics ---------------------------------------------------------------------------------------------------------


def test_sums_match_naive_per_tensor() -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.capture import torch_stats as S

    torch.manual_seed(0)
    a = torch.randn(5, 7)
    a[0, :3] = 0
    b = torch.tensor([1.0, float("nan"), 0.0, float("inf"), -2.0])
    c = torch.randn(3, 3).to(torch.bfloat16)
    norm, zero, bad = S.finish(S.sums([a, None, b, c], sizes=[35, 4, 5, 9]))
    assert norm[0].item() == pytest.approx(torch.linalg.norm(a).item(), rel=1e-6)
    assert zero[0].item() == pytest.approx(3 / 35)
    assert norm[1].item() == 0 and zero[1].item() == 1.0 and bad[1].item() == 0  # no gradient: all zeros
    assert math.isnan(norm[2].item()) and bad[2].item() == 2 and zero[2].item() == pytest.approx(1 / 5)
    assert norm[3].item() == pytest.approx(torch.linalg.norm(c.float()).item(), rel=1e-3)


def test_distributions_match_numpy() -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from kaimei.train._values import QUANTILES
    from kaimei.train.capture import torch_stats as S

    x = torch.randn(4000, dtype=torch.float64)
    x[7] = float("nan")
    values = S.describe(x, 65_536, torch.Generator().manual_seed(0), True)[0].tolist()
    quantiles, hist = S.read_description(values, True)
    finite = x[torch.isfinite(x)].numpy()
    assert quantiles == pytest.approx(list(np.quantile(finite, QUANTILES)), rel=1e-9)
    counts, edges = np.histogram(finite, bins=64, range=(finite.min(), finite.max()))
    assert hist[1] == counts.tolist() and hist[0] == pytest.approx(edges.tolist())
    big = torch.randn(300_000)
    sampled, _ = S.read_description(S.describe(big, 65_536, torch.Generator().manual_seed(1), False)[0].tolist(), False)
    assert sampled[0] == big.min().item() and sampled[-1] == big.max().item()  # extremes exact
    assert sampled[4] == pytest.approx(0.0, abs=0.02)  # the median, from 65,536 sampled values


def test_sharded_sums_equal_unsharded() -> None:
    """The reduction math of FSDP/ZeRO-3 captures, with simulated shards: per-shard sums, extremes and histograms
    over the agreed edges, added (and maxed) as one all_reduce would, give the unsharded numbers."""
    torch = pytest.importorskip("torch")
    from kaimei.train.capture import torch_stats as S

    torch.manual_seed(3)
    tensors = [torch.randn(20_000, dtype=torch.float64), torch.randn(370, 11, dtype=torch.float64), torch.zeros(64, dtype=torch.float64)]
    tensors[1][3, 4] = float("inf")
    tensors[0][::7] = 0
    whole_norm, whole_zero, whole_bad = S.finish(S.sums(tensors))
    rng = torch.Generator().manual_seed(9)
    shards = []
    for t in tensors:
        flat = t.reshape(-1)
        cuts = sorted(torch.randint(0, flat.numel(), (3,), generator=rng).tolist())
        shards.append([flat[a:b] for a, b in zip([0] + cuts, cuts + [flat.numel()])])
    ranks = 4
    partial = [S.sums([shards[t][r] for t in range(len(tensors))]) for r in range(ranks)]
    total = sum(partial[1:], partial[0])
    norm, zero, bad = S.finish(total)
    assert norm.tolist()[:2] == [pytest.approx(whole_norm[0].item(), rel=1e-12), whole_norm[1].item()]  # inf stays inf
    assert zero.tolist() == pytest.approx(whole_zero.tolist(), rel=1e-12) and bad.tolist() == whole_bad.tolist()
    extreme = torch.stack([S.extremes([shards[t][r] for t in range(len(tensors))]) for r in range(ranks)]).amax(dim=0)
    assert extreme.tolist() == S.extremes(tensors).tolist()
    lo, hi = S.edges_from(extreme)
    fine = sum(torch.stack([S.histogram(shards[t][r], lo[t], hi[t], S.FINE_BINS) for t in range(len(tensors))]) for r in range(ranks))
    for t, tensor in enumerate(tensors):
        coarse = S.histogram(tensor, lo[t], hi[t], S.BINS)
        assert S.coarsen(fine[t].tolist()) == [int(c) for c in coarse.tolist()]  # the same 64 bins as unsharded
        finite = tensor[torch.isfinite(tensor)].reshape(-1)
        exact = torch.quantile(finite, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
        read = S.quantiles_from_histogram(fine[t].tolist(), lo[t].item(), hi[t].item(), finite.min().item(), finite.max().item())
        width = (hi[t] - lo[t]).item() / S.FINE_BINS
        assert read[0] == finite.min().item() and read[-1] == finite.max().item()
        # Read from the histogram (linear within a bin): with several values per bin, within a bin of the exact ones.
        assert all(abs(a - b) <= width + 1e-12 for a, b in zip(read[3:6], exact))


# --- the PyTorch engine -------------------------------------------------------------------------------------------------------


def _mlp(torch: Any, double: bool = True) -> Any:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 3))
    return model.double() if double else model


def _naive_hooks(torch: Any, model: Any, record: Dict[str, Any]) -> List[Any]:
    """Global optimizer hooks (the test's own) keeping each step's gradients, weights before and after."""
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    def pre(optimizer: Any, args: Any, kwargs: Any) -> None:
        record["before"] = {n: p.detach().clone() for n, p in model.named_parameters()}
        record["grads"] = {n: p.grad.detach().clone() for n, p in model.named_parameters()}

    def post(optimizer: Any, args: Any, kwargs: Any) -> None:
        after = {n: p.detach().clone() for n, p in model.named_parameters()}
        record.setdefault("steps", []).append({"before": record["before"], "grads": record["grads"], "after": after})

    return [register_optimizer_step_pre_hook(pre), register_optimizer_step_post_hook(post)]


@pytest.mark.parametrize("optimizer_name", ["sgd", "adamw"])
def test_capture_numbers_match_naive_per_tensor(tmp_path: Path, optimizer_name: str) -> None:
    torch = pytest.importorskip("torch")
    model = _mlp(torch)
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-3)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="standard", **QUIET)
    run.watch(model, optimizer)
    record: Dict[str, Any] = {}
    handles = _naive_hooks(torch, model, record)
    x, y = torch.randn(32, 4, dtype=torch.float64), torch.randint(0, 3, (32,))
    try:
        for _ in range(21):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            run.log({"train/loss": loss.item()})
    finally:
        for handle in handles:
            handle.remove()
    run.finish()
    data = _data(tmp_path)
    grad_norm = _matrix(data, "layers/grad_norm")
    # No adapter moves the step: update n is recorded at the step the loop logs it (n - 1).
    assert sorted(grad_norm) == [0, 9, 19]
    names = [n for n, _p in model.named_parameters()]
    for step in (0, 9, 19):
        naive = record["steps"][step]
        for name in names:
            g, w, w2 = naive["grads"][name], naive["before"][name], naive["after"][name]
            assert grad_norm[step][name] == pytest.approx(torch.linalg.norm(g).item(), rel=1e-12)
            assert _matrix(data, "layers/weight_norm")[step][name] == pytest.approx(torch.linalg.norm(w).item(), rel=1e-12)
            ratio = (torch.linalg.norm(w2 - w) / torch.linalg.norm(w)).item()
            assert _matrix(data, "layers/update_ratio")[step][name] == pytest.approx(ratio, rel=1e-9)
            assert _matrix(data, "layers/grad_zero_frac")[step][name] == pytest.approx((g == 0).double().mean().item())
            assert _matrix(data, "layers/nonfinite")[step][name] == 0
    assert _series(data, "opt/grad_norm")[0][1] == pytest.approx(
        math.sqrt(sum(torch.linalg.norm(record["steps"][0]["grads"][n]).item() ** 2 for n in names)), rel=1e-12
    )
    assert data["run"]["module_tree"]["framework"] == "pytorch"
    assert data["run"]["summary"]["internals"]["captures"] == 3


@pytest.mark.parametrize(
    "make",
    [
        lambda torch, p: torch.optim.SGD(p, lr=0.1),
        lambda torch, p: torch.optim.SGD(p, lr=0.1, momentum=0.9, weight_decay=1e-2),
        lambda torch, p: torch.optim.SGD(p, lr=0.1, momentum=0.9, nesterov=True),
        lambda torch, p: torch.optim.Adam(p, lr=0.01, weight_decay=1e-3),
        lambda torch, p: torch.optim.AdamW(p, lr=0.01, weight_decay=0.1),
        lambda torch, p: torch.optim.Adam(p, lr=0.01, amsgrad=True),
    ],
    ids=["sgd", "sgd-momentum-wd", "nesterov", "adam-wd", "adamw", "amsgrad"],
)
def test_estimated_updates_match_exact_ones(tmp_path: Path, make: Any) -> None:
    torch = pytest.importorskip("torch")
    ratios = []
    for mode in ("exact", "estimate"):
        model = _mlp(torch)
        optimizer = make(torch, model.parameters())
        run = kaimei.init(dir=tmp_path / mode, sync="offline", **QUIET)
        run.watch(model, optimizer, update=mode)
        x, y = torch.randn(32, 4, dtype=torch.float64), torch.randint(0, 3, (32,))
        for _ in range(11):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
            run.log({"train/loss": 0.0})
        run.finish()
        ratios.append(_matrix(_data(tmp_path / mode), "layers/update_ratio"))
    assert ratios[0].keys() == ratios[1].keys() == {0, 9}
    for step in ratios[0]:
        for name, value in ratios[0][step].items():
            assert ratios[1][step][name] == pytest.approx(value, rel=1e-7, abs=1e-12)


def test_capture_never_changes_training(tmp_path: Path) -> None:
    """The same seed trains to bit-identical weights at every detail level: captures read, never write, and draw
    their samples from a generator of their own."""
    torch = pytest.importorskip("torch")
    finals = []
    for detail in ("metrics", "standard", "full", "max"):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Dropout(0.2), torch.nn.Tanh(), torch.nn.Linear(16, 3))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        run = kaimei.init(dir=tmp_path / detail, sync="offline", detail=detail, **QUIET)
        run.watch(model, optimizer)
        for _ in range(12):
            x, y = torch.randn(64, 4), torch.randint(0, 3, (64,))
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
            run.log({"train/loss": 0.0})
        run.finish()
        finals.append([p.detach().clone() for p in model.parameters()])
    for other in finals[1:]:
        assert all(torch.equal(a, b) for a, b in zip(finals[0], other))
    assert not _data(tmp_path / "metrics")["layers"]


def test_full_detail_activations_attention_and_batch_norm(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Linear(4, 8)
            self.attn = torch.nn.MultiheadAttention(8, 2, batch_first=True)
            self.norm = torch.nn.BatchNorm1d(8)
            self.act = torch.nn.Tanh()
            self.relu = torch.nn.ReLU()
            self.head = torch.nn.Linear(8, 3)

        def forward(self, x: Any) -> Any:
            h = self.embed(x)
            h, _w = self.attn(h, h, h)
            h = self.relu(self.act(self.norm(h.mean(dim=1))))
            return self.head(h)

    model = Net()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="full", **QUIET)
    run.watch(model, optimizer)
    seen: Dict[str, Any] = {}
    model.act.register_forward_hook(lambda m, i, o: seen.setdefault("tanh", o.detach().clone()))
    x, y = torch.randn(16, 5, 4), torch.randint(0, 3, (16,))
    for _ in range(10):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        run.log({"train/loss": 0.0})
    run.finish()
    data = _data(tmp_path)
    tanh = seen["tanh"]  # the first forward: step 0's
    assert _matrix(data, "layers/act_mean")[0]["act"] == pytest.approx(tanh.mean().item(), rel=1e-5)
    assert _matrix(data, "layers/act_std")[0]["act"] == pytest.approx(tanh.std(unbiased=False).item(), rel=1e-5)
    assert _matrix(data, "layers/act_max")[0]["act"] == pytest.approx(tanh.abs().max().item(), rel=1e-6)
    assert _matrix(data, "layers/act_sat_frac")[0]["act"] == pytest.approx((tanh.abs() >= 0.99).double().mean().item())
    assert "relu" in _matrix(data, "layers/act_zero_frac")[0]
    # Attention entropy per head (checked against the module's own weights in the next test): 0 to log(5 keys).
    entropy = _matrix(data, "layers/attn_entropy")
    assert set(entropy[0]) == {"attn/head0", "attn/head1"}
    assert all(0 < v <= math.log(5) + 1e-9 for v in entropy[0].values())
    assert "norm" in _matrix(data, "layers/bn_mean_drift")[0] and "norm" in _matrix(data, "layers/bn_var_drift")[0]
    keys = {d["key"] for d in data["distributions"]}
    assert {"dist/grad/head.weight", "dist/weight/head.weight", "dist/update/head.weight", "dist/act/relu"} <= keys
    hists = [d for d in data["distributions"] if d["key"] == "dist/grad/head.weight"]
    assert hists[0]["hist"] is not None and all(d["hist"] is None for d in hists[1:])  # every 10th capture
    assert _matrix(data, "layers/adam_m_norm") == {}  # SGD without momentum keeps no state
    assert all(v == pytest.approx(0.1) for v in _matrix(data, "layers/eff_lr")[0].values())


def test_attention_entropy_matches_the_module_weights(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from kaimei.train.capture.internals_torch import _mha_entropy

    torch.manual_seed(1)
    attention = torch.nn.MultiheadAttention(12, 3, batch_first=False)
    q = torch.randn(7, 4, 12)
    padding = torch.zeros(4, 7, dtype=torch.bool)
    padding[0, -2:] = True
    with torch.no_grad():
        _o, weights = attention(q, q, q, key_padding_mask=padding, average_attn_weights=False)
    p = weights.clamp_min(1e-30)
    expected = -(p * p.log()).sum(-1).mean(dim=(0, 2))
    got = _mha_entropy(attention, (q, q, q), {"key_padding_mask": padding})
    assert got.tolist() == pytest.approx(expected.tolist(), rel=1e-5)


def test_max_detail_example_losses_and_noise_scale(tmp_path: Path) -> None:
    """Per-example losses from a side computation of the loss; the noise scale from gradient-accumulation
    micro-batches, against the formula computed by hand."""
    torch = pytest.importorskip("torch")
    model = _mlp(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    run = kaimei.init(dir=tmp_path, sync="offline", detail="max", **QUIET)
    run.watch(model, optimizer)
    torch.manual_seed(5)
    batches = [(torch.randn(8, 4, dtype=torch.float64), torch.randint(0, 3, (8,))) for _ in range(2)]
    run.batch_ids([f"ex{i}" for i in range(8)])
    micro_sq, grad_sq = [], None
    for step in range(10):
        optimizer.zero_grad()
        squares = []
        for x, y in batches:
            before = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in model.parameters()]
            (torch.nn.functional.cross_entropy(model(x), y) / 2).backward()
            squares.append(sum(((p.grad - b) ** 2).sum().item() for p, b in zip(model.parameters(), before)))
        if step == 0:
            micro_sq = squares
            grad_sq = sum((p.grad**2).sum().item() for p in model.parameters())
            per = torch.nn.functional.cross_entropy(model(batches[0][0]), batches[0][1], reduction="none").detach()
        optimizer.step()
        run.log({"train/loss": 0.0})
    run.finish()
    data = _data(tmp_path)
    dist = [d for d in data["distributions"] if d["key"] == "train/example_loss"]
    assert dist and dist[0]["step"] == 0 and dist[0]["quantiles"][-1] == pytest.approx(per.max().item(), rel=1e-6)
    hardest = [e for e in data["events"] if e["kind"] == "custom" and e["payload"]["name"] == "hardest_examples"]
    assert hardest[0]["payload"]["ids"][0] == f"ex{int(per.argmax())}" and not hardest[0]["payload"]["ids_are_positions"]
    n, b = 2, 8
    small = n * n * sum(micro_sq) / n  # micro-batch gradients scaled to the whole-batch loss
    noise = b * n * (small - grad_sq) / (n - 1)
    signal = (n * grad_sq - small) / (n - 1)
    noise_series = _series(data, "landscape/noise_scale")
    if signal > 0:
        assert noise_series[0] == (0, pytest.approx(noise / signal, rel=1e-6))
    assert all(v > 0 for _s, v in noise_series)


def test_autolog_finds_a_plain_loops_model(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    kaimei.autolog("pytorch")
    model = _mlp(torch, double=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    x, y = torch.randn(16, 4), torch.randint(0, 3, (16,))
    for _ in range(12):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    run.finish()
    data = _data(tmp_path)
    grad_norm = _matrix(data, "layers/grad_norm")
    # The plain-loop adapter moves the step after each update: update n is at step n, as train/loss is.
    assert sorted(grad_norm) == [1, 10] and set(grad_norm[1]) == {"0.weight", "0.bias", "2.weight", "2.bias"}
    assert [s for s, _v in _series(data, "train/loss")][:2] == [1, 2]
    assert data["run"]["module_tree"]["modules"][1]["name"] == "0"


def test_the_governor_slows_captures_and_says_so(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _mlp(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    run.watch(model, optimizer, overhead=1e-9, every=2, early_every=2)
    x, y = torch.randn(8, 4, dtype=torch.float64), torch.randint(0, 3, (8,))
    for _ in range(40):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        run.log({"train/loss": 0.0})
    run.finish()
    data = _data(tmp_path)
    governor = [e for e in data["events"] if e["kind"] == "governor"]
    assert governor and governor[0]["payload"]["interval"] == 2 * governor[0]["payload"]["interval_before"]
    steps = sorted(_matrix(data, "layers/grad_norm"))
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    assert gaps and gaps[-1] > 2 and len(steps) < 15


def test_nonfinite_gradients_are_counted_and_found(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _mlp(torch)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run = kaimei.init(dir=tmp_path, sync="offline", **QUIET)
    findings: List[Any] = []
    run.on_finding(findings.append)
    run.watch(model, optimizer)
    x, y = torch.randn(8, 4, dtype=torch.float64), torch.randint(0, 3, (8,))
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(model(x), y).backward()
    model[2].weight.grad[0, :2] = float("nan")
    optimizer.step()
    run.finish()
    data = _data(tmp_path)
    nonfinite = _matrix(data, "layers/nonfinite")[0]
    assert nonfinite["2.weight"] == 2  # the two NaN gradients (the weights are read before the step they spoil)
    assert nonfinite["0.weight"] == 0
    assert any(f["detector"] == "non_finite" and "2.weight" in f["title"] for f in data["findings"])
    assert findings and findings[0]["detector"] == "non_finite"


def test_matrices_and_distributions_reach_kaimei(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(300)])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    run = kaimei.init(dir=tmp_path, client=fake.client(), detail="full", **QUIET)
    run.watch(model, optimizer)
    x = torch.randn(2, 4)
    optimizer.zero_grad()
    model(x).sum().backward()
    optimizer.step()
    run.finish()
    server = fake.runs[run.id]
    rows = [m for m in server["matrices"] if m["key"] == "layers/grad_norm"]
    assert sum(len(m["layers"]) for m in rows) == 600 and all(len(m["layers"]) * len(m["step"]) <= 1000 for m in rows)
    assert {m["key"] for m in server["matrices"]} >= {"layers/grad_norm", "layers/weight_norm", "layers/update_ratio"}
    assert len([k for k in server["dists"] if k.startswith("dist/grad/")]) == 600
    assert all(len(row[1]) == 9 for rows in server["dists"].values() for row in rows)


# --- Keras -------------------------------------------------------------------------------------------------------------------


def _keras_subprocess(backend: str, tmp_path: Path, autolog: bool) -> Dict[str, Any]:
    code = textwrap.dedent(
        f"""
        import os
        os.environ["KERAS_BACKEND"] = {backend!r}
        import numpy as np, kaimei, keras
        run = kaimei.init(dir={str(tmp_path)!r}, sync="offline", detail="full", console=False, hardware=False,
                          environment=False, quiet=True)
        if {autolog!r}:
            kaimei.autolog("keras")
        model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
        if not {autolog!r}:
            kaimei.keras.instrument(model)
        x, y = np.random.rand(96, 4).astype("float32"), np.random.rand(96, 1).astype("float32")
        model.fit(x, y, batch_size=8, epochs=2, verbose=0)
        run.finish()
        """
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(kaimei.__file__).parents[1])] + sys.path))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    return _data(tmp_path)


@pytest.mark.parametrize("autolog", [False, True], ids=["instrument", "autolog"])
def test_keras_on_pytorch_uses_the_pytorch_engine(tmp_path: Path, autolog: bool) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("keras")
    data = _keras_subprocess("torch", tmp_path, autolog)
    grad_norm = _matrix(data, "layers/grad_norm")
    assert sorted(grad_norm) == [0, 9, 19]  # batches 1, 10 and 20, at the steps the Keras adapter logs them
    assert set(grad_norm[0]) == {"dense.kernel", "dense.bias", "dense_1.kernel", "dense_1.bias"}
    assert _matrix(data, "layers/adam_m_norm") and _matrix(data, "layers/update_ratio")[9]["dense.kernel"] > 0
    assert any(d["key"] == "dist/grad/dense.kernel" for d in data["distributions"])
    if autolog:
        names = {p["name"] for m in data["run"]["module_tree"]["modules"] for p in m.get("params", [])}
        assert set(grad_norm[0]) <= names  # the module tree names the same tensors


def test_keras_on_jax_measures_inside_jit(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("keras")
    data = _keras_subprocess("jax", tmp_path, False)
    grad_norm = _matrix(data, "layers/grad_norm")
    assert sorted(grad_norm) == [0, 9, 19]
    assert all(v > 0 for v in _matrix(data, "layers/update_ratio")[9].values())


# --- JAX -------------------------------------------------------------------------------------------------------------------------


def test_jax_monitor_matches_naive_norms(tmp_path: Path) -> None:
    jax = pytest.importorskip("jax")
    optax = pytest.importorskip("optax")
    np = pytest.importorskip("numpy")
    import jax.numpy as jnp

    run = kaimei.init(dir=tmp_path, sync="offline", detail="full", **QUIET)
    params = {"dense": {"w": jnp.asarray(np.random.default_rng(0).normal(size=(3, 2)), jnp.float32), "b": jnp.zeros(2)}}

    def loss_fn(p: Any, x: Any, y: Any) -> Any:
        return jnp.mean((x @ p["dense"]["w"] + p["dense"]["b"] - y) ** 2)

    tx = kaimei.jax.monitor(optax.sgd(0.1))
    state = tx.init(params)

    @jax.jit
    def step(p: Any, s: Any, x: Any, y: Any) -> Any:
        grads = jax.grad(loss_fn)(p, x, y)
        updates, s = tx.update(grads, s, p)
        return optax.apply_updates(p, updates), s, grads

    x = jnp.asarray(np.random.default_rng(1).random((16, 3)), jnp.float32)
    y = jnp.asarray(np.random.default_rng(2).random((16, 2)), jnp.float32)
    first = None
    for i in range(11):
        before = params
        params, state, grads = step(params, state, x, y)
        if i == 0:
            first = (before, grads)
    jax.effects_barrier()
    run.finish()
    data = _data(tmp_path)
    grad_norm = _matrix(data, "layers/grad_norm")
    assert sorted(grad_norm) == [0, 9]
    before, grads = first
    assert grad_norm[0]["dense.w"] == pytest.approx(float(np.linalg.norm(np.asarray(grads["dense"]["w"]))), rel=1e-5)
    assert _matrix(data, "layers/weight_norm")[0]["dense.w"] == pytest.approx(float(np.linalg.norm(np.asarray(before["dense"]["w"]))), rel=1e-5)
    ratio = 0.1 * np.linalg.norm(np.asarray(grads["dense"]["w"])) / np.linalg.norm(np.asarray(before["dense"]["w"]))
    assert _matrix(data, "layers/update_ratio")[0]["dense.w"] == pytest.approx(float(ratio), rel=1e-4)
    assert any(d["key"] == "dist/grad/dense.w" for d in data["distributions"])


# --- trees and scikit-learn ---------------------------------------------------------------------------------------------


def _binary(n: int = 200) -> Any:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 4))
    return x, (x[:, 0] + 0.5 * x[:, 2] + rng.normal(scale=0.5, size=n) > 0).astype(int)


def test_xgboost_gain_by_feature(tmp_path: Path) -> None:
    xgboost = pytest.importorskip("xgboost")
    x, y = _binary()
    kaimei.autolog("xgboost", sync="offline", dir=str(tmp_path), **QUIET)
    dtrain = xgboost.DMatrix(x, label=y, feature_names=["a", "b", "c", "d"])
    xgboost.train({"objective": "binary:logistic", "max_depth": 2, "nthread": 1}, dtrain, 12, evals=[(dtrain, "train")])
    data = _data(tmp_path)
    gain = _matrix(data, "layers/tree_gain")
    assert sorted(gain) == [0, 9]  # rounds 1 and 10: the second row sums rounds 2 to 10
    total = sum(v for _s, v in _series(data, "tree/gain")[:10])
    assert sum(sum(row.values()) for row in gain.values()) == pytest.approx(total, rel=1e-6)
    assert set(gain[9]) <= {"a", "b", "c", "d"} and gain[9].get("a", 0) > 0


def test_lightgbm_gain_by_feature(tmp_path: Path) -> None:
    lightgbm = pytest.importorskip("lightgbm")
    x, y = _binary()
    kaimei.autolog("lightgbm", sync="offline", dir=str(tmp_path), **QUIET)
    train = lightgbm.Dataset(x, label=y, feature_name=["a", "b", "c", "d"])
    lightgbm.train({"objective": "binary", "verbose": -1, "num_leaves": 4, "num_threads": 1}, train, 10, valid_sets=[train], valid_names=["train"])
    data = _data(tmp_path)
    gain = _matrix(data, "layers/tree_gain")
    total = sum(v for _s, v in _series(data, "tree/gain"))
    assert sorted(gain) == [0, 9] and sum(sum(r.values()) for r in gain.values()) == pytest.approx(total, rel=1e-6)


def test_sklearn_partial_fit_coefficient_norms(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")
    from sklearn.linear_model import SGDClassifier

    x, y = _binary()
    run = kaimei.init(dir=tmp_path, sync="offline", detail="full", **QUIET)
    kaimei.autolog("sklearn")
    model = SGDClassifier(random_state=0)
    norms = []
    for i in range(12):
        model.partial_fit(x, y, classes=[0, 1])
        norms.append(float(np.linalg.norm(model.coef_)))
    run.finish()
    data = _data(tmp_path)
    coef = _matrix(data, "layers/coef_norm")
    assert sorted(coef) == [0, 9] and coef[9]["coef"] == pytest.approx(norms[9]) and "intercept" in coef[0]
    assert any(d["key"] == "dist/weight/coef" for d in data["distributions"])


def test_metrics_detail_captures_nothing(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    run = kaimei.init(dir=tmp_path, sync="offline", detail="metrics", **QUIET)
    model = _mlp(torch)
    assert run.watch(model) is None
    run.finish()
    assert _data(tmp_path)["run"]["module_tree"] is not None  # the tree is still recorded


def test_import_kaimei_keras_and_jax_stay_lazy() -> None:
    code = "import sys, kaimei; kaimei.keras; kaimei.jax; print('keras' in sys.modules, 'jax' in sys.modules, 'torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False", "False"]

