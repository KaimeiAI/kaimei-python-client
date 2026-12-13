"""A classifier's checkpoint is read as one when the run knows its task (kaimei.train.task_hint)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest

import kaimei
from kaimei.structure import spec_is_executable
from kaimei.train import task_hint as T

QUIET = dict(console=False, hardware=False, environment=False, quiet=True)


def test_a_loss_says_its_task_through_what_is_added_to_it() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    torch.manual_seed(0)
    w = torch.randn(4, 3, requires_grad=True)
    logits = torch.randn(8, 4) @ w
    one = logits[:, :1]
    y, yb = torch.randint(0, 3, (8,)), torch.randint(0, 2, (8, 1)).float()
    assert T.from_grad_fn(F.cross_entropy(logits, y)) == T.MULTICLASS
    assert T.from_grad_fn(F.cross_entropy(logits, y, label_smoothing=0.1)) == T.MULTICLASS
    for _ in range(50):  # read the same every time, though PyTorch hands a dropped node's memory to the next
        smoothed = F.cross_entropy(logits, y, label_smoothing=0.1) + 0.01 * (w**2).sum()
        assert T.from_grad_fn(smoothed) == T.MULTICLASS
    assert T.from_grad_fn(F.cross_entropy(logits, F.softmax(torch.randn(8, 3), 1))) == T.MULTICLASS  # soft targets
    assert T.from_grad_fn(F.cross_entropy(logits, y) + 0.01 * (w**2).sum()) == T.MULTICLASS  # with a regulariser
    assert T.from_grad_fn(F.cross_entropy(logits, y) / 4 * 1024.0) == T.MULTICLASS  # accumulated, loss-scaled
    assert T.from_grad_fn(F.binary_cross_entropy_with_logits(one, yb)) == T.BINARY
    assert T.from_grad_fn(F.binary_cross_entropy(torch.sigmoid(one), yb)) == T.BINARY
    assert T.from_grad_fn(F.mse_loss(one, yb)) == T.REGRESSION
    assert T.from_grad_fn(F.huber_loss(one, yb)) == T.REGRESSION
    assert T.from_grad_fn((w**2).sum()) is None and T.from_grad_fn(object()) is None


def test_loss_modules_and_keras_losses_say_their_task() -> None:
    class Compiled:  # what a compiled Keras model holds, without Keras
        def __init__(self, loss: Any) -> None:
            self.loss = loss

    class BinaryCrossentropy:
        name = "binary_crossentropy"

    def sparse_categorical_crossentropy(y_true: Any, y_pred: Any) -> Any:
        return None

    assert T.from_model(Compiled("sparse_categorical_crossentropy")) == T.MULTICLASS
    assert T.from_model(Compiled(sparse_categorical_crossentropy)) == T.MULTICLASS
    assert T.from_model(Compiled(BinaryCrossentropy())) == T.BINARY
    assert T.from_model(Compiled("mse")) == T.REGRESSION
    assert T.from_model(Compiled({"out": "mse"})) is None and T.from_model(Compiled("hinge")) is None
    assert T.from_model(None) is None
    torch = pytest.importorskip("torch")
    assert T.from_criterion(torch.nn.CrossEntropyLoss()) == T.MULTICLASS
    assert T.from_criterion(torch.nn.BCEWithLogitsLoss()) == T.BINARY
    assert T.from_criterion(torch.nn.MSELoss()) == T.REGRESSION
    assert T.from_criterion(torch.nn.functional.cross_entropy) is None  # a function says nothing

    class Module(torch.nn.Module):  # as a Lightning module keeps its criterion
        def __init__(self) -> None:
            super().__init__()
            self.criterion = torch.nn.NLLLoss()

    assert T.from_model(Module()) == T.MULTICLASS and T.from_model(torch.nn.Linear(2, 2)) is None


def _net(torch: Any, outputs: int) -> Any:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, outputs))


def _train(torch: Any, model: Any, loss: Any, target: Any) -> None:
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(32, 4)
    for _ in range(3):
        optimizer.zero_grad()
        loss(model(x), target).backward()
        optimizer.step()


def _structures(fake: Any, run: Any) -> List[Any]:
    return [fake.models_made[c["model"]["id"]]["structure"] for c in fake.runs[run.id]["checkpoints"]]


@pytest.mark.parametrize("outputs, task", [(3, T.MULTICLASS), (2, T.MULTICLASS), (1, T.BINARY)])
def test_autolog_s_loss_makes_a_classifier_s_checkpoint_one_kaimei_runs(fake, tmp_path: Path, outputs: int, task: str) -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **QUIET)
    kaimei.autolog("pytorch")
    model = _net(torch, outputs)
    if task == T.MULTICLASS:
        _train(torch, model, F.cross_entropy, torch.randint(0, outputs, (32,)))
    else:
        _train(torch, model, F.binary_cross_entropy_with_logits, torch.randint(0, 2, (32, 1)).float())
    made = run.checkpoint(model.eval(), upload="structure", structure={"input_shape": [4]})
    # The caller's task stands.
    run.checkpoint(model, upload="structure", structure={"input_shape": [4], "task": "regression"})
    run.finish()
    assert made is not None and made.structure
    told, given = _structures(fake, run)
    assert told["task"] == task and spec_is_executable(told) and not told.get("approximate")
    assert given["task"] == "regression"


def test_without_a_hint_a_network_is_read_as_before_and_a_probe_set_s_classes_are_one(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = _net(torch, 3).eval()
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **QUIET)
    run.checkpoint(model, upload="structure", structure={"input_shape": [4]})  # no autolog, no probe: nothing says
    run.probe(torch.randn(6, 4).numpy(), labels=["a", "b", "c"] * 2, classes=["a", "b", "c"], every="checkpoint", model=model)
    run.checkpoint(model, upload="structure", structure={"input_shape": [4]})
    run.finish()
    unknown, probed = _structures(fake, run)
    # Read as before: a regression of three outputs, whose answers Kaimei's own check finds aren't the model's.
    assert unknown["task"] == "regression"
    assert probed["task"] == T.MULTICLASS and spec_is_executable(probed) and probed["family"] == "network"


def test_a_regression_loss_or_a_summary_leaves_the_reading_alone(fake, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **QUIET)
    kaimei.autolog("pytorch")
    model = _net(torch, 2)
    _train(torch, model, F.mse_loss, torch.randn(32, 2))  # two outputs, a regression's loss
    run.probe(torch.randn(4, 4).numpy(), labels=[0, 1, 0, 1], classes=[0, 1], every="checkpoint", model=model)
    run.checkpoint(model.eval(), upload="structure", structure={"input_shape": [4]})
    assert run._loss_task == T.REGRESSION
    run.finish()
    [read] = _structures(fake, run)
    assert read["task"] == "regression"  # the loss outranks the probe set, and a regression is not re-read
