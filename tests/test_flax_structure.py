"""Flax NNX modules: Kaimei's own reader draws their layers (never runs them: NNX calls its activations as functions,
which the module does not hold), and ``input_shape`` gives the JAX conversion an example, so ``jax2onnx`` makes a
structure Kaimei runs. A checkpoint of an NNX module records a structure either way, and leaves the module as the
training left it."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
jax = pytest.importorskip("jax")
nnx = pytest.importorskip("flax.nnx")

import kaimei  # noqa: E402
from kaimei import converters, graphs  # noqa: E402
from kaimei.structure import extract_structure, spec_is_executable  # noqa: E402

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


class MLP(nnx.Module):
    def __init__(self, rngs: Any) -> None:
        self.l1 = nnx.Linear(8, 16, rngs=rngs)
        self.bn = nnx.BatchNorm(16, rngs=rngs)
        self.drop = nnx.Dropout(0.2, rngs=rngs)
        self.l2 = nnx.Linear(16, 3, rngs=rngs)

    def __call__(self, x: Any) -> Any:
        return self.l2(self.drop(jax.nn.relu(self.bn(self.l1(x)))))


class CNN(nnx.Module):
    def __init__(self, rngs: Any) -> None:
        self.conv = nnx.Conv(1, 4, kernel_size=(3, 3), strides=2, padding="VALID", rngs=rngs)
        self.head = nnx.Linear(4 * 3 * 3, 2, rngs=rngs)

    def __call__(self, x: Any) -> Any:
        x = jax.nn.relu(self.conv(x))
        return self.head(x.reshape(x.shape[0], -1))


def _training(model: Any) -> Any:
    """Moved on from its first numbers, and left in training mode, as a checkpoint mid-training finds it."""
    model.train()
    model(np.random.default_rng(0).normal(size=(16, 8)).astype("float32"))
    return model


def _as_left(model: Any) -> tuple:
    return (
        model.bn.use_running_average,
        model.drop.deterministic,
        np.asarray(model.bn.mean[...]).copy(),
        int(model.drop.rngs.count[...]),
    )


def _same(one: tuple, other: tuple) -> bool:
    return one[:2] == other[:2] and np.array_equal(one[2], other[2]) and one[3] == other[3]


def runs(spec: Any) -> bool:
    return "check" in spec and not spec.get("approximate") and spec_is_executable(spec)


def test_the_native_reading_of_an_nnx_module_is_drawn_never_run() -> None:
    model = _training(MLP(nnx.Rngs(0)))
    spec = extract_structure(model, via="native", weights="summary").spec
    assert spec["family"] == "network" and spec["framework"] == "flax" and spec["approximate"] is True
    assert not spec_is_executable(spec) and "drawn, not run" in spec["summary"]
    assert spec["feature_names"] == [f"x{i}" for i in range(8)]  # the first Linear's width
    kinds = [(layer["id"], layer["type"]) for layer in spec["layers"]]
    assert kinds == [("input", "input"), ("l1", "dense"), ("bn", "batchnorm"), ("drop", "dropout"), ("l2", "dense")]
    l1 = spec["layers"][1]
    assert l1["weight"]["$shape"] == [16, 8] and l1["bias"]["$shape"] == [16]  # Kaimei's (out, in); Flax's is (in, out)
    # Full weights are read as they are, still drawn: what NNX does between its layers is not in the module.
    full = extract_structure(model, via="native").spec
    assert full["approximate"] is True and np.allclose(full["layers"][1]["weight"], np.asarray(model.l1.kernel[...]).T)
    # A convolutional one is read for the picture size it is given, its kernels as (out, in, height, width).
    cnn = extract_structure(CNN(nnx.Rngs(1)), via="native", weights="summary", input_shape=(8, 8, 1)).spec
    assert [layer["type"] for layer in cnn["layers"]] == ["input", "conv2d", "flatten", "dense"]
    assert cnn["layers"][1]["weight"]["$shape"] == [4, 1, 3, 3] and cnn["approximate"] is True
    # Layers in an nnx.List are read in its order; a Flax module Kaimei has no layer for is one step, drawn.
    stack = nnx.Sequential(nnx.Linear(4, 6, rngs=nnx.Rngs(0)), nnx.relu, nnx.MultiHeadAttention(2, 6, decode=False, rngs=nnx.Rngs(0)))
    stack.extra = nnx.List([nnx.Linear(6, 6, rngs=nnx.Rngs(0)), nnx.Linear(6, 2, rngs=nnx.Rngs(0))])
    read = extract_structure(stack, via="native", weights="summary").spec["layers"]
    assert [(layer["id"], layer["type"]) for layer in read] == [
        ("input", "input"), ("layers.0", "dense"), ("layers.1", "activation"), ("layers.2", "opaque"),
        ("extra.0", "dense"), ("extra.1", "dense"),
    ]
    assert read[3]["op"] == "MultiHeadAttention" and "query.kernel" in read[3]["params"]


def test_a_checkpoint_of_an_nnx_module_records_its_structure(fake, tmp_path: Path) -> None:
    model = _training(MLP(nnx.Rngs(0)))
    before = _as_left(model)
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **OPTIONS)
    run.log({"train/loss": 0.5})
    made = run.checkpoint(model, label="epoch-1")
    run.finish()
    assert made is not None and made.upload == "auto" and made.structure is True
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    spec = fake.models_made[checkpoint["model"]["id"]]["structure"]
    assert spec["weights"] == "summary" and spec["framework"] == "flax" and spec["approximate"] is True
    assert [layer["type"] for layer in spec["layers"]][1:] == ["dense", "batchnorm", "dropout", "dense"]
    assert spec["metadata"]["checkpoint"] == "epoch-1"
    assert _same(_as_left(model), before)


def test_input_shape_converts_an_nnx_module_through_jax2onnx_and_matches_it() -> None:
    pytest.importorskip("jax2onnx")
    pytest.importorskip("onnx")
    model = _training(MLP(nnx.Rngs(0)))
    before = _as_left(model)
    spec = extract_structure(model, input_shape=[8]).spec
    assert spec["family"] == "graph" and spec["framework"] == "jax" and runs(spec)
    # Converted and checked as it predicts, and left as the training left it: its flags, statistics, random counter.
    assert _same(_as_left(model), before)
    names = spec["feature_names"]
    rows = np.array([[spec["check"]["inputs"][name][row][0] for name in names] for row in range(len(spec["check"]["outputs"]))])
    assert len(rows) > 1 and np.abs(rows).max() > 0  # more than the zeros it was converted for
    model.eval()
    np.testing.assert_allclose(spec["check"]["outputs"], np.asarray(model(rows.astype("float32"))), rtol=1e-5, atol=1e-5)
    # feature_names gives the width as well; with neither, nothing says what to convert it for.
    assert extract_structure(model, feature_names=[f"f{i}" for i in range(8)]).spec["feature_names"][0] == "f0"
    with pytest.raises(kaimei.StructureError) as caught:
        extract_structure(model)
    assert caught.value.param == "sample" and "input_shape" in str(caught.value)


def test_a_checkpoint_with_upload_structure_is_one_kaimei_runs(fake, tmp_path: Path) -> None:
    pytest.importorskip("jax2onnx")
    pytest.importorskip("onnx")
    model = _training(MLP(nnx.Rngs(0)))
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **OPTIONS)
    made = run.checkpoint(model, label="best", upload="structure", structure={"input_shape": [8]})
    run.finish()
    assert made is not None and made.structure is True
    [checkpoint] = fake.runs[run.id]["checkpoints"]
    spec = fake.models_made[checkpoint["model"]["id"]]["structure"]
    assert spec["family"] == "graph" and not spec.get("approximate") and spec.get("weights") != "summary"


def test_without_jax2onnx_the_warning_says_what_to_install(fake, tmp_path: Path, monkeypatch, caplog) -> None:
    for module in (converters, graphs):
        real = module._has
        monkeypatch.setattr(module, "_has", lambda package, real=real: package not in ("jax2onnx", "onnx") and real(package))
    class Unconverted(MLP):  # a class of its own: the warning is said once for each class and error
        pass

    model = Unconverted(nnx.Rngs(0))
    run = kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **OPTIONS)
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        made = run.checkpoint(model, upload="structure", structure={"input_shape": [8]})
    run.finish()
    assert made is not None and made.structure is False
    assert any("pip install jax2onnx" in record.getMessage() for record in caplog.records)
