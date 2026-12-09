"""Linking runs to registered models (contract §17): ``kaimei.init(model=...)`` through every sync mode,
``run.link_model`` and ``run.register_checkpoint`` against the fake Kaimei."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

import kaimei
from kaimei.errors import KaimeiError
from kaimei.train.run import model_ref
from kaimei.train.sync import sync_journal

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


def _live(fake, tmp_path: Path, **options: Any):
    return kaimei.init(dir=tmp_path, client=fake.client(max_retries=0), **{**OPTIONS, **options})


def _classifier() -> Any:
    np = pytest.importorskip("numpy")
    linear = pytest.importorskip("sklearn.linear_model")
    rows = np.random.default_rng(0).random((20, 3))
    return linear.LogisticRegression().fit(rows, [0, 1] * 10)


def test_model_ref_takes_a_slug_an_id_or_a_model_object() -> None:
    assert model_ref(None) is None and model_ref(" credit-risk ") == "credit-risk" and model_ref("") is None
    assert model_ref({"id": "mdl_1", "slug": "credit-risk"}) == "mdl_1"
    assert model_ref(kaimei.APIObject({"slug": "credit-risk"})) == "credit-risk"
    with pytest.raises(TypeError):
        model_ref(3)


def test_init_links_the_run_in_its_create_body(fake, tmp_path: Path) -> None:
    run = _live(fake, tmp_path, model="credit-risk")
    run.log({"train/loss": 1.0})
    run.finish()
    stored = fake.runs[run.id]
    assert stored["create"]["model"] == "credit-risk" and stored["model"] == "credit-risk"
    assert stored["patches"] == []
    # Without one, the create body has no model at all.
    plain = _live(fake, tmp_path)
    plain.finish()
    assert "model" not in fake.runs[plain.id]["create"]


def test_after_and_offline_runs_link_when_they_are_created(fake, tmp_path: Path) -> None:
    after = _live(fake, tmp_path / "a", sync="after", model="credit-risk")
    after.log({"train/loss": 1.0})
    after.finish()
    assert fake.runs[after.id]["model"] == "credit-risk"
    offline = kaimei.init(dir=tmp_path / "o", sync="offline", model="credit-risk", **OPTIONS)
    offline.log({"train/loss": 1.0})
    offline.finish()
    assert offline.id not in fake.runs
    assert sync_journal(offline.dir, fake.client(max_retries=0), progress=False).outcome == "uploaded"
    assert fake.runs[offline.id]["create"]["model"] == "credit-risk" and fake.runs[offline.id]["model"] == "credit-risk"


def test_an_unknown_model_leaves_the_run_unlinked_not_unrecorded(fake, tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        run = _live(fake, tmp_path, model="no-such-model")
        run.log({"train/loss": 1.0})
        run.finish()
    stored = fake.runs[run.id]
    assert stored["model"] is None and "model" not in stored["create"] and stored["status"] == "finished"
    assert fake.values(run.id, "train/loss") == [1.0]
    assert "no model no-such-model" in caplog.text


def test_an_api_from_before_model_on_create_is_linked_with_a_patch(fake, tmp_path: Path) -> None:
    fake.create_ignores_model = True
    run = _live(fake, tmp_path, model="credit-risk")
    run.finish()
    assert fake.runs[run.id]["patches"][0] == {"model": "credit-risk"}
    assert fake.runs[run.id]["model"] == "credit-risk"


def test_a_resumed_run_given_another_model_is_relinked(fake, tmp_path: Path) -> None:
    fake.models.add("fraud")
    client = fake.client(max_retries=0)
    first = kaimei.init(dir=tmp_path, id="run_" + "e5" * 10, client=client, model="credit-risk", **OPTIONS)
    first.finish()
    again = kaimei.init(dir=tmp_path, id=first.id, client=client, model="fraud", **OPTIONS)
    again.finish()
    assert fake.runs[first.id]["model"] == "fraud" and {"model": "fraud"} in fake.runs[first.id]["patches"]


def test_link_model_links_and_unlinks_through_the_journal(fake, tmp_path: Path, caplog) -> None:
    run = _live(fake, tmp_path)
    run.link_model("credit-risk")
    run.log({"train/loss": 1.0})
    run.finish()
    assert fake.runs[run.id]["model"] == "credit-risk"
    offline = kaimei.init(dir=tmp_path / "o", sync="offline", **OPTIONS)
    offline.link_model({"slug": "credit-risk"})
    offline.link_model(None)
    offline.finish()
    sync_journal(offline.dir, fake.client(max_retries=0), progress=False)
    assert fake.runs[offline.id]["model"] is None
    assert [p for p in fake.runs[offline.id]["patches"] if "model" in p][-1] == {"model": None}
    # An unknown model is said, and what comes after it still arrives.
    with caplog.at_level(logging.WARNING, logger="kaimei"):
        other = _live(fake, tmp_path / "x")
        other.link_model("no-such-model")
        other.log({"train/loss": 2.0})
        other.finish()
    assert fake.runs[other.id]["model"] is None and fake.values(other.id, "train/loss") == [2.0]
    assert "refused a change" in caplog.text


def test_register_checkpoint_waits_for_the_upload_and_returns_the_model(fake, tmp_path: Path) -> None:
    classifier = _classifier()
    run = _live(fake, tmp_path, name="calm-otter")
    run.log({"train/loss": 0.5})
    best = run.checkpoint(classifier, label="best", upload="structure")
    assert best is not None and best.structure
    model = run.register_checkpoint(best, name="Otter classifier", slug="otter", timeout=30)
    assert model.status == "active" and model.slug == "otter" and model.name == "Otter classifier"
    stored = fake.runs[run.id]
    [(run_id, checkpoint_id, body)] = fake.registrations
    assert run_id == run.id and checkpoint_id == stored["checkpoints"][0]["id"]
    assert body == {"name": "Otter classifier", "slug": "otter", "link": True}
    assert stored["model"] == "otter"
    # Registered once; again is the API's refusal, raised.
    with pytest.raises(KaimeiError) as caught:
        run.register_checkpoint(checkpoint_id)
    assert caught.value.code == "checkpoint_already_registered"
    # Weights summarised (the default upload): refused, with the hint.
    summary = run.checkpoint(classifier, label="last")
    with pytest.raises(KaimeiError) as caught:
        run.register_checkpoint(summary, link=False, timeout=30)
    assert caught.value.code == "checkpoint_not_runnable" and 'upload="structure"' in str(caught.value)
    assert fake.registrations[-1][2] == {"link": False}
    run.finish()
    with pytest.raises(ValueError):
        run.register_checkpoint("epoch-3")


def test_register_checkpoint_needs_kaimei_and_an_after_run_finished(fake, tmp_path: Path) -> None:
    classifier = _classifier()
    offline = kaimei.init(dir=tmp_path / "o", sync="offline", **OPTIONS)
    made = offline.checkpoint(classifier, upload="structure")
    with pytest.raises(RuntimeError, match="kaimei sync"):
        offline.register_checkpoint(made)
    offline.finish()
    after = _live(fake, tmp_path / "a", sync="after")
    best = after.checkpoint(classifier, label="best", upload="structure")
    with pytest.raises(RuntimeError, match="after run.finish"):
        after.register_checkpoint(best)
    after.finish()
    model = after.register_checkpoint(best)
    assert model.status == "active" and fake.runs[after.id]["model"] == model.slug


def test_the_runs_resource_lists_and_registers_checkpoints(fake, tmp_path: Path) -> None:
    classifier = _classifier()
    run = _live(fake, tmp_path)
    run.checkpoint(classifier, label="best", upload="structure")
    run.finish()
    client = fake.client(max_retries=0)
    [checkpoint] = client.runs.checkpoints(run.id)["data"]
    model = client.runs.register_checkpoint(run.id, checkpoint["id"], project="vision", link=False)
    assert model.status == "active" and fake.registrations[-1][2] == {"project": "vision", "link": False}
    assert fake.runs[run.id]["model"] is None
