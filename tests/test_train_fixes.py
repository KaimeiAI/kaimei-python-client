"""Regression tests for the review of the training client (December 2026): each test is one bug a reviewer proved.

1. FSDP/ZeRO-3: a capture's all-reduce only when every rank issues it (rank 0 alone watching hung in NCCL).
2. One refused value lost its whole batch (and a second one lost a good item instead of itself).
3. ``update="exact"`` copied every weight before each capture step, by default.
4. scikit-learn under autolog: git ran again for every ``fit``, and ``cross_val_score`` made a run per fold.
5. Importers and ``kaimei sync`` read files outside the folder they were given.
6. ``kaimei sync`` marked a live run crashed when its lock looked old, and lost its later points.
7. Plain ``torchrun`` made one run per rank.
8. ``kaimei.compat.wandb.install()`` served stubs to the real wandb's own lazy imports.
9. A loop with no torch.optim step kept every loss tensor and pinned ``run.log`` at step 0.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

import kaimei
from _train_fake import FakeKaimei, _error
from kaimei.train import uploader as U

OPTIONS = dict(console=False, hardware=False, environment=False, quiet=True)


@pytest.fixture(autouse=True)
def quick_backoff(monkeypatch):
    monkeypatch.setattr(U, "_backoff", lambda failures: 0.02 * min(failures, 5))


# --- 2. a refused part of a batch ---------------------------------------------------------------------------------


class StrictFake(FakeKaimei):
    """The fake, plus two of the API's rules for records (services/training/ingest.py): a series key is at most 250
    characters (``param`` ``scalars[i].key``), and a series keeps one kind (``param`` is the key itself)."""

    def __init__(self) -> None:
        super().__init__()
        self.kinds: Dict[str, str] = {}
        self.refusals = 0
        #: Values Kaimei refuses with a param that names nothing in the batch.
        self.poison: set = set()

    def _records(self, run: Dict[str, Any], body: Dict[str, Any]) -> Tuple[int, Dict[str, str], Any]:
        seen: Dict[str, str] = {}
        for i, item in enumerate(body.get("scalars") or []):
            if len(item["key"]) > 250:
                self.refusals += 1
                return _error(400, "invalid_records", "A series key is at most 250 characters.", param=f"scalars[{i}].key")
            if self.poison & set(item["value"]):
                self.refusals += 1
                return _error(400, "invalid_records", "Something is wrong.", param="body")
        for kind, section in (("scalar", "scalars"), ("distribution", "distributions")):
            for item in body.get(section) or []:
                key = item["key"]
                if key in seen and seen[key] != kind:
                    self.refusals += 1
                    return _error(400, "invalid_records", f"'{key}' is sent both as a {seen[key]} and as a {kind}.", param=key)
                seen[key] = kind
                if self.kinds.get(key, kind) != kind:
                    self.refusals += 1
                    message = f"'{key}' is a {self.kinds[key]} series in this run; it can't take {kind} values."
                    return _error(400, "invalid_records", message, param=key)
        status, headers, answer = super()._records(run, body)
        if status == 200 and not answer.get("duplicate"):
            for key, kind in seen.items():
                self.kinds.setdefault(key, kind)
        return status, headers, answer


def test_a_value_of_another_kind_loses_only_itself(tmp_path: Path) -> None:
    """Per-example losses are a distribution each step, but the epoch's last batch held one example (a scalar).
    Kaimei names the key: only that point stays behind, not the batch's 500 steps of train/loss."""
    np = pytest.importorskip("numpy")
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(3000):
        run.log({"train/loss": 1.0 / (i + 1), "train/example_loss": np.random.rand(1 if i == 1500 else 8)})
        if i % 10 == 9:
            run._flush()  # the journal thread's flush, about every 10 steps
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(3000))
    stored = fake.runs[run.id]["dists"]["train/example_loss"]
    assert sorted(step for step, _q, _h in stored) == [i for i in range(3000) if i != 1500]
    assert "train/example_loss" not in fake.runs[run.id]["scalars"]


def test_two_refused_keys_in_one_batch_lose_only_themselves(tmp_path: Path) -> None:
    """The second refusal's index counts the body without the first: dropping by index left a good series out and
    sent the bad one again, until the whole batch was skipped."""
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(300):
        run.log({"train/loss": 1.0, "a" * 300: 1.0, "train/acc": 0.5, "b" * 300: 1.0, "val/x": 2.0})
    run.finish()
    for key in ("train/loss", "train/acc", "val/x"):
        assert fake.steps(run.id, key) == list(range(300)), key
    assert not [key for key in fake.runs[run.id]["scalars"] if len(key) > 250]


def test_a_refused_key_is_left_out_of_later_batches_without_asking_again(tmp_path: Path) -> None:
    fake = StrictFake()
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, sync="after", **OPTIONS)
    for i in range(5000):
        run.log({"train/loss": float(i), "x" * 300: 1.0})
        if i % 500 == 499:
            run._flush()
    run.finish()
    assert fake.steps(run.id, "train/loss") == list(range(5000))
    assert fake.refusals == 1  # the key is remembered (upload.json), not refused again batch after batch
    saved = json.loads((run.dir / "upload.json").read_text(encoding="utf-8"))
    assert saved["refused"] == [["scalars", "key", "x" * 300]]


def test_a_refusal_that_names_nothing_leaves_out_one_record(tmp_path: Path, caplog) -> None:
    """A refusal Kaimei can't pin on a part of the batch: the batch is halved until the record it won't take is
    alone, and only that record stays behind."""
    caplog.set_level(logging.WARNING, logger="kaimei")
    fake = StrictFake()
    fake.poison = {1500.0}
    run = kaimei.init(project="p", client=fake.client(), dir=tmp_path, **OPTIONS)
    for i in range(3000):
        run.log({"train/loss": float(i)})
        if i % 10 == 9:
            run._flush()
    run.finish()
    got = fake.steps(run.id, "train/loss")
    assert got == [i for i in range(3000) if not 1500 <= i < 1510]
    assert any("refused a journal record" in r.getMessage() for r in caplog.records)
