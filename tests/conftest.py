"""Shared test setup.

The test files that came before the ONNX route describe Kaimei's own readers: what they read exactly, what
they draw, and what they refuse. With ``via="auto"`` a model those readers can only draw is now converted
to ONNX when the converter for its framework happens to be installed, which is what the newer test files
cover. So that the older files say the same thing whether or not ``onnx``, ``torch`` or ``skl2onnx`` is
installed beside them, they run with no conversion available: exactly the case of an environment that has
only this package's own extras.
"""

from __future__ import annotations

import pytest

#: Test modules written for the native readers alone.
NATIVE_READERS_ONLY = {
    "test_activations",
    "test_actuals",
    "test_client",
    "test_display",
    "test_drawn_models",
    "test_honest_uploads",
    "test_image_helpers",
    "test_images",
    "test_live",
    "test_organizations",
    "test_projects",
    "test_scale",
    "test_tabular",
    "test_upload",
}


@pytest.fixture(autouse=True)
def _no_stored_credentials(monkeypatch, tmp_path_factory):
    """Keys stored by `kaimei login` (on this machine, or by another test) and journal folders stay out of each
    test: every test gets empty ones of its own."""
    monkeypatch.setenv("KAIMEI_CONFIG_DIR", str(tmp_path_factory.mktemp("kaimei-config")))
    monkeypatch.setenv("KAIMEI_DIR", str(tmp_path_factory.mktemp("kaimei-runs")))
    # A test that forgets its fake server must fail here, not reach api.kaimei.ai (port 9 is discard: refused).
    monkeypatch.setenv("KAIMEI_BASE_URL", "http://127.0.0.1:9")
    yield


@pytest.fixture(autouse=True)
def _native_readers_only(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] in NATIVE_READERS_ONLY:
        from kaimei import graphs

        monkeypatch.setattr(graphs, "via_onnx", lambda *args, **kwargs: None)
    yield


@pytest.fixture
def fake():
    """An in-process Kaimei answering the training routes (see ``_train_fake``)."""
    from _train_fake import FakeKaimei

    return FakeKaimei()


@pytest.fixture(autouse=True)
def _training_state(request):
    """A training test starts with no run open and no framework hooked, and leaves none behind."""
    yield
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_train"):
        return
    from kaimei.train import adapters, uploader
    from kaimei.train import run as run_module

    for open_run in list(run_module._open_runs):
        open_run.finish(wait=False, timeout=1.0)
    adapters.autolog(disable=True)
    uploader.UPLOADS.wait_all(stall=3.0)
    for pending in uploader.UPLOADS.pending():
        uploader.UPLOADS.remove(pending)
    run_module._set_current(None)
