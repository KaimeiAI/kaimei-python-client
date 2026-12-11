"""Kaimei (解明) — official Python client for the explainability API.

Install from PyPI::

    pip install kaimei

Then::

    from kaimei import Kaimei

    client = Kaimei(api_key="km_live_...")
    explanation = client.explanations.create(
        model="credit-risk-v3",
        input={"income": 72000, "credit_score": 681, "utilization": 0.41},
    )
"""

from typing import TYPE_CHECKING, Any

from . import display
from ._http import API_VERSION
from ._objects import APIObject, Page
from .client import Kaimei, __version__
from .curves import threshold_for
from .display import mode as display_mode
from .display import set_mode as set_display
from .errors import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    KaimeiError,
    NotFoundError,
    PermissionDeniedError,
    PermissionError,
    RateLimitError,
)
from .logger import BackgroundLogger
from .resources.audit_log import verify_stream_signature
from .structure import Extraction, StructureError, estimator_to_spec, extract_structure

if TYPE_CHECKING:
    from typing import Optional

    from .train import Image, Run, Table, Text, autolog, finish, init, log, sweep, sweep_agent

    #: The current training run (``kaimei.init`` makes one), or None.
    run: Optional[Run]

#: Training monitoring (``kaimei.init``, ``kaimei.log``, …) loads on first use, so ``import kaimei`` stays light.
_TRAINING = ("init", "log", "finish", "autolog", "sweep", "sweep_agent", "Run", "Image", "Text", "Table")


def __getattr__(name: str) -> Any:
    if name in _TRAINING:
        from . import train

        return getattr(train, name)
    if name in ("keras", "jax"):
        # kaimei.keras.instrument(model) and kaimei.jax.monitor(): the frameworks load only when these are called.
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    if name == "run":
        from .train import current_run

        return current_run()
    raise AttributeError(f"module 'kaimei' has no attribute {name!r}")


__all__ = [
    "init",
    "log",
    "finish",
    "autolog",
    "sweep",
    "sweep_agent",
    "Run",
    "Image",
    "Text",
    "Table",
    "Extraction",
    "extract_structure",
    "Kaimei",
    "BackgroundLogger",
    "display",
    "display_mode",
    "set_display",
    "KaimeiError",
    "AuthenticationError",
    "PermissionDeniedError",
    "PermissionError",
    "NotFoundError",
    "RateLimitError",
    "APIConnectionError",
    "APIStatusError",
    "APIObject",
    "Page",
    "StructureError",
    "estimator_to_spec",
    "threshold_for",
    "verify_stream_signature",
    "API_VERSION",
    "__version__",
]
