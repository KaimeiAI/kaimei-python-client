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

from . import display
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

__all__ = [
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
    "__version__",
]
