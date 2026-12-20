"""The ``Kaimei`` client — the object you construct once and reuse."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union

import httpx

from ._http import (
    API_VERSION,
    DEFAULT_BASE_URL,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_TIMEOUT,
    KEYED_PATIENCE,
    MAX_RETRY_WAIT,
    Transport,
)
from .resources.analyses import Analyses
from .resources.api_keys import APIKeys
from .resources.audit_log import AuditLog
from .resources.auth import Auth
from .resources.decisions import Decisions
from .resources.explanations import Explanations
from .resources.insights import Insights
from .resources.models import Models
from .resources.organization import Organization
from .resources.organizations import Invitations, Organizations
from .resources.predictions import Predictions
from .resources.projects import Projects
from .resources.reason_tables import ReasonTables
from .resources.retention import Retention
from .resources.runs import Runs
from .resources.subjects import Subjects
from .resources.sweeps import Sweeps

if TYPE_CHECKING:
    from .logger import BackgroundLogger

__version__ = "0.30.0"


class Kaimei:
    """Official Python client for the Kaimei explainability API.

    Typical usage matches the snippet on https://kaimei.ai ::

        from kaimei import Kaimei

        client = Kaimei(api_key="km_live_...")
        explanation = client.explanations.create(
            model="credit-risk-v3",
            input={"income": 72000, "credit_score": 681, "utilization": 0.41},
        )
        print(explanation.output)
        print(explanation.top_features)

    Credentials are read from ``KAIMEI_API_KEY`` (and optionally
    ``KAIMEI_BASE_URL``) when not passed explicitly, and failing those from what
    ``kaimei login`` stored.

    Every request asks for the dated API version this client is written for
    (``kaimei.API_VERSION``, sent as ``Kaimei-Version``), so it is answered the same way
    whatever version its workspace is pinned to. ``api_version="2026-12-08"`` asks for another;
    ``api_version=None`` sends none, and the workspace's pinned version answers. An API before
    1.20.0 ignores it.

    A POST sent with an ``Idempotency-Key`` (logging, explaining, starting an analysis) that the API is still working
    on, or that Cloudflare stopped waiting for after 100 seconds (524), is asked for again until its answer comes, for
    up to ``keyed_patience`` seconds (240): it is made once, however long it takes.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        timeout: Union[float, httpx.Timeout] = DEFAULT_TIMEOUT,
        max_retries: int = 3,
        default_headers: Optional[Mapping[str, str]] = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        max_retry_wait: float = MAX_RETRY_WAIT,
        api_version: Optional[str] = API_VERSION,
        keyed_patience: float = KEYED_PATIENCE,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("KAIMEI_API_KEY")
        saved: Mapping[str, Any] = {}
        if key is None:
            # What `kaimei login` stored, when neither the call nor the environment gives a key.
            from ._credentials import stored

            saved = stored()
            key = saved.get("api_key") or None
        url = (base_url or os.environ.get("KAIMEI_BASE_URL") or saved.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self._transport = Transport(
            api_key=key,
            base_url=url,
            timeout=timeout,
            max_retries=max_retries,
            user_agent=f"kaimei-python/{__version__}",
            extra_headers=default_headers,
            connect_timeout=connect_timeout,
            max_retry_wait=max_retry_wait,
            api_version=api_version,
            keyed_patience=keyed_patience,
        )
        #: The dated API version asked for with every request (``Kaimei-Version``), or None for the workspace's own.
        self.api_version = api_version
        self.explanations = Explanations(self)
        self.decisions = Decisions(self)
        self.reason_tables = ReasonTables(self)
        self.retention = Retention(self)
        self.audit_log = AuditLog(self)
        self.subjects = Subjects(self)
        self.models = Models(self)
        self.projects = Projects(self)
        self.predictions = Predictions(self)
        self.analyses = Analyses(self)
        self.insights = Insights(self)
        self.auth = Auth(self)
        self.api_keys = APIKeys(self)
        self.organization = Organization(self)
        self.organizations = Organizations(self)
        self.invitations = Invitations(self)
        self.runs = Runs(self)
        self.sweeps = Sweeps(self)

    @property
    def base_url(self) -> str:
        return self._transport.base_url

    @property
    def last_api_version(self) -> Optional[str]:
        """The dated API version the latest answer was given under, as its ``Kaimei-Version`` header said (Kaimei
        API 1.20.0). None until an answer names one; with ``api_version=None``, the workspace's pinned version."""
        return self._transport.answered_version

    def use_token(self, token: str) -> None:
        """Switch the Authorization header (used after ``auth.login`` / ``auth.signup``)."""
        self._transport.api_key = token
        self._transport._client.headers["Authorization"] = f"Bearer {token}"

    def health(self) -> Any:
        """``GET /health`` — liveness of the API process."""
        from ._objects import wrap

        return wrap(self._request("GET", "/health"))

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "Kaimei":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Any = None,
        content: Optional[bytes] = None,
        raw: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> Any:
        return self._transport.request(
            method,
            path,
            params=params,
            json_body=json_body,
            content=content,
            raw=raw,
            idempotency_key=idempotency_key,
        )

    def logger(
        self,
        model: str,
        *,
        batch_size: int = 500,
        flush_interval: float = 2.0,
        max_queue: int = 10_000,
        sample_rate: float = 1.0,
    ) -> "BackgroundLogger":
        """A logger that sends ``model``'s predictions in batches from a thread of its own.

        ``log()`` only puts a prediction in a queue, so serving is never slowed or stopped by Kaimei: when the queue
        is full or Kaimei can't be reached, predictions are dropped and counted, never raised. See
        :class:`kaimei.BackgroundLogger`.
        """
        from .logger import BackgroundLogger

        return BackgroundLogger(
            self,
            model,
            batch_size=batch_size,
            flush_interval=flush_interval,
            max_queue=max_queue,
            sample_rate=sample_rate,
        )
