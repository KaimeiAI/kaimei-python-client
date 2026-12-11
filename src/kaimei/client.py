"""The ``Kaimei`` client — the object you construct once and reuse."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union

import httpx

from ._http import (
    DEFAULT_BASE_URL,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_TIMEOUT,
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

__version__ = "0.26.0"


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
        )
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
