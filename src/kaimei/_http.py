"""Low-level HTTP transport."""

from __future__ import annotations

import json
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Set, Union
from urllib.parse import urlencode

import httpx

from .errors import APIConnectionError, error_from_response

DEFAULT_BASE_URL = "https://api.kaimei.ai"
DEFAULT_TIMEOUT = 120.0
#: Seconds to open a connection. A host that does not answer fails in this long, not after the whole timeout: one
#: timeout covering both made each call against an unreachable host block for about 8 minutes across its retries.
DEFAULT_CONNECT_TIMEOUT = 10.0
#: The longest the API may ask a call to wait (Retry-After) for the call still to wait and retry. An hourly rate
#: limit can ask for most of an hour; past this the call raises RateLimitError at once, carrying ``retry_after``,
#: instead of holding the caller's thread (it used to sleep 30 s three times, then raise anyway).
MAX_RETRY_AFTER = 30.0
#: The most one call spends waiting between its attempts in all, whatever ``max_retries`` allows.
MAX_RETRY_WAIT = 60.0
#: 502–504, and Cloudflare's 520–523: the request did not reach the API, or the API's answer did not come back.
RETRYABLE_STATUS: Set[int] = {429, 502, 503, 504, 520, 521, 522, 523}
#: Cloudflare stopped waiting after 100 seconds while the API still worked on the request: a keyed POST is sent again,
#: and gets its answer (or waits for it) instead of being applied twice. Anything else is not retried on it.
PROXY_TIMEOUT = 524
#: How long one keyed POST may keep waiting for the server to finish it (it answers 409 ``idempotency_key_in_use``,
#: or the proxy gives up with 524 meanwhile), in seconds, counting each try's own time: an explanation of a large model
#: can take a minute or two, and the API stops a request's model at 90 seconds (Kaimei API 1.24.0).
KEYED_PATIENCE = 240.0
#: Seconds between asks for the answer to a keyed POST still being handled, when the API doesn't say (Retry-After).
STILL_HANDLED_WAIT = 2.0
#: The POSTs this client sends with an Idempotency-Key. Each has honoured the key since Kaimei API 1.10.0, so on a
#: server that names a dated version (1.20.0 and later) they are retried before an answer on that route has echoed it.
KEYED_ROUTES = frozenset(
    {
        "/v1/analyses",
        "/v1/explanations",
        "/v1/explanations/batch",
        "/v1/predictions",
        "/v1/predictions/actuals",
        "/v1/predictions/batch",
    }
)
IDEMPOTENT_METHODS = {"GET", "HEAD", "OPTIONS"}
#: Failures that happen before a request reaches the server, so any method can be retried.
NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
IDEMPOTENCY_HEADER = "Idempotency-Key"
#: The dated API version this client is written for (Kaimei API 1.20.0). It is sent with every request, so the client
#: is answered the same way whatever version its workspace is pinned to; ``Kaimei(api_version=...)`` asks for another,
#: and ``api_version=None`` sends none, so the workspace's own is used.
API_VERSION = "2026-12-09"
VERSION_HEADER = "Kaimei-Version"


def new_idempotency_key() -> str:
    """A key for one call, sent again with each of its retries so the server applies it once."""
    return uuid.uuid4().hex


class Transport:
    def __init__(
        self,
        *,
        api_key: Optional[str],
        base_url: str,
        timeout: Union[float, httpx.Timeout],
        user_agent: str,
        extra_headers: Optional[Mapping[str, str]] = None,
        max_retries: int = 3,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        max_retry_wait: float = MAX_RETRY_WAIT,
        api_version: Optional[str] = API_VERSION,
        keyed_patience: float = KEYED_PATIENCE,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max(0, int(max_retries))
        self.max_retry_wait = max(0.0, float(max_retry_wait))
        self.keyed_patience = max(0.0, float(keyed_patience))
        if not isinstance(timeout, httpx.Timeout):
            # The read stays as long as asked (an analysis, a large upload); opening the connection does not.
            timeout = httpx.Timeout(float(timeout), connect=min(float(connect_timeout), float(timeout)))
        headers = {
            "Accept": "application/json",
            "User-Agent": user_agent,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if api_version:
            headers[VERSION_HEADER] = api_version
        if extra_headers:
            headers.update(extra_headers)
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)
        #: The dated version the latest answer that named one was given under (its ``Kaimei-Version``), on any
        #: thread. None until then, and always from an API before 1.20.0.
        self.answered_version: Optional[str] = None
        #: The paths on which this server has answered with the Idempotency-Key it was sent. Only a POST to one of
        #: them is retried after a timeout: a server ignores the key on a route that doesn't take it (any route
        #: before 1.9.0, analyses before 1.10.0) and would apply the POST again.
        self.keys_honoured_on: Set[str] = set()

    def close(self) -> None:
        self._client.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Any = None,
        content: Optional[bytes] = None,
        raw: bool = False,
        expected: Optional[int] = None,
        idempotency_key: Optional[str] = None,
    ) -> Any:
        """Send one request. ``content`` uploads raw bytes; ``raw`` returns the response bytes.

        With ``idempotency_key``, a POST is sent with that key, and once this server has shown it honours keys, a
        POST that timed out or met a 502, 503, 504 or 520–523 is sent again with it: the server applies it once. One
        the server is still working on (409 ``idempotency_key_in_use``, or Cloudflare's 524 after 100 seconds) is
        asked for again until its answer comes, for up to ``keyed_patience`` seconds.
        """
        query = _clean_params(params)
        url = path if path.startswith("http") else path
        verb = method.upper()
        headers: Optional[Dict[str, str]] = None
        if json_body is not None:
            headers = {"Content-Type": "application/json"}
            content = encode_json(json_body)
        elif content is not None:
            headers = {"Content-Type": "application/octet-stream"}
        if raw:
            headers = {**(headers or {}), "Accept": "application/octet-stream"}
        if idempotency_key:
            headers = {**(headers or {}), IDEMPOTENCY_HEADER: idempotency_key}
        waited = 0.0
        #: Seconds spent waiting for a keyed POST the server is still handling, its tries included.
        held = 0.0
        attempt = 0
        while True:
            started = time.monotonic()
            try:
                response = self._client.request(
                    verb,
                    url,
                    params=query or None,
                    content=content,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                # A POST that timed out may still be running on the server; sending it again would
                # apply it twice (a batch of predictions logged four times). Retry only requests that
                # are safe to repeat, that never reached the server, or that carry a key the server honours.
                if not (verb in IDEMPOTENT_METHODS or isinstance(exc, NOT_SENT_ERRORS) or self._keyed(idempotency_key, path)):
                    raise APIConnectionError(
                        f"No response from Kaimei at {self.base_url}: {exc}. The {verb} was not retried "
                        "because the server may already have applied it."
                    ) from exc
                delay = _backoff(attempt)
                if attempt >= self.max_retries or waited + delay > self.max_retry_wait:
                    raise APIConnectionError(f"Could not reach Kaimei at {self.base_url}: {exc}") from exc
                time.sleep(delay)
                waited += delay
                attempt += 1
                continue

            self.answered_version = response.headers.get(VERSION_HEADER) or self.answered_version
            if idempotency_key and response.headers.get(IDEMPOTENCY_HEADER) == idempotency_key:
                self.keys_honoured_on.add(path)
            if raw and 200 <= response.status_code < 300:
                return response.content
            if expected is not None and response.status_code == expected:
                return _empty_or_decode(response)
            if 200 <= response.status_code < 300:
                return _empty_or_decode(response)
            keyed = self._keyed(idempotency_key, path)
            if keyed and _still_handled(response):
                # The first copy is still running (or the proxy stopped waiting for it): its answer comes to a later try.
                wait = _handled_delay(response)
                held += (time.monotonic() - started) + wait
                if held <= self.keyed_patience:
                    time.sleep(wait)
                    continue
            elif _should_retry(verb, response, keyed) and attempt < self.max_retries:
                pause = _retry_delay(response, attempt)
                if pause is not None and waited + pause <= self.max_retry_wait:
                    time.sleep(pause)
                    waited += pause
                    attempt += 1
                    continue
            raise error_from_response(response.status_code, _decode(response), response.headers)

    @property
    def keys_honoured(self) -> bool:
        """Whether any route of this server has honoured a key."""
        return bool(self.keys_honoured_on)

    def _keyed(self, idempotency_key: Optional[str], path: str) -> bool:
        """Whether a POST with ``idempotency_key`` may be sent again: this server has echoed a key on ``path``, or it
        names a dated version (Kaimei API 1.20.0 and later), and ``path`` has honoured keys since before then."""
        if not idempotency_key:
            return False
        return path in self.keys_honoured_on or (self.answered_version is not None and path in KEYED_ROUTES)


def encode_json(body: Any) -> bytes:
    """Compact JSON, as httpx sends it, that also accepts NumPy arrays and scalars."""
    try:
        return _dumps(body)
    except ValueError:
        pass
    # pandas and numpy write a missing value as NaN. JSON has no NaN, and its word for that is null.
    try:
        return _dumps(_null_for_nan(json.loads(json.dumps(body, default=_json_default))))
    except ValueError as exc:
        raise ValueError(_why_not_sent(exc)) from exc


def _why_not_sent(exc: ValueError) -> str:
    """Why a body cannot be written as JSON, said as what is wrong with it: a number that is not finite, text
    that is not text, or a list or a dict that holds itself."""
    if isinstance(exc, UnicodeEncodeError):
        # The JSON text, and where in it the character is: what comes just before usually names the value.
        text = str(exc.object)
        code = f"U+{ord(text[exc.start]):04X}" if 0 <= exc.start < len(text) else "a surrogate"
        before = text[max(0, exc.start - 40) : exc.start]
        return (
            f"This can't be sent to Kaimei: its text holds a character that cannot be written as UTF-8 ({code}, half of "
            f"a pair whose other half is missing{f', right after {before!r}' if before else ''}). Take it out or "
            "replace it."
        )
    said = str(exc)
    if said.startswith("Out of range float values"):
        return "Infinity can't be sent to Kaimei, because JSON can't hold it. Replace it with a number."
    if said.startswith("Circular reference"):
        return (
            "This can't be sent to Kaimei: it holds itself (a list or a dict that is inside itself), and JSON can't "
            "write that."
        )
    return f"This can't be sent to Kaimei, because it can't be written as JSON: {said}"


def _null_for_nan(value: Any) -> Any:
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, dict):
        return {key: _null_for_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_for_nan(item) for item in value]
    return value


def _dumps(body: Any) -> bytes:
    return json.dumps(body, default=_json_default, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def _json_default(value: Any) -> Any:
    # NumPy arrays and scalars (and anything else array-like) serialize as their Python values.
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _empty_or_decode(response: httpx.Response) -> Any:
    if response.status_code == 204 or not response.content:
        return None
    return _decode(response)


def _should_retry(method: str, response: httpx.Response, keyed: bool = False) -> bool:
    status_code = response.status_code
    if status_code == 429:
        return True
    if keyed and _still_handled(response):
        return True
    return (method in IDEMPOTENT_METHODS or keyed) and status_code in RETRYABLE_STATUS


def _still_handled(response: httpx.Response) -> bool:
    """Whether the server is still working on the first copy of a keyed request: it says so (409
    ``idempotency_key_in_use``), or Cloudflare stopped waiting for it (524) while it went on."""
    if response.status_code == PROXY_TIMEOUT:
        return True
    return response.status_code == 409 and _error_code(response) == "idempotency_key_in_use"


def _handled_delay(response: httpx.Response) -> float:
    """Seconds before asking again for a keyed request's answer: as the API asks (Kaimei API 1.24.0 asks for 5), or
    :data:`STILL_HANDLED_WAIT`. After a 524 the answer may already be stored, so the next try goes soon."""
    if response.status_code == PROXY_TIMEOUT:
        return random.uniform(0.5, 1.5)
    header = response.headers.get("Retry-After")
    try:
        asked = min(max(float(header), 0.0), MAX_RETRY_AFTER) if header else STILL_HANDLED_WAIT
    except ValueError:
        asked = STILL_HANDLED_WAIT
    return asked + random.uniform(0.0, 0.5)


def _error_code(response: httpx.Response) -> Optional[str]:
    body = _decode(response)
    error = body.get("error") if isinstance(body, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def _retry_delay(response: httpx.Response, attempt: int) -> Optional[float]:
    """How long to wait before trying again, or ``None`` when the API asks for longer than is worth blocking for."""
    header = response.headers.get("Retry-After")
    if header:
        try:
            asked = max(float(header), 0.0)
        except ValueError:
            return _backoff(attempt)
        if asked > MAX_RETRY_AFTER:
            return None
        # A little later than asked, and not in step with every other client the same limit stopped.
        return asked + random.uniform(0.0, min(1.0, 0.1 * asked + 0.1))
    return _backoff(attempt)


def _backoff(attempt: int) -> float:
    """Full jitter: anywhere up to the doubling cap, so clients an outage stopped together do not retry together."""
    return random.uniform(0.0, min(0.5 * (2**attempt), 8.0))


def _decode(response: httpx.Response) -> Any:
    if not response.content:
        return None
    try:
        return response.json()
    except json.JSONDecodeError:
        return {"message": response.text}


def _clean_params(params: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not params:
        return {}
    cleaned: Dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            cleaned[key] = "true" if value else "false"
        elif isinstance(value, datetime):
            # A time without a zone is taken as UTC, as the API takes it.
            cleaned[key] = value.isoformat() if value.tzinfo else value.replace(tzinfo=timezone.utc).isoformat()
        else:
            cleaned[key] = value
    return cleaned


def qs(params: Mapping[str, Any]) -> str:
    cleaned = _clean_params(params)
    return urlencode(cleaned, doseq=True)
